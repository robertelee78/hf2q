//! Original cohort bytes and native metadata, never normalized request history.
use super::*;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    path::Component,
};

const WIRE_LIMIT: u64 = 8 * 1024 * 1024;

pub(super) struct Capture {
    pub root: PathBuf,
    pub summary: Value,
    pub plan: Value,
    pub records: Vec<Value>,
    pub requests: Vec<Request>,
    pub count: usize,
}

#[derive(Deserialize)]
pub(super) struct Request {
    pub rank: usize,
    pub index: usize,
    pub wire: String,
    pub request_sha256: String,
    pub request_json_sha256: String,
    pub response_id: String,
    pub prompt_record: usize,
    pub terminal_record: usize,
    pub service_records: Vec<usize>,
    pub commit_record: usize,
    pub cached_tokens: usize,
    pub actual_new_prefill: usize,
    pub partitions: Vec<[usize; 2]>,
    pub decode_rows: Vec<[usize; 2]>,
    pub slot: usize,
    pub generation: u64,
    pub recovery: Value,
    pub commit: Value,
}

pub(super) fn number(v: &Value) -> Result<usize> {
    usize::try_from(v.as_u64().context("missing nonnegative integer")?).map_err(Into::into)
}

pub(super) fn ids(v: &Value) -> Result<Vec<u32>> {
    v.as_array()
        .context("missing native IDs")?
        .iter()
        .map(|id| u32::try_from(id.as_u64().context("invalid native token")?).map_err(Into::into))
        .collect()
}

fn confined(root: &Path, relative: &str) -> Result<PathBuf> {
    let relative = Path::new(relative);
    ensure!(
        !relative.as_os_str().is_empty()
            && relative
                .components()
                .all(|p| matches!(p, Component::Normal(_))),
        "unconfined cohort path: {}",
        relative.display()
    );
    let mut path = root.to_owned();
    for part in relative.components() {
        path.push(part);
        ensure!(
            !path.symlink_metadata()?.file_type().is_symlink(),
            "cohort symlink: {}",
            path.display()
        );
    }
    ensure!(
        path.is_file() && path.canonicalize()?.starts_with(root),
        "cohort file escaped root"
    );
    Ok(path)
}

impl Capture {
    pub fn load(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let summary: Value =
            serde_json::from_reader(File::open(confined(&root, "summary.json")?)?)?;
        ensure!(
            summary["schema"] == "hf2q.omp-port-cohort.v1"
                && summary["status"] == "captured-needs-parent-g3-proof",
            "not a successful original cohort capture"
        );
        let files = summary["files"]
            .as_object()
            .context("missing cohort file digests")?;
        // Check the complete exported evidence, not just the selected requests.
        for (relative, digest) in files {
            ensure!(
                file_hash(&confined(&root, relative)?)?
                    == digest.as_str().context("invalid file digest")?,
                "cohort file hash mismatch: {relative}"
            );
        }
        for required in [
            "plan.json",
            "native-request-map.json",
            "native-records.jsonl",
            "server.log",
        ] {
            ensure!(
                files.contains_key(required),
                "unbound required evidence: {required}"
            );
        }
        let plan: Value = serde_json::from_reader(File::open(confined(&root, "plan.json")?)?)?;
        ensure!(
            plan == summary["plan"]
                && file_hash(&root.join("plan.json"))? == summary["plan_sha256"],
            "frozen plan mismatch"
        );
        let count = number(&summary["count"])?;
        ensure!(
            matches!(count, 1 | 4)
                && plan["clients"].as_array().context("missing clients")?.len() == count,
            "need a genuine one/four-client cohort"
        );
        ensure!(
            plan["cache_policy"] == "fresh-server-per-cohort" && plan["warmup_policy"] == "none",
            "unsupported cohort cache/warmup policy"
        );
        let clients = summary["clients"]
            .as_array()
            .context("missing completed clients")?;
        let cleanup = summary["proxy_cleanup"]
            .as_array()
            .context("missing proxy cleanup")?;
        ensure!(
            clients.len() == count
                && cleanup.len() == count
                && cleanup.iter().all(|c| c["complete"] == true),
            "incomplete cohort cleanup"
        );
        for (rank, client) in clients.iter().enumerate() {
            ensure!(
                number(&client["rank"])? == rank
                    && client["task_completed"] == true
                    && client["frozen_oracle"]["passed"] == true
                    && client["frozen_oracle"]["turns"]
                        .as_array()
                        .context("missing seven verdicts")?
                        .len()
                        == 7
                    && client["fixture"]["passed"] == true
                    && client["fixture"]["verified"] == true,
                "failed/incomplete frozen client {rank}"
            );
        }
        for (name, digest) in summary["sources"]
            .as_object()
            .context("missing collector sources")?
        {
            ensure!(
                Path::new(name).components().count() == 1,
                "invalid collector source name"
            );
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("scripts")
                .join(name);
            ensure!(
                file_hash(&path)? == digest.as_str().context("invalid source digest")?,
                "collector source changed: {name}"
            );
        }
        let arm = summary["arm"].as_str().context("missing capture arm")?;
        let binary = &plan["binaries"][arm];
        ensure!(
            option_env!("HF2Q_BUILD_GIT_SHA").context("G3 executable lacks source binding")?
                == binary["source_commit"],
            "G3 executable source commit differs from frozen serving binary"
        );
        let mut artifacts = BTreeMap::new();
        for artifact in std::iter::once(binary).chain(
            plan["artifacts"]
                .as_array()
                .context("missing plan artifacts")?,
        ) {
            let path = artifact["path"].as_str().context("missing artifact path")?;
            let digest = artifact["sha256"]
                .as_str()
                .context("missing artifact digest")?;
            if let Some(previous) = artifacts.insert(path, digest) {
                ensure!(previous == digest, "contradictory frozen artifact hashes");
            } else {
                validate_artifact(artifact)?;
            }
        }
        let records = std::io::BufRead::lines(std::io::BufReader::new(File::open(
            root.join("native-records.jsonl"),
        )?))
        .map(|line| -> Result<Value> {
            let wrapper: Value = serde_json::from_str(&line?)?;
            ensure!(
                wrapper["log_line"].as_u64().is_some(),
                "missing native log source"
            );
            Ok(wrapper["record"].clone())
        })
        .collect::<Result<Vec<_>>>()?;
        let mut logged = Vec::new();
        for line in std::io::BufRead::lines(std::io::BufReader::new(File::open(
            root.join("server.log"),
        )?)) {
            let line = line?;
            let Ok(event) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let Some(record) = event
                .get("fields")
                .and_then(|fields| fields.get("inkling_record"))
            else {
                continue;
            };
            logged.push(if let Some(json) = record.as_str() {
                serde_json::from_str(json)?
            } else {
                record.clone()
            });
        }
        ensure!(
            logged == records,
            "native JSONL differs from original structured server log"
        );
        let map: Value =
            serde_json::from_reader(File::open(root.join("native-request-map.json"))?)?;
        ensure!(
            map == summary["native_request_map"],
            "native request map differs from summary"
        );
        let mut requests: Vec<Request> = serde_json::from_value(map)?;
        requests.sort_by_key(|request| request.prompt_record);
        let mut seen = BTreeSet::new();
        let mut assigned = BTreeSet::new();
        let mut last = BTreeMap::new();
        for request in &requests {
            ensure!(
                request.rank < count
                    && request.slot < count
                    && seen.insert(request.response_id.clone()),
                "invalid/duplicate request owner"
            );
            ensure!(
                request.prompt_record < request.terminal_record
                    && request.terminal_record < request.commit_record,
                "invalid native request ordering"
            );
            if let Some((commit, generation)) =
                last.insert(request.slot, (request.commit_record, request.generation))
            {
                ensure!(
                    commit < request.prompt_record && generation < request.generation,
                    "overlapping/stale original slot ownership"
                );
            }
            for index in std::iter::once(request.prompt_record)
                .chain(std::iter::once(request.terminal_record))
                .chain(request.service_records.iter().copied())
                .chain(std::iter::once(request.commit_record))
            {
                let record = records
                    .get(index)
                    .context("native record index out of bounds")?;
                ensure!(
                    record["id"] == request.response_id && assigned.insert(index),
                    "crossed/duplicate native record"
                );
            }
            let prompt = &records[request.prompt_record];
            let terminal = &records[request.terminal_record];
            let p = ids(&prompt["ids"])?;
            let g = ids(&terminal["ids"])?;
            ensure!(
                prompt["kind"] == "tokens"
                    && prompt["stage"] == "prompt"
                    && prompt["terminal"].is_null()
                    && terminal["kind"] == "tokens"
                    && matches!(terminal["stage"].as_str(), Some("stop" | "tool_calls"))
                    && prompt["recovery"] == request.recovery
                    && terminal["recovery"] == request.recovery
                    && number(&prompt["cached"])? == request.cached_tokens
                    && number(&terminal["cached"])? == request.cached_tokens
                    && number(&request.recovery["cached"])? == request.cached_tokens
                    && number(&request.recovery["prompt"])? == p.len()
                    && !g.is_empty()
                    && terminal["terminal"] == *terminal["ids"].as_array().unwrap().last().unwrap(),
                "native token metadata mismatch"
            );
            let commit = &records[request.commit_record];
            ensure!(
                commit == &request.commit
                    && commit["kind"] == "commit"
                    && commit["published"] == true
                    && number(&commit["slot"])? == request.slot
                    && commit["generation"].as_u64() == Some(request.generation),
                "unsuccessful/crossed native settlement"
            );
            let mut cursor = request.cached_tokens;
            let mut partitions = Vec::new();
            let mut decode_rows = Vec::new();
            let mut round = None;
            let mut decoding = false;
            for (offset, index) in request.service_records.iter().copied().enumerate() {
                let service = &records[index];
                let before = number(&service["before"])?;
                let after = number(&service["after"])?;
                let next_round = number(&service["round"])?;
                ensure!(
                    request.prompt_record < index
                        && index < request.commit_record
                        && service["kind"] == "service"
                        && number(&service["slot"])? == request.slot
                        && service["generation"].as_u64() == Some(request.generation)
                        && number(&service["cached"])? == request.cached_tokens
                        && service["cancelled"] == false
                        && service["finished"] == (offset + 1 == request.service_records.len())
                        && round.is_none_or(|r| next_round > r)
                        && before == cursor
                        && after >= before,
                    "invalid original service lifecycle"
                );
                round = Some(next_round);
                cursor = after;
                match service["phase"].as_str() {
                    Some("prefill") => {
                        ensure!(
                            !decoding && after <= p.len(),
                            "prefill after decode/outside prompt"
                        );
                        if after > before {
                            partitions.push([before, after]);
                        }
                    }
                    Some("decode") => {
                        decoding = true;
                        ensure!(
                            before >= p.len() && after <= before + 1,
                            "non-scalar generated feedback"
                        );
                        if after > before {
                            decode_rows.push([before, after]);
                        }
                    }
                    _ => anyhow::bail!("unknown native service phase"),
                }
            }
            ensure!(
                partitions == request.partitions
                    && decode_rows == request.decode_rows
                    && partitions.first().map(|p| p[0]) == Some(request.cached_tokens)
                    && partitions.last().map(|p| p[1]) == Some(p.len())
                    && request.actual_new_prefill == p.len() - request.cached_tokens
                    && cursor == p.len() + g.len() - 1
                    && number(
                        &records[*request
                            .service_records
                            .last()
                            .context("missing native service")?]["generated"]
                    )? == g.len(),
                "recorded physical work/consumed generated IDs mismatch"
            );
            ensure!(
                files.contains_key(&format!("{}/request.http", request.wire))
                    && files.contains_key(&format!("{}/response.http", request.wire)),
                "unbound original wire files"
            );
        }
        ensure!(
            assigned.len() == records.len(),
            "foreign/unmapped native records"
        );
        for rank in 0..count {
            let observations = clients[rank]["observations"]
                .as_array()
                .context("missing rank observations")?;
            let mut indices = BTreeSet::new();
            for request in requests.iter().filter(|r| r.rank == rank) {
                ensure!(
                    indices.insert(request.index),
                    "duplicate rank request index"
                );
                let observation = observations
                    .get(request.index)
                    .context("rank request index outside observations")?;
                ensure!(
                    observation["measured"]["response_id"] == request.response_id
                        && observation["request_sha256"] == request.request_sha256
                        && format!(
                            "rank-{rank}/{}",
                            observation["wire"]
                                .as_str()
                                .context("missing observation wire")?
                        ) == request.wire,
                    "rank wire/native request identity mismatch"
                );
                ensure!(
                    (request.index == 0
                        && request.cached_tokens == 0
                        && request.recovery["source"] == "cold")
                        || (request.index > 0 && request.cached_tokens > 0),
                    "missing measured cold bootstrap/positive followup"
                );
            }
            ensure!(
                indices.len() == observations.len(),
                "missing original rank requests"
            );
        }
        Ok(Self {
            root,
            summary,
            plan,
            records,
            requests,
            count,
        })
    }

    pub fn wire(&self, request: &Request) -> Result<Vec<u8>> {
        let raw = bounded(&confined(
            &self.root,
            &format!("{}/request.http", request.wire),
        )?)?;
        ensure!(
            hex::encode(Sha256::digest(&raw)) == request.request_sha256,
            "original request hash mismatch"
        );
        let (head, body) = split(&raw)?;
        let head = std::str::from_utf8(head)?;
        let mut lines = head.split("\r\n");
        ensure!(
            lines.next() == Some("POST /v1/chat/completions HTTP/1.1"),
            "wrong original route"
        );
        let mut length = None;
        for line in lines {
            let (name, value) = line.split_once(':').context("invalid HTTP header")?;
            ensure!(
                !name.eq_ignore_ascii_case("x-hf2q-session-id")
                    && !name.eq_ignore_ascii_case("transfer-encoding")
                    && !name.eq_ignore_ascii_case("expect"),
                "unsupported/vendor request header"
            );
            if name.eq_ignore_ascii_case("content-encoding") {
                ensure!(value.trim() == "identity", "encoded request");
            }
            if name.eq_ignore_ascii_case("content-length") {
                ensure!(
                    length.replace(value.trim().parse::<usize>()?).is_none(),
                    "duplicate request length"
                );
            }
        }
        ensure!(
            length == Some(body.len())
                && hex::encode(Sha256::digest(body)) == request.request_json_sha256,
            "changed original request body"
        );
        let json: Value = serde_json::from_slice(body)?;
        ensure!(
            json["stream"] == true && json["model"] == self.plan["model"],
            "changed original model/surface"
        );
        Ok(body.to_vec())
    }

    pub fn response(&self, request: &Request) -> Result<Value> {
        let raw = bounded(&confined(
            &self.root,
            &format!("{}/response.http", request.wire),
        )?)?;
        let (head, mut chunks) = split(&raw)?;
        let head = std::str::from_utf8(head)?;
        ensure!(
            head.starts_with("HTTP/1.1 200 ")
                && head.split("\r\n").skip(1).any(|h| {
                    h.split_once(':').is_some_and(|(k, v)| {
                        k.eq_ignore_ascii_case("transfer-encoding")
                            && v.trim().eq_ignore_ascii_case("chunked")
                    })
                }),
            "not an original chunked successful response"
        );
        let mut sse = Vec::new();
        loop {
            let end = chunks
                .windows(2)
                .position(|w| w == b"\r\n")
                .context("truncated chunk size")?;
            ensure!(end <= 16, "oversized chunk size");
            let n = usize::from_str_radix(std::str::from_utf8(&chunks[..end])?, 16)?;
            chunks = &chunks[end + 2..];
            ensure!(
                n <= chunks.len().saturating_sub(2) && chunks.get(n..n + 2) == Some(b"\r\n"),
                "truncated chunk body"
            );
            if n == 0 {
                ensure!(chunks.len() == 2, "response trailers/trailing bytes");
                break;
            }
            sse.extend_from_slice(&chunks[..n]);
            chunks = &chunks[n + 2..];
        }
        let sse = std::str::from_utf8(&sse)?;
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls: BTreeMap<usize, (String, String)> = BTreeMap::new();
        let mut finish = None;
        let mut usage = None;
        let mut done = false;
        for event in sse.split("\n\n").filter(|event| !event.is_empty()) {
            let data = event
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect::<Vec<_>>()
                .join("\n");
            ensure!(!data.is_empty() && !done, "invalid SSE event");
            if data == "[DONE]" {
                ensure!(finish.is_some(), "premature SSE DONE");
                done = true;
                continue;
            }
            let event: Value = serde_json::from_str(&data)?;
            ensure!(
                event["id"] == request.response_id
                    && event["object"] == "chat.completion.chunk"
                    && event.get("error").is_none()
                    && finish.is_none(),
                "crossed/failed original stream"
            );
            let choices = event["choices"].as_array().context("missing SSE choice")?;
            ensure!(
                choices.len() == 1 && choices[0]["index"] == 0,
                "unexpected SSE choices"
            );
            let choice = &choices[0];
            let delta = &choice["delta"];
            if let Some(piece) = delta["content"].as_str() {
                text.push_str(piece);
            }
            if let Some(piece) = delta["reasoning_content"].as_str() {
                reasoning.push_str(piece);
            }
            if let Some(fragments) = delta["tool_calls"].as_array() {
                for fragment in fragments {
                    let call = calls.entry(number(&fragment["index"])?).or_default();
                    if let Some(name) = fragment["function"]["name"].as_str() {
                        call.0.push_str(name);
                    }
                    if let Some(arguments) = fragment["function"]["arguments"].as_str() {
                        call.1.push_str(arguments);
                    }
                }
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish = Some(reason.to_owned());
                usage = Some(event["usage"].clone());
            }
        }
        ensure!(done, "incomplete original SSE");
        let p = ids(&self.records[request.prompt_record]["ids"])?;
        let g = ids(&self.records[request.terminal_record]["ids"])?;
        let usage = usage.context("missing terminal usage")?;
        ensure!(
            number(&usage["prompt_tokens"])? == p.len()
                && number(&usage["completion_tokens"])? == g.len()
                && number(&usage["prompt_tokens_details"]["cached_tokens"])?
                    == request.cached_tokens
                && finish.as_deref() == self.records[request.terminal_record]["stage"].as_str(),
            "wire/native usage or finish mismatch"
        );
        let calls = calls
            .into_iter()
            .enumerate()
            .map(|(expected, (index, (name, arguments)))| -> Result<Value> {
                ensure!(index == expected, "noncontiguous ordered tool calls");
                Ok(json!({"name":name,"arguments":serde_json::from_str::<Value>(&arguments)?}))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({"text":text,"reasoning":reasoning,"finish":finish,"calls":calls}))
    }
}

pub(super) fn validate_artifact(entry: &Value) -> Result<PathBuf> {
    let path = PathBuf::from(entry["path"].as_str().context("missing artifact path")?);
    ensure!(
        path.is_absolute() && path.symlink_metadata()?.is_file(),
        "artifact must be an absolute regular non-symlink file"
    );
    ensure!(
        file_hash(&path)? == entry["sha256"].as_str().context("missing artifact hash")?,
        "artifact hash mismatch: {}",
        path.display()
    );
    Ok(path)
}

fn bounded(path: &Path) -> Result<Vec<u8>> {
    ensure!(
        path.metadata()?.len() <= WIRE_LIMIT,
        "wire file exceeds capture budget"
    );
    let mut bytes = Vec::new();
    File::open(path)?
        .take(WIRE_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= WIRE_LIMIT,
        "wire file grew beyond capture budget"
    );
    Ok(bytes)
}

fn split(raw: &[u8]) -> Result<(&[u8], &[u8])> {
    let boundary = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("missing HTTP boundary")?;
    ensure!(boundary <= 65536, "oversized HTTP headers");
    Ok((&raw[..boundary], &raw[boundary + 4..]))
}
