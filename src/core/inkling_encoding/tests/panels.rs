//! Cross-check C3 image, retrieval and coding carriers with S1 before inference.
use super::*;
use std::io::{BufRead, BufReader};

#[derive(Deserialize)]
struct Tokens {
    row: usize,
    prompt_ids: Vec<u32>,
    answer_ids: Vec<u32>,
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn media(request: &Value, record: &Value) -> Result<Vec<ImageSize>> {
    let content = &request["messages"][0]["content"];
    if content.is_string() {
        ensure!(record.get("images").is_none(), "missing media");
        return Ok(Vec::new());
    }
    let parts = content.as_array().context("expected multimodal content")?;
    let images = record["images"]
        .as_array()
        .context("missing image bindings")?;
    ensure!(
        parts.len() == images.len() + 1 && matches!(images.len(), 1 | 2),
        "bad image count"
    );
    let mut sizes = Vec::new();
    for (part, binding) in parts[1..].iter().zip(images) {
        let data = part["image_url"]["url"]
            .as_str()
            .and_then(|s| s.strip_prefix("data:image/png;base64,"))
            .context("expected inline PNG")?;
        let png = STANDARD.decode(data)?;
        ensure!(
            binding["sha256"] == digest(&png),
            "image order or content changed"
        );
        let (width, height) =
            image::ImageReader::with_format(std::io::Cursor::new(png), image::ImageFormat::Png)
                .into_dimensions()?;
        ensure!(
            (width, height) == (640, 320) && binding["grid_hw"] == json!([8, 16]),
            "wrong B3 image geometry"
        );
        sizes.push(ImageSize { width, height });
    }
    Ok(sizes)
}

#[test]
#[ignore = "H assets; HF2Q_INKLING_PANEL and independently retained HF2Q_INKLING_PANEL_SHA256"]
fn native_profile_panel() -> Result<()> {
    let tok = InklingTokenizer::load(&PathBuf::from(
        std::env::var_os("HF2Q_INKLING_SOURCE").context("need H assets")?,
    ))?;
    let root = PathBuf::from(std::env::var_os("HF2Q_INKLING_PANEL").context("missing panel")?);
    let data = std::fs::read(root.join("manifest.json"))?;
    let sha = digest(&data);
    ensure!(
        sha == std::env::var("HF2Q_INKLING_PANEL_SHA256")?,
        "wrong panel"
    );
    let manifest: Value = serde_json::from_slice(&data)?;
    ensure!(
        matches!(
            manifest["schema"].as_str(),
            Some(
                "hf2q.adr070.image-carrier.v1"
                    | "hf2q.adr070.retrieval.inputs.v1"
                    | "hf2q.adr070.coding.inputs.v1"
            )
        ) && manifest["seal"]
            == digest(include_bytes!(
                "../../../../scripts/fixtures/adr070-gates.json"
            )),
        "wrong panel authority"
    );
    let mut files = ["requests.jsonl", "ids.jsonl", "receipts.jsonl"]
        .map(|name| {
            Ok::<_, std::io::Error>((
                name,
                BufReader::new(std::fs::File::open(root.join(name))?),
                Sha256::new(),
                Vec::new(),
            ))
        })
        .into_iter()
        .collect::<std::io::Result<Vec<_>>>()?;
    let rows = manifest["rows"].as_u64().context("missing row count")? as usize;
    ensure!(rows > 0, "empty panel");
    let coding = manifest["schema"] == "hf2q.adr070.coding.inputs.v1";
    let mut previous = Vec::new();
    let mut tokens = 0usize;
    for row in 0..rows {
        for (_, reader, hash, line) in &mut files {
            line.clear();
            reader.read_until(b'\n', line)?;
            hash.update(&line);
            ensure!(line.pop() == Some(b'\n'), "incomplete row {row}");
        }
        let wire = &files[0].3;
        let ids: Tokens = serde_json::from_slice(&files[1].3)?;
        let record: Value = serde_json::from_slice(&files[2].3)?;
        ensure!(
            row == ids.row
                && record["row"] == row
                && record["request_sha256"] == digest(wire)
                && record["ids_sha256"] == digest(&files[1].3),
            "unbound input row {row}"
        );
        let body: Value = serde_json::from_slice(wire)?;
        let sizes = media(&body, &record)?;
        let prompt = tok.render(&serde_json::from_slice(wire)?, &sizes)?;
        let n = prompt.ids.len();
        ensure!(
            prompt.ids == ids.prompt_ids
                && record["prompt_tokens"] == n
                && (coding
                    || (n >= 128
                        && record["prime_tokens"] == n - 128
                        && record["context"] == n + 512
                        && body["max_tokens"] == 512))
                && prompt.images.len() == sizes.len(),
            "wrong prompt row {row}"
        );
        for (i, range) in prompt.images.iter().enumerate() {
            let view = &record["images"][i];
            ensure!(
                view["start"] == range.start && view["end"] == range.end,
                "patch offset drift"
            );
        }
        tokens += n;
        let mut prompt = prompt;
        let patches = std::mem::take(&mut prompt.images);
        if coding {
            ensure!(
                rows == 31
                    && sizes.is_empty()
                    && record["panel"] == "coding"
                    && record["context"] == 8192
                    && n + 4096 <= 8192
                    && body["max_completion_tokens"] == 4096
                    && body["reasoning_effort"] == manifest["effort"]
                    && body["stream"] == manifest["stream"]
                    && prompt.ids.starts_with(&previous)
                    && record["prime_tokens"] == previous.len(),
                "wrong coding continuation {row}"
            );
            if row >= 7 {
                ensure!(record["instance"] == row - 7, "wrong instance");
            }
            previous.clear();
            if row == 6 {
                ensure!(
                    record["expected_assistant"].is_null() && ids.answer_ids.is_empty(),
                    "free-text report cannot use a canned answer"
                );
            } else {
                let call: Message = serde_json::from_value(record["expected_assistant"].clone())?;
                let before = prompt.call_count();
                let suffix = prompt.bridge(&tok, &[call], &[])?;
                ensure!(
                    suffix.call_count() == before + 1 && suffix.ids == ids.answer_ids,
                    "wrong native tool response {row}"
                );
                if row < 6 {
                    previous = ids.prompt_ids;
                    previous.extend(suffix.ids);
                }
            }
        } else {
            let answer = &record["expected_answer"];
            let text = answer
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| answer.to_string());
            let mut expected = vec![ASSISTANT, TEXT];
            expected.extend(tok.ordinary(&text)?);
            expected.extend([END, EOS]);
            ensure!(ids.answer_ids == expected, "wrong answer row {row}");
        }
        eprintln!(
            "{}",
            json!({"panel":sha,"row":row,"tokens":n,"patches":patches,"request":record["request_sha256"],"ids":record["ids_sha256"]})
        );
    }
    ensure!(
        !coding || (tokens >= 4096 && manifest["prompt_tokens"] == tokens),
        "incomplete coding workload"
    );
    for (name, mut reader, hash, _) in files {
        ensure!(
            reader.fill_buf()?.is_empty()
                && manifest["files_sha256"][name] == hex::encode(hash.finalize()),
            "unexpected or changed {name}"
        );
    }
    Ok(())
}
