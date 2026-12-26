//! B6-bound trained teacher replay. No score at a rejected suffix can be
//! relabelled as a committed position. Load through the actual serving gate.
use super::*;
use crate::core::deepseek_v41_encoding::{EncodeOptions, ThinkingMode};
use crate::inference::models::deepseek4::flash1017::PromptScratch;
use crate::serve::kv_persist::lcp_registry::LcpResumeBudget;
use mlx_native::MlxBuffer;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, io::Write};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
enum Profile {
    #[serde(rename = "c9a")]
    C9a,
    #[serde(rename = "m2-ista-target-only")]
    M2IstaTargetOnly,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Manifest {
    Legacy(Vec<Case>),
    V2 {
        schema: String,
        profile: Profile,
        context: u32,
        cases: Vec<Case>,
    },
}

impl Manifest {
    fn parse(raw: &[u8]) -> Result<(Profile, u32, Vec<Case>)> {
        let (profile, context, cases) = match serde_json::from_slice(raw)? {
            Self::Legacy(cases) => (Profile::C9a, 8192, cases),
            Self::V2 { schema, profile, context, cases } => {
                ensure!(schema == "hf2q/adr066-teacher-v2", "unknown teacher schema");
                (profile, context, cases)
            }
        };
        ensure!(context > 0, "teacher context must be positive");
        ensure!(!cases.is_empty(), "no teacher rows");
        if profile == Profile::M2IstaTargetOnly {
            ensure!(
                cases.iter().all(|case| case.draft_blocks.is_empty()
                    && case.records.iter().all(|record| record.mode != "draft")),
                "target-only teacher cannot contain draft records"
            );
        }
        Ok((profile, context, cases))
    }
}

#[derive(Deserialize)]
struct Case {
    name: String,
    session: usize,
    #[serde(default)]
    primer: Vec<usize>,
    donor: Option<Vec<u32>>,
    prompt: usize,
    count: usize,
    ids: Vec<u32>,
    records: Vec<Record>,
    image: Option<String>,
    forwarded: Vec<u32>,
    cached: usize,
    targets: Vec<(usize, usize)>,
    draft_blocks: Vec<usize>,
}

#[derive(Deserialize)]
struct Record {
    mode: String,
    at: usize,
    ids: Vec<u32>,
    tail: usize,
}

impl Case {
    fn images(
        &self,
        encoder: &mut Option<crate::inference::vision::deepseek41::VisionEncoder>,
    ) -> Result<
        Option<(
            crate::inference::vision::PromptPictures,
            Vec<crate::inference::models::deepseek4::flash1017::ImageSpan>,
        )>,
    > {
        use crate::core::deepseek_v41_encoding::OrderedValue;
        let Some(url) = &self.image else {
            return Ok(None);
        };
        ensure!(
            url.starts_with("data:image/png;base64,"),
            "only inline teacher PNGs"
        );
        let mut raw = self.ids[..self.prompt].to_vec();
        raw.dedup_by(|a, b| *a == 129264 && *b == 129264);
        let record = OrderedValue::Object(vec![("url".into(), OrderedValue::String(url.clone()))]);
        let (expanded, images) = vision::PromptImages::expand(&raw, &[record], usize::MAX, None)?;
        ensure!(
            expanded == self.ids[..self.prompt],
            "teacher image position or grid changed"
        );
        let mut spans = Vec::new();
        images.encode(encoder.as_mut(), &super::super::engine_supervisor::EngineSupervisor::new(), 0..self.prompt, &mut { usize::MAX }, &mut spans)?;
        Ok(Some((images.pictures, spans)))
    }
}

fn write_scores(
    file: &mut fs::File,
    logits: &MlxBuffer,
    range: std::ops::Range<usize>,
) -> Result<()> {
    let rows = logits.as_logical_slice::<f32>()?;
    ensure!(
        rows.len() % 129280 == 0 && range.end <= rows.len() / 129280,
        "invalid output extent"
    );
    let scores = &rows[range.start * 129280..range.end * 129280];
    ensure!(
        scores.iter().all(|v| v.is_finite()),
        "non-finite trained output"
    );
    file.write_all(bytemuck::cast_slice(scores))?;
    Ok(())
}

#[test]
#[ignore = "requires a bound teacher ledger, matched model and exclusive Studio reservation"]
fn trained_served_logits() -> Result<()> {
    let path = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .with_context(|| format!("set {name}"))
    };
    let ledger = fs::read(path("HF2Q_G7_LEDGER")?)?;
    let digest = hex::encode(Sha256::digest(&ledger));
    ensure!(
        digest == std::env::var("HF2Q_G7_SHA256")?,
        "unbound teacher ledger"
    );
    let (profile, context, cases) = Manifest::parse(&ledger)?;
    let output = path("HF2Q_G7_OUTPUT")?;
    fs::create_dir(&output)?;
    let options = LoadOptions {
        model_path: path("MODEL")?,
        tokenizer_path: None,
        config_path: None,
        dwq_overlay_path: None,
        kv_persist_dir: None,
        kv_persist_budget_bytes: 0,
        glp_path: None,
        glp_alpha: None,
        kv_graft_path: None,
        mmproj_path: std::env::var_os("HF2Q_G7_MMPROJ")
            .map(PathBuf::from)
            .map(ProjectorPath::Named),
        lcp_resume_budget: LcpResumeBudget::DEFAULT,
    };
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut loaded = Deepseek41LoadedModel::load_with_context(&options, Some(context), None)?;
    ensure!(loaded.adaptive_draft(), "expected a served target");
    match profile {
        Profile::C9a => ensure!(loaded.draft.is_some(), "expected DSpark"),
        Profile::M2IstaTargetOnly => {
            ensure!(loaded.draft.is_none(), "target-only teacher loaded a drafter");
        }
    }
    let draft = loaded.draft.as_ref();
    let mut session = None;
    for (i, case) in cases.iter().enumerate() {
        let p = case.prompt;
        ensure!(
            p > 0
                && case.count > 0
                && case.targets.len() == case.count
                && case.ids.len() == p + case.count - 1,
            "incomplete committed ledger"
        );
        let prompt = &case.ids[..p];
        let mode = if case.image.is_some() {
            "vision"
        } else {
            "main"
        };
        let mut main = fs::File::create_new(output.join(format!("{i:03}.{mode}.f32")))?;
        let mut stages = if case.draft_blocks.is_empty() {
            None
        } else {
            Some(fs::File::create_new(output.join(format!("{i:03}.dspark.f32")))?)
        };
        let images = case.images(&mut loaded.vision)?;
        let options = EncodeOptions::new(ThinkingMode::Chat);
        if session != Some(case.session) {
            loaded.session.reset()?;
            session = Some(case.session);
            if let Some(donor) = &case.donor {
                ensure!(
                    case.primer.is_empty() && images.is_none() && case.records[0].mode == "replay",
                    "unexpected approximate restore"
                );
                let init = loaded.session.prefill_with(
                    donor,
                    &options,
                    None,
                    &Default::default(),
                    |model, chunk, remaining, scratch| {
                        model.prompt_chunk(chunk, &[], remaining, draft, scratch)
                    },
                )?;
                ensure!(init.cached_tokens == 0, "slice donor not cold");
                loaded
                    .session
                    .teacher_slice(prompt, case.cached, &options, draft)?;
                eprintln!("{} approximate SWA replay at {}", case.name, case.cached);
            } else if !case.primer.is_empty() {
                ensure!(
                    images.is_none() && case.cached + 1 == p,
                    "unexpected initialized prompt"
                );
                let mut spans = case.primer.iter();
                let cold = loaded.session.prefill_with(
                    prompt,
                    &options,
                    None,
                    &Default::default(),
                    |model, mut chunk, remaining, scratch| {
                        if model.cache().position() == p - 1 {
                            return model.prompt_chunk(chunk, &[], remaining, draft, scratch);
                        }
                        let mut output = None;
                        while !chunk.is_empty() {
                            let width = *spans.next().context("missing initializer span")?;
                            ensure!(
                                width > 0 && width <= chunk.len(),
                                "invalid initializer span"
                            );
                            let (ids, rest) = chunk.split_at(width);
                            output = model.prompt_chunk(
                                ids,
                                &[],
                                remaining + rest.len(),
                                draft,
                                scratch,
                            )?;
                            chunk = rest;
                        }
                        Ok(output)
                    },
                )?;
                ensure!(
                    cold.cached_tokens == 0 && spans.next().is_none(),
                    "incomplete cold initialization"
                );
            }
        } else {
            ensure!(
                case.primer.is_empty() && case.donor.is_none(),
                "unexpected mid-session initializer"
            );
        }
        loaded.session.teacher_anchor(
            prompt,
            &options,
            &images.as_ref().map(|x| x.0.clone()).unwrap_or_default(),
            case.cached,
        )?;

        let mut spans = case.records[..=case.targets[0].0]
            .iter()
            .filter(|x| matches!(x.mode.as_str(), "last" | "encode"));
        let prefill = loaded.session.prefill_with(
            prompt,
            &options,
            None,
            &images.as_ref().map(|x| x.0.clone()).unwrap_or_default(),
            |model, chunk, remaining, scratch| {
                let block = spans.next().context("missing reference prefill span")?;
                ensure!(
                    block.at == model.cache().position() && block.ids == chunk,
                    "teacher changed prefill schedule at {}",
                    case.name
                );
                let row = model.prompt_chunk(
                    chunk,
                    images.as_ref().map_or(&[], |x| x.1.as_slice()),
                    remaining,
                    draft,
                    scratch,
                )?;
                ensure!(
                    row.is_some() == (block.mode == "last"),
                    "different encoder boundary at {}",
                    case.name
                );
                Ok(row)
            },
        )?;
        ensure!(spans.next().is_none(), "unconsumed prefill span");
        eprintln!(
            "{} prompt={} cached={} rows={}",
            case.name, p, prefill.cached_tokens, case.count
        );
        ensure!(
            prefill.cached_tokens == case.cached,
            "teacher restored a different prefix"
        );
        let n = prefill.logits.shape()[0];
        write_scores(&mut main, &prefill.logits, n - 1..n)?;
        ensure!(case.forwarded.len() <= 2, "unexpected teacher suffix");
        let extent = case.ids.len() + case.forwarded.len();
        let mut scored = 1;
        let mut emitted = 0;
        let mut scratch = PromptScratch::default();
        for (j, block) in case.records.iter().enumerate() {
            if block.mode == "draft" && case.draft_blocks.contains(&j) {
                let draft = draft.context("draft row without DSpark")?;
                let model = loaded.session.decode_model()?;
                ensure!(
                    model.cache().position() == block.at && block.ids[0] == case.ids[block.at],
                    "wrong draft prefix"
                );
                ensure!(block.ids.len() == 6, "invalid draft block");
                let proposal = draft.teacher_block(model, block.ids[..5].try_into()?)?;
                let chain = proposal.ids.as_logical_slice::<i32>()?;
                ensure!(chain.len() == block.ids.len(), "draft width");
                write_scores(
                    stages.as_mut().context("missing draft output")?,
                    &proposal.logits,
                    0..chain.len() - 1,
                )?;
                emitted += 1;
                continue;
            }
            let start = loaded.session.decode_model()?.cache().position();
            // Score only committed predictions. The verified final token
            // and EOS have no scored successor, but their original block
            // width still determines the next turn's target and draft KV.
            ensure!(start <= extent, "teacher exceeded committed prefix");
            let terminal = scored == case.count;
            if terminal {
                if start == extent || !matches!(block.mode.as_str(), "last" | "all") {
                    continue;
                }
            } else if case.targets[scored].0 != j {
                continue;
            }
            let scores = case.targets[scored..]
                .iter()
                .take_while(|(index, _)| *index == j)
                .count();
            let keep = if scored + scores == case.count {
                block.ids.len().min(extent - start)
            } else {
                scores
            };
            ensure!(
                matches!(block.mode.as_str(), "last" | "all")
                    && block.at == start
                    && block.tail == 0
                    && block.ids.len() <= 24
                    && keep > 0
                    && scores <= keep
                    && keep <= block.ids.len(),
                "wrong target block at {}:{}",
                case.name,
                start
            );
            ensure!(
                case.targets[scored..scored + scores]
                    .iter()
                    .enumerate()
                    .all(|(idx, &(_, k))| idx == k),
                "non-contiguous target rows"
            );
            ensure!(
                case.ids
                    .iter()
                    .chain(&case.forwarded)
                    .skip(start)
                    .take(keep)
                    .eq(&block.ids[..keep]),
                "wrong prefix at {}:{}",
                case.name,
                start
            );
            if let Some(draft) = draft {
                let model = loaded.session.decode_model()?;
                let anchor = model.cache().snapshot()?;
                let (logits, taps, pools) = model.verify_block(&block.ids, false, None)?;
                write_scores(&mut main, &logits, 0..scores)?;
                if keep < block.ids.len() {
                    model.cache().retain_verified(&anchor, keep, pools)?;
                }
                draft.capture(model, &taps, 0..keep)?;
            } else {
                for (k, &token) in block.ids[..keep].iter().enumerate() {
                    let logits = loaded.session.commit_token(token, &mut scratch)?;
                    if k < scores {
                        write_scores(&mut main, &logits, 0..1)?;
                    }
                }
            }
            scored += scores;
        }
        ensure!(
            loaded.session.decode_model()?
                .cache()
                .committed_tokens()
                .iter()
                .eq(case.ids.iter().chain(&case.forwarded))
                && scored == case.count
                && emitted == case.draft_blocks.len(),
            "incomplete teacher case {}",
            case.name
        );
    }
    fs::write(output.join("binding"), digest)?;
    Ok(())
}

#[test]
fn manifest_keeps_legacy_c9a_and_requires_explicit_target_only() -> Result<()> {
    let case = serde_json::json!({
        "name": "manifest", "session": 0, "prompt": 1, "count": 1, "ids": [31],
        "records": [{"mode": "last", "at": 0, "ids": [31], "tail": 0}],
        "forwarded": [], "cached": 0, "targets": [[0, 0]], "draft_blocks": []
    });
    let parse = |value: &serde_json::Value| {
        Manifest::parse(&serde_json::to_vec(value)?)
    };
    let legacy = parse(&serde_json::json!([case.clone()]))?;
    assert_eq!((legacy.0, legacy.1), (Profile::C9a, 8192));
    let mut explicit = serde_json::json!({
        "schema": "hf2q/adr066-teacher-v2",
        "profile": "m2-ista-target-only", "context": 16384, "cases": [case]
    });
    let target = parse(&explicit)?;
    assert_eq!((target.0, target.1), (Profile::M2IstaTargetOnly, 16384));
    explicit["cases"][0]["draft_blocks"] = serde_json::json!([0]);
    assert!(parse(&explicit).is_err());
    explicit["cases"][0]["draft_blocks"] = serde_json::json!([]);
    explicit["cases"][0]["records"][0]["mode"] = serde_json::json!("draft");
    assert!(parse(&explicit).is_err());
    explicit["profile"] = serde_json::json!("c9a");
    assert_eq!(parse(&explicit)?.0, Profile::C9a);
    for (field, invalid) in [
        ("schema", serde_json::json!("hf2q/adr066-teacher-v3")),
        ("profile", serde_json::json!("target-only")),
        ("context", serde_json::json!(0)),
        ("context", serde_json::json!(-1)),
        ("context", serde_json::json!(1.5)),
        ("context", serde_json::json!(4294967296_u64)),
        ("cases", serde_json::json!([])),
    ] {
        let mut changed = explicit.clone();
        changed[field] = invalid;
        assert!(parse(&changed).is_err(), "accepted invalid {field}");
    }
    for field in ["schema", "profile", "context", "cases"] {
        let mut missing = explicit.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(parse(&missing).is_err(), "accepted missing {field}");
    }
    Ok(())
}
