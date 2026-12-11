use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::super::model::Deepseek4Model;
use super::record::sha;

pub(super) struct Settings {
    pub model: PathBuf,
    pub output: PathBuf,
    pub corpus: Value,
    pub corpus_sha256: String,
    pub corpus_id: String,
    pub tokens: Vec<u32>,
    pub route: String,
    pub mode: String,
    pub runs: usize,
}

fn required(name: &str) -> Result<String> {
    env::var(name).with_context(|| format!("set {name}"))
}

fn physical(path: &Path, fresh: bool) -> Result<PathBuf> {
    ensure!(path.is_absolute(), "capture paths must be absolute");
    let mut prefix = PathBuf::new();
    let count = path.components().count();
    for (index, component) in path.components().enumerate() {
        ensure!(
            !matches!(component, Component::ParentDir | Component::CurDir),
            "noncanonical capture path"
        );
        prefix.push(component.as_os_str());
        if fresh && index + 1 == count {
            ensure!(
                fs::symlink_metadata(&prefix)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
                "output must be fresh"
            );
        } else {
            ensure!(
                !fs::symlink_metadata(&prefix)?.file_type().is_symlink(),
                "capture path symlink"
            );
        }
    }
    Ok(path.to_owned())
}

impl Settings {
    pub fn read() -> Result<Self> {
        let mode = required("HF2Q_B1_MODE")?;
        let route = required("HF2Q_B1_ROUTE")?;
        ensure!(
            matches!(mode.as_str(), "production" | "diagnostic"),
            "unknown capture mode"
        );
        ensure!(
            matches!(
                route.as_str(),
                "serial"
                    | "one_shot"
                    | "sequential"
                    | "cooperative2"
                    | "cooperative4"
                    | "joint4"
                    | "mixed"
                    | "diagnostic"
            ),
            "unknown route"
        );
        ensure!(
            (mode == "diagnostic") == (route == "diagnostic"),
            "diagnostic/production route mismatch"
        );
        let allowed = [
            "HF2Q_DEEPSEEK4_GGUF",
            "HF2Q_B1_CORPUS",
            "HF2Q_B1_OUTPUT",
            "HF2Q_B1_MODE",
            "HF2Q_B1_ROUTE",
            "HF2Q_B1_CORPUS_ID",
            "HF2Q_B1_RUNS",
        ];
        for (key, _) in env::vars_os() {
            let name = key.to_string_lossy();
            let numerical = ["HF2Q_", "MLX_", "METAL_", "MTL_"]
                .iter()
                .any(|prefix| name.starts_with(prefix));
            ensure!(
                !numerical
                    || allowed.contains(&name.as_ref())
                    || (mode == "diagnostic" && name == "HF2Q_DEEPSEEK_DUMP_LAYER_DIR"),
                "unexpected numerical environment {name}"
            );
        }
        let runs = env::var_os("HF2Q_B1_RUNS")
            .map(|s| {
                s.into_string()
                    .map_err(|_| anyhow::anyhow!("HF2Q_B1_RUNS is not UTF8"))?
                    .parse::<usize>()
                    .context("invalid measured run count")
            })
            .transpose()?
            .unwrap_or(5);
        ensure!(
            runs == 1 || runs == 5,
            "only one or five measured runs accepted"
        );
        let model = physical(Path::new(&required("HF2Q_DEEPSEEK4_GGUF")?), false)?;
        ensure!(
            fs::metadata(&model)?.is_file() && fs::metadata(&model)?.len() == 107_431_343_264,
            "canonical model extent mismatch"
        );
        let corpus_path = physical(Path::new(&required("HF2Q_B1_CORPUS")?), false)?;
        let raw = fs::read(corpus_path)?;
        let corpus: Value = serde_json::from_slice(&raw)?;
        let corpus_id = required("HF2Q_B1_CORPUS_ID")?;
        let expected = match corpus_id.as_str() {
            "agentic" => 6684,
            "prompt128" => 128,
            "prompt2048" => 2048,
            "prompt9000" => 9000,
            _ => anyhow::bail!("unknown corpus ID"),
        };
        let entries = corpus["corpora"].as_array().context("corpora array")?;
        let matching = entries
            .iter()
            .filter(|v| v["id"] == corpus_id)
            .collect::<Vec<_>>();
        ensure!(matching.len() == 1, "corpus selection not unique");
        let tokens = matching[0]["token_ids"]
            .as_array()
            .context("token vector")?
            .iter()
            .map(|v| {
                u32::try_from(v.as_u64().context("token ID must be u32")?)
                    .context("token ID exceeds u32")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            tokens.len() == expected && tokens.iter().all(|&t| t < 129_280),
            "corpus length/vocabulary mismatch"
        );
        let output = physical(Path::new(&required("HF2Q_B1_OUTPUT")?), true)?;
        if let Some(dump) = env::var_os("HF2Q_DEEPSEEK_DUMP_LAYER_DIR") {
            ensure!(
                PathBuf::from(dump) == output.join("warmup/diagnostics"),
                "diagnostic directory must match warmup endpoint"
            );
        }
        Ok(Self {
            model,
            output,
            corpus,
            corpus_sha256: sha(&raw),
            corpus_id,
            tokens,
            route,
            mode,
            runs,
        })
    }
}

pub(super) fn resolved(model: &Deepseek4Model, diagnostic: bool) -> Result<Value> {
    let audit = model.default_route_audit();
    let selected = |name: &str, value: &str| {
        audit
            .iter()
            .any(|route| route.name == name && route.value == value && route.source == "default")
    };
    ensure!(
        selected("deepseek_row_exact_matvec", "RowExact")
            && selected("deepseek_tail_rows_step", "On")
            && selected("deepseek_batched_attn_cores", "Batched"),
        "noncanonical resolved production defaults"
    );
    ensure!(
        model.cfg.num_hidden_layers == 43
            && model.cfg.vocab_size == 129_280
            && model.cfg.hidden_size == 4096
            && model.cfg.hyper_connection_count == 4
            && model.cfg.sliding_window == 128,
        "canonical model shape mismatch"
    );
    let wrapper_prefill_max_rows =
        model.matrix_prefill_window_multiplier()? * model.cfg.sliding_window as usize;
    ensure!(
        model.glp.is_none() && model.kv_graft.is_none(),
        "capture forbids steering/grafts"
    );
    Ok(
        json!({"row_exact_matvec":true,"batched_attention_cores":true,"tail_rows_step":true,
        "prefill_max_rows":2048,"graph_reorder":true,
        "wrapper_prefill_max_rows":wrapper_prefill_max_rows,
        "prefill_layers_per_cb":if diagnostic { 1 } else { 4 },
        "decode_layers_per_cb":if diagnostic { 1 } else { 2 }}),
    )
}

pub(super) fn pipeline_identities(model: &Deepseek4Model) -> Result<Value> {
    let mut identities = model
        .ctx
        .registry
        .cached_pipeline_identities()
        .map(|(label, identity)| Ok((label, identity?)))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !identities.is_empty(),
        "no observed compiled pipelines after warmup"
    );
    identities.sort_unstable_by_key(|&(label, _)| label);
    let observed = identities
        .into_iter()
        .map(|(label, identity)| {
            let value = serde_json::to_value(identity)?;
            ensure!(
                value["pipeline_label"] == label,
                "cached pipeline label/identity mismatch"
            );
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!(observed))
}
