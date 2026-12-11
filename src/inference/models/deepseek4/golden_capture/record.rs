use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Result};
use mlx_native::MlxBuffer;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use super::super::{cache::Deepseek4Cache, model::Deepseek4Model};

pub(super) fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn logits_bytes(buffer: &MlxBuffer) -> Result<Vec<u8>> {
    let values = buffer.as_logical_slice::<f32>()?;
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "nonfinite logits"
    );
    Ok(values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect())
}

fn top_k(bytes: &[u8]) -> Value {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(6);
    for (id, raw) in bytes.chunks_exact(4).enumerate() {
        let value = f32::from_bits(u32::from_le_bytes(raw.try_into().unwrap()));
        let index = best
            .iter()
            .position(|&(other_id, other)| value > other || (value == other && id < other_id))
            .unwrap_or(best.len());
        if index < 5 {
            best.insert(index, (id, value));
            best.truncate(5);
        }
    }
    json!(best
        .iter()
        .map(|&(token_id, value)| { json!({"token_id":token_id,"f32_bits":value.to_bits()}) })
        .collect::<Vec<_>>())
}

pub(super) struct Lane {
    pub cache: Deepseek4Cache,
    pub logits: Option<MlxBuffer>,
    pub prefill: Vec<u8>,
    pub anchor: Vec<u8>,
    pub lead: Vec<u32>,
    pub generated: Vec<u32>,
    pub evaluated_logits: Option<Vec<String>>,
}

impl Lane {
    pub fn cold(model: &Deepseek4Model) -> Result<Self> {
        Ok(Self {
            cache: model.allocate_cache(9216)?,
            logits: None,
            prefill: Vec::new(),
            anchor: Vec::new(),
            lead: Vec::new(),
            generated: Vec::new(),
            evaluated_logits: None,
        })
    }

    pub fn freeze_prompt(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(
            self.cache.position() == tokens.len(),
            "prompt endpoint cursor mismatch"
        );
        self.prefill = logits_bytes(self.logits.as_ref().unwrap())?;
        let snapshot = self.cache.snapshot()?;
        self.anchor = self.cache.serialize_anchor_image(&snapshot, tokens)?;
        Ok(())
    }

    pub fn remember_logits(&mut self) -> Result<()> {
        if let Some(history) = &mut self.evaluated_logits {
            let mut digest = Sha256::new();
            for value in self.logits.as_ref().unwrap().as_logical_slice::<f32>()? {
                ensure!(value.is_finite(), "nonfinite evaluated logits");
                digest.update(value.to_bits().to_le_bytes());
            }
            history.push(format!("{:x}", digest.finalize()));
        }
        Ok(())
    }
}

pub(super) fn event(
    schedule: &mut Vec<Value>,
    kind: &str,
    lanes: &[usize],
    positions: &[usize],
    rows: &[usize],
) {
    schedule.push(json!({"kind":kind,"lanes":lanes,"positions":positions,"rows":rows}));
}

pub(super) struct Recorder {
    pub root: PathBuf,
    pub files: Vec<Value>,
}

impl Recorder {
    pub fn new(root: &Path) -> Result<Self> {
        fs::create_dir(root)?;
        Ok(Self {
            root: root.to_owned(),
            files: Vec::new(),
        })
    }

    pub fn write(
        &mut self,
        path: &str,
        bytes: &[u8],
        kind: &str,
        lane: Option<usize>,
        endpoint: &str,
    ) -> Result<()> {
        let destination = self.root.join(path);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        ensure!(!destination.exists(), "duplicate artifact {path}");
        fs::write(destination, bytes)?;
        self.files
            .push(json!({"path":path,"bytes":bytes.len(),"sha256":sha(bytes),
            "kind":kind,"lane":lane,"endpoint":endpoint}));
        Ok(())
    }

    pub fn lane(
        &mut self,
        id: usize,
        lane: &Lane,
        tokens: &[u32],
        tokenizer: &Tokenizer,
        twin: bool,
    ) -> Result<Value> {
        let final_logits = logits_bytes(lane.logits.as_ref().unwrap())?;
        let generated_text = tokenizer
            .decode(&lane.generated, false)
            .map_err(|e| anyhow::anyhow!("decode generated tokens: {e}"))?;
        let lead_in_text = tokenizer
            .decode(&lane.lead, false)
            .map_err(|e| anyhow::anyhow!("decode lead-in tokens: {e}"))?;
        let prefix = if twin {
            format!("twin-lane-{id}")
        } else {
            format!("lane-{id}")
        };
        let endpoint = |name: &str| {
            if twin {
                format!("twin-{name}")
            } else {
                name.to_owned()
            }
        };
        for (name, bytes, kind, end) in [
            (
                "prefill-logits.f32le",
                lane.prefill.as_slice(),
                "logits",
                "prefill",
            ),
            (
                "final-logits.f32le",
                final_logits.as_slice(),
                "logits",
                "final",
            ),
            ("anchor.dsimg", lane.anchor.as_slice(), "anchor", "prompt"),
            (
                "transcript.utf8",
                generated_text.as_bytes(),
                "transcript",
                "generated",
            ),
        ] {
            self.write(
                &format!("{prefix}/{name}"),
                bytes,
                kind,
                Some(id),
                &endpoint(end),
            )?;
        }
        let mut result = json!({"lane":id,"prompt_tokens":tokens.len(),
            "lead_in_token_ids":lane.lead,"lead_in_text":lead_in_text,
            "generated_token_ids":lane.generated,"generated_text":generated_text,
            "prefill_logits_sha256":sha(&lane.prefill),"final_logits_sha256":sha(&final_logits),
            "prefill_top_k":top_k(&lane.prefill),"final_top_k":top_k(&final_logits),
            "anchor_sha256":sha(&lane.anchor),"anchor_bytes":lane.anchor.len(),
            "anchor_position":tokens.len(),"final_position":lane.cache.position()});
        if twin {
            result["reference_lane"] = json!(id);
        }
        Ok(result)
    }

    pub fn assert_twin(&self, id: usize) -> Result<()> {
        for name in [
            "prefill-logits.f32le",
            "final-logits.f32le",
            "anchor.dsimg",
            "transcript.utf8",
        ] {
            ensure!(
                fs::read(self.root.join(format!("lane-{id}/{name}")))?
                    == fs::read(self.root.join(format!("twin-lane-{id}/{name}")))?,
                "lane {id} solo twin {name} differs"
            );
        }
        Ok(())
    }

    pub fn diagnostics(
        &mut self,
        layers: usize,
        elements: usize,
        schedule: &[Value],
    ) -> Result<Vec<Value>> {
        let mut expected = std::collections::BTreeSet::new();
        let mut ledger = Vec::new();
        for event in schedule {
            let position =
                event["positions"][0].as_u64().unwrap() + event["rows"][0].as_u64().unwrap();
            for layer in 0..layers {
                let name = format!("hf2q_deepseek_layer_state_layer{layer:02}_pos{position}.bin");
                ensure!(
                    expected.insert(name.clone()),
                    "duplicate diagnostic endpoint"
                );
                let path = format!("diagnostics/{name}");
                let full = self.root.join(&path);
                ensure!(
                    !fs::symlink_metadata(&full)?.file_type().is_symlink(),
                    "diagnostic symlink"
                );
                let bytes = fs::read(full)?;
                ensure!(bytes.len() == elements * 4, "diagnostic extent mismatch");
                ensure!(
                    bytes
                        .chunks_exact(4)
                        .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
                    "nonfinite diagnostic"
                );
                let digest = sha(&bytes);
                self.files.push(json!({"path":path,"bytes":bytes.len(),"sha256":digest,
                    "kind":"diagnostic","lane":0,"endpoint":format!("layer-{layer:02}-pos-{position}")}));
                ledger.push(json!({"path":path,"layer":layer,"position":position,"bytes":bytes.len(),"sha256":digest}));
            }
        }
        let actual = fs::read_dir(self.root.join("diagnostics"))?
            .map(|entry| {
                let entry = entry?;
                ensure!(entry.file_type()?.is_file(), "nonfile diagnostic output");
                Ok(entry
                    .file_name()
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("non-UTF8 dump name"))?)
            })
            .collect::<Result<std::collections::BTreeSet<_>>>()?;
        ensure!(actual == expected, "missing/extra diagnostic layer files");
        Ok(ledger)
    }
}
