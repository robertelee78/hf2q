//! Compare the actual loaded roles directly with HF ranges. This decoder uses
//! neither the converter's catalog nor its transform/receipt implementation.
use super::*;
use crate::core::bounded_file::StableRegularFile;
use crate::input::hf_download::qwen4::LOCK;
use mlx_native::BufferProvenance;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

struct Member {
    stable: StableRegularFile,
    file: File,
    header: Value,
    base: u64,
}

struct Oracle {
    files: BTreeMap<String, Member>,
    remaining: BTreeMap<String, String>,
    scratch: Vec<u8>,
    compared: usize,
}

impl Oracle {
    fn open(root: &Path, official: bool) -> Result<Self> {
        let lock: Value = serde_json::from_str(LOCK)?;
        let target = &lock["target"];
        let index = "model.safetensors.index.json";
        let digest = if official {
            target["files"][index]["sha256"]
                .as_str()
                .context("missing B1 index pin")?
        } else {
            "3c5cb607ed79b6558286fc56fa37b051cbb263fd818fe851ea59fcfbc6b8af71"
        };
        let bytes = fs::read(root.join(index))?;
        ensure!(
            hex::encode(Sha256::digest(&bytes)) == digest,
            "source index pin"
        );
        let index: Value = serde_json::from_slice(&bytes)?;
        let mut remaining = BTreeMap::new();
        let mut files = BTreeMap::new();
        for (key, file) in index["weight_map"].as_object().context("weight_map")? {
            if !key.starts_with("mtp.")
                && key != "lm_head.weight"
                && key != "model.language_model.embed_tokens.weight"
            {
                continue;
            }
            let file = file.as_str().context("shard name")?;
            remaining.insert(key.clone(), file.to_owned());
            if files.contains_key(file) {
                continue;
            }
            let (size, header_pin) = if official {
                (
                    target["files"][file]["size"].as_u64().context("B1 size")?,
                    target["headers"][file]["header_sha256"]
                        .as_str()
                        .context("B1 header pin")?,
                )
            } else {
                (
                    16_108_976,
                    "7bc8fa1bb95590d3fb7cb650dbf5f7021bc5b96f752dbde1a4ba41d758d3bf21",
                )
            };
            let stable = StableRegularFile::open_exact(&root.join(file), size)?
                .context("wrong source extent")?;
            let fd = stable.try_clone()?;
            let mut prefix = [0; 8];
            fd.read_exact_at(&mut prefix, 0)?;
            let n = u64::from_le_bytes(prefix);
            ensure!(n <= 1 << 20, "{file}: oversized header");
            let mut bytes = vec![0; n as usize];
            fd.read_exact_at(&mut bytes, 8)?;
            ensure!(
                hex::encode(Sha256::digest(&bytes)) == header_pin,
                "{file}: header pin"
            );
            files.insert(
                file.to_owned(),
                Member {
                    stable,
                    file: fd,
                    header: serde_json::from_slice(&bytes)?,
                    base: n + 8,
                },
            );
        }
        ensure!(remaining.len() == 31 + 2, "wrong source role count");
        Ok(Self {
            files,
            remaining,
            scratch: vec![0; 1 << 20],
            compared: 0,
        })
    }

    fn compare<'a>(
        &mut self,
        key: &str,
        shape: &[usize],
        fragments: impl IntoIterator<Item = &'a [u16]>,
    ) -> Result<()> {
        let owner = self
            .remaining
            .remove(key)
            .with_context(|| format!("missing or repeated {key}"))?;
        let shard = &self.files[&owner];
        let info = &shard.header[key];
        let expected: Vec<usize> = serde_json::from_value(info["shape"].clone())?;
        ensure!(
            info["dtype"] == "BF16" && expected == shape,
            "{key}: source layout {info} != BF16 {shape:?}"
        );
        let start = info["data_offsets"][0].as_u64().context("start")?;
        let end = info["data_offsets"][1].as_u64().context("end")?;
        let mut offset = 0;
        let mut hash = Sha256::new();
        for fragment in fragments {
            for actual in bytemuck::cast_slice::<u16, u8>(fragment).chunks(self.scratch.len()) {
                let expected = &mut self.scratch[..actual.len()];
                shard
                    .file
                    .read_exact_at(expected, shard.base + start + offset as u64)?;
                if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
                    anyhow::bail!(
                        "payload {owner}/{key} first differing byte {}: source={} loaded={}",
                        offset + i,
                        expected[i],
                        actual[i]
                    );
                }
                hash.update(actual);
                offset += actual.len();
            }
        }
        ensure!(
            offset as u64 == end - start,
            "{key}: incomplete source extent"
        );
        self.compared += offset;
        eprintln!(
            "D1 source {owner}:{key} BF16 {shape:?} bytes={offset} sha256={:x}",
            hash.finalize()
        );
        Ok(())
    }
}

fn mapped(buf: &MlxBuffer) -> Result<usize> {
    let backing = buf.backing_snapshot()?;
    ensure!(
        buf.dtype() == mlx_native::DType::BF16
            && backing.provenance == BufferProvenance::NoCopy
            && backing.no_copy.is_some(),
        "expected mapped BF16"
    );
    Ok(backing.metal_root_bytes)
}

pub(super) fn compare(
    root: &Path,
    official: bool,
    draft: &NativeMtp<'_>,
    placement: Placement,
) -> Result<()> {
    let mut oracle = Oracle::open(root, official)?;
    let target = draft.target();
    let mut shared = 0;
    for (key, buf) in [
        ("lm_head.weight", target.head()),
        (
            "model.language_model.embed_tokens.weight",
            target.embedding(),
        ),
    ] {
        shared += mapped(buf)?;
        oracle.compare(key, buf.shape(), [buf.as_slice::<u16>()?])?;
    }
    ensure!(
        shared == placement.shared_bytes,
        "shared mapping charge {shared} != {placement:?}"
    );
    let mut private = 0;
    for role in Weight::ALL {
        private += mapped(draft.weight(role))?;
    }
    ensure!(
        private == placement.draft_bytes,
        "draft mapping charge {private} != {placement:?}"
    );

    use Weight::*;
    let h = target.descriptor().hidden;
    let projection = draft.weight(Projection);
    ensure!(projection.shape() == [h, 2 * h], "fc column layout");
    for (key, col) in [("mtp.fc_embedding.weight", 0), ("mtp.fc_hidden.weight", h)] {
        oracle.compare(
            key,
            &[h, h],
            projection
                .as_slice::<u16>()?
                .chunks_exact(2 * h)
                .map(|r| &r[col..col + h]),
        )?;
    }
    let q = draft.weight(IndexQuery);
    let k = draft.weight(IndexKey);
    let width = draft.weight(IndexKeyNorm).shape()[0];
    ensure!(
        q.shape() == [4 * width, h] && k.shape() == [width, h],
        "index Q/K split"
    );
    oracle.compare(
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        &[5 * width, h],
        [q.as_slice()?, k.as_slice()?],
    )?;
    let router = draft.weight(SharedRouter);
    ensure!(router.shape() == [h], "shared expert gate layout");
    oracle.compare(
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        &[1, h],
        [router.as_slice()?],
    )?;
    for (role, key) in [
        (EmbeddingNorm, "mtp.pre_fc_norm_embedding.weight"),
        (HiddenNorm, "mtp.pre_fc_norm_hidden.weight"),
        (
            AttentionNorm,
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        ),
        (
            AttentionDown,
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        ),
        (
            AttentionUp,
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        ),
        (
            AttentionInject,
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        ),
        (Query, "mtp.layers.0.self_attn.q_proj.weight"),
        (Key, "mtp.layers.0.self_attn.k_proj.weight"),
        (Value, "mtp.layers.0.self_attn.v_proj.weight"),
        (Output, "mtp.layers.0.self_attn.o_proj.weight"),
        (QueryNorm, "mtp.layers.0.self_attn.q_norm.weight"),
        (KeyNorm, "mtp.layers.0.self_attn.k_norm.weight"),
        (
            IndexQueryNorm,
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        ),
        (
            IndexKeyNorm,
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        ),
        (MlpNorm, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight"),
        (
            MlpDown,
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        ),
        (
            MlpUp,
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        ),
        (
            MlpInject,
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        ),
        (Router, "mtp.layers.0.mlp.gate.weight"),
        (ExpertGateUp, "mtp.layers.0.mlp.experts.gate_up_proj"),
        (ExpertDown, "mtp.layers.0.mlp.experts.down_proj"),
        (
            SharedGate,
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        ),
        (SharedUp, "mtp.layers.0.mlp.shared_expert.up_proj.weight"),
        (
            SharedDown,
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        ),
        (MixerNorm, "mtp.hyper_connection_mixer.hc_norm.weight"),
        (
            MixerDown,
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        ),
        (
            MixerUp,
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        ),
    ] {
        let buf = draft.weight(role);
        oracle.compare(key, buf.shape(), [buf.as_slice()?])?;
    }
    ensure!(
        oracle.remaining.is_empty(),
        "unconsumed roles {:?}",
        oracle.remaining
    );
    for member in oracle.files.values() {
        ensure!(member.stable.is_stable()?, "source changed");
    }
    eprintln!(
        "D1 mapped {placement:?} compared={} source_scratch={}",
        oracle.compared,
        oracle.scratch.len()
    );
    Ok(())
}
