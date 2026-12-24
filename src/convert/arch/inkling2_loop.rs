//! ADR-070: inspect, convert a source-preserved bundle or write a calibrated
//! overlay against it. None of these operations admits an inference graph.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use mlx_native::gguf::{GgufFile, GgufHeaderLimits, MetadataValue};
use serde_json::json;

use crate::arch::entries::inkling2_loop::{
    VisitPlan, ENTRY, EXPERT_ENCODING, GLOBAL, REPO, REVISION, TAPS,
};
use crate::backends::gguf::types::MetaValue;
use crate::convert::source_reader::inkling2_loop::{
    open_text_checkpoint, CONFIG_SHA, GROUPS_SHA, INDEX_SHA, MAIN, MTP, PROCESSOR_SHA,
};
use crate::core::bounded_file::StableRegularFile;

pub(crate) mod catalog;
pub(crate) mod profile;
mod public;
mod publication;
pub(crate) use public::{
    convert_public, public_tensor_layout, public_tensor_name, PublicTensorLayout,
};
pub(crate) mod schema;
mod stream;
mod tokenizer;
pub(crate) use publication::{convert, VerifiedSet};

use catalog::{catalog, Catalog, Component, Group};

type Metadata = Vec<(&'static str, MetaValue)>;

fn metadata(catalog: &Catalog, visits: &VisitPlan) -> Result<Metadata> {
    use MetaValue::{ArrayString, ArrayU32, String as Text, U32};
    let mut source = Vec::with_capacity(catalog.len());
    let mut ratios = Vec::new();
    for (name, tensor) in catalog {
        source.push(serde_json::to_string(&(name, tensor))?);
        if tensor.group == Group::Nvfp4 {
            let base = tensor
                .destination
                .strip_suffix(".weight")
                .context("NVFP4 weight name")?;
            ratios.push(format!("{base}.scale"));
        }
    }
    let mut groups = Vec::new();
    for kind in schema::MODEL_GROUPS {
        let mut parameters = schema::parameter_group(kind);
        // Membership is encoded once, on the individual catalog records.
        parameters.as_object_mut().unwrap().remove("tensors");
        groups.push(serde_json::to_string(&(kind, parameters))?);
    }
    let mut kv = vec![
        ("general.architecture", Text(ENTRY.arch.into())),
        ("hf2q.catalog.schema", Text("inkling2-loop-header-v1".into())),
        ("hf2q.catalog.source_repo", Text(REPO.into())),
        ("hf2q.catalog.source_revision", Text(REVISION.into())),
        ("hf2q.catalog.config_sha256", Text(CONFIG_SHA.into())),
        ("hf2q.catalog.processor_sha256", Text(PROCESSOR_SHA.into())),
        ("hf2q.catalog.index_sha256", Text(INDEX_SHA.into())),
        ("hf2q.catalog.quant_sha256", Text(GROUPS_SHA.into())),
        ("hf2q.catalog.main.header_sha256", Text(MAIN.header_sha.into())),
        ("hf2q.catalog.main.expected_lfs_sha256", Text(MAIN.lfs_sha.into())),
        ("hf2q.catalog.mtp.header_sha256", Text(MTP.header_sha.into())),
        ("hf2q.catalog.mtp.expected_lfs_sha256", Text(MTP.lfs_sha.into())),
        ("hf2q.catalog.parameters", ArrayString(groups)),
        ("hf2q.catalog.source_tensors", ArrayString(source)),
        ("hf2q.catalog.config", Text(schema::configuration().to_string())),
        ("hf2q.catalog.processor", Text(schema::processor().to_string())),
        ("inkling2_loop.context_length", U32(1048576)),
        ("inkling2_loop.embedding_length", U32(2304)),
        ("inkling2_loop.vocab_size", U32(201024)),
        ("inkling2_loop.unpadded_vocab_size", U32(200058)),
        ("inkling2_loop.block_count", U32(24)),
        ("inkling2_loop.global_layers", ArrayU32(GLOBAL.into())),
        ("inkling2_loop.loop.core_start", U32(6)),
        ("inkling2_loop.loop.core_end", U32(18)),
        ("inkling2_loop.loop.num_passes", U32(3)),
        ("inkling2_loop.loop.gate_rank", U32(64)),
        ("inkling2_loop.expert_count", U32(128)),
        ("inkling2_loop.expert_used_count", U32(8)),
        ("inkling2_loop.expert_feed_forward_length", U32(1152)),
        ("inkling2_loop.expert_encoding", Text(EXPERT_ENCODING.into())),
        ("inkling2_loop.expert_gate_up_rows", Text("alternating_to_split_values_and_scales".into())),
        ("inkling2_loop.nvfp4.derived_scales", ArrayString(ratios)),
        ("inkling2_loop.nvfp4.scale_rule", Text("f32[128]=amax[128]/outer_scale_denominator[1]".into())),
        ("inkling2_loop.mxfp8.declared_block_shape", ArrayU32(vec![32, 32])),
        ("inkling2_loop.mxfp8.stored_block_shape", ArrayU32(vec![1, 32])),
        ("inkling2_loop.vision.source", Text(MAIN.name.into())),
        ("inkling2_loop.vision.model_type", Text("inkling2_vision".into())),
        ("inkling2_loop.vision.projector_output", U32(2304)),
        ("inkling2_loop.mtp.source", Text(MTP.name.into())),
        ("inkling2_loop.mtp.schema", Text("dspark_markov_rnn_hidden".into())),
        ("inkling2_loop.mtp.target_taps", ArrayU32(TAPS.into())),
        ("inkling2_loop.mtp.local_layers", ArrayU32(vec![0, 2])),
        ("inkling2_loop.mtp.global_layers", ArrayU32(vec![1])),
        ("inkling2_loop.mtp.block_size", U32(8)),
        // D is a different, unadmitted external candidate. Its qwen3 model
        // type and shared capture indices do not identify H's bundled MTP.
        ("inkling2_loop.external_draft.candidate", Text(json!({
            "repo": "incoai/Inkling-2-Mini-DFlash2",
            "revision": "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
            "header_sha256": "ae66860d0b451696ef7df275512344963cd6d1761535d1b32a393e04add59220",
            "config_sha256": "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
            "schema": "dflash2", "architecture": "DFlash2DraftModel", "model_type": "qwen3", "admitted": false,
            "layers": 5, "sliding_window": 2048, "hidden_size": 2304, "rope_theta": 10000.0,
            "heads": 32, "kv_heads": 8, "head_dim": 128, "intermediate": 6912,
            "block_size": 8, "target_taps": TAPS, "mask_token_id": 200056, "selector_rank": 256,
            "selector_top_k": 16, "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_softcap_mode": "after_correction", "final_logit_softcapping": 30.0
        }).to_string())),
    ];
    let v = &visits.0;
    kv.extend([
        (
            "inkling2_loop.visit.physical",
            ArrayU32(v.iter().map(|x| x.physical).collect()),
        ),
        (
            "inkling2_loop.visit.pass",
            ArrayU32(v.iter().map(|x| x.pass).collect()),
        ),
        (
            "inkling2_loop.visit.cache_slot",
            ArrayU32(v.iter().map(|x| x.cache_slot).collect()),
        ),
        (
            "inkling2_loop.visit.global",
            ArrayU32(v.iter().map(|x| u32::from(x.global)).collect()),
        ),
    ]);
    Ok(kv)
}

#[cfg(test)]
fn emit(kv: &Metadata) -> Result<Vec<u8>> {
    let mut writer = crate::backends::gguf::writer::GgufWriter::new(std::io::Cursor::new(Vec::new()));
    writer.write_header(0, kv.len() as u64)?;
    for (key, value) in kv {
        writer.write_metadata_kv(key, value)?;
    }
    writer.pad_to_alignment()?;
    writer.finalize()?;
    Ok(writer.into_inner().into_inner())
}

fn load(path: &Path, expected: &Metadata) -> Result<()> {
    let len = std::fs::symlink_metadata(path)?.len();
    let file =
        StableRegularFile::open_exact(path, len)?.context("expected a regular catalog GGUF")?;
    let limits = GgufHeaderLimits {
        max_read_bytes: 1024 * 1024,
        max_declared_allocation_bytes: 2 * 1024 * 1024,
        max_metadata_entries: expected.len() as u64,
        max_tensors: 0,
        max_string_bytes: 8192,
        max_total_array_elements: 2048,
        max_nesting_depth: 1,
    };
    let gguf = GgufFile::from_file_with_limits(file.try_clone()?, limits)
        .context("expected inkling2_loop metadata-only catalog GGUF, not model weights")?;
    // Capping declared entries at expected.len() and requiring every distinct
    // key below also rejects duplicate keys collapsed by a map-based reader.
    for (key, value) in expected {
        use MetadataValue as V;
        let actual = gguf
            .metadata(key)
            .with_context(|| format!("missing GGUF key {key}"))?;
        let matches = match (value, actual) {
            (MetaValue::String(a), V::String(b)) => a == b,
            (MetaValue::U32(a), V::Uint32(b)) => a == b,
            (MetaValue::ArrayU32(a), V::Array(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| matches!(y, V::Uint32(n) if n == x))
            }
            (MetaValue::ArrayString(a), V::Array(b)) => {
                for (index, (x, y)) in a.iter().zip(b).enumerate() {
                    ensure!(
                        matches!(y, V::String(s) if s == x),
                        "conflicting {key}[{index}], expected {x}"
                    );
                }
                a.len() == b.len()
            }
            _ => false,
        };
        ensure!(matches, "conflicting inkling2_loop GGUF field {key}");
    }
    let shard = gguf.shard_info(0).context("missing catalog shard")?;
    ensure!(
        shard.tensor_data_offset == len && file.is_stable()?,
        "unexpected payload, truncation or unstable Inkling catalog"
    );
    Ok(())
}

pub(crate) fn inspect(path: &Path, projector: Option<&Path>) -> Result<String> {
    ensure!(projector.is_none(), "inkling2_loop: --mmproj is not admitted; H's vision catalog belongs to the indexed main shard");
    let source = path.is_dir();
    if !source && crate::core::split_artifact::is_split_document_path(path) {
        return publication::inspect(path);
    }
    if source {
        let (tensors, shards, vision) = open_text_checkpoint(path, true)?;
        let count = |kind| tensors.values().filter(|t| t.component == kind).count();
        return Ok(format!(
            "Inkling 2 Mini source, experimental\n\
             Checked: config and the headers of {} weight file(s); {} text tensors, vision {}\n\
             `hf2q convert` with --quant q8_0, q4_k_m or nvfp4 writes a GGUF to run",
            shards.files.len(),
            count(Component::Text),
            if vision { "included" } else { "not in this source" },
        ));
    }
    let tensors = catalog();
    let visits = VisitPlan::reference();
    let kv = metadata(&tensors, &visits)?;
    load(path, &kv)?;
    let evidence = "GGUF metadata catalog only; source files not inspected";
    let count = |kind| tensors.values().filter(|t| t.component == kind).count();
    let (text, vision, mtp) = (
        count(Component::Text),
        count(Component::Vision),
        count(Component::Mtp),
    );
    let main = text + vision;
    let global = visits.0.iter().filter(|v| v.global).count();
    Ok(format!(
        "Family: Inkling 2 Mini (inkling2_loop), experimental metadata only\n\
         Reference: {REPO}@{REVISION}\n\
         Validation: {evidence}\n\
         Main: {main} ({text} text, {vision} vision); separate MTP: {mtp} BF16 (DSpark/Markov)\n\
         Visits: {} logical ({global} global), 24 physical, core [6,18) x3; MTP taps {TAPS:?}\n\
         Experts: {EXPERT_ENCODING}; MXFP8 declared [32,32], stored [1,32] (H only)\n\
         Operations: header inspection here; `hf2q convert` with --quant q8_0, q4_k_m or nvfp4 writes a GGUF to run\n\
         Source-numeric activation authority unestablished; external DFlash2 candidate not admitted",
        visits.0.len()
    ))
}

#[cfg(test)]
mod tests;
