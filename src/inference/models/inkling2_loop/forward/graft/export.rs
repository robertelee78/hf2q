//! The producer uses a complete G2 prefix snapshot in logical visit order.
//! Only the two KV planes cross the boundary; raw conv rings never do.
use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::quantize::ggml_quants::GgmlType;
use half::bf16;
use MetaValue::{ArrayI32, ArrayU32, String as Text, U32};

fn capture(target: &Target<'_>, n: usize) -> Result<Vec<u32>> {
    ensure!(
        target.position() == n && n < 1024,
        "incomplete or wrapped capture"
    );
    let mut words = Vec::with_capacity(48 * 2 * n * ROW);
    for visit in VisitPlan::reference().0 {
        let slot = &target.slots[visit.cache_slot as usize];
        ensure!(slot.matches(visit, n), "wrong producer slot {visit:?}");
        let mut plane = 0;
        let before = words.len();
        slot.capture(n, false, |raw| {
            if plane < 2 {
                words.extend(
                    raw.iter()
                        .map(|&bits| bf16::from_bits(bits).to_f32().to_bits().to_le()),
                );
            }
            plane += 1;
        })?;
        ensure!(
            words.len() - before == 2 * n * ROW,
            "incomplete KV {visit:?}"
        );
    }
    ensure!(
        words
            .iter()
            .all(|&x| f32::from_bits(u32::from_le(x)).is_finite()),
        "nonfinite post-write KV"
    );
    Ok(words)
}

pub(super) fn write(root: &Path, target: &Target<'_>, ids: &[u32]) -> Result<String> {
    let n = ids.len() as u32;
    let words = capture(target, ids.len())?;
    let bytes = bytemuck::cast_slice::<u32, u8>(&words);
    let content = sha(bytes);
    let config = config_digest(ids)?;
    let header = [
        ("graft.spec_version", U32(envelope::SPEC_VERSION)),
        ("graft.mode", Text("splice_regions".into())),
        ("graft.kind", Text("prefill_kv".into())),
        (
            "general.base_model.0.repo_url",
            Text(format!("https://huggingface.co/{REPO}")),
        ),
        ("general.base_model.0.version", Text(REVISION.into())),
        ("graft.family", Text("inkling2_loop".into())),
        ("graft.family_version", U32(1)),
        (
            "graft.quant_lane",
            Text(format!(
                "inkling2-source-preserved:c2:{}",
                target.identity()
            )),
        ),
        ("graft.numeric_mode", Text(Target::ARITHMETIC.into())),
        ("graft.source_sha256", Text(LOCK.into())),
        ("graft.oracle_sha256", Text(ORACLE.into())),
        ("graft.position_config_sha256", Text(config.clone())),
        ("graft.region_count", U32(48)),
        ("graft.content_sha256", Text(content.clone())),
    ];
    let mut writer = GgufWriter::new(File::create_new(root.join("bank.gguf"))?);
    let mut visits = Vec::with_capacity(48);
    let mut planes = Vec::with_capacity(96);
    for (logical, visit) in VisitPlan::reference().0.into_iter().enumerate() {
        let (site, live) = if visit.global {
            ("global_postwrite_kv", 1 << 20)
        } else {
            ("local_postwrite_kv", 1024)
        };
        let owner = vec![visit.physical, logical as u32];
        let fields = [
            ("site", Text(site.into())),
            ("role", Text("always_visible".into())),
            ("owner", ArrayU32(owner.clone())),
            ("consumers", ArrayU32(owner)),
            ("coordinates", Text(COORDINATES.into())),
            ("positions", ArrayI32((-(n as i32)..0).collect())),
            ("real_position_base", U32(0)),
            ("bank_start", U32(0)),
            ("real_start", U32(n)),
            ("real_rows", U32(live)),
            ("capacity", U32(n + live)),
            ("heads", U32(8)),
            ("head_dim", U32(128)),
        ];
        if logical == 0 {
            writer.write_header(96, (header.len() + 48 * fields.len()) as u64)?;
            for (key, value) in &header {
                writer.write_metadata_kv(key, value)?;
            }
        }
        for (field, value) in fields {
            writer.write_metadata_kv(&format!("graft.region.{logical}.{field}"), &value)?;
        }
        visits.push(visit_record(logical, visit));
    }
    for logical in 0..48 {
        for side in ["k", "v"] {
            // F3s prescribes this literal directory order (not the reversed
            // weight-tensor convention); each contiguous row is 8x128.
            planes.push(writer.reserve_tensor_info(
                &format!("graft.region.{logical}.{side}"),
                &[n.into(), 8, 128],
                GgmlType::F32,
            )?);
        }
    }
    writer.pad_to_alignment()?;
    for (index, plane) in planes
        .into_iter()
        .zip(bytes.chunks_exact(ids.len() * ROW * 4))
    {
        writer.stream_tensor_payload(index, plane)?;
    }
    writer.finalize()?;
    let length = writer.into_inner().metadata()?.len();
    let derivation = json!({"recipe":recipe(ids), "position_config_sha256":config,
        "visits":visits, "content_sha256":content, "artifact_bytes":length,
        "payload_bytes":bytes.len()});
    serde_json::to_writer_pretty(File::create_new(root.join("derivation.json"))?, &derivation)?;
    Ok(content)
}
