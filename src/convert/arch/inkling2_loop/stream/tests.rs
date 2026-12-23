use super::*;
use crate::backends::gguf::types::MetaValue;
use mlx_native::gguf::{
    inkling::{ENCODING, ENCODING_KEY},
    GgufFile,
};
use std::io::Read;

const MEMBER: &str = "inkling2.gguf";
const DENSE: &str = "model.llm.layers.0.attn_sconv.weight";
const DENSE_BITS: [u8; 12] = [0, 128, 127, 63, 1, 0, 0, 0, 128, 63, 128, 191];

struct Fixture {
    catalog: Catalog,
    file: File,
    offsets: BTreeMap<String, u64>,
    weight: String,
}

fn fixture(nv: bool, gate: bool) -> Result<Fixture> {
    let mut full = super::super::catalog::catalog();
    let mut catalog = Catalog::new();
    let mut offsets = BTreeMap::new();
    let mut file = tempfile::tempfile()?;
    file.write_all(b"not payload")?;
    let mut add = |key: &str, shape: &'static [u32], data: &[u8]| -> Result<()> {
        let mut t = full.remove(key).unwrap();
        t.shape = shape;
        catalog.insert(key.into(), t);
        offsets.insert(key.into(), file.stream_position()?);
        file.write_all(data)?;
        Ok(())
    };
    let layer = if nv { 19 } else { 20 };
    let proj = if gate { "w13" } else { "w2" };
    let weight = format!("model.llm.layers.{layer}.mlp.experts.{proj}_weight");
    if nv {
        add(
            &format!("{weight}_amax"),
            &[2],
            &[3.0f32.to_le_bytes(), 1.0f32.to_le_bytes()].concat(),
        )?;
        add(
            &format!("{weight}_outer_scale_denominator"),
            &[1],
            &7.0f32.to_le_bytes(),
        )?;
    }
    let scales: Vec<u8> = (0..8)
        .flat_map(|i| {
            if nv {
                vec![56 + i; 4]
            } else {
                vec![127 + i; 2]
            }
        })
        .collect();
    add(
        &format!("{weight}_scale"),
        if nv { &[2, 4, 4] } else { &[2, 4, 2] },
        &scales,
    )?;
    add(DENSE, &[2, 1, 3], &DENSE_BITS)?;
    let codes: Vec<u8> = (0..8)
        .flat_map(|i| {
            if nv {
                vec![128 | i; 32]
            } else {
                vec![56 + i; 64]
            }
        })
        .collect();
    add(&weight, if nv { &[2, 4, 32] } else { &[2, 4, 64] }, &codes)?;
    if let Storage::Expert { gguf_shape, .. } = &mut catalog.get_mut(&weight).unwrap().storage {
        *gguf_shape = [64, 4, 2];
    }
    Ok(Fixture {
        catalog,
        offsets,
        file,
        weight,
    })
}

fn metadata() -> Metadata {
    vec![
        (
            "general.architecture",
            MetaValue::String("inkling2_loop".into()),
        ),
        (ENCODING_KEY, MetaValue::String(ENCODING.into())),
    ]
}

#[test]
fn native_planes_operands_dense_rank_and_replay_match_finalized_file() -> Result<()> {
    let kv = metadata();
    for (nv, gate) in [(true, true), (false, true), (false, false)] {
        let f = fixture(nv, gate)?;
        let plan = Plan::new(&f.catalog, Component::Text)?;
        let mut out = tempfile::tempfile()?;
        let (hash, receipt) =
            plan.stream(MEMBER, &kv, &f.file, &f.offsets, Some(out.try_clone()?))?;
        let (replay, replay_receipt) = plan.stream(MEMBER, &kv, &f.file, &f.offsets, None)?;
        out.rewind()?;
        let mut bytes = Vec::new();
        out.read_to_end(&mut bytes)?;
        assert_eq!(bytes.len() as u64, plan.bytes(&kv)?);
        assert_eq!(hash, hex::encode(Sha256::digest(&bytes)));
        assert_eq!(replay, hash);
        assert_eq!(
            serde_json::to_value(&receipt)?,
            serde_json::to_value(replay_receipt)?
        );
        out.rewind()?;
        let gguf = GgufFile::from_file(out)?;
        assert_eq!(gguf.tensor_count(), if nv { 5 } else { 2 });
        for t in &receipt {
            let info = gguf.tensor_info(&t.name).unwrap();
            assert_eq!(
                t.absolute_offset,
                gguf.shard_info(0).unwrap().tensor_data_offset + info.offset
            );
            let payload = &bytes[t.absolute_offset as usize..][..info.byte_len];
            assert_eq!(t.sha256, hex::encode(Sha256::digest(payload)));
            if t.name == f.catalog[DENSE].destination {
                assert_eq!(info.shape, [2, 1, 3]);
                assert_eq!(payload, DENSE_BITS);
            }
        }
        let weight = &f.catalog[&f.weight].destination;
        let base = weight.strip_suffix(".weight").unwrap();
        if nv {
            assert_eq!(
                gguf.read_tensor_f32_host(&format!("{base}.amax"))?,
                [3., 1.]
            );
            assert_eq!(
                gguf.read_tensor_f32_host(&format!("{base}.outer_scale_denominator"))?,
                [7.]
            );
            assert_eq!(
                gguf.read_tensor_f32_host(&format!("{base}.scale"))?,
                [3. / 7., 1. / 7.]
            );
        }
        let values = gguf.read_tensor_f32_host(weight)?;
        for (i, row) in values.chunks_exact(64).enumerate() {
            let src = if gate { [0, 2, 1, 3, 4, 6, 5, 7][i] } else { i };
            let mantissa = 1. + src as f32 / 8.;
            let expected = if nv {
                [0., 0.5, 1., 1.5, 2., 3., 4., 6.][src] * mantissa * ([3., 1.][i / 4] / 7.)
            } else {
                mantissa * (1 << src) as f32
            };
            for (j, value) in row.iter().enumerate() {
                let v = if nv && j % 2 == 1 { -0.0 } else { expected };
                assert_eq!(value.to_bits(), v.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_final_block_outer_divisor_and_truncated_source_abort_replay_and_writes() -> Result<()> {
    let kv = metadata();
    for nv in [true, false] {
        let f = fixture(nv, true)?;
        let plan = Plan::new(&f.catalog, Component::Text)?;
        let reject = || -> Result<()> {
            for out in [None, Some(tempfile::tempfile()?)] {
                assert!(plan.stream(MEMBER, &kv, &f.file, &f.offsets, out).is_err());
            }
            Ok(())
        };
        let scale = format!("{}_scale", f.weight);
        let last = f.offsets[&scale] + f.catalog[&scale].byte_len() - 1;
        f.file.write_all_at(&[255], last)?;
        reject()?;
        f.file.write_all_at(&[if nv { 63 } else { 134 }], last)?;
        if nv {
            let denominator = f.offsets[&format!("{}_outer_scale_denominator", f.weight)];
            f.file.write_all_at(&0f32.to_le_bytes(), denominator)?;
            reject()?;
            f.file.write_all_at(&7f32.to_le_bytes(), denominator)?;
        }
        f.file.set_len(f.file.metadata()?.len() - 1)?;
        reject()?;
    }
    Ok(())
}
