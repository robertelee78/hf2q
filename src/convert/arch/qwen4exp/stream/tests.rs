use super::super::catalog::{Catalog, Profile};
use super::super::{gguf, plan};
use super::*;
use crate::convert::cli_driver::split_transaction::recover_pending;
use crate::core::provenance::source_shard::{compute_source_bundle_sha256, SourceShard};
use crate::core::provenance::KEY_SOURCE_SHA256;
use std::collections::BTreeMap;
use std::io::Write;

#[test]
fn source_profiles_bind_every_weight_and_original_bpe() -> Result<()> {
    for profile in [Profile::B1, Profile::B2, Profile::Q8, Profile::Q4] {
        let inputs = super::super::hf::pins(profile)?;
        let shards: Vec<_> = inputs
            .into_iter()
            .filter(|record| {
                record.name.ends_with(".safetensors") || record.name == "tiktoken.model"
            })
            .map(|record| SourceShard {
                filename: record.name,
                bytes: record.bytes,
                sha256: Some(record.sha256),
                hf_etag: String::new(),
                is_lfs: true,
                verified_at_secs: 0,
            })
            .collect();
        let digest = compute_source_bundle_sha256(&shards).unwrap();
        let catalog = Catalog::for_profile(&plan(), profile)?;
        for vision in [true, false] {
            let fields = gguf::metadata(&catalog, vision);
            assert!(fields.contains(&(KEY_SOURCE_SHA256, M::String(digest.clone()))));
        }
    }
    Ok(())
}

fn source() -> Result<Source> {
    Ok(Source {
        catalog: Catalog::for_profile(&plan(), Profile::B2)?,
        files: vec![tempfile::tempfile()?],
        tensors: BTreeMap::new(),
        shards: BTreeMap::new(),
    })
}

#[test]
fn finite_bf16_bits_survive_chunk_boundaries_and_native_reader() -> Result<()> {
    let mut input = source()?;
    let mapping = &input.catalog.text[0];
    let source = &mapping.sources()[0];
    let file = &input.files[0];
    input.tensors.insert(source.name.clone(), (0, 0));
    file.set_len(source.bytes() as u64)?;
    // ±max finite BF16 overflow F16. Signed zero and a BF16 subnormal
    // distinguish a bit-preserving path from floating point arithmetic.
    let words = [0x7f7fu16, 0xff7f, 0x8000, 0x0001, 0x3f81];
    let sentinel = words.map(u16::to_le_bytes).concat();
    let start = CHUNK as u64 - 4;
    file.write_all_at(&sentinel, start)?;
    let member = Member {
        name: "body.gguf".into(),
        fields: vec![],
        outputs: vec![Destination {
            mapping,
            index: 0,
            codec: GgmlType::BF16,
        }],
    };
    let dir = tempfile::tempdir()?;
    let workspace = GenerationWorkspace::create(&dir.path().join("model.hf2q.json"))?;
    let sealed = Stream::new().write(&workspace, &member, &input)?;
    let stored = mlx_native::gguf::GgufFile::open(&workspace.staged_path(&member.name)?)?;
    let info = stored.tensor_info("output.weight").unwrap();
    assert_eq!(info.ggml_type, mlx_native::GgmlType::BF16);
    let file = stored.try_clone_shard_file(0)?;
    let mut got = [0; 10];
    file.read_exact_at(
        &mut got,
        stored.shard_info(0).unwrap().tensor_data_offset + info.offset + start,
    )?;
    assert_eq!(got.as_slice(), sentinel);
    Stream::new().verify(&member, &file, &sealed.record().sha256)?;
    Ok(())
}

#[test]
fn exact_mtp_rows_qk_temporal_slices_and_numeric_table_parts() -> Result<()> {
    let catalog = Catalog::new(&plan())?;
    let mut witnessed = 0;
    for mapping in catalog.text.iter().chain(&catalog.vision) {
        for (index, output) in mapping.outputs().iter().enumerate() {
            let dest = Destination {
                mapping,
                index,
                codec: GgmlType::BF16,
            };
            match output.name.as_str() {
                "blk.40.nextn.eh_proj.weight" => {
                    let mut n = 0;
                    stripes(dest, |src, offset, len| {
                        assert_eq!(
                            src.name,
                            ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"][n % 2]
                        );
                        assert_eq!((offset, len), (n / 2 * 4096, 4096));
                        n += 1;
                        Ok(())
                    })?;
                    assert_eq!(n, 4096);
                }
                "blk.3.indexer.k_proj.weight" => {
                    stripes(dest, |src, offset, len| {
                        assert!(src.name.ends_with("index_qk_proj.weight"));
                        assert_eq!((offset, len), (512 * 4096, 128 * 4096));
                        Ok(())
                    })?;
                }
                "v.patch_embd.weight.1" => {
                    let mut n = 0;
                    stripes(dest, |_, offset, len| {
                        assert_eq!((offset, len), (1024 * n + 512, 512));
                        n += 1;
                        Ok(())
                    })?;
                    assert_eq!(n, 1152 * 3);
                }
                "per_layer_token_embd.weight" => {
                    let mut n = 0;
                    stripes(dest, |src, offset, len| {
                        assert!(src.name.ends_with(&format!(".shard_{n}.weight")));
                        assert_eq!((offset, len), (0, 1_250_028 * 128 * 2));
                        n += 1;
                        Ok(())
                    })?;
                    assert_eq!(n, 128);
                }
                _ => continue,
            }
            witnessed += 1;
        }
    }
    assert_eq!(witnessed, 4);
    Ok(())
}

#[test]
fn controls_require_exact_integer_values_not_a_rounded_or_default_replacement() -> Result<()> {
    let mut input = source()?;
    let mut fields: Fields = gguf::metadata(&input.catalog, false)
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let mut offset = 0;
    for mapping in &input.catalog.text {
        if let Mapping::Control { source, control } = mapping {
            input.tensors.insert(source.name.clone(), (0, offset));
            let M::ArrayU64(values) = &fields
                .iter()
                .find(|(key, _)| key == control.key())
                .unwrap()
                .1
            else {
                panic!()
            };
            for value in values {
                input.files[0].write_all_at(&value.to_le_bytes(), offset)?;
                offset += 8;
            }
        }
    }
    input.controls(&mut fields)?;
    for bad in [-1i64, 23_703_573_157_768] {
        input.files[0].write_all_at(&bad.to_le_bytes(), 0)?;
        assert!(input.controls(&mut fields).is_err());
    }
    Ok(())
}

#[test]
fn short_source_after_first_chunk_remains_private_and_restart_recovers_only_its_inode() -> Result<()>
{
    let mut input = source()?;
    let mapping = &input.catalog.text[0];
    input
        .tensors
        .insert(mapping.sources()[0].name.clone(), (0, 0));
    input.files[0].set_len(CHUNK as u64)?;
    let member = Member {
        name: "body.gguf".into(),
        fields: vec![],
        outputs: vec![Destination {
            mapping,
            index: 0,
            codec: GgmlType::BF16,
        }],
    };
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("model.hf2q.json");
    let first = GenerationWorkspace::create(&output)?;
    assert!(Stream::new().write(&first, &member, &input).is_err());
    let partial = first.staged_path("body.gguf")?;
    assert!(partial.metadata()?.len() > CHUNK as u64);
    drop(first);
    assert!(!output.exists());
    let retry = GenerationWorkspace::create(&output)?;
    assert!(!partial.exists());
    let mut file = retry.create_stream("body.gguf", CHUNK as u64)?;
    file.write_all(b"unfinished")?;
    let path = retry.staged_path("body.gguf")?;
    std::fs::rename(&path, dir.path().join("retained"))?;
    std::fs::write(&path, b"unrelated")?;
    drop(retry);
    assert!(recover_pending(&output).is_err());
    assert_eq!(std::fs::read(path)?, b"unrelated");
    Ok(())
}
