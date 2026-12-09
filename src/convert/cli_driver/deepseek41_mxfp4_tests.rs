//! C3 consumer tests. The independent CPU decoder is mlx-native's published
//! GGUF decoder. Wire layout/scale semantics are frozen against peer
//! 74bca3950054eed1795f525cb9cf06bfe796492d: ggml-quants.c SHA256
//! 5574a2dccf7c07e75b143733e04a5412d3d8c819e7945f5217a7b83a2b2ff8ab,
//! ggml-common.h 0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c,
//! ggml-impl.h 43564db0238aebb7ed68501e346c194866b5dac218d1d37b26baff9f458c00d3.
use super::*;
use crate::convert::tensor_lineage::{
    tensor_conversion_receipt_path, RawMxfp4ConversionReceipt, RawMxfp4SourceIdentity,
    RAW_MXFP4_SCOPE,
};
use sha2::{Digest, Sha256};
use std::os::unix::fs::FileExt;

const EXPONENTS: [u8; 9] = [0, 1, 2, 3, 126, 127, 128, 253, 254];

fn raw_config() -> Value {
    let mut config = fixture_config();
    config["text_config"]["engram_layer_ids"] = json!([]);
    config
}

fn raw_source(rows: usize) -> Vec<SourceTensor> {
    let mut tensors = vec![
        ("norm.weight".into(), Dtype::F32, vec![32], vec![0; 128]),
        (
            "layers.1.attn.wq_a.weight".into(),
            Dtype::BF16,
            vec![2, 32],
            bf16_data(vec![1.0; 64]),
        ),
    ];
    for expert in 0..2 {
        for (projection, role) in ["w1", "w2", "w3"].into_iter().enumerate() {
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{role}.weight"),
                Dtype::I8,
                vec![rows, 32],
                (0..rows * 32)
                    .map(|i| ((i + expert * 37 + projection * 53) % 256) as u8)
                    .collect(),
            ));
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{role}.scale"),
                Dtype::U8,
                vec![rows, 2],
                (0..rows * 2)
                    .map(|i| EXPONENTS[(i + expert + projection) % EXPONENTS.len()])
                    .collect(),
            ));
        }
    }
    tensors
}

fn args(dir: &Path, selector: &str, remote: bool) -> ConvertArgs {
    ConvertArgs {
        hf_dir: dir.into(),
        selector: QuantSelector::from_name(selector).unwrap(),
        output: dir.join("raw.gguf"),
        no_clobber: false,
        dry_run: false,
        imatrix: None,
        imatrix_corpus: None,
        imatrix_out: None,
        imatrix_n_ctx: None,
        mode: ConvertMode::TextOnly,
        remote_source: remote.then(|| {
            RemoteConversionSource::for_test(
                crate::input::hf_reference::HfModelReference::parse("fixture/deepseek41", None)
                    .unwrap()
                    .resolve(&"a".repeat(40))
                    .unwrap(),
                "b".repeat(64),
            )
        }),
    }
}

fn convert(args: ConvertArgs) -> Result<ConvertRunOutcome, ConvertError> {
    run_convert_internal(args, None, PairBinding::default(), false)
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

// Source E2M1 semantics, not the implementation's dequantizer/repacker.
fn source_value(code: u8, exponent: u8) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
    let value = if code > 8 { -magnitude } else { magnitude };
    let scale = f32::from_bits(if exponent == 0 {
        1 << 22
    } else {
        (exponent as u32) << 23
    });
    value * scale
}

#[test]
fn raw_mxfp4_production_conversion_preserves_all_codes_scales_and_receipts() {
    // 4,100 blocks per expert crosses the fixed 4,096-block stream boundary.
    let rows = 2050;
    let tensors = raw_source(rows);
    // Frozen independently from the deterministic original-byte fixture,
    // before any candidate conversion/expected payload was generated.
    assert_eq!(
        digest(
            &tensors
                .iter()
                .find(|t| t.0 == "layers.1.ffn.experts.0.w1.weight")
                .unwrap()
                .3
        ),
        "340fd37ce1b0b95f26badc5cc8689aee8973c7ca5987948e14d6ce4fcea0e514"
    );
    assert_eq!(
        digest(
            &tensors
                .iter()
                .find(|t| t.0 == "layers.1.ffn.experts.0.w1.scale")
                .unwrap()
                .3
        ),
        "15b3273ddcede38d174129f40fc818baab7dbb8b3f43df43094e27bc34a6ab15"
    );
    for remote in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        write_source(dir.path(), &raw_config(), &tensors);
        write_tokenizer(dir.path());
        let args = args(dir.path(), "mxfp4_moe", remote);
        let output = args.output.clone();
        for path in [
            &output,
            &tensor_conversion_receipt_path(&output),
            &crate::convert::receipt::receipt_path(&output),
        ] {
            std::fs::write(path, b"prior-artifact-or-proof").unwrap();
        }
        convert(args).unwrap();
        let gguf = GgufFile::open(&output).unwrap();
        let receipt: RawMxfp4ConversionReceipt = serde_json::from_slice(
            &std::fs::read(tensor_conversion_receipt_path(&output)).unwrap(),
        )
        .unwrap();
        assert_eq!(receipt.scope, RAW_MXFP4_SCOPE);
        assert_eq!(receipt.schema_version, 1);
        assert_eq!(
            receipt.output_sha256,
            digest(&std::fs::read(&output).unwrap())
        );
        assert_eq!(
            receipt.output_bytes,
            std::fs::metadata(&output).unwrap().len()
        );
        assert_eq!(receipt.experts.len(), 6);
        assert_eq!(
            crate::convert::receipt::receipt_path(&output).exists(),
            remote
        );
        if remote {
            let remote_receipt: crate::convert::receipt::ConversionReceipt =
                serde_json::from_slice(
                    &std::fs::read(crate::convert::receipt::receipt_path(&output)).unwrap(),
                )
                .unwrap();
            assert_eq!(remote_receipt.output.sha256, receipt.output_sha256);
            assert_eq!(
                remote_receipt.peak_chunk_bound.max_chunk_elements,
                4096 * 32
            );
            assert_eq!(
                remote_receipt.peak_chunk_bound.max_working_vec_bytes,
                4096 * (16 + 1 + 17)
            );
            assert_eq!(
                remote_receipt.peak_chunk_bound.max_f16_roundtrip_f32_bytes,
                0
            );
        }
        match (&receipt.source_identity, remote) {
            (RawMxfp4SourceIdentity::UnverifiedLocal, false) => {}
            (
                RawMxfp4SourceIdentity::DeclaredRemote {
                    repository,
                    revision,
                    bundle_sha256,
                },
                true,
            ) => {
                assert_eq!(repository, "fixture/deepseek41");
                assert_eq!(revision, &"a".repeat(40));
                assert_eq!(bundle_sha256, &"b".repeat(64));
            }
            _ => panic!("source trust must not be invented"),
        }
        assert_eq!(
            gguf.metadata_u32("general.file_type"),
            Some(GgufFtype::MostlyMXFP4_MOE as u32)
        );
        let file = std::fs::File::open(&output).unwrap();
        let source_file = std::fs::File::open(dir.path().join("model.safetensors")).unwrap();
        for stored in &receipt.experts {
            let evidence = &stored.original;
            let (_, _, _, codes) = tensors
                .iter()
                .find(|t| t.0 == evidence.source_tensor_name)
                .unwrap();
            let scale_name = evidence.source_tensor_name.replace(".weight", ".scale");
            let (_, _, _, scales) = tensors.iter().find(|t| t.0 == scale_name).unwrap();
            assert_eq!(evidence.source_payload.sha256, digest(codes));
            assert_eq!(evidence.source_scales.sha256, digest(scales));
            for (span, expected) in [
                (&evidence.source_payload, codes),
                (&evidence.source_scales, scales),
            ] {
                assert_eq!(span.artifact_id, "model.safetensors");
                let mut original = vec![0; span.byte_len as usize];
                source_file
                    .read_exact_at(&mut original, span.absolute_byte_offset)
                    .unwrap();
                assert_eq!(&original, expected);
            }
            assert_eq!(stored.tensor_shape_outermost_first, [2, rows, 64]);
            assert_eq!(evidence.logical_shape, [rows, 64]);
            assert_eq!(evidence.wire_type, 39);
            let info = gguf.tensor_info(&evidence.tensor_name).unwrap();
            assert_eq!(
                format!("{:?}", info.ggml_type).to_ascii_lowercase(),
                "mxfp4"
            );
            assert_eq!(info.byte_len, rows * 2 * 17 * 2);
            assert_eq!(info.offset % 32, 0);
            let per_expert_bytes = rows * 2 * 17;
            assert_eq!(
                stored.absolute_payload_offset,
                gguf.tensor_data_offset()
                    + info.offset
                    + (evidence.expert_index * per_expert_bytes) as u64
            );
            let mut wire = vec![0; per_expert_bytes];
            file.read_exact_at(&mut wire, stored.absolute_payload_offset)
                .unwrap();
            assert_eq!(evidence.output_payload_sha256, digest(&wire));
            // Read each logical nibble from the independent canonical wire
            // layout, including code 8 (whose sign is lost by float roundtrips).
            for (block, packed) in codes.chunks_exact(16).enumerate() {
                let target = &wire[block * 17..(block + 1) * 17];
                assert_eq!(target[0], scales[block]);
                for logical in 0..32 {
                    let source = (packed[logical / 2] >> (4 * (logical % 2))) & 15;
                    let actual = (target[1 + logical % 16] >> (4 * (logical / 16))) & 15;
                    assert_eq!(actual, source, "source code must never be requantized");
                }
            }
        }
        for (projection, role) in ["gate", "down", "up"].into_iter().enumerate() {
            let name = format!("blk.1.ffn_{role}_exps.weight");
            let decoded = gguf.read_tensor_f32_host(&name).unwrap();
            let mut expected = Vec::new();
            for expert in 0..2 {
                for i in 0..rows * 64 {
                    let packed = ((i / 2 + expert * 37 + projection * 53) % 256) as u8;
                    let code = (packed >> (4 * (i % 2))) & 15;
                    let scale = EXPONENTS[(i / 32 + expert + projection) % EXPONENTS.len()];
                    expected.push(source_value(code, scale));
                }
            }
            assert_eq!(
                decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "native CPU decode: {name}"
            );
        }
        // Tensor extents and every alignment byte agree with the wire header.
        let mut previous_end = gguf.tensor_data_offset();
        let mut names = gguf.tensor_names();
        names.sort_by_key(|name| gguf.tensor_info(name).unwrap().offset);
        for name in names {
            let info = gguf.tensor_info(name).unwrap();
            let absolute = gguf.tensor_data_offset() + info.offset;
            assert!(absolute >= previous_end && absolute % 32 == 0);
            let mut padding = vec![0; (absolute - previous_end) as usize];
            file.read_exact_at(&mut padding, previous_end).unwrap();
            assert!(padding.iter().all(|&byte| byte == 0));
            previous_end = absolute + info.byte_len as u64;
        }
        let mut tail = vec![0; (receipt.output_bytes - previous_end) as usize];
        file.read_exact_at(&mut tail, previous_end).unwrap();
        assert!(tail.iter().all(|&byte| byte == 0));
        assert_eq!(receipt.output_bytes % 32, 0);
    }
}

#[test]
fn raw_mxfp4_reserved_scale_refusal_preserves_existing_artifact_and_proofs() {
    for remote in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = raw_source(2050);
        // Last block of expert 1: a previous expert and stream chunk have
        // already been written to the private temporary artifact.
        let bad = tensors
            .iter_mut()
            .find(|t| t.0 == "layers.1.ffn.experts.1.w3.scale")
            .unwrap();
        *bad.3.last_mut().unwrap() = 0xff;
        write_source(dir.path(), &raw_config(), &tensors);
        write_tokenizer(dir.path());
        let args = args(dir.path(), "mxfp4_moe", remote);
        let paths = [
            args.output.clone(),
            tensor_conversion_receipt_path(&args.output),
            crate::convert::receipt::receipt_path(&args.output),
        ];
        for path in &paths {
            std::fs::write(path, b"prior-user-output").unwrap();
        }
        let error = convert(args).err().unwrap();
        assert!(matches!(
            error,
            ConvertError::Orchestrator(OrchestratorError::Source(SourceError::Mxfp4Source {
                error: crate::convert::source_dtype::mxfp4::Mxfp4Error::NonFiniteScale {
                    block_index: 4099
                },
                ..
            }))
        ));
        for path in paths {
            assert_eq!(std::fs::read(path).unwrap(), b"prior-user-output");
        }
    }
}

#[test]
fn raw_mxfp4_non_mxfp4_selectors_keep_legacy_targets() {
    let mut tensors = raw_source(2);
    // Moderate scales keep the explicitly requested F32 lane finite.
    for tensor in &mut tensors {
        if tensor.0.ends_with(".scale") {
            tensor.3.fill(127);
        }
    }
    for (selector, expected) in [("f32", "f32"), ("q8_0", "q8_0")] {
        let dir = tempfile::tempdir().unwrap();
        write_source(dir.path(), &raw_config(), &tensors);
        write_tokenizer(dir.path());
        let args = args(dir.path(), selector, false);
        let output = args.output.clone();
        convert(args).unwrap();
        let gguf = GgufFile::open(&output).unwrap();
        for role in ["gate", "down", "up"] {
            let info = gguf
                .tensor_info(&format!("blk.1.ffn_{role}_exps.weight"))
                .unwrap();
            assert_eq!(
                format!("{:?}", info.ggml_type).to_ascii_lowercase(),
                expected
            );
        }
        assert!(!tensor_conversion_receipt_path(&output).exists());
    }
}

#[test]
fn raw_mxfp4_malformed_source_and_float_inputs_fail_before_publication() {
    for malformed in [
        "missing_scale",
        "scale_shape",
        "scale_dtype",
        "row_alignment",
        "empty",
        "float",
        "float_f32",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors = raw_source(2);
        match malformed {
            "missing_scale" => tensors.retain(|t| t.0 != "layers.1.ffn.experts.0.w1.scale"),
            "scale_shape" => {
                let t = tensors
                    .iter_mut()
                    .find(|t| t.0 == "layers.1.ffn.experts.0.w1.scale")
                    .unwrap();
                t.2 = vec![1, 4];
            }
            "scale_dtype" => {
                let t = tensors
                    .iter_mut()
                    .find(|t| t.0 == "layers.1.ffn.experts.0.w1.scale")
                    .unwrap();
                t.1 = Dtype::F32;
                t.3 = vec![0; 16];
            }
            "empty" => {
                for t in &mut tensors {
                    if t.0.starts_with("layers.1.ffn.experts.0.w1.") {
                        t.2[0] = 0;
                        t.3.clear();
                    }
                }
            }
            "row_alignment" => {
                let t = tensors
                    .iter_mut()
                    .find(|t| t.0 == "layers.1.ffn.experts.0.w1.weight")
                    .unwrap();
                t.2 = vec![2, 31];
                t.3.truncate(62);
            }
            "float" | "float_f32" => {
                for t in &mut tensors {
                    if t.0.contains(".experts.") && t.0.ends_with(".weight") {
                        t.2 = vec![2, 64];
                        if malformed == "float" {
                            t.1 = Dtype::BF16;
                            t.3 = bf16_data(vec![1.0; 128]);
                        } else {
                            t.1 = Dtype::F32;
                            t.3 = vec![1.0f32; 128]
                                .into_iter()
                                .flat_map(f32::to_le_bytes)
                                .collect();
                        }
                    }
                }
                tensors.retain(|t| !t.0.ends_with(".scale"));
            }
            _ => unreachable!(),
        }
        write_source(dir.path(), &raw_config(), &tensors);
        write_tokenizer(dir.path());
        let args = args(dir.path(), "mxfp4_moe", false);
        let output = args.output.clone();
        std::fs::write(&output, b"prior").unwrap();
        let error = convert(args).err().unwrap();
        match malformed {
            "missing_scale" => assert!(matches!(
                error,
                ConvertError::Source(SourceError::MissingFp8Scales { .. })
            )),
            // The metadata-only scale validator may reject this before the
            // weight-side FP8/MXFP4 check. Assert the typed source boundary,
            // not the incidental ordering of those validations.
            "scale_dtype" => assert!(
                matches!(&error, ConvertError::Source(_)),
                "{malformed}: {error:?}"
            ),
            "float" | "float_f32" => assert!(
                matches!(
                    &error,
                    ConvertError::Orchestrator(OrchestratorError::StreamProtocol(_))
                ),
                "{malformed}: {error:?}"
            ),
            _ => assert!(matches!(
                error,
                ConvertError::Source(SourceError::Mxfp4Source { .. })
            )),
        }
        assert_eq!(std::fs::read(&output).unwrap(), b"prior");
        assert!(!tensor_conversion_receipt_path(&output).exists());
    }
}

#[test]
fn raw_mxfp4_receipt_destination_failure_rolls_back_prior_output() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &raw_config(), &raw_source(2));
    write_tokenizer(dir.path());
    let args = args(dir.path(), "mxfp4_moe", false);
    let output = args.output.clone();
    std::fs::write(&output, b"prior").unwrap();
    // A user-owned directory at the canonical proof destination cannot be
    // replaced. Transaction preflight must preserve the old text artifact.
    let proof = tensor_conversion_receipt_path(&output);
    std::fs::create_dir(&proof).unwrap();
    assert!(convert(args).is_err());
    assert_eq!(std::fs::read(&output).unwrap(), b"prior");
    assert!(proof.is_dir());
}

#[test]
fn raw_mxfp4_no_clobber_publishes_both_members_and_preserves_them_on_conflict() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &raw_config(), &raw_source(2));
    write_tokenizer(dir.path());
    let mut args = args(dir.path(), "mxfp4_moe", false);
    args.no_clobber = true;
    let output = args.output.clone();
    convert(args.clone()).unwrap();
    let before_output = std::fs::read(&output).unwrap();
    let proof = tensor_conversion_receipt_path(&output);
    let before_proof = std::fs::read(&proof).unwrap();
    assert!(convert(args).is_err());
    assert_eq!(std::fs::read(output).unwrap(), before_output);
    assert_eq!(std::fs::read(proof).unwrap(), before_proof);
}

#[test]
fn raw_mxfp4_file_spans_are_checked_and_keep_the_original_source_inode() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &raw_config(), &raw_source(2));
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let raw = source
        .raw_source_tensor("layers.1.ffn.experts.0.w1.weight")
        .unwrap();
    let original = raw.bytes.read_range(0..raw.bytes.len()).unwrap();
    let path = dir.path().join("model.safetensors");
    std::fs::rename(&path, dir.path().join("original.safetensors")).unwrap();
    std::fs::write(&path, b"replacement-path").unwrap();
    let mut first = [0; 17];
    raw.bytes.read_into(13, &mut first).unwrap();
    assert_eq!(first.as_slice(), &original[13..30]);
    assert!(matches!(
        raw.bytes.read_into(raw.bytes.len() - 1, &mut first),
        Err(SourceError::Safetensors(_))
    ));
    assert!(matches!(
        raw.bytes.read_into(usize::MAX, &mut first),
        Err(SourceError::Safetensors(_))
    ));
    // Truncation is a typed bounded I/O error, not a mapping fault/SIGBUS.
    std::fs::OpenOptions::new()
        .write(true)
        .open(dir.path().join("original.safetensors"))
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(matches!(
        raw.bytes.read_into(0, &mut first),
        Err(SourceError::Io(_))
    ));
}

#[test]
fn raw_mxfp4_truncated_safetensors_never_replaces_a_user_output() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &raw_config(), &raw_source(2));
    write_tokenizer(dir.path());
    let path = dir.path().join("model.safetensors");
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    let args = args(dir.path(), "mxfp4_moe", false);
    let output = args.output.clone();
    std::fs::write(&output, b"prior").unwrap();
    assert!(matches!(
        convert(args),
        Err(ConvertError::Source(SourceError::Safetensors(_)))
    ));
    assert_eq!(std::fs::read(&output).unwrap(), b"prior");
}

#[test]
fn raw_mxfp4_stored_byte_corruption_cannot_mint_a_replacement_proof() {
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &raw_config(), &raw_source(2));
    write_tokenizer(dir.path());
    let args = args(dir.path(), "mxfp4_moe", false);
    let output = args.output.clone();
    convert(args).unwrap();
    let proof = tensor_conversion_receipt_path(&output);
    let previous_proof = std::fs::read(&proof).unwrap();
    let receipt: RawMxfp4ConversionReceipt = serde_json::from_slice(&previous_proof).unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&output)
        .unwrap();
    let offset = receipt.experts[0].absolute_payload_offset + 1;
    let mut byte = [0];
    file.read_exact_at(&mut byte, offset).unwrap();
    byte[0] ^= 1;
    file.write_all_at(&byte, offset).unwrap();
    let original: Vec<_> = receipt
        .experts
        .into_iter()
        .map(|stored| stored.original)
        .collect();
    assert!(crate::convert::tensor_lineage::prepare_raw_mxfp4_receipt(
        &output, &file, &original, &[], "mxfp4_moe", None,
    )
    .is_err());
    assert_eq!(std::fs::read(proof).unwrap(), previous_proof);
}
