//! C4 consumer fixtures. Reduced expected bytes come only from the pinned
//! independent ggml harness (gen.c's engram-c4 input mode), never hf2q.
//! Run with HF2Q_UNSAFE_EXPERIMENTS=1; no Metal/model loads are needed.
use super::*;
use crate::convert::quant_selector::EngramEncoding;
use crate::convert::tensor_lineage::{tensor_conversion_receipt_path, RawMxfp4ConversionReceipt};
use sha2::{Digest, Sha256};
use std::os::unix::fs::FileExt;

fn table_config(width: usize, rows: [usize; 2]) -> Value {
    let mut config = fixture_config();
    config["text_config"]["engram_layer_ids"] = json!([0, 1]);
    config["text_config"]["engram_num_embeddings"] = json!(rows);
    config["text_config"]["engram_head_dim"] = json!(width);
    config["text_config"]["engram_vocab_size"] = json!(rows[0]);
    config
}

fn original_tables(width: usize, rows: [usize; 2]) -> Vec<SourceTensor> {
    let mut tensors = Vec::new();
    // Reverse source order deliberately. The layer/row plan, not file order,
    // defines the table's hash offsets.
    for layer in [1, 0] {
        let count = rows[layer] * width;
        tensors.push((
            format!("layers.{layer}.engram.embed.weight"),
            Dtype::F8_E4M3,
            vec![rows[layer], width],
            (0..count)
                .map(|i| {
                    let code = ((i * 37 + layer * 53) % 254) as u8;
                    if code >= 127 {
                        code + 1
                    } else {
                        code
                    }
                })
                .collect(),
        ));
        tensors.push((
            format!("layers.{layer}.engram.embed.scale"),
            Dtype::F8_E8M0,
            vec![rows[layer], width / 32],
            (0..count / 32)
                .map(|i| (120 + ((i * 5 + layer * 3) % 15)) as u8)
                .collect(),
        ));
    }
    // Exercise C3's unchanged original-byte expert path in the same receipt.
    for expert in 0..2 {
        for role in ["w1", "w2", "w3"] {
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{role}.weight"),
                Dtype::I8,
                vec![2, 16],
                vec![0x21 + expert as u8; 32],
            ));
            tensors.push((
                format!("layers.1.ffn.experts.{expert}.{role}.scale"),
                Dtype::U8,
                vec![2, 1],
                vec![127; 2],
            ));
        }
    }
    tensors
}

fn args(dir: &Path, selector: &str, remote: bool) -> ConvertArgs {
    ConvertArgs {
        hf_dir: dir.into(),
        selector: QuantSelector::from_name(selector).unwrap(),
        output: dir.join("engram.gguf"),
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

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/ggml_quants")
            .join(name),
    )
    .unwrap()
}

fn payload(path: &Path) -> Vec<u8> {
    let gguf = GgufFile::open(path).unwrap();
    let table = gguf.tensor_info("per_layer_token_embd.weight").unwrap();
    let mut bytes = vec![0; table.byte_len];
    std::fs::File::open(path)
        .unwrap()
        .read_exact_at(&mut bytes, gguf.tensor_data_offset() + table.offset)
        .unwrap();
    bytes
}

fn receipt(path: &Path) -> RawMxfp4ConversionReceipt {
    serde_json::from_slice(&std::fs::read(tensor_conversion_receipt_path(path)).unwrap()).unwrap()
}

#[test]
fn engram_all_explicit_selectors_match_independently_frozen_original_source_oracles() {
    let tensors = original_tables(256, [3, 5]);
    let dir = tempfile::tempdir().unwrap();
    write_source(dir.path(), &table_config(256, [3, 5]), &tensors);
    write_tokenizer(dir.path());
    let source = HfModelSource::open_with_experiments(dir.path(), true).unwrap();
    let mut decoded = Vec::new();
    for (layer, rows) in [(0, 3), (1, 5)] {
        decoded.extend(
            source
                .materialize_tensor_rows(&format!("layers.{layer}.engram.embed.weight"), 0..rows)
                .unwrap()
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
    }
    assert_eq!(decoded, fixture("engram_c4_input.bin"));
    for encoding in [
        EngramEncoding::Q8_0,
        EngramEncoding::Q6_K,
        EngramEncoding::Q5_K,
        EngramEncoding::Mxfp8,
    ] {
        for remote in [false, true] {
            let args = args(dir.path(), encoding.selector(), remote);
            let output = args.output.clone();
            convert(args).unwrap();
            let gguf = GgufFile::open(&output).unwrap();
            assert_eq!(
                gguf.metadata_string("deepseek41.engram.encoding"),
                Some(encoding.name())
            );
            assert_eq!(
                gguf.metadata_string("hf2q.quantization.profile"),
                Some(encoding.selector())
            );
            assert_eq!(
                gguf.metadata_u32("general.file_type"),
                Some(GgufFtype::MostlyMXFP4_MOE as u32)
            );
            let table = gguf.tensor_info("per_layer_token_embd.weight").unwrap();
            assert_eq!(table.shape, [8, 256]);
            assert_eq!(
                format!("{:?}", table.ggml_type).to_ascii_lowercase(),
                encoding.ggml_type().name()
            );
            assert_eq!(
                payload(&output),
                fixture(&format!(
                    "engram_c4_{}_expected.bin",
                    encoding.ggml_type().name()
                ))
            );
            let receipt = receipt(&output);
            assert_eq!(receipt.schema_version, 2);
            assert_eq!(
                receipt.scope,
                "original_source_engram_and_raw_mxfp4_to_stored_v1"
            );
            assert_eq!(receipt.quant_selector.as_deref(), Some(encoding.selector()));
            assert_eq!(
                receipt
                    .engram
                    .iter()
                    .map(|table| table.original.row_offset)
                    .collect::<Vec<_>>(),
                [0, 3]
            );
            assert_eq!(receipt.experts.len(), 6);
            assert_eq!(
                receipt.output_sha256,
                hex::encode(Sha256::digest(std::fs::read(&output).unwrap()))
            );
            for stored in &receipt.engram {
                let original = &stored.original;
                let codes = tensors
                    .iter()
                    .find(|tensor| tensor.0 == original.source_tensor_name)
                    .unwrap();
                let scale_name = original.source_tensor_name.replace(".weight", ".scale");
                let scales = tensors
                    .iter()
                    .find(|tensor| tensor.0 == scale_name)
                    .unwrap();
                assert_eq!(original.encoding, encoding.name());
                assert_eq!(
                    original.source_payload.sha256,
                    hex::encode(Sha256::digest(&codes.3))
                );
                assert_eq!(
                    original.source_scales.as_ref().unwrap().sha256,
                    hex::encode(Sha256::digest(&scales.3))
                );
            }
            if remote {
                let remote: crate::convert::receipt::ConversionReceipt = serde_json::from_slice(
                    &std::fs::read(crate::convert::receipt::receipt_path(&output)).unwrap(),
                )
                .unwrap();
                assert_eq!(remote.quant_selector, encoding.selector());
                assert_eq!(remote.peak_chunk_bound.max_f16_roundtrip_f32_bytes, 0);
            }
        }
    }
    let bare = args(dir.path(), "mxfp4_moe", false);
    let output = bare.output.clone();
    convert(bare).unwrap();
    assert_eq!(payload(&output), fixture("engram_c4_q8_0_expected.bin"));
    assert_eq!(
        receipt(&output).quant_selector.as_deref(),
        Some("mxfp4_moe")
    );
}

#[test]
fn engram_mxfp8_crosses_bounded_source_shards_and_preserves_extreme_scale_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let config = table_config(256, [521, 523]);
    let mut tensors = original_tables(256, [521, 523]);
    for tensor in &mut tensors {
        if tensor.0.ends_with("engram.embed.scale") {
            for (i, byte) in tensor.3.iter_mut().enumerate() {
                *byte = [0, 1, 2, 3, 126, 127, 128, 246, 247, 253, 254][i % 11];
            }
        }
    }
    write_source(dir.path(), &config, &tensors);
    write_tokenizer(dir.path());
    // Independent source descriptors: one shard per tensor, indexed by name.
    let mut index = serde_json::Map::new();
    for (i, tensor) in tensors.iter().enumerate() {
        let name = format!("source-{i}.safetensors");
        let view = TensorView::new(tensor.1, tensor.2.clone(), &tensor.3).unwrap();
        let data = safetensors::tensor::serialize([(tensor.0.clone(), &view)], None).unwrap();
        std::fs::write(dir.path().join(&name), data).unwrap();
        index.insert(tensor.0.clone(), json!(name));
    }
    std::fs::remove_file(dir.path().join("model.safetensors")).unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    let args = args(dir.path(), "mxfp4_moe-engram-mxfp8", true);
    let output = args.output.clone();
    convert(args).unwrap();
    let output_bytes = payload(&output);
    let mut block = 0;
    for layer in [0, 1] {
        let codes = &tensors
            .iter()
            .find(|tensor| tensor.0 == format!("layers.{layer}.engram.embed.weight"))
            .unwrap()
            .3;
        let scales = &tensors
            .iter()
            .find(|tensor| tensor.0 == format!("layers.{layer}.engram.embed.scale"))
            .unwrap()
            .3;
        for (source_codes, &scale) in codes.chunks_exact(32).zip(scales) {
            let target = &output_bytes[block * 33..(block + 1) * 33];
            assert_eq!(target[0], scale);
            assert_eq!(&target[1..], source_codes);
            block += 1;
        }
    }
    let remote: crate::convert::receipt::ConversionReceipt = serde_json::from_slice(
        &std::fs::read(crate::convert::receipt::receipt_path(&output)).unwrap(),
    )
    .unwrap();
    assert_eq!(remote.peak_chunk_bound.max_chunk_elements, 4096 * 32);
    assert_eq!(remote.peak_chunk_bound.max_input_f32_bytes, 0);
    assert_eq!(
        remote.peak_chunk_bound.max_working_vec_bytes,
        4096 * (32 + 1 + 33)
    );
}

#[test]
fn engram_malformed_source_and_incompatible_explicit_encoding_never_replace_artifacts() {
    for (case, selector) in [
        ("reserved-scale", "mxfp4_moe-engram-mxfp8"),
        ("nan-code", "mxfp4_moe-engram-q8_0"),
        ("missing-scale", "mxfp4_moe-engram-mxfp8"),
        ("scale-dtype", "mxfp4_moe-engram-q6_k"),
        ("scale-shape", "mxfp4_moe-engram-q5_k"),
        ("table-rows", "mxfp4_moe-engram-mxfp8"),
        ("float-source", "mxfp4_moe-engram-mxfp8"),
        ("short-k-row", "mxfp4_moe-engram-q6_k"),
        ("short-k-row", "mxfp4_moe-engram-q5_k"),
        ("no-table", "mxfp4_moe-engram-q8_0"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let width = if case == "short-k-row" { 32 } else { 256 };
        let config = table_config(width, [3, 5]);
        let mut tensors = original_tables(width, [3, 5]);
        let index = tensors
            .iter()
            .position(|tensor| tensor.0 == "layers.0.engram.embed.scale")
            .unwrap();
        match case {
            "reserved-scale" => tensors[index].3[0] = 255,
            "nan-code" => {
                tensors
                    .iter_mut()
                    .find(|tensor| tensor.0 == "layers.0.engram.embed.weight")
                    .unwrap()
                    .3[0] = 0x7f;
            }
            "missing-scale" => {
                tensors.remove(index);
            }
            "scale-dtype" => {
                tensors[index].1 = Dtype::F32;
                tensors[index].3 = vec![0; 3 * (width / 32) * 4];
            }
            "scale-shape" => {
                tensors[index].2 = vec![3, 1];
                tensors[index].3 = vec![127; 3];
            }
            "table-rows" => {
                let weight = tensors
                    .iter_mut()
                    .find(|tensor| tensor.0 == "layers.0.engram.embed.weight")
                    .unwrap();
                weight.2[0] = 2;
                weight.3.truncate(2 * width);
                tensors[index].2[0] = 2;
                tensors[index].3.truncate(2 * width / 32);
            }
            "float-source" => {
                tensors.retain(|tensor| !tensor.0.ends_with("engram.embed.scale"));
                for tensor in &mut tensors {
                    if tensor.0.ends_with("engram.embed.weight") {
                        tensor.1 = Dtype::F32;
                        tensor.3 = vec![0; tensor.2[0] * width * 4];
                    }
                }
            }
            "no-table" => tensors.retain(|tensor| !tensor.0.contains(".engram.embed.")),
            "short-k-row" => {}
            _ => unreachable!(),
        }
        write_source(dir.path(), &config, &tensors);
        write_tokenizer(dir.path());
        let args = args(dir.path(), selector, false);
        let output = args.output.clone();
        let proof = tensor_conversion_receipt_path(&output);
        std::fs::write(&output, b"prior artifact").unwrap();
        std::fs::write(&proof, b"prior proof").unwrap();
        let error = match convert(args) {
            Ok(_) => panic!("{case}: malformed source was published"),
            Err(error) => error,
        };
        assert!(
            matches!(
                error,
                ConvertError::Source(
                    SourceError::InvalidDeepseek41(_)
                        | SourceError::InvalidFp8Config(_)
                        | SourceError::MissingFp8Scales { .. }
                ) | ConvertError::Orchestrator(OrchestratorError::Source(
                    SourceError::InvalidDeepseek41(_)
                )) | ConvertError::Orchestrator(OrchestratorError::Quantize(
                    crate::quantize::ggml_quants::QuantizeError::NotBlockAligned { .. }
                ))
            ),
            "{case}: {error}"
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"prior artifact", "{case}");
        assert_eq!(std::fs::read(proof).unwrap(), b"prior proof", "{case}");
    }
}

#[test]
fn engram_stored_corruption_cannot_mint_a_replacement_receipt() {
    let dir = tempfile::tempdir().unwrap();
    write_source(
        dir.path(),
        &table_config(256, [3, 5]),
        &original_tables(256, [3, 5]),
    );
    write_tokenizer(dir.path());
    let args = args(dir.path(), "mxfp4_moe-engram-mxfp8", false);
    let output = args.output.clone();
    convert(args).unwrap();
    let proof = std::fs::read(tensor_conversion_receipt_path(&output)).unwrap();
    let receipt = receipt(&output);
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&output)
        .unwrap();
    file.write_all_at(&[255], receipt.engram[0].absolute_payload_offset)
        .unwrap();
    assert!(crate::convert::tensor_lineage::prepare_raw_mxfp4_receipt(
        &output,
        &file,
        &receipt
            .experts
            .iter()
            .map(|stored| stored.original.clone())
            .collect::<Vec<_>>(),
        &receipt
            .engram
            .iter()
            .map(|stored| stored.original.clone())
            .collect::<Vec<_>>(),
        "mxfp4_moe-engram-mxfp8",
        None,
    )
    .is_err());
    assert_eq!(
        std::fs::read(tensor_conversion_receipt_path(&output)).unwrap(),
        proof
    );
}

#[test]
fn engram_original_source_gate_is_not_bypassed_by_explicit_selector() {
    let dir = tempfile::tempdir().unwrap();
    write_source(
        dir.path(),
        &table_config(256, [3, 5]),
        &original_tables(256, [3, 5]),
    );
    assert!(matches!(
        HfModelSource::open_with_experiments(dir.path(), false),
        Err(SourceError::UnsafeExperimentsRequired {
            architecture: "deepseek_v41"
        })
    ));
}

#[test]
fn engram_explicit_selectors_refuse_other_architectures() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = fixture_config()["text_config"].clone();
    config["model_type"] = json!("llama");
    config["architectures"] = json!(["LlamaForCausalLM"]);
    write_source(
        dir.path(),
        &config,
        &[(
            "model.norm.weight".into(),
            Dtype::F32,
            vec![32],
            vec![0; 128],
        )],
    );
    for encoding in [
        EngramEncoding::Q8_0,
        EngramEncoding::Q6_K,
        EngramEncoding::Q5_K,
        EngramEncoding::Mxfp8,
    ] {
        assert!(matches!(
            convert(args(dir.path(), encoding.selector(), false)),
            Err(ConvertError::UnsupportedArch { .. })
        ));
        assert!(!dir.path().join("engram.gguf").exists());
    }
}
