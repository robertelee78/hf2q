//! C7a: real owned conversion, authenticated fixture calibration, stored bytes.
use super::*;
use crate::quantize::ggml_quants::quantizer::{quantizer_for, Quantizer};
use crate::quantize::imatrix::third_party;
use crate::quantize::imatrix::{write_imatrix_to_path, AccumulatorRegistry};
use sha2::{Digest, Sha256};
use std::os::unix::fs::FileExt;

fn values(rows: usize, width: usize) -> Vec<f32> {
    (0..rows * width)
        .map(|i| (((i * 73 + i / 11) % 997) as f32 - 498.0) / 103.0)
        .map(|v| half::bf16::from_f32(v).to_f32())
        .collect()
}

// Prime bucket spans are 3 and 5; actual padded table capacities are 4 and 7.
const ZERO_ROWS: usize = 4;
const ONE_ROWS: usize = 7;

fn source(dir: &Path) {
    let mut config = fixture_config();
    let text = &mut config["text_config"];
    text["hidden_size"] = json!(256);
    text["moe_intermediate_size"] = json!(256);
    text["engram_head_dim"] = json!(256);
    text["engram_layer_ids"] = json!([0, 1]);
    text["engram_num_embeddings"] = json!([ZERO_ROWS, ONE_ROWS]);
    let mut tensors = vec![
        (
            "embed.weight".into(),
            Dtype::BF16,
            vec![8, 256],
            bf16_data(values(8, 256)),
        ),
        (
            "head.weight".into(),
            Dtype::BF16,
            vec![8, 256],
            bf16_data(values(8, 256)),
        ),
        ("norm.weight".into(), Dtype::F32, vec![256], vec![0; 1024]),
        (
            "layers.1.engram.embed.weight".into(),
            Dtype::BF16,
            vec![ONE_ROWS, 256],
            bf16_data(values(ONE_ROWS, 256)),
        ),
        (
            "layers.0.engram.embed.weight".into(),
            Dtype::BF16,
            vec![ZERO_ROWS, 256],
            bf16_data(values(ZERO_ROWS, 256)),
        ),
    ];
    for expert in 0..2 {
        tensors.push((
            format!("layers.0.ffn.experts.{expert}.w1.weight"),
            Dtype::BF16,
            vec![2, 256],
            bf16_data(values(2, 256).into_iter().map(|v| v + expert as f32)),
        ));
    }
    write_source(dir, &config, &tensors);
    write_tokenizer(dir);
}

fn matrix(path: &Path, bad_name: bool, width: usize, experts: usize) -> (String, u64) {
    let mut registry = AccumulatorRegistry::new();
    for (index, name) in [
        "blk.1.engram_embd.weight",
        "blk.0.engram_embd.weight",
        "output.weight",
    ]
    .iter()
    .enumerate()
    {
        let name = if bad_name && index == 0 {
            "blk.1.unknown.weight"
        } else {
            name
        };
        let acc = registry.register(name, width, 1).unwrap();
        acc.values = (0..width)
            .map(|i| {
                if (i < width / 2) == (index == 0) {
                    50.0
                } else {
                    0.01
                }
            })
            .collect();
        acc.counts[0] = [7, 31, 11][index];
    }
    let acc = registry
        .register("blk.0.ffn_gate_exps.weight", 256, experts)
        .unwrap();
    acc.values = (0..256 * experts)
        .map(|i| {
            if (i % 256 < 128) == (i / 256 == 0) {
                70.0
            } else {
                0.02
            }
        })
        .collect();
    acc.counts = (0..experts).map(|i| 3 + i as i64 * 16).collect();
    write_imatrix_to_path(
        path,
        &registry,
        &[
            "fixture-primary".into(),
            "fixture-supplement".into(),
            "fixture-probe".into(),
        ],
        2,
        512,
    )
    .unwrap();
    let bytes = std::fs::read(path).unwrap();
    (hex::encode(Sha256::digest(&bytes)), bytes.len() as u64)
}

fn args(dir: &Path, matrix: Option<&Path>, remote: bool, name: &str) -> ConvertArgs {
    ConvertArgs {
        hf_dir: dir.into(),
        selector: QuantSelector::Standard(GgufFtype::MostlyQ4_K_S),
        output: dir.join(format!("{name}.hf2q.json")),
        no_clobber: false,
        dry_run: false,
        imatrix: matrix.map(Path::to_path_buf),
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

fn convert(args: ConvertArgs, sha: &str, bytes: u64) -> Result<ConvertRunOutcome, ConvertError> {
    run_convert_internal_with_imatrix_loader(args, None, PairBinding::default(), false, |path| {
        third_party::load_fixture(path, sha, bytes)
    })
}

fn payload(
    bundle: &crate::core::split_artifact::ResolvedSplitBundle,
    gguf: &GgufFile,
    name: &str,
) -> Vec<u8> {
    let info = gguf.tensor_info(name).unwrap();
    let member = gguf.shard_info(info.shard_index).unwrap();
    let file = std::fs::File::open(
        bundle
            .generation_dir()
            .join(&bundle.manifest().text.shards[info.shard_index].name),
    )
    .unwrap();
    let mut bytes = vec![0; info.byte_len];
    file.read_exact_at(&mut bytes, member.tensor_data_offset + info.offset)
        .unwrap();
    bytes
}

#[test]
fn c7a_local_remote_conversion_preserves_member_calibration_bytes_and_provenance() {
    for remote in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        source(dir.path());
        let input = tempfile::NamedTempFile::new().unwrap();
        let (sha, bytes) = matrix(input.path(), false, 256, 2);
        let args = args(dir.path(), Some(input.path()), remote, "calibrated");
        let output = args.output.clone();
        convert(args, &sha, bytes).unwrap();
        let (bundle, gguf) = open_split(&output);
        let receipt = canonical_receipt(&bundle);
        assert!(receipt.peak_chunk_bound.max_input_f32_bytes <= 1024 * 1024);
        assert!(receipt.peak_chunk_bound.max_working_vec_bytes <= 4 * 1024 * 1024);
        assert_eq!(receipt.source.as_remote().is_some(), remote);
        let provenance = receipt.imatrix.as_ref().unwrap();
        assert!(!provenance.interim);
        assert!(gguf.metadata("hf2q.quantization.interim").is_none());
        assert_eq!(provenance.sha256, sha);
        assert_eq!(provenance.bytes, bytes);
        assert_eq!(
            provenance.datasets,
            ["fixture-primary", "fixture-supplement", "fixture-probe"]
        );
        assert_eq!(
            gguf.metadata_string("hf2q.imatrix.sha256"),
            Some(sha.as_str())
        );
        assert_eq!(
            gguf.metadata_string("hf2q.imatrix.origin_url"),
            Some(provenance.origin_url.as_str())
        );
        let stored_bindings: Vec<third_party::ImatrixBindingReceipt> =
            serde_json::from_str(gguf.metadata_string("hf2q.imatrix.bindings").unwrap()).unwrap();
        assert_eq!(stored_bindings, provenance.bindings);
        let members: Vec<_> = provenance
            .bindings
            .iter()
            .filter(|b| b.target_tensor == "per_layer_token_embd.weight")
            .collect();
        assert_eq!(members.len(), 2);
        let one = members
            .iter()
            .find(|b| b.source_tensor == "blk.1.engram_embd.weight")
            .unwrap();
        let zero = members
            .iter()
            .find(|b| b.source_tensor == "blk.0.engram_embd.weight")
            .unwrap();
        assert_eq!(
            (one.start_row, one.rows, one.counts.as_slice()),
            (ZERO_ROWS, ONE_ROWS, &[7][..])
        );
        assert_eq!(
            (zero.start_row, zero.rows, zero.counts.as_slice()),
            (0, ZERO_ROWS, &[31][..])
        );
        let data = crate::quantize::imatrix::ImatrixData::load_from_path(input.path()).unwrap();
        let info = gguf.tensor_info("per_layer_token_embd.weight").unwrap();
        let ty = GgmlType::from_name(&format!("{:?}", info.ggml_type)).unwrap();
        let encoder = quantizer_for(ty).unwrap();
        let mut expected = encoder
            .quantize(
                &values(ZERO_ROWS, 256),
                256,
                Some(
                    &data
                        .loaded
                        .accumulator("blk.0.engram_embd.weight")
                        .unwrap()
                        .values,
                ),
            )
            .unwrap();
        expected.extend(
            encoder
                .quantize(
                    &values(ONE_ROWS, 256),
                    256,
                    Some(
                        &data
                            .loaded
                            .accumulator("blk.1.engram_embd.weight")
                            .unwrap()
                            .values,
                    ),
                )
                .unwrap(),
        );
        assert_eq!(
            payload(&bundle, &gguf, "per_layer_token_embd.weight"),
            expected
        );
        let wrong = encoder
            .quantize(
                &values(ONE_ROWS, 256),
                256,
                Some(
                    &data
                        .loaded
                        .accumulator("blk.0.engram_embd.weight")
                        .unwrap()
                        .values,
                ),
            )
            .unwrap();
        assert_ne!(&expected[expected.len() - wrong.len()..], wrong.as_slice());
        let expert = &provenance
            .bindings
            .iter()
            .find(|b| b.source_tensor == "blk.0.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(expert.counts, [3, 19]);
    }
}

#[test]
fn c7a_fail_closed_inputs_preserve_existing_publication() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path());
    let input = tempfile::NamedTempFile::new().unwrap();
    let (sha, bytes) = matrix(input.path(), false, 256, 2);
    let original = args(dir.path(), Some(input.path()), false, "preserved");
    convert(original.clone(), &sha, bytes).unwrap();
    let descriptor = std::fs::read(&original.output).unwrap();
    let (old_bundle, _) = open_split(&original.output);
    let old_receipt = std::fs::read(old_bundle.conversion_receipt_path().unwrap()).unwrap();
    for (unknown, width, experts) in [(true, 256, 2), (false, 128, 2), (false, 256, 3)] {
        let (hash, size) = matrix(input.path(), unknown, width, experts);
        assert!(convert(original.clone(), &hash, size).is_err());
        assert_eq!(std::fs::read(&original.output).unwrap(), descriptor);
        assert_eq!(
            std::fs::read(old_bundle.conversion_receipt_path().unwrap()).unwrap(),
            old_receipt
        );
    }
    let (hash, size) = matrix(input.path(), false, 256, 2);
    let mut corrupt = std::fs::read(input.path()).unwrap();
    *corrupt.last_mut().unwrap() ^= 1;
    std::fs::write(input.path(), corrupt).unwrap();
    assert!(convert(original.clone(), &hash, size).is_err());
    assert_eq!(std::fs::read(&original.output).unwrap(), descriptor);
    // A tiny fixture cannot bypass either production trust anchor.
    assert!(run_convert(original).is_err());
}

#[test]
#[ignore = "requires the audited Flash-1214 cdv3 imatrix"]
fn c10_native_iq_admission_rejects_another_source_before_publication() {
    let path = PathBuf::from(std::env::var_os("HF2Q_C7B_IMATRIX_INPUT").unwrap());
    let dir = tempfile::tempdir().unwrap();
    source(dir.path());
    for (profile, dry_run) in [("deepseek41-iq2", true), ("deepseek41-iq3", false)] {
        let mut request = args(dir.path(), Some(&path), false, profile);
        request.selector = QuantSelector::from_name(profile).unwrap();
        request.dry_run = dry_run;
        let copy = dir.path().join("copy.gguf");
        request.imatrix_out = Some(copy.clone());
        let (data, receipt) =
            imatrix_input::resolve(&request, ArchName::Deepseek41, third_party::load).unwrap();
        let data = data.unwrap();
        assert_eq!(data.tensor_pair_count(), 120);
        assert_eq!((data.loaded.chunk_count, data.loaded.chunk_size), (250, 256));
        drop(data);
        let mut receipt = receipt.unwrap();
        assert!(receipt.is_native_1214() && !receipt.interim);
        assert_eq!(receipt.datasets, ["cdv3"]);
        assert!(receipt
            .origin_url
            .ends_with("/docs/research/ADR-066-c7b-1214-results.json"));
        receipt.sha256.pop();
        assert!(!receipt.is_native_1214());
        let output = request.output.clone();
        let err = run_convert(request).unwrap_err().to_string();
        assert!(err.contains("measured on the official weights"), "{err}");
        assert!(!output.exists() && !copy.exists());
    }
}

#[test]
fn iq_profiles_reject_missing_calibration_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path());
    for profile in ["deepseek41-iq3", "deepseek41-iq2"] {
        let mut request = args(dir.path(), None, false, profile);
        request.selector = QuantSelector::from_name(profile).unwrap();
        let output = request.output.clone();
        std::fs::write(&output, b"previous").unwrap();
        for corpus in [None, Some("generic".to_owned())] {
            request.imatrix_corpus = corpus;
            let error = run_convert(request.clone()).unwrap_err().to_string();
            assert!(error.contains(profile) && error.contains("--imatrix <path>"), "{error}");
            assert_eq!(std::fs::read(&output).unwrap(), b"previous");
        }
    }
}

#[test]
fn c7a_does_not_auto_select_neighboring_calibration_and_rejects_projector_input() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path());
    matrix(&dir.path().join("imatrix_unsloth.gguf_file"), false, 256, 2);
    let uncalibrated = args(dir.path(), None, false, "uncalibrated");
    run_convert(uncalibrated.clone()).unwrap();
    let (_, gguf) = open_split(&uncalibrated.output);
    assert!(gguf.metadata_string("hf2q.imatrix.sha256").is_none());
    let mut projector = uncalibrated;
    projector.mode = ConvertMode::ProjectorOnly;
    projector.imatrix = Some(dir.path().join("imatrix_unsloth.gguf_file"));
    assert!(run_convert(projector)
        .unwrap_err()
        .to_string()
        .contains("--mmproj"));
}

#[test]
fn c7a_standard_conversion_consumes_explicit_generic_owned_imatrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = fixture_config()["text_config"].clone();
    config["model_type"] = json!("deepseek_v4");
    config["architectures"] = json!(["DeepseekV4ForCausalLM"]);
    config["hidden_size"] = json!(256);
    config["num_hash_layers"] = json!(0);
    config["compress_ratios"] = json!([0, 0]);
    write_source(
        dir.path(),
        &config,
        &[
            (
                "embed.weight".into(),
                Dtype::BF16,
                vec![8, 256],
                bf16_data(values(8, 256)),
            ),
            (
                "head.weight".into(),
                Dtype::BF16,
                vec![8, 256],
                bf16_data(values(8, 256)),
            ),
            ("norm.weight".into(), Dtype::F32, vec![256], vec![0; 1024]),
        ],
    );
    write_tokenizer(dir.path());
    let input = tempfile::NamedTempFile::new().unwrap();
    let mut registry = AccumulatorRegistry::new();
    let acc = registry.register("output.weight", 256, 1).unwrap();
    acc.values = (0..256)
        .map(|i| if i < 128 { 100.0 } else { 0.001 })
        .collect();
    acc.counts[0] = 7;
    write_imatrix_to_path(input.path(), &registry, &["owned-fixture".into()], 1, 512).unwrap();
    let mut calibrated = args(dir.path(), Some(input.path()), false, "generic");
    calibrated.output = dir.path().join("generic.gguf");
    run_convert(calibrated.clone()).unwrap();
    let gguf = GgufFile::open(&calibrated.output).unwrap();
    let info = gguf.tensor_info("output.weight").unwrap();
    let ty = GgmlType::from_name(&format!("{:?}", info.ggml_type)).unwrap();
    let expected = quantizer_for(ty)
        .unwrap()
        .quantize(
            &values(8, 256),
            256,
            Some(&registry.get("output.weight").unwrap().values),
        )
        .unwrap();
    let mut actual = vec![0; info.byte_len];
    std::fs::File::open(&calibrated.output)
        .unwrap()
        .read_exact_at(&mut actual, gguf.tensor_data_offset() + info.offset)
        .unwrap();
    assert_eq!(actual, expected);
    let without = quantizer_for(ty)
        .unwrap()
        .quantize(&values(8, 256), 256, None)
        .unwrap();
    assert_ne!(actual, without);
    let receipt: crate::convert::receipt::ConversionReceipt = serde_json::from_slice(
        &std::fs::read(crate::convert::receipt::receipt_path(&calibrated.output)).unwrap(),
    )
    .unwrap();
    assert!(receipt.source.as_remote().is_none());
    assert!(
        receipt.imatrix.is_none(),
        "generic calibration must not claim Unsloth provenance"
    );
}

#[test]
fn c7a_float_codec_records_inapplicable_importance_without_claiming_application() {
    let dir = tempfile::tempdir().unwrap();
    source(dir.path());
    let input = tempfile::NamedTempFile::new().unwrap();
    let (sha, bytes) = matrix(input.path(), false, 256, 2);
    let mut request = args(dir.path(), Some(input.path()), false, "float");
    request.selector = QuantSelector::Standard(GgufFtype::AllF32);
    let output = request.output.clone();
    convert(request, &sha, bytes).unwrap();
    let (bundle, gguf) = open_split(&output);
    let receipt = canonical_receipt(&bundle);
    assert!(receipt
        .imatrix
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .all(
            |b| b.disposition == "not_applied_codec_does_not_consume_importance"
                && GgmlType::from_name(&b.codec) == Some(GgmlType::F32)
        ));
    let expected: Vec<_> = values(ZERO_ROWS, 256)
        .into_iter()
        .chain(values(ONE_ROWS, 256))
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(
        payload(&bundle, &gguf, "per_layer_token_embd.weight"),
        expected
    );
}
