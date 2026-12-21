//! ADR-066 C8b. Retain both immutable generations for the pinned peer loader.
//! Run in a fresh directory (the official-shaped projector is about 1 GiB):
//! ```sh
//! export HF2Q_IQ_FIXTURE_DIR="$(mktemp -d)" HF2Q_UNSAFE_EXPERIMENTS=1
//! cargo test --locked --release --bin hf2q deepseek41_iq_paired_checkpoint -- --ignored
//! ```
use super::*;
use crate::convert::cli_driver::deepseek41_tests::single_stored_engram;
use crate::inference::models::deepseek4::engram::reader::{
    EngramIoPolicy, EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME,
};
use crate::inference::models::deepseek4::{weights, Deepseek4Model};
use crate::quantize::ggml_quants::quantizer::{quantizer_for, Quantizer};
use crate::quantize::imatrix::{third_party, write_imatrix_to_path, AccumulatorRegistry};
use mlx_native::gguf::MetadataValue;
use sha2::{Digest, Sha256};

const WIDTH: usize = 256;
const TABLE_INPUT: &str = "blk.1.engram_embd.weight";
const MISSING: &str = "blk.1.ffn_down_exps.weight";
const DATASET: &str = "c8b-synthetic";

struct Calibration {
    path: PathBuf,
    sha256: String,
    bytes: u64,
    registry: AccumulatorRegistry,
}

impl Calibration {
    fn write(path: PathBuf, omit: Option<&str>) -> Self {
        let mut registry = AccumulatorRegistry::new();
        for layer in 0..2 {
            for (index, (role, width)) in [("gate", 5120), ("up", 5120), ("down", WIDTH)]
                .into_iter()
                .enumerate()
            {
                let name = format!("blk.{layer}.ffn_{role}_exps.weight");
                if Some(name.as_str()) == omit {
                    continue;
                }
                let acc = registry.register(&name, width, 2).unwrap();
                let seed = layer * 3 + index;
                acc.counts
                    .copy_from_slice(&[3 + seed as i64, 19 - seed as i64]);
                for (expert, sums) in acc.values.chunks_exact_mut(width).enumerate() {
                    for (column, sum) in sums.iter_mut().enumerate() {
                        // Complementary emphases within each block, not merely
                        // different scalar factors that a codec could cancel.
                        let first = (column * 17 + seed * 7) % 31 < 15;
                        let weight = if first == (expert == 0) { 32.0 } else { 0.125 };
                        *sum = weight * acc.counts[expert] as f32;
                    }
                }
            }
        }
        let table = registry.register(TABLE_INPUT, WIDTH, 1).unwrap();
        table.counts[0] = 22;
        for (column, sum) in table.values.iter_mut().enumerate() {
            *sum = (1 + column % 7) as f32;
        }
        write_imatrix_to_path(&path, &registry, &[DATASET.into()], 1, 22).unwrap();
        let sha256 = crate::core::sha256::compute_file_sha256(&path).unwrap();
        let bytes = fs::metadata(&path).unwrap().len();
        Self {
            path,
            sha256,
            bytes,
            registry,
        }
    }

    fn convert(&self, args: ConvertArgs) -> Result<(), ConvertError> {
        // This is the run_convert driver with only the production B2 trust
        // anchor replaced by C7a's authenticated, test-only fixture lock.
        run_convert_internal_with_imatrix_loader(args, None, PairBinding::default(), false, |path| {
            assert_eq!(path, self.path.as_path());
            third_party::load_fixture(path, &self.sha256, self.bytes)
        })
        .map(|_| ())
    }

    fn check_receipt(&self, file: &GgufFile, receipt: &ConversionReceipt) {
        let input = receipt.imatrix.as_ref().unwrap();
        assert!(input.interim);
        assert!(matches!(
            file.metadata("hf2q.quantization.interim"),
            Some(MetadataValue::Bool(true))
        ));
        assert_eq!(input.sha256, self.sha256);
        assert_eq!(input.bytes, self.bytes);
        assert_eq!(input.origin_url, "fixture://c7a");
        assert_eq!(input.datasets, [DATASET]);
        let lock = format!("hf2q.c7a.fixture.v1\n{}\n{}\n", self.sha256, self.bytes);
        assert_eq!(input.reference_lock_sha256, hex::encode(Sha256::digest(lock)));
        for (key, value) in [
            ("hf2q.imatrix.sha256", &input.sha256),
            ("hf2q.imatrix.origin_url", &input.origin_url),
            (
                "hf2q.imatrix.reference_lock_sha256",
                &input.reference_lock_sha256,
            ),
        ] {
            assert_eq!(file.metadata_string(key), Some(value.as_str()), "{key}");
        }
        let Some(MetadataValue::Array(datasets)) = file.metadata("hf2q.imatrix.datasets") else {
            panic!("missing GGUF imatrix datasets");
        };
        assert_eq!(datasets.len(), 1);
        assert_eq!(datasets[0].as_str(), Some(DATASET));
        let stored: Vec<third_party::ImatrixBindingReceipt> =
            serde_json::from_str(file.metadata_string("hf2q.imatrix.bindings").unwrap()).unwrap();
        assert_eq!(stored, input.bindings);
        assert_eq!(input.bindings.len(), 7);
        for (name, acc) in self.registry.iter() {
            let binding = input
                .bindings
                .iter()
                .find(|b| b.source_tensor == name)
                .unwrap();
            let (target, disposition) = if name == TABLE_INPUT {
                (ENGRAM_TABLE_NAME, "applied_independent_dense_member_sums")
            } else {
                (name, "applied_tensor")
            };
            let info = file.tensor_info(target).unwrap();
            assert_eq!(binding.target_tensor, target);
            assert_eq!(binding.disposition, disposition, "{name}");
            assert_eq!(binding.counts, acc.counts, "{name}");
            assert_eq!(binding.n_mat, acc.n_mat);
            assert_eq!(binding.n_per_row, acc.n_per_row);
            assert_eq!(binding.start_row, 0);
            assert_eq!(
                binding.rows,
                info.shape.iter().product::<usize>() / acc.n_per_row
            );
            assert_eq!(
                binding.codec,
                format!("{:?}", info.ggml_type).to_ascii_lowercase()
            );
        }
    }
}

// C6 proves the individual encoders against ggml. Here compare the physical
// rows in each expert plane to that codec with the original per-expert sums,
// independently of the converter's MXFP4 decoder and imatrix slicing.
fn check_experts(bundle: &ResolvedSplitBundle, file: &GgufFile, name: &str, cal: &Calibration) {
    let acc = cal.registry.get(name).unwrap();
    let info = file.tensor_info(name).unwrap();
    let shard = file.shard_info(info.shard_index).unwrap();
    let record = &bundle.manifest().text.shards[info.shard_index];
    let input = File::open(bundle.generation_dir().join(&record.name)).unwrap();
    let codec = GgmlType::from_name(&format!("{:?}", info.ggml_type)).unwrap();
    let encoder = quantizer_for(codec).unwrap();
    let width = acc.n_per_row;
    // Low nibble first; E8M0 exponent 127 is unit scale.
    let row = [
        0.5, 1.0, -3.0, 4.0, 1.5, 6.0, 2.0, -2.0, -4.0, 3.0, -0.5, 1.5, 1.0, -1.5, 0.5, -6.0,
    ]
    .repeat(width / 16);
    let mut stored = vec![0; codec.row_size(width)];
    let mut first = None;
    for (expert, sums) in acc.values.chunks_exact(width).enumerate() {
        let weights: Vec<_> = sums
            .iter()
            .map(|&sum| sum / acc.counts[expert] as f32)
            .collect();
        let expected = encoder.quantize(&row, width, Some(&weights)).unwrap();
        let offset = shard.tensor_data_offset + info.offset + (expert * info.byte_len / 2) as u64;
        input.read_exact_at(&mut stored, offset).unwrap();
        assert_eq!(stored, expected, "{name}, expert {expert}");
        if let Some(previous) = &first {
            assert_ne!(previous, &expected, "{name}: expert calibration collapsed");
        } else {
            first = Some(expected);
        }
    }
}

fn check_table(bundle: &ResolvedSplitBundle, file: &GgufFile, encoding: &str, cal: &Calibration) {
    let (evidence, bytes) = single_stored_engram(bundle, file);
    let codec = GgmlType::from_name(encoding).unwrap();
    assert_eq!(evidence.encoding, encoding);
    assert_eq!(evidence.wire_type, codec as u32);
    assert_eq!(evidence.source_tensor_name, "layers.1.engram.embed.weight");
    assert_eq!(evidence.logical_shape, [3, WIDTH]);
    // Independent E4M3 values and one E8M0 scale per group of 32 columns.
    let codes = [1.0, -1.5, 0.46875, 2.5, 3.25, -1.25, 0.8125, -0.4375];
    let values: Vec<_> = (0..3 * WIDTH)
        .map(|i| codes[i % 8] * [1.0, 0.5, 2.0][i / 32 % 3])
        .collect();
    let sums = &cal.registry.get(TABLE_INPUT).unwrap().values;
    let expected = quantizer_for(codec)
        .unwrap()
        .quantize(&values, WIDTH, Some(sums))
        .unwrap();
    assert_eq!(bytes, expected);

    let mut reader = EngramReader::new(
        file,
        EngramReaderConfig {
            max_selected_rows: 3,
            workers: 1,
            io_policy: EngramIoPolicy::Buffered,
        },
    )
    .unwrap();
    assert_eq!(reader.row_count(), 3);
    let decoded = reader.gather(&[0, 1, 2]).unwrap();
    assert_eq!(decoded.len(), values.len());
    for (i, (actual, original)) in decoded.iter().zip(values).enumerate() {
        // Allow a Q5 step plus BF16 rounding within each source scale group.
        let scale = [1.0, 0.5, 2.0][i / 32 % 3];
        assert!((actual.to_f32() - original).abs() <= 0.25 * scale, "Engram[{i}]");
    }
}

#[test]
#[ignore = "retains two official-sized vision projectors for the pinned peer probe"]
fn deepseek41_iq_paired_checkpoint() {
    let root = PathBuf::from(std::env::var_os("HF2Q_IQ_FIXTURE_DIR").expect("fresh fixture root"));
    fs::create_dir_all(&root).unwrap();
    let source = root.join("source");
    fs::create_dir(&source).unwrap();
    let inputs = official_inputs("BF16");
    write_paired_profile_source(&source, &inputs, WIDTH);
    let complete = Calibration::write(root.join("imatrix.gguf"), None);
    let partial = Calibration::write(root.join("partial.gguf"), Some(MISSING));
    for (profile, gate_up, down, table, encoding) in [
        (
            "deepseek41-iq3",
            NativeType::IQ3_XXS,
            NativeType::IQ3_S,
            NativeType::Q6_K,
            "q6_k",
        ),
        (
            "deepseek41-iq2",
            NativeType::IQ2_XXS,
            NativeType::IQ2_S,
            NativeType::Q5_K,
            "q5_k",
        ),
    ] {
        let request = ConvertArgs {
            hf_dir: source.clone(),
            selector: QuantSelector::from_name(profile).unwrap(),
            output: root.join(format!("{profile}.hf2q.json")),
            mode: ConvertMode::Paired {
                projector_output: None,
            },
            no_clobber: true,
            dry_run: false,
            imatrix: Some(complete.path.clone()),
            imatrix_corpus: None,
            imatrix_out: None,
            imatrix_n_ctx: None,
            remote_source: None,
        };
        let incomplete = ConvertArgs {
            mode: ConvertMode::TextOnly,
            dry_run: true,
            imatrix: Some(partial.path.clone()),
            ..request.clone()
        };
        let error = partial.convert(incomplete).unwrap_err().to_string();
        assert!(
            error.contains("missing expert calibration") && error.contains(MISSING),
            "{error}"
        );
        assert!(!request.output.exists());

        complete.convert(request.clone()).unwrap();
        let (bundle, file, receipt) = assert_paired_output(&request, &inputs);
        assert_eq!(bundle.manifest().profile, profile);
        assert_eq!(receipt.quant_selector, profile);
        assert_eq!(
            file.metadata_string("hf2q.quantization.profile"),
            Some(profile)
        );
        assert_eq!(
            file.metadata_string("deepseek41.engram.encoding"),
            Some(encoding)
        );
        complete.check_receipt(&file, &receipt);
        let config = Deepseek4Model::load_config_only(&file).unwrap();
        for spec in weights::validate_tensor_catalog(&file, &config).unwrap() {
            let name = spec.name.as_str();
            let expected = if name == ENGRAM_TABLE_NAME {
                table
            } else if name.ends_with(".ffn_gate_exps.weight")
                || name.ends_with(".ffn_up_exps.weight")
            {
                gate_up
            } else if name.ends_with(".ffn_down_exps.weight") {
                down
            } else if spec.shape.len() == 1 || name.ends_with(".engram_gate.weight") {
                NativeType::F32
            } else {
                NativeType::Q8_0
            };
            assert_eq!(file.tensor_info(name).unwrap().ggml_type, expected, "{name}");
            if name == ENGRAM_TABLE_NAME {
                check_table(&bundle, &file, encoding, &complete);
                continue;
            }
            let values = file.read_tensor_f32_host(name).unwrap();
            assert_eq!(values.len(), spec.shape.iter().product::<usize>(), "{name}");
            if name.ends_with("_exps.weight") {
                assert!(values.iter().all(|v| v.is_finite()), "{name}");
                check_experts(&bundle, &file, name, &complete);
            } else if name.ends_with(".engram_gate.weight") {
                assert!(values.iter().all(|&v| v == -16641.0 / 16384.0));
            } else {
                let tolerance = if expected == NativeType::Q8_0 {
                    1.0 / 127.0
                } else {
                    0.0
                };
                assert!(values.iter().all(|&v| (v - 1.0).abs() <= tolerance), "{name}");
            }
        }
    }
}
