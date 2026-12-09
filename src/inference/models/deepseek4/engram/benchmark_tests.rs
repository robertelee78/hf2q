#![cfg(target_os = "macos")]

use super::reader::{EngramIoPolicy, EngramReader, EngramReaderConfig, ENGRAM_TABLE_NAME};
use half::bf16;
use mlx_native::gguf::GgufFile;
use mlx_native::{
    dense_matmul_id, DType, DenseMatmulIdInputLayout, DenseMatmulIdMultiplicity,
    DenseMatmulIdParams, DenseMatmulIdRoute, KernelRegistry, MlxBuffer, MlxDevice,
};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::{Duration, Instant};

const PREFILL_TOKENS: usize = 2048;
const HASH_COLUMNS: usize = 24;
const SELECTED_ROWS: usize = PREFILL_TOKENS * HASH_COLUMNS;

fn selection(count: usize, row_count: u64, mut seed: u64) -> Vec<u64> {
    let mut rows = Vec::with_capacity(count);
    for index in 0..count {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rows.push(if index % 8 == 7 {
            rows[index - 1]
        } else {
            seed % row_count
        });
    }
    rows
}

fn verify_rows(values: &[bf16], rows: &[u64]) {
    assert_eq!(values.len(), rows.len() * 256);
    for (&row, values) in rows.iter().zip(values.chunks_exact(256)) {
        for (column, value) in values.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                0x3e00 + (((row % 1024) * 13 + column as u64 * 7) % 0x700) as u16
            );
        }
    }
}

fn metadata_identity(file: &std::fs::Metadata) -> Value {
    json!({"st_dev":file.dev(),"st_ino":file.ino(),"st_size":file.len(),
        "st_mtime_ns":file.mtime() as i128 * 1_000_000_000 + file.mtime_nsec() as i128,
        "st_ctime_ns":file.ctime() as i128 * 1_000_000_000 + file.ctime_nsec() as i128})
}

struct IndependentLayer {
    device: MlxDevice,
    registry: KernelRegistry,
    weights: MlxBuffer,
    input: MlxBuffer,
    ids: MlxBuffer,
    output: MlxBuffer,
    params: DenseMatmulIdParams,
}

impl IndependentLayer {
    fn new() -> Self {
        let device = MlxDevice::new().unwrap();
        let mut weights = device
            .alloc_buffer(512 * 512 * 2, DType::BF16, vec![1, 512, 512])
            .unwrap();
        weights
            .as_mut_slice::<bf16>()
            .unwrap()
            .fill(bf16::from_f32(1.0 / 512.0));
        let input = device
            .alloc_buffer(
                PREFILL_TOKENS * 512 * 4,
                DType::F32,
                vec![PREFILL_TOKENS, 512],
            )
            .unwrap();
        let mut ids = device
            .alloc_buffer(PREFILL_TOKENS * 4, DType::U32, vec![PREFILL_TOKENS, 1])
            .unwrap();
        ids.as_mut_slice::<u32>().unwrap().fill(0);
        let output = device
            .alloc_buffer(
                PREFILL_TOKENS * 512 * 4,
                DType::F32,
                vec![PREFILL_TOKENS, 1, 512],
            )
            .unwrap();
        let params = DenseMatmulIdParams {
            m: PREFILL_TOKENS as u32,
            n: 512,
            k: 512,
            top_k: 1,
            n_experts: 1,
            expert_stride_bytes: 512 * 512 * 2,
            input_layout: DenseMatmulIdInputLayout::SharedPerToken,
            id_multiplicity: DenseMatmulIdMultiplicity::MayRepeat,
            route: DenseMatmulIdRoute::Direct,
        };
        Self {
            device,
            registry: KernelRegistry::new(),
            weights,
            input,
            ids,
            output,
            params,
        }
    }

    fn execute(&mut self, value: f32) {
        self.input.as_mut_slice::<f32>().unwrap().fill(value);
        self.output.as_mut_slice::<f32>().unwrap().fill(f32::NAN);
        let mut encoder = self.device.command_encoder().unwrap();
        dense_matmul_id(
            &mut encoder,
            &mut self.registry,
            &self.device,
            &self.weights,
            &self.input,
            &self.ids,
            &self.output,
            None,
            &self.params,
        )
        .unwrap();
        encoder.commit_and_wait().unwrap();
        assert!(self
            .output
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == value.to_bits()));
    }
}

fn cell(path: &Path, policy: EngramIoPolicy, decode: &[u64], prefill: &[u64]) -> Value {
    let gguf = GgufFile::open(path)
        .unwrap()
        .with_tensor_exclusions(&[ENGRAM_TABLE_NAME])
        .unwrap();
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let plan = gguf
        .mapped_tensor_storage_plan_with_limits(page, usize::MAX)
        .unwrap();
    assert_eq!(plan.storage_plan().physical_byte_len(), 0);
    assert_eq!(plan.tensor_views().len(), 0);
    let mut reader = EngramReader::new(
        &gguf,
        EngramReaderConfig {
            max_selected_rows: SELECTED_ROWS,
            workers: 4,
            io_policy: policy,
        },
    )
    .unwrap();
    let allocation = reader.staging_allocation();
    let decode_time = {
        let start = Instant::now();
        let values = reader.gather(decode).unwrap();
        let elapsed = start.elapsed();
        verify_rows(values, decode);
        elapsed.as_secs_f64()
    };
    let prefill_time = {
        let start = Instant::now();
        let values = reader.gather(prefill).unwrap();
        let elapsed = start.elapsed();
        verify_rows(values, prefill);
        elapsed.as_secs_f64()
    };
    assert_eq!(reader.staging_allocation(), allocation);
    json!({"policy":format!("{policy:?}"),"decode_seconds":decode_time,
        "prefill_seconds":prefill_time,"prefill_tokens_per_second":PREFILL_TOKENS as f64/prefill_time,
        "selected_rows":SELECTED_ROWS,"staging_bytes":allocation.staging_bytes(),
        "including_worker_stacks_bytes":allocation.including_worker_stacks_bytes(),
        "physical_table_mapped_bytes":0,"all_bf16_rows_match_independent_pattern":true})
}

/// One actual asynchronous disk gather while independent native BF16-weight
/// linear layers execute. Progress counts successful preads, not just queued
/// jobs; every layer overwrites poisoned output and must compute exact 1 or 2.
fn overlap(path: &Path, rows: &[u64]) -> Value {
    let gguf = GgufFile::open(path)
        .unwrap()
        .with_tensor_exclusions(&[ENGRAM_TABLE_NAME])
        .unwrap();
    let mut reader = EngramReader::new(
        &gguf,
        EngramReaderConfig {
            max_selected_rows: SELECTED_ROWS,
            workers: 4,
            io_policy: EngramIoPolicy::NoCache,
        },
    )
    .unwrap();
    let mut layer = IndependentLayer::new();
    layer.execute(1.0); // Pipeline warmup is outside the overlapping observation.
    let start = Instant::now();
    let pending = reader.prefetch(rows).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while pending.io_progress().0 == 0 && !pending.io_progress().1 {
        assert!(Instant::now() < deadline, "reader never started");
        std::thread::yield_now();
    }
    let (reads_before, finished_before) = pending.io_progress();
    assert!(
        reads_before > 0 && !finished_before,
        "no live physical I/O at layer start"
    );
    let layer_start = Instant::now();
    let mut layers = 0;
    while layers < 64 {
        layer.execute(if layers % 2 == 0 { 2.0 } else { 1.0 });
        layers += 1;
        let progress = pending.io_progress();
        if progress.0 > reads_before || progress.1 {
            break;
        }
    }
    let layer_seconds = layer_start.elapsed().as_secs_f64();
    let (reads_after, _) = pending.io_progress();
    let values = pending.wait().unwrap();
    let total_seconds = start.elapsed().as_secs_f64();
    verify_rows(values, rows);
    assert!(
        reads_after > reads_before,
        "no physical reads completed during native layer submission/wait"
    );
    json!({"policy":"NoCache","completed_preads_before_layer":reads_before,
        "completed_preads_after_layer":reads_after,"native_linear_layers":layers,
        "native_layer_scope_seconds":layer_seconds,"prefetch_total_seconds":total_seconds,
        "layer_shape":[PREFILL_TOKENS,512,512],"layer_weight_dtype":"BF16",
        "layer_output_exact":true,"row_output_exact":true,
        "boundary":"successful physical preads during native GPU layer submission/wait; not a full V4.1 graph"})
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2.0
}

#[test]
#[ignore = "parent-reserved materialized 100GB table + native Metal overlap; micro profile is explicitly labelled"]
fn materialized_table_decode_prefill_and_native_layer_overlap() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let source = option_env!("HF2Q_BUILD_GIT_SHA").expect("build with exact GIT_COMMIT_SHA");
    let path = std::path::PathBuf::from(
        std::env::var_os("HF2Q_ENGRAM_IO_FIXTURE").expect("fixture required"),
    );
    let output = std::path::PathBuf::from(
        std::env::var_os("HF2Q_ENGRAM_IO_REPORT").expect("fresh report path required"),
    );
    let profile =
        std::env::var("HF2Q_ENGRAM_IO_PROFILE").expect("explicit micro or full profile required");
    assert!(matches!(profile.as_str(), "micro" | "full"));
    let receipt: Value =
        serde_json::from_slice(&std::fs::read(format!("{}.fixture.json", path.display())).unwrap())
            .unwrap();
    let bytes = receipt["payload_bytes"].as_u64().unwrap();
    if profile == "full" {
        assert!(bytes >= 100_000_000_000);
    }
    let before = std::fs::metadata(&path).unwrap();
    assert_eq!(metadata_identity(&before), receipt["file_identity"]);
    assert!(before.blocks() * 512 >= bytes);
    let rows = receipt["rows"].as_u64().unwrap();
    let mut observations = Vec::new();
    for pair in 0..7 {
        let decode = selection(HASH_COLUMNS, rows, 660594 + pair);
        let prefill = selection(SELECTED_ROWS, rows, 660_594_000 + pair);
        let policies = if pair % 2 == 0 {
            [EngramIoPolicy::Buffered, EngramIoPolicy::NoCache]
        } else {
            [EngramIoPolicy::NoCache, EngramIoPolicy::Buffered]
        };
        for policy in policies {
            let mut result = cell(&path, policy, &decode, &prefill);
            result["warmup"] = json!(pair == 0);
            result["pair"] = json!(pair);
            observations.push(result);
        }
    }
    let overlap = overlap(&path, &selection(SELECTED_ROWS, rows, 6660594));
    assert_eq!(
        metadata_identity(&std::fs::metadata(&path).unwrap()),
        receipt["file_identity"]
    );
    let summary: Vec<Value> = ["Buffered","NoCache"].into_iter().map(|policy| {
        let cells: Vec<_> = observations.iter().filter(|r| r["policy"]==policy && r["warmup"]==false).collect();
        assert_eq!(cells.len(),6);
        json!({"policy":policy,"observations":6,
            "decode_median_seconds":median(cells.iter().map(|r|r["decode_seconds"].as_f64().unwrap()).collect()),
            "prefill_median_seconds":median(cells.iter().map(|r|r["prefill_seconds"].as_f64().unwrap()).collect())})
    }).collect();
    let host = ["-productVersion", "-buildVersion"].map(|arg| {
        String::from_utf8(
            std::process::Command::new("sw_vers")
                .arg(arg)
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned()
    });
    let report = json!({"schema":"hf2q.adr066-l3-io-benchmark.v1","profile":profile,
        "source_candidate":source,"native_version":env!("HF2Q_MLX_NATIVE_VERSION"),
        "macos":host,"fixture":receipt,"observations":observations,"summary":summary,"overlap":overlap,
        "claims_not_made":["trained-model performance","full V4.1 graph admission","served quality","Metal table residency","B6 threshold freeze"]});
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)
        .unwrap();
    file.write_all(serde_json::to_string_pretty(&report).unwrap().as_bytes())
        .unwrap();
    println!("{}", serde_json::to_string(&report).unwrap());
}
