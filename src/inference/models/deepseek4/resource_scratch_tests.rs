//! Real-artifact allocation measurements. Warm prefixes are executed, never
//! synthesized by moving a cursor or populating a fabricated cache.

use super::cache::Deepseek4Cache;
use super::forward_support::{
    decode_scratch_stats, prefill_scratch_stats, release_decode_scratch, release_prefill_scratch,
};
use super::model::Deepseek4Model;
use super::real_artifact_tests::official_artifact;
use super::resource_admission::CapacitySnapshot;
use super::MAX_COOPERATIVE_PREFILL_ROWS;
use serde_json::{json, Value};
use std::time::Instant;

fn tokens(start: usize, rows: usize, vocab: u32) -> Vec<u32> {
    (start..start + rows)
        .map(|position| ((position * 97 + 11) % vocab as usize) as u32)
        .collect()
}

fn append(model: &mut Deepseek4Model, cache: &mut Deepseek4Cache, rows: usize) {
    let chunk = model.cfg.sliding_window as usize
        * model
            .matrix_prefill_window_multiplier()
            .expect("resolve prefix chunk");
    let target = cache.position() + rows;
    while cache.position() < target {
        let batch = tokens(
            cache.position(),
            chunk.min(target - cache.position()),
            model.cfg.vocab_size,
        );
        model
            .forward_verifier_prefill(&batch, cache)
            .expect("commit genuine prefix");
    }
}

fn measure(
    model: &mut Deepseek4Model,
    context: usize,
    prefix: Option<&Deepseek4Cache>,
    rows: &[usize],
    offsets: &[usize],
    label: &str,
    cached_tail: bool,
) -> Value {
    assert_eq!(rows.len(), offsets.len());
    let mut caches = rows
        .iter()
        .map(|_| {
            let mut cache = model
                .allocate_logical_cache(context)
                .expect("allocate measurement cache");
            if let Some(prefix) = prefix {
                cache
                    .migrate_from(prefix, None)
                    .expect("copy genuine live prefix");
                assert_eq!(cache.position(), prefix.position());
            }
            cache
        })
        .collect::<Vec<_>>();
    for (cache, &offset) in caches.iter_mut().zip(offsets) {
        if offset > 0 {
            append(model, cache, offset);
        }
    }
    let positions = caches
        .iter()
        .map(Deepseek4Cache::position)
        .collect::<Vec<_>>();
    let batches = caches
        .iter()
        .zip(rows)
        .map(|(cache, &rows)| {
            assert!(cache.position() + rows <= context);
            tokens(cache.position(), rows, model.cfg.vocab_size)
        })
        .collect::<Vec<_>>();
    release_prefill_scratch();
    release_decode_scratch();
    let started = Instant::now();
    if cached_tail {
        assert_eq!(caches.len(), 1);
        let step_rows = model.token_wise_step_rows();
        for chunk in batches[0].chunks(step_rows) {
            match chunk {
                [token] => model
                    .forward_verifier_one_with_commit_gate(*token, &mut caches[0], || Ok(()))
                    .expect("commit actual cached scalar tail"),
                tokens => model
                    .forward_verifier_rows_step_with_commit_gate(tokens, &mut caches[0], || Ok(()))
                    .expect("commit actual cached rows-step tail"),
            };
        }
    } else if caches.len() == 1 {
        model
            .forward_verifier_prefill(&batches[0], &mut caches[0])
            .expect("commit serial measurement");
    } else {
        let batches = batches.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut caches = caches.iter_mut().collect::<Vec<_>>();
        model
            .forward_verifier_prefill_cohort(&batches, &mut caches)
            .expect("commit cohort measurement");
    }
    let stats = prefill_scratch_stats();
    let decode = decode_scratch_stats();
    assert!(
        stats.free_bytes + decode.free_bytes > 0,
        "completed transaction retained no scratch"
    );
    for ((cache, &position), &rows) in caches.iter().zip(&positions).zip(rows) {
        assert_eq!(cache.position(), position + rows);
        assert!(!cache.is_poisoned());
    }
    let record = json!({"arm":label,"positions":positions,"rows":rows,
        "scratch_bytes":stats.free_bytes,"scratch_buffers":stats.free_buffers,
        "decode_scratch_bytes":decode.free_bytes,
        "combined_scratch_bytes":stats.free_bytes + decode.free_bytes,
        "dispatch":if cached_tail { "cached-tail" } else { "prefill" },
        "elapsed_seconds":started.elapsed().as_secs_f64()});
    eprintln!("DS4_RESOURCE_SCRATCH {record}");
    release_prefill_scratch();
    release_decode_scratch();
    record
}

#[test]
#[ignore = "requires exclusive host and canonical real0731 weights; executes genuine context-length prefixes"]
fn official_artifact_resource_scratch_high_water() {
    let context = std::env::var("HF2Q_RESOURCE_CONTEXT")
        .expect("set explicit measured context")
        .parse::<usize>()
        .expect("positive context");
    let output = std::path::PathBuf::from(
        std::env::var("HF2Q_RESOURCE_RECEIPT").expect("set new receipt path"),
    );
    assert!(!output.exists(), "never overwrite a calibration receipt");
    let allowed = [
        "HF2Q_DEEPSEEK4_GGUF",
        "HF2Q_RESOURCE_CONTEXT",
        "HF2Q_RESOURCE_RECEIPT",
    ];
    let unexpected = std::env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter(|name| {
            (name.starts_with("HF2Q_")
                || name.starts_with("MLX_")
                || name.starts_with("METAL_")
                || name.starts_with("MTL_"))
                && !allowed.contains(&name.as_str())
        })
        .collect::<Vec<_>>();
    assert!(
        unexpected.is_empty(),
        "calibration requires default runtime environment: {unexpected:?}"
    );
    let (path, gguf) = official_artifact();
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let mut model = Deepseek4Model::load_from_gguf(&gguf).expect("load exact calibration artifact");
    assert!(context <= model.cfg.max_position_embeddings as usize);
    let serial_rows = model.cfg.sliding_window as usize
        * model
            .matrix_prefill_window_multiplier()
            .expect("resolve default chunk");
    assert!(context > serial_rows + 128);
    let cohort_rows = MAX_COOPERATIVE_PREFILL_ROWS;
    let mut records = Vec::new();
    for prefix in [false, true] {
        let warm = if prefix {
            // Migration requires actual capacity growth, not an equal-size fork.
            // The genuine prefix fits here; each measured lane then grows to C.
            let mut cache = model
                .allocate_logical_cache(context - 1)
                .expect("allocate genuine prefix cache");
            let target = context - serial_rows.max(cohort_rows) - 128;
            release_prefill_scratch();
            release_decode_scratch();
            while cache.position() < target {
                let position = cache.position();
                let rows = serial_rows.min(target - position);
                let started = Instant::now();
                append(&mut model, &mut cache, rows);
                let stats = prefill_scratch_stats();
                let decode = decode_scratch_stats();
                let record = json!({"arm":"warm-prefix-retained-history","positions":[position],
                    "rows":[rows],"scratch_bytes":stats.free_bytes,"scratch_buffers":stats.free_buffers,
                    "decode_scratch_bytes":decode.free_bytes,
                    "combined_scratch_bytes":stats.free_bytes + decode.free_bytes,
                    "dispatch":"prefill-history","elapsed_seconds":started.elapsed().as_secs_f64()});
                eprintln!("DS4_RESOURCE_SCRATCH {record}");
                records.push(record);
            }
            assert_eq!(cache.position(), target);
            Some(cache)
        } else {
            None
        };
        for (label, rows, offsets, cached_tail) in [
            ("serial-max", vec![serial_rows], vec![0], false),
            ("serial-two", vec![2], vec![0], false),
            ("serial-three", vec![3], vec![0], false),
            ("serial-tail-33", vec![33], vec![37], false),
            ("serial-tail-32", vec![32], vec![111], false),
            ("serial-tail-127", vec![127], vec![0], false),
            ("serial-256", vec![256], vec![0], false),
            ("serial-257", vec![257], vec![0], false),
            ("serial-one", vec![1], vec![20], false),
            ("cohort-2x1024-equal", vec![1024, 1024], vec![0, 0], false),
            ("cohort-3x640", vec![640, 640, 640], vec![0, 37, 111], false),
            (
                "cohort-4x512",
                vec![512, 512, 512, 512],
                vec![0, 37, 111, 20],
                false,
            ),
            (
                "cohort-4x512-equal",
                vec![512, 512, 512, 512],
                vec![0; 4],
                false,
            ),
            (
                "cohort-uneven-max",
                vec![1024, 640, 384],
                vec![0, 37, 111],
                false,
            ),
            (
                "cohort-four-uneven-max",
                vec![768, 640, 384, 256],
                vec![0, 37, 111, 20],
                false,
            ),
            ("cached-tail-32", vec![32], vec![111], true),
            ("cached-tail-one", vec![1], vec![20], true),
        ] {
            if cached_tail && !prefix {
                continue;
            }
            assert!(rows.len() == 1 || rows.iter().sum::<usize>() <= cohort_rows);
            let offsets = if let Some(warm) = warm.as_ref() {
                rows.iter()
                    .zip(&offsets)
                    .map(|(&rows, &remainder)| context - warm.position() - rows - remainder)
                    .collect::<Vec<_>>()
            } else {
                vec![0; rows.len()]
            };
            let label = format!("{}-{label}", if prefix { "warm" } else { "cold" });
            records.push(measure(
                &mut model,
                context,
                warm.as_ref(),
                &rows,
                &offsets,
                &label,
                cached_tail,
            ));
        }
    }
    let peak = records
        .iter()
        .map(|record| record["scratch_bytes"].as_u64().unwrap())
        .max()
        .unwrap();
    let decode_peak = records
        .iter()
        .map(|record| record["decode_scratch_bytes"].as_u64().unwrap())
        .max()
        .unwrap();
    let combined_peak = records
        .iter()
        .map(|record| record["combined_scratch_bytes"].as_u64().unwrap())
        .max()
        .unwrap();
    let capacity = CapacitySnapshot::for_device(model.ctx.device())
        .expect("sample the actual measurement device");
    let receipt = json!({"schema":1,"status":"pass","scope":"observed allocation high-water, not payload-independent bound or model quality qualification",
        "model_path":path,"context_tokens":context,"slots":4,"max_serial_rows":serial_rows,
        "max_cohort_rows":cohort_rows,"scratch_high_water_bytes":peak,"actual_device":format!("{capacity:?}"),
        "decode_scratch_high_water_bytes":decode_peak,"combined_scratch_high_water_bytes":combined_peak,
        "records":records});
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .expect("create new receipt");
    use std::io::Write;
    writeln!(file, "{}", serde_json::to_string_pretty(&receipt).unwrap())
        .expect("seal calibration receipt");
}
