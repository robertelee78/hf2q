use std::path::PathBuf;
use std::sync::Arc;

use mlx_native::MlxDevice;
use sha2::{Digest, Sha256};

use super::*;

fn artifact(variable: &str) -> PathBuf {
    PathBuf::from(
        std::env::var(variable)
            .unwrap_or_else(|_| panic!("set {variable} to the independently verified local GGUF")),
    )
}

// Borrow slices without copying or faulting the complete ~700 MB target view.
// Synthetic consumer tests check ALL bytes; this resource-gated real test only
// reads the first/last page of each target view around each drafter lifetime.
fn edge_hash(view: DsparkTensorRef<'_>) -> String {
    let bytes = view.buffer.as_slice::<u8>().unwrap();
    let width = bytes.len().min(4096);
    let mut sha = Sha256::new();
    sha.update(&bytes[..width]);
    sha.update(&bytes[bytes.len() - width..]);
    format!("{:x}", sha.finalize())
}

#[test]
#[ignore = "opt-in: maps both independently verified DSpark references in sequence and only the target embedding/head; parent schedules Metal/resources"]
fn exact_reference_pair_loads_native_with_borrowed_target() {
    let target_path = artifact("HF2Q_DSPARK_TARGET_GGUF");
    let q8_path = artifact("HF2Q_DSPARK_Q8_GGUF");
    let bf16_path = artifact("HF2Q_DSPARK_BF16_GGUF");
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    let device = MlxDevice::new().unwrap();
    let target = Arc::new(DsparkTargetWeights::load_path(&target_path, device.clone()).unwrap());
    let embedding_hash = edge_hash(target.embedding());
    let head_hash = edge_hash(target.head());
    for (path, storage) in [
        (q8_path, DsparkStorage::Q8_0),
        (bf16_path, DsparkStorage::Bf16),
    ] {
        // load_path drops the retained native header after loading; the buffers
        // must independently retain their mappings, not borrow a parser/mmap.
        let draft = DsparkWeights::load_path(&path, Arc::clone(&target), device.clone()).unwrap();
        assert_eq!(draft.storage(), storage);
        assert_eq!(draft.config(), &DsparkConfig::reference());
        assert_eq!(draft.token_map_identity(), target.token_map_identity());
        assert!(std::ptr::eq(
            draft.target_embedding().buffer,
            target.embedding().buffer
        ));
        assert!(std::ptr::eq(
            draft.target_head().buffer,
            target.head().buffer
        ));
        let specs = tensor_specs(draft.config(), storage);
        assert_eq!(draft.tensors.len(), specs.len());
        let mut bytes = 0;
        for spec in specs {
            let view = draft.tensor(&spec.name).unwrap();
            assert_eq!(view.shape, spec.shape);
            assert_eq!(view.ggml_type, spec.ggml_type);
            assert!(view.buffer.is_file_backed());
            assert!(!view.buffer.is_cpu_writable());
            bytes += view.buffer.data_byte_len() as u64;
        }
        assert_eq!(draft.logical_bytes(), bytes);
        assert_eq!(edge_hash(draft.target_embedding()), embedding_hash);
        assert_eq!(edge_hash(draft.target_head()), head_hash);
        eprintln!("DSpark native structural load: {} ({storage:?}), {} logical drafter bytes, {} mapped bytes / {} resources; {} selected target bytes. Not payload authentication or forward qualification.",
            path.display(), draft.logical_bytes(), draft.mapped_bytes(), draft.mapped_segment_count(), target.logical_bytes());
        drop(draft);
        assert_eq!(edge_hash(target.embedding()), embedding_hash);
        assert_eq!(edge_hash(target.head()), head_hash);
    }
}
