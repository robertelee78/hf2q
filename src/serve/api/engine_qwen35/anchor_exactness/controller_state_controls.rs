//! Synthetic CPU persistence control only; no Native/model acquisition claim.
use super::*;

#[test]
fn c2_controller_state_persists_fresh_child_with_narrowed_acquisition() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let identity = Identity {
        family: Family::Qwen38,
        source_commit: "a".repeat(40),
        binary_sha256: "1".repeat(64),
        native_version: env!("HF2Q_MLX_NATIVE_VERSION").into(),
        native_checksum: "2".repeat(64),
        model_sha256: "3".repeat(64),
        tokenizer_sha256: "4".repeat(64),
        template_sha256: "5".repeat(64),
        config_sha256: "6".repeat(64),
        token_vectors_sha256: "7".repeat(64),
    };
    let acquisition = acquisition::synthetic(&root, &identity);
    let layout = state_layout::StateLayout {
        cursors: 2,
        parity: 1,
        regions: vec![8, 0],
        ledger: 2,
    };
    let child = Child {
        slot: 0,
        role: "ActualCache",
        expected: layout.expected("controller/slot0", 0).unwrap(),
        state: trace::State {
            target: vec![2],
            mtp: Some(3),
            parity: vec![true],
            regions: vec![vec![9; 8], Vec::new()],
        },
        ledger: vec![7, 8],
        actual: Some(vec![7, 8]),
        root: root.join("event-0/slot-0"),
        layout,
    };
    assert!(!child.root.exists());
    let (mut store, narrowed) = create_child_store(
        &child, &identity, &acquisition, child.layout.logical_bytes().unwrap(),
    ).unwrap();
    assert_eq!(narrowed.output_root, child.root);
    assert_eq!(narrowed.nonce, acquisition.nonce);
    assert_eq!(narrowed.provenance, "SyntheticOracleControl");
    store.bind_acquisition(narrowed).unwrap();
    state_layout::capture(
        &mut store, &child.layout, &child.state, &child.ledger, "controller/slot0", 0,
    ).unwrap();
    let completed = store.finish().unwrap();
    let retained: crate::adr063_invariance::receipt::Trace =
        serde_json::from_slice(&fs::read(child.root.join("trace.json")).unwrap()).unwrap();
    assert_eq!(retained.acquisition.unwrap().output_root, child.root);
    assert!(retained.coverage.errors.is_empty());
    assert_eq!(retained.coverage.expected, child.expected);
    let expected = [
        (0, [2u32.to_le_bytes(), 3u32.to_le_bytes()].concat()),
        (1, vec![1]),
        (2, vec![9; 8]),
        (u32::MAX, [7u32.to_le_bytes(), 8u32.to_le_bytes()].concat()),
    ];
    assert_eq!(completed.coverage.captured.len(), expected.len());
    for (segment, bytes) in expected {
        let tensor = retained.coverage.captured.iter()
            .find(|tensor| tensor.at.segment == segment).unwrap();
        assert_eq!(fs::read(child.root.join(&tensor.file)).unwrap(), bytes);
        assert_eq!(tensor.sha256, crate::adr063_invariance::store::hash(&bytes));
    }
    // A completed store cannot be overwritten or given a replacement namespace.
    assert!(create_child_store(&child, &identity, &acquisition, 1024).is_err());
}
