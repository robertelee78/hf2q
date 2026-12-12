//! Independent ADR-053/054 controls from c677052eed85ccf4676f54561706ef49489de1f8.
//! Git blobs: reader 5b71a78a984f3c629f294a606c19c93d9390f323,
//! bind b3f74989464a1da925e68b683744fd059d7ff8e0,
//! compatibility 7e7f8b9f8f2367b938588e3e1492a1d239a8c648,
//! source_identity 33118924e3eac126dfd56ae60b801e99aa0f9cfb,
//! discovery 0fea53a82807742f2db64e0d6e6c7d3323e03232,
//! calibrate/export_tests dd23966a4e2a0827623c9527342a1777d3d83642.

use super::{Envelope, Target};
use crate::inference::glp::{
    CheckpointIdentity, Compatibility, GlpHookPoint, GlpMode, GlpVector, GLP_SERVING_ARCHITECTURES,
};
use sha2::{Digest, Sha256};

// Pre-envelope reader::tests wire inputs, not regenerated via a candidate writer.
const ABSENT_MODE: &str = concat!(
    "4747554603000000010000000000000003000000000000001000000000000000676c702e737065635f766572",
    "73696f6e04000000010000000e00000000000000676c702e686f6f6b5f706f696e74080000001a0000000000",
    "0000726573696475616c5f73747265616d5f706f73745f6c617965721100000000000000676c702e616c7068",
    "615f64656661756c7406000000000080400b00000000000000646972656374696f6e2e330100000001000000",
    "000000000000000000000000000000000000803f",
);
const OUT_OF_ORDER: &str = concat!(
    "4747554603000000020000000000000006000000000000000800000000000000676c702e6d6f646508000000",
    "070000000000000070726f6a6563741000000000000000676c702e737065635f76657273696f6e0400000001",
    "0000000e00000000000000676c702e686f6f6b5f706f696e74080000001a0000000000000072657369647561",
    "6c5f73747265616d5f706f73745f6c617965721100000000000000676c702e616c7068615f64656661756c74",
    "06000000000080401200000000000000676c702e636f6e74656e745f73686132353608000000400000000000",
    "0000374637373436423030353538394634424338374444454335393543323630393834393636464338313830",
    "413134353533334637433935353734354145464241420b00000000000000676c702e63726561746564080000",
    "001c00000000000000646966666572656e74207061636b6167696e67206d657461646174610c000000000000",
    "00646972656374696f6e2e31310100000002000000000000000000000000000000000000000b000000000000",
    "00646972656374696f6e2e330100000002000000000000000000000008000000000000000000000000000000",
    "0000000000000000000040c00000003f0000803f00000040",
);

#[test]
fn legacy_wire_defaults_and_numeric_direction_order_survive() {
    let checkpoint = CheckpointIdentity::default();
    let mut target = Target {
        architecture: "qwen35",
        checkpoint: &checkpoint,
        layers: 12,
        hidden: 1,
        residual_streams: 1,
    };
    let bytes = hex::decode(ABSENT_MODE).unwrap();
    let add = Envelope::read(&bytes, &target, None).unwrap();
    assert_eq!(add.vector().mode, GlpMode::Add);
    assert_eq!(add.alpha(), 4.0);
    assert_eq!(add.compatibility(), Compatibility::Undeclared);
    assert_eq!(add.direction(3, 0), Some(&[1.0][..]));
    assert_eq!(add.direction(2, 0), None);
    target.architecture = "deepseek4";
    target.residual_streams = 4;
    assert!(Envelope::read(&bytes, &target, None).is_err());

    target.hidden = 2;
    let mut bytes = hex::decode(OUT_OF_ORDER).unwrap();
    let project = Envelope::read(&bytes, &target, Some(0.5)).unwrap();
    assert_eq!(project.vector().mode, GlpMode::Project);
    assert_eq!(project.alpha(), 0.5);
    assert_eq!(project.direction(3, 3), Some(&[1.0, 2.0][..]));
    assert_eq!(project.direction(11, 0), Some(&[-3.0, 0.5][..]));
    assert_eq!(project.direction(11, 4), None);
    assert_eq!(project.vector().layers, GlpVector::from_bytes(&bytes).unwrap().layers);
    *bytes.last_mut().unwrap() ^= 1;
    assert!(Envelope::read(&bytes, &target, None).is_err());
}

// The engine hook lists at the freeze are engine_qwen35.rs:479,
// engine_deepseek4.rs:836 and engine.rs:3813. Bits: dense residual add/project,
// stream-width residual add/project, dense writer add/project. All other
// combinations (including attention) are refusals, not a default mode.
const FAMILY_CONTROLS: &[(&str, u32, u8)] = &[
    ("qwen35", 1, 0b11_00_11),
    ("qwen35moe", 1, 0b11_00_11),
    ("deepseek4", 4, 0b11_10_10),
    ("gemma4", 1, 0b00_00_11),
];

#[test]
fn legacy_site_width_and_mode_matrix() {
    assert!(FAMILY_CONTROLS.iter().all(|(arch, _, _)| GLP_SERVING_ARCHITECTURES.contains(arch)));
    let checkpoint = CheckpointIdentity::default();
    for &(architecture, residual_streams, supported) in FAMILY_CONTROLS {
        let target = Target { architecture, checkpoint: &checkpoint, layers: 4, hidden: 2, residual_streams };
        for (site, hook) in ["residual_stream_post_layer", "ffn_out_pre_residual", "attn_out_pre_residual"].into_iter().enumerate() {
            for (dim, width) in [2, 8, 3].into_iter().enumerate() {
                for (op, mode) in ["add", "project"].into_iter().enumerate() {
                    let bytes = super::envelope_tests::legacy_vector(hook, mode, width);
                    let bit = site * 4 + dim * 2 + op;
                    let expected = site < 2 && dim < 2 && supported & (1 << bit) != 0;
                    assert_eq!(Envelope::read(&bytes, &target, None).is_ok(), expected,
                        "{architecture} {hook} {width} {mode}");
                }
            }
        }
    }
}

// Cargo excludes scripts/grammar_probe from the published archive. Run this
// additional source-checkout control explicitly with --include-ignored.
#[test]
#[ignore = "requires the repository-only published GLP-29 and canary GGUF files"]
fn original_repository_artifacts() {
    let checkpoint = CheckpointIdentity {
        repository: Some("deepseek-ai/DeepSeek-V4-Flash-0731".into()),
        revision: Some("7872f01b1d1fe23eabc4c98b48bffcef5a386062".into()),
        ..Default::default()
    };
    let target = Target {
        architecture: "deepseek4",
        checkpoint: &checkpoint,
        layers: 43,
        hidden: 4096,
        residual_streams: 4,
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/grammar_probe");
    for (name, digest, raw) in [
        ("dsv4-glp29-real.gguf", "910e6e52cfef6b69ea74d1f39da82e5cc49d813da187845de5256663fb49a5a0", "15cf61d02399d21c33a19ef4b93d8e2c2a254677dcac0046462d3bfb47c06ab4"),
        ("probe.glp.gguf", "279e654ea447c0ec2d2cc40cc1962c8ba42bcd5bcee2b3184d1f84202fdff16d", "aa068111904dd8e67a493465c6b576ee5169810b93a3e45020fd4e72119a6abe"),
        ("noop.glp.gguf", "05fd07abe0cec0b77053a234e899a6f182fafb172c97f459f17bed629ba822c2", "78811d995e988243329647c9db7b0f9efc6cf3a239c778a33ffb2267a8adedce"),
        ("zero.glp.gguf", "96463add73ee683b26e8bb8f92ae5802525fab1809b0711736ff585000e3985b", "2aae7dc846aaf25f1cadf55f1666862046c6db9d65d84bdc07fa039dac405606"),
    ] {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&bytes)), digest);
        let vector = GlpVector::from_bytes(&bytes).unwrap();
        let mut hash = Sha256::new();
        for value in vector.layers.values().flatten() {
            hash.update(value.to_le_bytes());
        }
        assert_eq!(hex::encode(hash.finalize()), raw);
        let result = Envelope::read(&bytes, &target, None);
        if name == "zero.glp.gguf" {
            assert!(result.is_err(), "zero project norm must not bind");
            continue;
        }
        let envelope = result.unwrap();
        assert_eq!(envelope.vector().layers, vector.layers);
        assert_eq!(vector.mode, GlpMode::Project);
        assert_eq!(vector.width, 4096);
        if name == "dsv4-glp29-real.gguf" {
            assert_eq!(envelope.compatibility(), Compatibility::Checkpoint);
            assert_eq!(envelope.alpha(), 6.0);
            assert_eq!(vector.hook_point, GlpHookPoint::FfnOutPreResidual);
            assert_eq!(vector.derived_at.as_deref(), Some("residual_stream_post_layer"));
            assert!(vector.layers.keys().copied().eq(10..=38));
        } else {
            assert_eq!(envelope.compatibility(), Compatibility::Undeclared);
            assert_eq!(vector.hook_point, GlpHookPoint::ResidualStreamPostLayer);
            assert!(vector.layers.keys().copied().eq([10, 20, 30]));
        }
    }
}
