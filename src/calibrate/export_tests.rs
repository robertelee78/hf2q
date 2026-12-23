//! Offline export → reader → binder contract, without derivation
//! or device-heavy work.
//!
//! #300 W9: the round-trip is parameterized over every `{writer, residual}
//! × {writer, residual}` site pair and both family bind contracts
//! (DeepSeek mHC residual site; Qwen dense), plus the architecture
//! dispatch matrix — the reader/bind must accept exactly what calibrate
//! writes for each family, and unsupported architectures (incl. gemma4)
//! are refused before any config parse.

use super::*;
use crate::backends::gguf::{types::MetaValue, writer::GgufWriter};
use crate::inference::glp::GlpResidualSite;
use mlx_native::gguf::GgufFile;

#[test]
fn site_pair_round_trips_on_every_family_hook_set() {
    use crate::inference::glp::BoundGlp;
    use sha2::Digest;
    let device = match mlx_native::MlxDevice::new() {
        Ok(device) => device,
        Err(error) => {
            eprintln!("skipping site-pair bind test (no Metal device): {error}");
            return;
        }
    };
    let dir = tempfile::tempdir().unwrap();
    let direction = [0.0f32, 0.6, -0.8];
    let raw: Vec<u8> = direction
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest = hex::encode(sha2::Sha256::digest(&raw));
    let checkpoint = CheckpointIdentity {
        name: Some("test-model".into()),
        organization: Some("test-org".into()),
        ..Default::default()
    };
    let hooks = [
        (GlpHookPoint::FfnOutPreResidual, "ffn_out_pre_residual"),
        (
            GlpHookPoint::ResidualStreamPostLayer,
            "residual_stream_post_layer",
        ),
    ];
    let derived_sites = ["ffn_out_pre_residual", "residual_stream_post_layer"];
    for (hook, hook_str) in hooks {
        for derived_str in derived_sites {
            let path = dir
                .path()
                .join(format!("pair-{hook_str}-{derived_str}.glp.gguf"));
            write_glp_gguf(
                &path,
                3,
                &direction,
                1.0,
                &digest,
                &checkpoint,
                hook,
                derived_str,
                None,
            )
            .unwrap();
            let vector = GlpVector::load(&path).unwrap();
            assert_eq!(vector.hook_point, hook, "hook round-trip {hook_str}");
            assert_eq!(
                vector.derived_at.as_deref(),
                Some(derived_str),
                "derived_at round-trip {derived_str}"
            );
            // The reader must accept what calibrate writes for each
            // family: bind the SAME vector on both family contracts.
            BoundGlp::bind_for_family(
                vector.clone(),
                None,
                &device,
                &[
                    GlpHookPoint::ResidualStreamPostLayer,
                    GlpHookPoint::FfnOutPreResidual,
                ],
                43,
                3,
                GlpResidualSite::MhcStreams { hc: 4 },
            )
            .unwrap_or_else(|error| panic!("deepseek bind {hook_str}/{derived_str}: {error}"));
            BoundGlp::bind(
                vector,
                None,
                &device,
                &[
                    GlpHookPoint::ResidualStreamPostLayer,
                    GlpHookPoint::FfnOutPreResidual,
                ],
                4,
                3,
            )
            .unwrap_or_else(|error| panic!("qwen bind {hook_str}/{derived_str}: {error}"));
        }
    }
}

/// #300 W9 — the dispatch matrix: qwen35/qwen35moe/deepseek4 dispatch;
/// gemma4 (serves `--glp` since #299 but has no calibrate capture adapter)
/// and unknown architectures are refused with the adapter set named and
/// the honest serve-vs-calibrate split stated (the surfaces are no longer
/// one set).
#[test]
fn calibrate_dispatch_matrix_names_the_capture_adapter_families() {
    use super::family::{family_kind_for_architecture, FamilyKind};

    assert_eq!(
        family_kind_for_architecture("deepseek4").unwrap(),
        FamilyKind::Deepseek4
    );
    for architecture in ["qwen35", "qwen35moe"] {
        assert_eq!(
            family_kind_for_architecture(architecture).unwrap(),
            FamilyKind::Qwen35,
            "{architecture} dispatches to the shared Qwen adapter"
        );
    }
    for refused in ["gemma4", "llama3", "qwen3vl", ""] {
        let error = family_kind_for_architecture(refused)
            .expect_err(&format!("{refused:?} must be refused"));
        let message = format!("{error:#}");
        assert!(
            message.contains("qwen35, qwen35moe, deepseek4"),
            "refusal names the capture-adapter family set: {message}"
        );
        assert!(
            message.contains("gemma4"),
            "refusal names the gemma4 serve/calibrate split: {message}"
        );
    }
}

/// #300 W9 — `load_family` refuses an unsupported architecture BEFORE any
/// config parse or weight load (a metadata-only fixture cannot load a
/// model, so reaching the adapter would fail differently — the refusal
/// must fire first). A missing `general.architecture` is its own named
/// refusal.
#[test]
fn load_family_refuses_unsupported_architectures_before_loading() {
    let dir = tempfile::tempdir().unwrap();
    for (name, architecture) in [
        ("gemma4", Some("gemma4")),
        ("unknown", Some("coolnewarch")),
        ("missing", None),
    ] {
        let path = dir.path().join(format!("{name}.gguf"));
        let mut writer = GgufWriter::new(std::fs::File::create(&path).unwrap());
        let count = usize::from(architecture.is_some()) + 1;
        writer.write_header(0, count as u64).unwrap();
        if let Some(architecture) = architecture {
            writer
                .write_metadata_kv(
                    "general.architecture",
                    &MetaValue::String(architecture.into()),
                )
                .unwrap();
        }
        writer
            .write_metadata_kv("general.name", &MetaValue::String(name.into()))
            .unwrap();
        writer.pad_to_alignment().unwrap();
        drop(writer);

        let gguf = GgufFile::open(&path).unwrap();
        let error = match super::family::load_family(&gguf) {
            Ok(_) => panic!("{name} must be refused by load_family"),
            Err(error) => error,
        };
        let message = format!("{error:#}");
        if architecture.is_some() {
            assert!(
                message.contains("qwen35, qwen35moe, deepseek4"),
                "{name} refusal names the supported family set: {message}"
            );
        } else {
            assert!(
                message.contains("general.architecture"),
                "missing-architecture refusal names the missing key: {message}"
            );
        }
    }
}
