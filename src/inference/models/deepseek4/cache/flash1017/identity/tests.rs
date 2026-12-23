use std::{collections::HashSet, fs::File};

use mlx_native::gguf::GgufFile;

use super::super::test_config;
use super::{AttentionPrecision, CacheIdentity, DraftPolicy, OutputHead, ReplayPolicy};
use crate::backends::gguf::{types::MetaValue as M, writer::GgufWriter};
use crate::inference::models::deepseek4::{
    config::Flash1017Config,
    engram::hash::EngramHashConfig,
    layer_plan::{Compressor1017, LayerPlan, Route0731, Source},
    Deepseek4Config, Deepseek4Variant,
};

fn identity() -> CacheIdentity {
    CacheIdentity {
        glp_sha256: None,
        graft_sha256: None,
        model_sha256: [1; 32],
        engram_sha256: [2; 32],
        replay: ReplayPolicy::Exact,
        attention: AttentionPrecision::Bf16,
        flash_attention: false,
        stored_dense: false,
        output_head: OutputHead::AsLoaded,
        draft: DraftPolicy::Disabled,
    }
}

#[test]
fn effective_modes_and_each_artifact_have_distinct_keys() {
    let config = test_config();
    let base = identity();
    let ced = CacheIdentity {
        replay: ReplayPolicy::CedLastWindow,
        ..base
    };
    let draft = |byte, exact_rows, adaptive, depth| CacheIdentity {
        draft: DraftPolicy::Dspark {
            artifact_sha256: [byte; 32],
            exact_rows,
            adaptive,
            depth,
        },
        ..base
    };
    assert!(!base.is_approximate() && !base.has_draft());
    assert!(ced.is_approximate() && !ced.has_draft());
    assert!(draft(3, false, true, 6).has_draft());
    let mut keys = HashSet::new();
    for mode in [
        base,
        ced,
        CacheIdentity {
            graft_sha256: Some([0; 32]),
            ..ced
        },
        CacheIdentity {
            graft_sha256: Some([1; 32]),
            ..ced
        },
        CacheIdentity {
            glp_sha256: Some([1; 32]),
            ..ced
        },
        CacheIdentity {
            glp_sha256: Some([0; 32]),
            ..base
        },
        CacheIdentity {
            glp_sha256: Some([1; 32]),
            ..base
        },
        CacheIdentity {
            glp_sha256: Some([1; 32]),
            ..draft(3, false, true, 6)
        },
        CacheIdentity {
            model_sha256: [9; 32],
            ..base
        },
        CacheIdentity {
            engram_sha256: [9; 32],
            ..base
        },
        CacheIdentity {
            attention: AttentionPrecision::F16,
            ..base
        },
        CacheIdentity {
            attention: AttentionPrecision::F32,
            ..base
        },
        CacheIdentity {
            flash_attention: true,
            stored_dense: false,
            ..base
        },
        CacheIdentity {
            output_head: OutputHead::Q8Group64,
            ..base
        },
        draft(3, false, true, 6),
        draft(4, false, true, 6),
        draft(3, true, true, 6),
        draft(3, false, false, 6),
        draft(3, false, true, 5),
    ] {
        assert!(keys.insert(mode.fingerprint(&config).unwrap()), "{mode:?}");
    }
}

#[test]
fn keys_bind_each_source_edge_compression_slot_and_graph_parameters() {
    let config = test_config();
    let key = |cfg: &Deepseek4Config| identity().fingerprint(cfg).unwrap();
    let mut keys = HashSet::from([key(&config)]);
    // Layer 25 reuses KV and candidates from 20 but indices from 24.
    for change in 0..7 {
        let mut other = config.clone();
        let LayerPlan::Flash1017 {
            attention: Some(shared),
            engram_slot,
        } = &mut other.layer_plans[25]
        else {
            panic!("expected a shared projection layer");
        };
        match change {
            0 => shared.kv = Source::Produce,
            1 => shared.index = Source::Reuse(20),
            2 => shared.candidates = None,
            3 => shared.compressor = Compressor1017::Gated,
            4 => *engram_slot = Some(0),
            5 => other.compress_rope_theta *= 2.0,
            6 => other.swiglu_clamp_experts[25] += 1.0,
            _ => unreachable!(),
        }
        assert!(keys.insert(key(&other)), "change {change}");
    }
    let mut invalid = config.clone();
    invalid.layer_plans[0] = LayerPlan::Flash0731(Route0731::Window);
    assert!(identity().fingerprint(&invalid).is_err());
    invalid = config;
    invalid.variant = Deepseek4Variant::V4Flash0731;
    assert!(identity().fingerprint(&invalid).is_err());
}

// Independently load equal-sized maps and bucket layouts. Only content, never
// an Arc address or a filename, may influence compatibility.
fn engram(multiplier: u64, last_id: i32, pad: u32) -> EngramHashConfig {
    let metadata = [
        ("ple.layers", M::ArrayU32(vec![1, 14])),
        ("ple.ngram_size", M::U32(4)),
        ("ple.heads_per_ngram", M::U32(1)),
        (
            "ple.layer_multipliers",
            M::ArrayU64(vec![1, 3, 5, 7, 3, 1, 7, multiplier]),
        ),
        ("ple.head_offsets", M::ArrayU64(vec![0, 5, 12, 23, 36, 53])),
        (
            "ple.head_vocab_sizes",
            M::ArrayU64(vec![5, 7, 11, 13, 17, 19]),
        ),
        ("engram.pad_token_id", M::U32(pad)),
        ("engram.token_map", M::ArrayI32(vec![2, 0, 1, 3, last_id])),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("engram.gguf");
    let mut writer = GgufWriter::new(File::create(&path).unwrap());
    writer.write_header(0, metadata.len() as u64).unwrap();
    for (key, value) in metadata {
        writer
            .write_metadata_kv(&format!("deepseek41.{key}"), &value)
            .unwrap();
    }
    writer.pad_to_alignment().unwrap();
    writer.finalize().unwrap();
    EngramHashConfig::from_gguf(&GgufFile::open(&path).unwrap()).unwrap()
}

#[test]
fn keys_bind_actual_engram_geometry_mapping_and_candidate_parameters() {
    let config = test_config();
    let key = |engram, engram_head_dim, candidate_block_size, candidate_top_k_blocks| {
        let mut other = config.clone();
        other.vocab_size = 5;
        other.variant = Deepseek4Variant::V41Flash1017(
            Flash1017Config {
                engram,
                engram_head_dim,
                candidate_block_size,
                candidate_top_k_blocks,
            }
            .into(),
        );
        identity().fingerprint(&other).unwrap()
    };
    let original = engram(5, 4, 0);
    let base = key(original.clone(), 256, 8, 2048);
    assert_eq!(base, key(engram(5, 4, 0), 256, 8, 2048));
    assert_ne!(base, key(engram(7, 4, 0), 256, 8, 2048));
    assert_ne!(base, key(engram(5, 3, 0), 256, 8, 2048));
    assert_ne!(base, key(engram(5, 4, 1), 256, 8, 2048));
    assert_ne!(base, key(original.clone(), 128, 8, 2048));
    assert_ne!(base, key(original.clone(), 256, 4, 2048));
    assert_ne!(base, key(original, 256, 8, 1024));
}

#[test]
fn restored_clones_continue_with_identical_ids_at_every_image_boundary() {
    let hash = engram(5, 4, 0);
    let tokens = [4, 3, 2, 1, 0, 4, 2, 3, 1, 2];
    let images = [
        false, true, false, false, true, true, false, false, false, false,
    ];
    let mapped = [4, -1, 1, 0, -1, -1, 1, 3, 0, 1];
    let live = images.map(|image| !image);
    let mut whole = hash.new_sequence();
    let mut ids = vec![0; hash.output_len(tokens.len()).unwrap()];
    hash.hash_chunk(&mut whole, 0, &tokens, Some(&live), &mut ids)
        .unwrap();
    for cut in 0..=tokens.len() {
        let snapshot = hash
            .clone()
            .restore_sequence(&tokens[..cut], &images[..cut])
            .unwrap();
        let mut resumed = snapshot.clone();
        let mut tail = vec![0; hash.output_len(tokens.len() - cut).unwrap()];
        hash.hash_chunk(
            &mut resumed,
            cut as u64,
            &tokens[cut..],
            Some(&live[cut..]),
            &mut tail,
        )
        .unwrap();
        assert_eq!(tail, ids[cut * hash.output_columns()..], "cut {cut}");
        assert_eq!(resumed.mapped_history(), whole.mapped_history());
        assert_eq!(resumed.next_position(), tokens.len() as u64);
        assert_eq!(snapshot.next_position(), cut as u64);
        let mut history = mapped[cut.saturating_sub(3)..cut].to_vec();
        history.reverse();
        assert_eq!(snapshot.mapped_history(), history);
    }
}

#[test]
fn restore_checks_only_the_live_lookback_including_masked_ids() {
    let hash = engram(5, 4, 0);
    assert!(hash.restore_sequence(&[1], &[]).is_err());
    assert!(hash.restore_sequence(&[5, 1], &[true, false]).is_err());
    assert!(hash.restore_sequence(&[1, 5], &[false, false]).is_err());
    // An out-of-range sentinel before the lookback must never be inspected.
    let snapshot = hash
        .restore_sequence(&[u32::MAX, 1, 2, 3], &[false; 4])
        .unwrap();
    assert_eq!(snapshot.next_position(), 4);
    assert_eq!(snapshot.mapped_history(), &[3, 1, 0]);
}
