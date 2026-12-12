mod fixture;

use super::*;
use crate::inference::glp::compatibility::CheckpointIdentity;
use crate::inference::graft::{
    graft_params_hash, validate_compressed_kv_bank_for_model, validate_graft_bank_for_model,
    CompressedKvShape, GraftBank, GraftModelShape,
};
use fixture::{legacy, synthetic, Value::*};
use mlx_native::gguf::{GgufFile, MetadataValue};

const VISITS: Region<'static> = Region {
    site: "visits",
    role: Role::AlwaysVisible,
    owner: [4, 0],
    consumers: &[[4, 0], [4, 1]],
    coordinates: "relative",
    positions: &[-3, -1],
    real_position_base: 0,
    bank_start: 1,
    real_start: 3,
    real_rows: 5,
    capacity: 8,
    heads: 1,
    head_dim: 2,
};
const GROUP: Region<'static> = Region {
    site: "groups",
    role: Role::IndexBearing,
    owner: [2, 0],
    consumers: &[[2, 0], [8, 0]],
    coordinates: "pooled",
    positions: &[0, 2],
    head_dim: 1,
    ..VISITS
};
const FIRST_INDEX: Region<'static> = Region {
    role: Role::Index,
    coordinates: "blocks",
    consumers: &[[2, 0]],
    positions: &[0],
    ..GROUP
};
const REGIONS: [Region<'static>; 4] = [
    VISITS,
    GROUP,
    FIRST_INDEX,
    Region {
        owner: [8, 0],
        consumers: &[[8, 0]],
        positions: &[0, 1],
        ..FIRST_INDEX
    },
];
const CONTRACT: Contract<'static> = Contract {
    family: "synthetic",
    family_version: 7,
    source_sha256: fixture::SOURCE,
    oracle_sha256: fixture::ORACLE,
    position_config_sha256: fixture::POSITION,
    repo_url: "https://huggingface.co/test/synthetic",
    revision: fixture::REV,
    quant_lane: "f32",
    numeric_mode: "exact",
    kind: GraftKind::DirectKv,
    regions: &REGIONS,
};

#[test]
fn frozen_v1_bytes_identity_and_bind_boundaries() {
    let full = legacy(false).bytes(false);
    assert_eq!(
        hex::encode(Sha256::digest(&full)),
        "8076b0af9d7ef138d2f86db50fa29fb7f1041f4c1014d58584ee875fa738853d"
    );
    let bank = GraftBank::from_bytes(&full).unwrap();
    assert_eq!(graft_params_hash(None), 0x34c2946ce7af05d5);
    assert_eq!(graft_params_hash(Some(&bank)), 0x045d98c43381dc8f);
    assert_eq!(bank.layers[&7].v, [13., 14., 15., 16.]);
    let mut model = GraftModelShape {
        arch: "qwen35".into(),
        full_attn_layers: vec![3, 7],
        n_kv_heads: 1,
        head_dim: 2,
        rope_theta: 1e7,
        rotary_dim: 64,
        mrope_interleaved: false,
    };
    validate_graft_bank_for_model(&bank, &model).unwrap();
    model.full_attn_layers.push(11);
    assert!(validate_graft_bank_for_model(&bank, &model).is_err());

    let compressed = legacy(true).bytes(false);
    assert_eq!(
        hex::encode(Sha256::digest(&compressed)),
        "85e3493033f1c2a491e5f0d5b63bc88a1273305081b13102c5775fc7c5ef6aab"
    );
    let bank = GraftBank::from_bytes(&compressed).unwrap();
    assert_eq!(graft_params_hash(Some(&bank)), 0x37a099dd92abbb82);
    assert_eq!(bank.quant_lane.as_deref(), Some("bf16"));
    assert_eq!(bank.layers[&1].k, [5., 6., 7., 8.]);
    let mut model = CompressedKvShape {
        arch: "deepseek4".into(),
        compress_ratios: vec![4, 128, 0],
        covered_layers: vec![0, 1],
        n_kv_heads: 1,
        head_dim: 2,
        rope_theta: 1e7,
        rotary_dim: 64,
        context_length: 256,
    };
    validate_compressed_kv_bank_for_model(&bank, &model).unwrap();
    model.context_length = 255;
    let err = validate_compressed_kv_bank_for_model(&bank, &model).unwrap_err();
    assert!(err.to_string().contains("capacity"));
    for bytes in [full, compressed] {
        assert!(read(&bytes, &CONTRACT).is_err());
    }
}

#[test]
fn independent_gguf_reader_agrees_on_provenance_positions_and_payloads() {
    let bytes = synthetic().bytes(true);
    assert!(GraftBank::from_bytes(&bytes).is_err());
    let payloads = read(&bytes, &CONTRACT).unwrap();
    // The native reader only parses a tiny temporary file and copies raw
    // host bytes; no mapping, device or family loader is involved.
    let path = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(path.path(), &bytes).unwrap();
    let gguf = GgufFile::open(path.path()).unwrap();
    let id = CheckpointIdentity::from_gguf(&gguf).unwrap();
    assert_eq!(id.repository.as_deref(), Some("test/synthetic"));
    assert_eq!(id.revision.as_deref(), Some(fixture::REV));
    assert_eq!(gguf.metadata_u32("graft.spec_version"), Some(2));
    assert_eq!(gguf.metadata_u32("graft.region_count"), Some(4));
    assert_eq!(gguf.metadata_string("graft.region.1.role"), Some("index_bearing"));
    let Some(MetadataValue::Array(positions)) = gguf.metadata("graft.region.0.positions") else {
        panic!("missing signed positions");
    };
    assert!(matches!(
        positions.as_slice(),
        [MetadataValue::Int32(-3), MetadataValue::Int32(-1)]
    ));
    let Some(MetadataValue::Array(owner)) = gguf.metadata("graft.region.3.owner") else {
        panic!("missing index owner");
    };
    assert!(matches!(
        owner.as_slice(),
        [MetadataValue::Uint32(8), MetadataValue::Uint32(0)]
    ));
    let host = |name| gguf.read_tensor_bytes_host(name).unwrap();
    assert_eq!(
        payloads,
        [
            Payload::Kv {
                k: &host("graft.region.0.k"),
                v: &host("graft.region.0.v"),
            },
            Payload::Kv {
                k: &host("graft.region.1.k"),
                v: &host("graft.region.1.v"),
            },
            Payload::Index(&host("graft.region.2.index")),
            Payload::Index(&host("graft.region.3.index")),
        ]
    );
}

#[test]
fn region_schema_is_closed_typed_and_pinned() {
    for (key, replacement) in [
        ("graft.spec_version", Number(1)),
        ("graft.spec_version", Number(3)),
        ("graft.spec_version", Wide((1 << 32) + 2)),
        ("graft.mode", Text("splice_prefix")),
        ("graft.kind", Text("softprompt_kv")),
        ("general.base_model.0.version", Text("main")),
        ("general.base_model.0.repo_url", Text("https://huggingface.co/test/other")),
        ("graft.source_sha256", Text(fixture::ORACLE)),
        ("graft.oracle_sha256", Text(fixture::SOURCE)),
        ("graft.position_config_sha256", Text(fixture::SOURCE)),
        ("graft.quant_lane", Text("bf16")),
        ("graft.numeric_mode", Text("other")),
        ("graft.family", Text("other")),
        ("graft.family_version", Number(8)),
        ("graft.region_count", Number(3)),
        ("graft.region.0.role", Text("index_bearing")),
        ("graft.region.0.site", Text("full_attn_kv")),
        ("graft.region.0.positions", Signed(&[-3, 1])),
        ("graft.region.1.positions", Unsigned(&[0, 2])),
        ("graft.region.0.consumers", Unsigned(&[4, 0])),
        ("graft.region.1.owner", Unsigned(&[8, 0])),
        ("graft.region.2.coordinates", Text("relative")),
        ("graft.region.3.capacity", Number(7)),
        ("graft.region.3.real_position_base", Number(1)),
    ] {
        let mut file = synthetic();
        file.set(key, replacement);
        let err = read(&file.bytes(true), &CONTRACT).unwrap_err();
        assert!(err.to_string().contains(key), "{key}: {err}");
    }
    for key in ["graft.region.0.positions", "graft.region.1.owner", "graft.oracle_sha256"] {
        let mut file = synthetic();
        file.meta.retain(|(name, _)| name != key);
        assert!(read(&file.bytes(true), &CONTRACT).is_err(), "{key}");
    }
    for (key, value) in [
        ("graft.region.1.consumers", Unsigned(&[2, 0, 8, 0])),
        ("graft.spec_version", Number(2)),
        ("graft.hook_point", Text("full_attn_kv")),
        ("graft.region.4.owner", Unsigned(&[5, 0])),
        ("graft.region.0.index", Text("derive_from_k")),
    ] {
        let mut file = synthetic();
        file.meta.push((key.into(), value));
        assert!(read(&file.bytes(true), &CONTRACT).is_err(), "{key}");
    }
}

#[test]
fn invalid_topology_or_capacity_fails_even_when_the_descriptor_agrees() {
    for (key, value, changed, reason) in [
        ("owner", Unsigned(&[9, 0]), Region { owner: [9, 0], ..REGIONS[3] }, "missing owner"),
        ("consumers", Unsigned(&[8, 0, 2, 0]), Region { consumers: &[[8, 0], [2, 0]], ..REGIONS[3] }, "duplicate owner"),
        ("site", Text("other"), Region { site: "other", ..REGIONS[3] }, "index owner"),
        ("capacity", Number(7), Region { capacity: 7, ..REGIONS[3] }, "capacity"),
        ("bank_start", Number(7), Region { bank_start: 7, ..REGIONS[3] }, "capacity"),
        ("real_start", Number(2), Region { real_start: 2, ..REGIONS[3] }, "overlaps"),
        ("bank_start", Number(u32::MAX), Region { bank_start: u32::MAX, ..REGIONS[3] }, "overflow"),
        ("real_rows", Number(u32::MAX), Region { real_rows: u32::MAX, ..REGIONS[3] }, "overflow"),
    ] {
        let mut file = synthetic();
        file.set(&format!("graft.region.3.{key}"), value);
        let mut regions = REGIONS;
        regions[3] = changed;
        let contract = Contract { regions: &regions, ..CONTRACT };
        let err = read(&file.bytes(true), &contract).unwrap_err();
        assert!(err.to_string().contains(reason), "{key}: {err}");
    }
    let mut catalog = REGIONS;
    catalog[1].role = Role::AlwaysVisible;
    assert!(validate_catalog(&catalog).is_err());
    assert!(validate_catalog(&REGIONS[..3]).is_err());
    assert!(validate_catalog(&REGIONS[2..]).is_err());
}

#[test]
fn no_guessed_missing_aliased_or_corrupt_index_payloads() {
    for (name, values, reason) in [
        ("graft.region.1.k", &[14., 15.], "duplicate tensor"),
        ("graft.region.3.k", &[14., 15.], "missing graft.region.3.index"),
        ("graft.region.3.index", &[14., 16.], "content_sha256"),
        ("graft.region.3.index", &[14., f32::NAN], "nonfinite"),
    ] {
        let mut file = synthetic();
        file.tensors[0] = (name, [2, 1, 1], values);
        let err = read(&file.bytes(true), &CONTRACT).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
    let mut file = synthetic();
    file.tensors[0].1 = [1, 2, 1];
    assert!(read(&file.bytes(true), &CONTRACT).unwrap_err().to_string().contains("geometry"));
    let mut file = synthetic();
    file.tensors.push(("graft.region.0.index", [1, 1, 1], &[9.]));
    assert!(read(&file.bytes(true), &CONTRACT).unwrap_err().to_string().contains("unexpected"));
    let mut bytes = synthetic().bytes(true);
    let key = b"graft.region.2.index";
    let offset = bytes.windows(key.len()).position(|s| s == key).unwrap() + key.len() + 4 + 24 + 4;
    bytes[offset..offset + 8].fill(0);
    assert!(read(&bytes, &CONTRACT).unwrap_err().to_string().contains("overlapping"));
}
