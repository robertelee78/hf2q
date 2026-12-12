//! Independent GGUF wire writer: no production parser types, contract
//! serialization, computed payload digests or loader defaults.

use Value::*;

pub enum Value {
    Text(&'static str),
    Number(u32),
    Wide(u64),
    Float(f32),
    Signed(&'static [i32]),
    Unsigned(&'static [u32]),
}

pub struct File {
    pub meta: Vec<(String, Value)>,
    pub tensors: Vec<(&'static str, [u64; 3], &'static [f32])>,
}

fn text(bytes: &mut Vec<u8>, s: &str) {
    bytes.extend((s.len() as u64).to_le_bytes());
    bytes.extend(s.as_bytes());
}

impl File {
    pub fn set(&mut self, key: &str, value: Value) {
        self.meta.iter_mut().find(|(k, _)| k == key).unwrap().1 = value;
    }

    pub fn bytes(&self, aligned: bool) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((self.tensors.len() as u64).to_le_bytes());
        bytes.extend((self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            text(&mut bytes, key);
            match value {
                Text(s) => {
                    bytes.extend(8u32.to_le_bytes());
                    text(&mut bytes, s);
                }
                Number(n) => {
                    bytes.extend(4u32.to_le_bytes());
                    bytes.extend(n.to_le_bytes());
                }
                Wide(n) => {
                    bytes.extend(10u32.to_le_bytes());
                    bytes.extend(n.to_le_bytes());
                }
                Float(f) => {
                    bytes.extend(6u32.to_le_bytes());
                    bytes.extend(f.to_le_bytes());
                }
                Signed(a) => {
                    bytes.extend(9u32.to_le_bytes());
                    bytes.extend(5u32.to_le_bytes());
                    bytes.extend((a.len() as u64).to_le_bytes());
                    bytes.extend(a.iter().flat_map(|x| x.to_le_bytes()));
                }
                Unsigned(a) => {
                    bytes.extend(9u32.to_le_bytes());
                    bytes.extend(4u32.to_le_bytes());
                    bytes.extend((a.len() as u64).to_le_bytes());
                    bytes.extend(a.iter().flat_map(|x| x.to_le_bytes()));
                }
            }
        }
        let mut data = Vec::new();
        for (name, dims, values) in &self.tensors {
            text(&mut bytes, name);
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(dims.iter().flat_map(|x| x.to_le_bytes()));
            bytes.extend(0u32.to_le_bytes());
            bytes.extend((data.len() as u64).to_le_bytes());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            if aligned {
                data.resize(data.len().next_multiple_of(32), 0);
            }
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(data);
        bytes
    }
}

/// ADR-059 controls at c677052eed85ccf4676f54561706ef49489de1f8,
/// graft tree 60d277bd8738580a43954ec9694683fbb1abf99f. Full is the
/// reader's base_meta + bank_tensors; compressed follows the signed
/// schedule, K==V and digest conventions of build_canary_graft.py.
pub fn legacy(compressed: bool) -> File {
    let mut file = File {
        meta: vec![
            ("graft.mode".into(), Text("splice_prefix")),
            ("graft.spec_version".into(), Number(1)),
            ("graft.hook_point".into(), Text("full_attn_kv")),
            ("graft.kind".into(), Text("direct_kv")),
            ("graft.n_slots".into(), Number(2)),
            ("graft.rope_theta".into(), Float(1e7)),
            ("graft.rotary_dim".into(), Number(64)),
        ],
        tensors: vec![
            ("graft.k.3", [2, 1, 2], &[1., 2., 3., 4.]),
            ("graft.v.3", [2, 1, 2], &[5., 6., 7., 8.]),
            ("graft.k.7", [2, 1, 2], &[9., 10., 11., 12.]),
            ("graft.v.7", [2, 1, 2], &[13., 14., 15., 16.]),
        ],
    };
    if compressed {
        file.set("graft.hook_point", Text("compressed_kv"));
        file.meta.extend([
            ("graft.compress_ratios".into(), Signed(&[4, 128, 0])),
            ("graft.quant_lane".into(), Text("bf16")),
            (
                "graft.content_sha256".into(),
                Text("7f1b79fcd1b6dea1f3bb15f9dfa25e053063b2c40774f6bbe88c5deea5f5b39a"),
            ),
        ]);
        file.tensors = vec![
            ("graft.k.0", [2, 1, 2], &[1., 2., 3., 4.]),
            ("graft.v.0", [2, 1, 2], &[1., 2., 3., 4.]),
            ("graft.k.1", [2, 1, 2], &[5., 6., 7., 8.]),
            ("graft.v.1", [2, 1, 2], &[5., 6., 7., 8.]),
        ];
    }
    file
}

pub const REV: &str = "0123456789abcdef0123456789abcdef01234567";
pub const SOURCE: &str = "270c0d536da1e328c882cda409fc95a131d86851b817f538836313cad3b9ed03";
pub const ORACLE: &str = "4dfbc66f429119557b50e41ade0a835d71cc20b60a160377cffe7948beb45920";
pub const POSITION: &str = "5a57bd5399e6fd857bf1769df2ea76f348b97ee7a84bf47c9e3b4784610ee589";

pub fn synthetic() -> File {
    let mut file = File {
        meta: vec![
            ("graft.spec_version".into(), Number(2)),
            ("graft.mode".into(), Text("splice_regions")),
            ("graft.kind".into(), Text("direct_kv")),
            ("general.base_model.0.repo_url".into(), Text("https://huggingface.co/test/synthetic")),
            ("general.base_model.0.version".into(), Text(REV)),
            ("graft.family".into(), Text("synthetic")),
            ("graft.family_version".into(), Number(7)),
            ("graft.source_sha256".into(), Text(SOURCE)),
            ("graft.oracle_sha256".into(), Text(ORACLE)),
            ("graft.position_config_sha256".into(), Text(POSITION)),
            ("graft.numeric_mode".into(), Text("exact")),
            ("graft.quant_lane".into(), Text("f32")),
            ("graft.region_count".into(), Number(4)),
            (
                "graft.content_sha256".into(),
                Text("bce2f6f52842ca16dd995e2ebcc8adaa335edeca3ab410ea123694fdfc6d1302"),
            ),
        ],
        // Deliberately out of order. Numeric ordinal, not physical order,
        // gives the digest of little-endian floats 1..=15.
        tensors: vec![
            ("graft.region.3.index", [2, 1, 1], &[14., 15.]),
            ("graft.region.2.index", [1, 1, 1], &[13.]),
            ("graft.region.1.v", [2, 1, 1], &[11., 12.]),
            ("graft.region.1.k", [2, 1, 1], &[9., 10.]),
            ("graft.region.0.v", [2, 1, 2], &[5., 6., 7., 8.]),
            ("graft.region.0.k", [2, 1, 2], &[1., 2., 3., 4.]),
        ],
    };
    for (i, site, role, owner, consumers, space, positions, width) in [
        (0, "visits", "always_visible", &[4, 0], &[4, 0, 4, 1][..], "relative", &[-3, -1][..], 2),
        (1, "groups", "index_bearing", &[2, 0], &[2, 0, 8, 0], "pooled", &[0, 2], 1),
        (2, "groups", "index", &[2, 0], &[2, 0], "blocks", &[0], 1),
        (3, "groups", "index", &[8, 0], &[8, 0], "blocks", &[0, 1], 1),
    ] {
        for (field, value) in [
            ("site", Text(site)),
            ("role", Text(role)),
            ("owner", Unsigned(owner)),
            ("consumers", Unsigned(consumers)),
            ("coordinates", Text(space)),
            ("positions", Signed(positions)),
            ("real_position_base", Number(0)),
            ("bank_start", Number(1)),
            ("real_start", Number(3)),
            ("real_rows", Number(5)),
            ("capacity", Number(8)),
            ("heads", Number(1)),
            ("head_dim", Number(width)),
        ] {
            file.meta.push((format!("graft.region.{i}.{field}"), value));
        }
    }
    file
}
