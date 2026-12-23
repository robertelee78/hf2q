//! ADR-069 F2 only. Independent consumer of the developer producer. Not
//! forwarded, admitted or addressed by a runtime cache. Physical decoder
//! index is the owner; the single visit at each owner is numbered zero.
use crate::convert::arch::qwen4exp::VerifiedSet;
use crate::inference::glp::{CheckpointIdentity, Compatibility};
use crate::inference::graft::{
    reader::envelope::{self, Contract, Payload, Region, Role},
    GraftKind,
};
use crate::input::hf_download::qwen4::{REPOSITORY, REVISION};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::PathBuf};

const SET: &str = "3f4a5a6ee7c64b8981f673425568ad5ed9ee445d4901151b10d6e2ad8f21ace3";
const SOURCE: &str = "17099056005d46fc69471006fb8e8a15fd625d4cecbd3296d1b4b1fbb9b744ac";
const B2: &str = "97c8eeb519333127f79ba389f7e3a0715de7efacf7e2cdcdfbe6051f3462126e";
const POLICY: &str = "aaa8d26eab4b43ecdcf37fc029c16b46dea625aaa7858d4988a399dafc0c542b";
const POSITIONS: [i32; 4] = [-4, -3, -2, -1];
const LIMIT: usize = 10 * 2 * 4 * 2 * 256 * 4 + 32768;

fn sha(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn inspect(bytes: &[u8], set: &str) -> Result<String> {
    ensure!(set == SET, "requires the verified C2 preserved text set");
    let lane = format!("qwen4exp-source-preserved:c2:{set}");
    let owners: [[u32; 2]; 10] = std::array::from_fn(|i| [4 * i as u32 + 3, 0]);
    let regions: [Region<'_>; 10] = std::array::from_fn(|i| Region {
        site: "qwen4exp.qsa",
        role: Role::AlwaysVisible,
        owner: owners[i],
        consumers: std::slice::from_ref(&owners[i]),
        coordinates: "qwen4exp.signed-thw.live0.v1",
        positions: &POSITIONS,
        real_position_base: 0,
        bank_start: 0,
        real_start: 4,
        real_rows: 1_048_576,
        capacity: 1_048_580,
        heads: 2,
        head_dim: 256,
    });
    let contract = Contract {
        family: "qwen4exp",
        family_version: 1,
        source_sha256: SOURCE,
        oracle_sha256: B2,
        position_config_sha256: POLICY,
        repo_url: "https://huggingface.co/Qwen/Qwen4-35B-A3B",
        revision: REVISION,
        quant_lane: &lane,
        numeric_mode: "qwen4exp-b2-t-eager-bf16-kv-bf16-gdn-f32-stable-v1",
        kind: GraftKind::DirectKv,
        regions: &regions,
    };
    let mut digest = Sha256::new();
    for pair in envelope::read(bytes, &contract)? {
        let Payload::Kv { k, v } = pair else {
            anyhow::bail!("unexpected QSA index key")
        };
        for plane in [k, v] {
            ensure!(
                plane.chunks_exact(4).all(|f| f[..2] == [0, 0]),
                "lossy BF16 splice"
            );
            digest.update(plane);
        }
    }
    Ok(hex::encode(digest.finalize()))
}

#[test]
fn independent_locks() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for (file, expected) in [
        ("scripts/graft_probe/qwen4_positions.json", POLICY),
        ("docs/research/adr069-target-payload-receipt.json", SOURCE),
        ("scripts/fixtures/adr069-oracle-review.json", B2),
    ] {
        assert_eq!(sha(&std::fs::read(root.join(file)).unwrap()), expected);
    }
}

fn path(key: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(key)
        .with_context(|| key.to_owned())?
        .into())
}

#[test]
#[ignore = "independently retained producer SHA256, local GGUF and verified C2 descriptor"]
fn bind_trained() -> Result<()> {
    independent_locks();
    let bank = path("HF2Q_QWEN4_GRAFT_BANK")?;
    let expected = std::env::var("HF2Q_QWEN4_GRAFT_SHA256")?;
    let mut bytes = Vec::new();
    let file = File::open(&bank)?;
    (&file).take(LIMIT as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= LIMIT && sha(&bytes) == expected,
        "wrong bank"
    );
    let set = VerifiedSet::open(&path("HF2Q_QWEN4_GRAFT_C2")?)?;
    let identity = hex::encode(set.identity());
    let content = inspect(&bytes, &identity)?;
    let native = mlx_native::GgufFile::from_file(file)?;
    let checkpoint = CheckpointIdentity {
        repository: Some(REPOSITORY.into()),
        revision: Some(REVISION.into()),
        ..Default::default()
    };
    ensure!(
        CheckpointIdentity::from_gguf(&native)?.validate_for(&checkpoint)?
            == Compatibility::Checkpoint
            && native.metadata_string("graft.content_sha256") == Some(content.as_str()),
        "wrong native checkpoint or digest"
    );
    // Exercise the shared reader, not just the whole-file SHA guard.
    ensure!(inspect(&bytes, SOURCE).is_err(), "wrong C2 accepted");
    for needle in [
        REVISION,
        SET,
        SOURCE,
        B2,
        POLICY,
        "always_visible",
        "qwen4exp.signed-thw.live0.v1",
        "qwen4exp-b2-t-eager",
    ] {
        let index = bytes
            .windows(needle.len())
            .position(|s| s == needle.as_bytes())
            .context("missing contract field")?;
        bytes[index] ^= 1;
        ensure!(inspect(&bytes, SET).is_err(), "accepted altered {needle}");
        bytes[index] ^= 1;
    }
    for (needle, skip) in [
        ("graft.region.9.owner", 16),
        ("graft.region.5.positions", 16),
        ("graft.region.0.capacity", 4),
        ("graft.region.0.k", 4),
        ("graft.region.0.k", 28),
    ] {
        let index = bytes
            .windows(needle.len())
            .position(|s| s == needle.as_bytes())
            .context("missing region field")?
            + needle.len()
            + skip;
        bytes[index] ^= 1;
        ensure!(inspect(&bytes, SET).is_err(), "accepted altered {needle}");
        bytes[index] ^= 1;
    }
    *bytes.last_mut().context("empty bank")? ^= 1;
    ensure!(inspect(&bytes, SET).is_err(), "corrupt payload accepted");
    println!("C2={identity} bank={expected} content={content} owners=10 slots=4");
    Ok(())
}
