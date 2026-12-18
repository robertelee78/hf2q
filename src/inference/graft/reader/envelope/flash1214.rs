//! Flash-1214 F3 descriptor, not authorization to splice a bank into a live cache.
//! Only the four physical compressed-KV sources publish. Index-only layers
//! 24/28/32/36 are aliases of 20; bank rows do not compete for real top-k.
use super::{Contract, GraftKind, Payload, Region, Role, Visit};
use anyhow::{ensure, Context, Result};

pub(crate) const OWNERS: [(usize, usize, u32); 4] =
    [(2, 8, 2), (8, 14, 2), (14, 20, 2), (20, 40, 1)];

/// Only D varies with the supplied file. The final owner's ratio is one;
/// the contract below checks every coordinate, including that owner's.
pub(crate) fn inspect(bytes: &[u8], context: u32) -> Result<[&[u8]; 4]> {
    let parsed = super::parse_gguf(bytes, super::Schema::Regions)?;
    let Some(super::MetaValue::I32Array(positions)) = parsed.0.get("graft.region.3.positions") else {
        anyhow::bail!("missing Flash-1214 donor coordinates")
    };
    let tokens = u32::try_from(positions.len())?;
    validate(bytes, context, tokens, parsed)
}

/// One shared K=V byte span per owner (2,8,14,20), in that order. F4 must
/// still authenticate the checkpoint and bind real capacity independently.
pub fn read(bytes: &[u8], context: u32, donor_tokens: u32) -> Result<[&[u8]; 4]> {
    validate(bytes, context, donor_tokens, super::parse_gguf(bytes, super::Schema::Regions)?)
}

fn validate(
    bytes: &[u8],
    context: u32,
    donor_tokens: u32,
    parsed: super::Parsed,
) -> Result<[&[u8]; 4]> {
    ensure!(
        (1..=1_048_576).contains(&context),
        "invalid Flash-1214 context"
    );
    ensure!(
        (2..=128).contains(&donor_tokens) && donor_tokens % 2 == 0,
        "need complete pairs of 2..128 donor tokens"
    );
    let visits: [Visit; 40] = std::array::from_fn(|i| [i as u32, 0]);
    let positions: [i32; 128] = std::array::from_fn(|i| i as i32);
    let regions = OWNERS.map(|(first, end, ratio)| {
        let real = context / ratio;
        let count = donor_tokens / ratio;
        Region {
            site: "shared_compressed_kv",
            role: Role::AlwaysVisible,
            owner: visits[first],
            consumers: &visits[first..end],
            coordinates: if ratio == 2 {
                "compressed_ratio_2"
            } else {
                "compressed_ratio_1"
            },
            positions: &positions[..count as usize],
            real_position_base: 0,
            real_start: 0,
            real_rows: real,
            bank_start: real,
            capacity: real + count,
            heads: 1,
            head_dim: 512,
        }
    });
    let contract = Contract {
        family: "deepseek41_flash1214",
        family_version: 1,
        source_sha256: "cf498f31165f7207033c7ce03f8d7da3f95bf2223b0a4eabc8431c755ae8f09b",
        oracle_sha256: "7ffa0f34973584b2a0de3a359b6189b754aab6c8dfb3b7a261ba05cedfad8c87",
        position_config_sha256: "89d4b9dc42eda2480c8553fb9c1416400ba804562536cedb4b065a87b299cd36",
        repo_url: "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214",
        revision: "1589ebaad349c28fa53ee02584ff0b48c1728522",
        quant_lane: "deepseek41-mxfp4-lossless",
        numeric_mode: "bf16_kvfp4_post_rope_served_f16_ced_v1",
        kind: GraftKind::parse("prefill_kv").context("missing prefill_kv kind")?,
        regions: &regions,
    };
    let mut banks = [&[][..]; 4];
    for (slot, payload) in banks.iter_mut().zip(super::read_parsed(bytes, &contract, parsed)?) {
        *slot = shared(payload)?;
    }
    Ok(banks)
}

fn shared(payload: Payload<'_>) -> Result<&[u8]> {
    let Payload::Kv { k, v } = payload else {
        anyhow::bail!("unexpected Flash-1214 graft index")
    };
    ensure!(k == v, "Flash-1214 shared K/V bytes differ");
    // The generic reader checks finiteness and the digest. The donor writes
    // widened BF16, never an unrounded F32 surrogate or an overflowing F16.
    ensure!(
        k.chunks_exact(4).all(|raw| {
            let v = f32::from_le_bytes(raw.try_into().unwrap());
            v.to_bits() & 0xffff == 0 && half::f16::from_f32(v).is_finite()
        }),
        "invalid Flash-1214 donor precision"
    );
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_different_values_and_unrepresentable_keys() {
        let key = (-0.5_f32).to_le_bytes();
        assert_eq!(shared(Payload::Kv { k: &key, v: &key }).unwrap(), key);
        assert!(shared(Payload::Kv {
            k: &key,
            v: &0.5_f32.to_le_bytes()
        })
        .is_err());
        for value in [f32::from_bits(0x3f80_0001), 65536.0] {
            let bad = value.to_le_bytes();
            assert!(shared(Payload::Kv { k: &bad, v: &bad }).is_err());
        }
    }

    #[test]
    #[ignore = "external bank from python -m adr066_oracle.graft"]
    fn independently_produced_bank() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FLASH1214_DONOR")?);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
        let bytes = std::fs::read(dir.join("bank.gguf"))?;
        use sha2::{Digest, Sha256};
        assert_eq!(
            hex::encode(Sha256::digest(&bytes)),
            manifest["bank"]["sha256"]
        );
        let context: u32 = serde_json::from_value(manifest["context"].clone())?;
        let tokens: u32 = serde_json::from_value(manifest["donor_length"].clone())?;
        let banks = read(&bytes, context, tokens)?;
        assert_eq!(inspect(&bytes, context)?, banks);
        assert!(inspect(&bytes, context + 1).is_err());
        let mut damaged = bytes.clone();
        let start = banks[3].as_ptr() as usize - bytes.as_ptr() as usize;
        damaged[start + 2] ^= 1;
        assert!(inspect(&damaged, context).is_err());
        for ((owner, _, ratio), bank) in OWNERS.into_iter().zip(banks) {
            assert_eq!(bank.len(), (tokens / ratio) as usize * 512 * 4);
            match manifest["mode"].as_str() {
                Some("fixture") => {
                    assert_eq!((context, tokens), (5, 4));
                    let scale = match owner {
                        2 => 0.125,
                        8 => 0.25,
                        14 => 0.5,
                        20 => 1.,
                        _ => unreachable!(),
                    };
                    for (row, bytes) in bank.chunks_exact(512 * 4).enumerate() {
                        let p = (row + 1) * 4;
                        assert_eq!(
                            f32::from_le_bytes(bytes[p..p + 4].try_into()?),
                            -0.5 * scale
                        );
                    }
                }
                Some("trained") => {
                    let block = &manifest["evidence"]["trace"]["blocks"][owner];
                    assert_eq!(block["layer"], owner);
                    let mut hash = Sha256::new();
                    for value in bank.chunks_exact(4) {
                        hash.update(&value[2..]);
                    }
                    assert_eq!(hex::encode(hash.finalize()), block["kv_bf16_sha256"]);
                }
                _ => anyhow::bail!("unknown producer mode"),
            }
        }
        for wrong in [0, context + 1, 1_048_577] {
            assert!(read(&bytes, wrong, tokens).is_err());
        }
        for wrong in [0, 3, tokens + 2, 130] {
            assert!(read(&bytes, context, wrong).is_err());
        }
        Ok(())
    }
}
