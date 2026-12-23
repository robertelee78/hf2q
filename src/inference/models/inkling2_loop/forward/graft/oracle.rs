//! Independent I3 oracle, not an independent implementation of B2 arithmetic.
//! A fresh lane replays one token at a time including the head. Read each
//! committed row directly, in physical slot order, before the next dispatch.
//! No dependency on export, VisitPlan, snapshot plane order or F32 conversion.
use super::*;
use crate::inference::glp::{CheckpointIdentity, Compatibility};
use crate::inference::graft::GraftKind;
use envelope::{Contract, Payload, Region, Role};
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

// Reconstruct from six prelude, three twelve-layer core passes, six coda.
// The coda owns slots 18..23, not the second pass through physical 6..11.
fn axis(i: usize) -> Visit {
    let i = i as u32;
    let physical = match i {
        0..6 => i,
        6..42 => 6 + (i - 6) % 12,
        _ => 18 + i - 42,
    };
    Visit {
        physical,
        pass: if (6..42).contains(&i) {
            (i - 6) / 12 + 1
        } else {
            0
        },
        cache_slot: match i {
            0..18 => i,
            18..42 => i + 6,
            _ => physical,
        },
        global: i % 6 == 5,
    }
}

pub(super) fn replay(
    root: &Path,
    log: &mut File,
    target: &mut Target<'_>,
    ids: &[u32],
) -> Result<String> {
    ensure!(
        target.position() == 0 && target.identity() == C2,
        "not a cold C2 replay"
    );
    let stride = 48 * 2 * ROW;
    let mut raw = Vec::<u16>::with_capacity(ids.len() * stride);
    let run: Result<()> = (|| {
        for (pos, &id) in ids.iter().enumerate() {
            let top1 = target.token(id)?.greedy();
            for (slot, state) in target.slots.iter().enumerate() {
                let logical = match slot {
                    0..18 => slot,
                    18..24 => slot + 24,
                    _ => slot - 6,
                };
                for row in state.published_kv(axis(logical), pos + 1)? {
                    ensure!(row.len() == ROW, "wrong replay row shape");
                    raw.extend_from_slice(row);
                }
            }
            ensure!(raw.len() == (pos + 1) * stride, "short replay");
            writeln!(
                log,
                "{}",
                json!({"replay_position":pos,"token":id,"top1":top1})
            )?;
        }
        Ok(())
    })();
    // Preserve complete rows from failed attempts, never label these a bank.
    let n = raw.len() / stride;
    let policy = hex::decode(config_digest(ids)?)?;
    let tensors = [
        (
            "recipe_sha256",
            TensorView::new(Dtype::U8, vec![32], &policy)?,
        ),
        (
            "input_ids",
            TensorView::new(Dtype::U32, vec![n], bytemuck::cast_slice(&ids[..n]))?,
        ),
        (
            "postwrite_kv_by_slot",
            TensorView::new(
                Dtype::BF16,
                vec![n, 48, 2, 8, 128],
                bytemuck::cast_slice(&raw[..n * stride]),
            )?,
        ),
    ];
    let bytes = safetensors::tensor::serialize(tensors, None)?;
    let file = if run.is_ok() {
        "replay.safetensors"
    } else {
        "partial.safetensors"
    };
    File::create_new(root.join(file))?.write_all(&bytes)?;
    run?;
    Ok(sha(&bytes))
}

/// The sink is outside this set; `AlwaysVisible` here means no index
/// selection, never exemption from the local causal window. Both live text
/// and projected image queries use the same live cursor.
#[derive(Debug, PartialEq)]
enum Participation {
    Profile(u32),
    GlobalWithoutBias,
    Expired,
}

fn participation(global: bool, fabricated: i32, live: u32) -> Participation {
    let age = live + fabricated.unsigned_abs();
    if age < 1024 {
        Participation::Profile(age)
    } else if global {
        Participation::GlobalWithoutBias
    } else {
        Participation::Expired
    }
}

fn check_payload(bank: &[u8], contract: &Contract<'_>, raw: &[u8]) -> Result<String> {
    let kv = envelope::read(bank, contract)?;
    let mut digest = Sha256::new();
    for (logical, pair) in kv.into_iter().enumerate() {
        let Payload::Kv { k, v } = pair else {
            anyhow::bail!("unexpected index")
        };
        let slot = axis(logical).cache_slot as usize;
        for (side, plane) in [k, v].into_iter().enumerate() {
            for (row, expanded) in plane.chunks_exact(ROW * 4).enumerate() {
                let start = ((row * 48 + slot) * 2 + side) * ROW * 2;
                let bits = &raw[start..start + ROW * 2];
                // BF16 and F32 have identical sign/exponent. Compare every
                // bit, including signed zero, with no floating-point cast.
                for (j, (src, dst)) in bits
                    .chunks_exact(2)
                    .zip(expanded.chunks_exact(4))
                    .enumerate()
                {
                    ensure!(dst == [0, 0, src[0], src[1]],
                        "replay mismatch: visit {logical}, slot {slot}, side {side}, row {row}, element {j}");
                }
                digest.update(expanded);
            }
        }
    }
    Ok(hex::encode(digest.finalize()))
}

pub(super) fn audit(
    root: &Path,
    ids: &[u32],
    expected: &str,
    log: &mut impl Write,
) -> Result<Value> {
    let tape = read(root, "replay.safetensors", 20 << 20)?;
    ensure!(sha(&tape) == expected, "untrusted replay");
    let replay = SafeTensors::deserialize(&tape)?;
    let tokens = replay.tensor("input_ids")?;
    let identity = replay.tensor("recipe_sha256")?;
    let kv = replay.tensor("postwrite_kv_by_slot")?;
    let n = ids.len();
    let config = config_digest(ids)?;
    ensure!(
        replay.len() == 3
            && tokens.dtype() == Dtype::U32
            && tokens.shape() == [n]
            && tokens.data() == bytemuck::cast_slice::<u32, u8>(ids)
            && identity.dtype() == Dtype::U8
            && identity.shape() == [32]
            && hex::encode(identity.data()) == config
            && kv.dtype() == Dtype::BF16
            && kv.shape() == [n, 48, 2, 8, 128],
        "wrong replay derivation"
    );

    // This catalog is exclusively from the frozen input and schedule, not
    // from the writer, the derivation file or the GGUF directory.
    let owners: [[u32; 2]; 48] = std::array::from_fn(|i| [axis(i).physical, i as u32]);
    let positions: Vec<_> = (1..=n).rev().map(|d| -(d as i32)).collect();
    let regions: [Region<'_>; 48] = std::array::from_fn(|i| {
        let global = axis(i).global;
        let real_rows = if global { 1_048_576 } else { 1024 };
        Region {
            site: if global {
                "global_postwrite_kv"
            } else {
                "local_postwrite_kv"
            },
            role: Role::AlwaysVisible,
            owner: owners[i],
            consumers: std::slice::from_ref(&owners[i]),
            coordinates: "inkling2.signed-relative.live0.conv-zero.v1",
            positions: &positions,
            real_position_base: 0,
            bank_start: 0,
            real_start: n as u32,
            real_rows,
            capacity: real_rows + n as u32,
            heads: 8,
            head_dim: 128,
        }
    });
    let lane = format!("inkling2-source-preserved:c2:{C2}");
    let contract = Contract {
        family: "inkling2_loop",
        family_version: 1,
        source_sha256: LOCK,
        oracle_sha256: ORACLE,
        position_config_sha256: &config,
        repo_url: "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
        revision: REVISION,
        quant_lane: &lane,
        numeric_mode: B2,
        kind: GraftKind::PrefillKv,
        regions: &regions,
    };
    let bank = read(root, "bank.gguf", 40 << 20)?;
    let content = check_payload(&bank, &contract, kv.data())?;
    let visits: Vec<_> = (0..48).map(|i| visit_record(i, axis(i))).collect();
    let derived = json!({"recipe":recipe(ids), "visits":visits, "content_sha256":content,
        "position_config_sha256":config,"artifact_bytes":bank.len(),"payload_bytes":kv.data().len()*2});
    let receipt = read(root, "derivation.json", 128 << 10)?;
    ensure!(
        serde_json::from_slice::<Value>(&receipt)? == derived,
        "wrong I3 derivation"
    );
    let native = mlx_native::GgufFile::open(&root.join("bank.gguf"))?;
    let model = CheckpointIdentity {
        repository: Some(REPO.into()),
        revision: Some(REVISION.into()),
        ..Default::default()
    };
    ensure!(
        CheckpointIdentity::from_gguf(&native)?.validate_for(&model)? == Compatibility::Checkpoint
            && native.metadata_string("graft.content_sha256") == Some(content.as_str()),
        "native checkpoint or payload mismatch"
    );
    for &p in &positions {
        let edge = (1024 + p) as u32;
        ensure!(
            participation(false, p, edge - 1) == Participation::Profile(1023)
                && participation(false, p, edge) == Participation::Expired
                && participation(true, p, edge) == Participation::GlobalWithoutBias,
            "incorrect window edge"
        );
        writeln!(
            log,
            "{}",
            json!({"position":p,"local_expires_at_live":edge,"global_unbiased_from_live":edge})
        )?;
    }
    negatives::exercise(log, &bank, &content, ids, |candidate| {
        check_payload(candidate, &contract, kv.data())
    })?;
    Ok(
        json!({"passed":true,"scope":"I3 producer only","source_numeric":false,"qualified":false,
        "artifact_bytes":bank.len(), "bank_sha256":sha(&bank), "content_sha256":content,
        "replay_sha256":expected,"derivation_sha256":sha(&receipt),"rows":n,"visits":48,
        "bf16_words_checked":kv.data().len()/2,"position_config_sha256":config}),
    )
}

#[test]
fn loop_slots_and_window_edges() {
    assert_eq!(
        axis(23),
        Visit {
            physical: 11,
            pass: 2,
            cache_slot: 29,
            global: true
        }
    );
    assert_eq!(
        axis(41),
        Visit {
            physical: 17,
            pass: 3,
            cache_slot: 47,
            global: true
        }
    );
    assert_eq!(
        axis(42),
        Visit {
            physical: 18,
            pass: 0,
            cache_slot: 18,
            global: false
        }
    );
    assert_eq!(participation(false, -4, 0), Participation::Profile(4));
    assert_eq!(participation(false, -4, 1019), Participation::Profile(1023));
    assert_eq!(participation(false, -4, 1020), Participation::Expired);
    assert_eq!(participation(false, -1, 1020), Participation::Profile(1021));
    assert_eq!(
        participation(true, -4, 1_048_575),
        Participation::GlobalWithoutBias
    );
}
