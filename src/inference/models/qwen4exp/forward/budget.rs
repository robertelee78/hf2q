//! A scheduling cut is a promise of work, not a state transition. Only the
//! caller of a successful joint forward advances any of the input cursors.
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Demand {
    Idle,
    Decode,
    Prefill(usize),
}

/// Decode first, then water-fill prompt work. Never charge a lane for padding.
/// A short suffix returns its unused share within the same tick. During mixed
/// work cap the prompt contribution to four rows per active prompt: one QSA
/// block before checking for new decode work, not a whole cold microbatch.
pub fn allot(demand: &[Demand], capacity: usize) -> Result<[usize; 4]> {
    ensure!((1..=4).contains(&demand.len()), "invalid Qwen4 slot count");
    let mut rows = [0; 4];
    let mut decode = 0;
    let mut prompts = 0;
    for (lane, &d) in demand.iter().enumerate() {
        match d {
            Demand::Idle => (),
            Demand::Decode => {
                rows[lane] = 1;
                decode += 1;
            }
            Demand::Prefill(0) => anyhow::bail!("empty Qwen4 prefill"),
            Demand::Prefill(_) => prompts += 1,
        }
    }
    ensure!(
        capacity >= decode + prompts,
        "Qwen4 window cannot progress every active slot"
    );
    let mut left = capacity - decode;
    while left != 0 && prompts != 0 {
        let share = (left / prompts).max(1);
        for (lane, &d) in demand.iter().enumerate() {
            let Demand::Prefill(n) = d else { continue };
            let target = if decode == 0 { n } else { n.min(4) };
            if rows[lane] == target {
                continue;
            }
            let grant = share.min(target - rows[lane]).min(left);
            rows[lane] += grant;
            left -= grant;
            if rows[lane] == target {
                prompts -= 1;
            }
            if left == 0 {
                break;
            }
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::{allot, Demand::*};

    #[test]
    fn suffix_returns_its_share_and_decoders_always_progress() -> anyhow::Result<()> {
        assert_eq!(
            allot(&[Prefill(100), Prefill(1), Prefill(100), Prefill(2)], 11)?,
            [4, 1, 4, 2]
        );
        assert_eq!(
            allot(&[Prefill(100), Decode, Decode, Prefill(1)], 128)?,
            [4, 1, 1, 1]
        );
        assert_eq!(allot(&[Decode, Idle, Prefill(6), Decode], 3)?, [1, 0, 1, 1]);
        assert_eq!(allot(&[Decode; 4], 4)?, [1; 4]);
        assert!(allot(&[Decode, Prefill(2)], 1).is_err());
        assert!(allot(&[Prefill(0)], 8).is_err());
        Ok(())
    }
}
