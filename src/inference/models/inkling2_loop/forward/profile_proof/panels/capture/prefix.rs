//! Quality capture only. Reuse the common *text* history of one cell on
//! one target. Spill it through G3 so the prescribed checkpoint and the
//! free-response fork each still have the entire single-lane grant.
use super::*;
use crate::core::inkling_encoding::IMAGE;
use std::os::unix::fs::FileExt;

const SESSION: Option<&str> = Some("c3-shared-text");

fn common<'a>(mut prompts: impl Iterator<Item = (&'a [u32], usize)>) -> usize {
    let Some((first, cut)) = prompts.next() else {
        return 0;
    };
    let bound = |ids: &[u32], cut: usize| {
        if cut == 0 {
            ids.len()
        } else {
            ids.len().min(cut)
        }
    };
    let mut n = first[..bound(first, cut)]
        .iter()
        .take_while(|&&id| !matches!(id, IMAGE | PATCH))
        .count();
    for (ids, cut) in prompts {
        n = first[..n.min(bound(ids, cut))]
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
    }
    // Always leave a real text row to append on reload. Never serve the
    // last-prompt decision or a specified checkpoint from a saved head.
    n.saturating_sub(1)
}

impl Tape {
    // Read only from the first case on this same open descriptor. Do not
    // seek the append cursor or materialize a multi-GiB prefix in memory.
    fn repeat(&mut self, bytes: usize, expected: [u8; 32], scratch: &mut [u8]) -> Result<()> {
        let mut hash = Sha256::new();
        for offset in (0..bytes).step_by(scratch.len()) {
            let n = scratch.len().min(bytes - offset);
            let part = &mut scratch[..n];
            self.file.read_exact_at(part, offset as u64)?;
            hash.update(&*part);
            self.file.write_all(part)?;
            self.sha.update(&*part);
        }
        ensure!(
            <[u8; 32]>::from(hash.finalize()) == expected,
            "changed shared capture prefix"
        );
        Ok(())
    }
}

pub(super) struct Shared {
    archive: recovery::Archive,
    _dir: tempfile::TempDir,
    key: [u8; 32],
    greedy: Vec<usize>,
    compute_ns: u64,
    logits: [u8; 32],
    states: [u8; 32],
    scratch: Vec<u8>,
}

impl Shared {
    pub(super) fn seed(
        target: &mut Target<'_>,
        cases: &[Case],
        out: &Path,
        logits: &mut Tape,
        states: &mut Tape,
    ) -> Result<Self> {
        let n = common(cases.iter().map(|c| {
            (
                c.ids.prompt_ids.as_slice(),
                c.receipt["prime_tokens"]
                    .as_u64()
                    .expect("authenticated prime cut") as usize,
            )
        }));
        ensure!(cases.len() > 1 && n > 0, "no reusable text prefix");
        let ids = &cases[0].ids.prompt_ids[..n];
        let dir = tempfile::tempdir_in(out)?;
        let budget = target
            .admission()
            .context("missing admission")?
            .plan
            .checkpoint_bytes();
        let archive = recovery::Archive::open(dir.path(), budget, rand::random())?;
        let mut owner = recovery::Recovery::new(target)?;
        owner.attach(archive.clone());
        let mut turn = owner.resume(target, SESSION, ids)?;
        ensure!(
            turn.receipt().source == recovery::Source::Cold,
            "expected a fresh text history"
        );
        let mut greedy = Vec::with_capacity(n);
        let mut compute_ns = 0u64;
        for &id in ids {
            let start = Instant::now();
            let row = turn.target().token(id)?;
            compute_ns += u64::try_from(start.elapsed().as_nanos())?;
            ensure!(
                row.logits.len() == VOCAB && row.captures[3].len() == WIDTH,
                "incomplete prefix row"
            );
            greedy.push(row.greedy());
            logits.push(&row.logits)?;
            states.push(&row.captures[3])?;
        }
        turn.retain(ids)?;
        turn.finish(&[])?;
        ensure!(owner.spill(target)?, "missing C3 prefix archive");
        Ok(Self {
            archive,
            _dir: dir,
            key: target.prefix_key(),
            greedy,
            compute_ns,
            logits: logits.sha.clone().finalize().into(),
            states: states.sha.clone().finalize().into(),
            scratch: vec![0; 1 << 20],
        })
    }

    pub(super) fn begin(
        &mut self,
        target: &mut Target<'_>,
        prompt: &[u32],
        offset: usize,
        logits: &mut Tape,
        states: &mut Tape,
        greedy: &mut Vec<usize>,
    ) -> Result<u64> {
        let n = self.greedy.len();
        if offset != 0 {
            target.reset()?;
            let mut owner = recovery::Recovery::new(target)?;
            owner.attach(self.archive.clone());
            let turn = owner.resume(target, SESSION, &prompt[..=n])?;
            ensure!(
                turn.receipt().source == recovery::Source::Disk && turn.cached() == n,
                "wrong C3 disk prefix"
            );
            // No publication on this turn. The remainder includes real image
            // rows and forks with their own checkpoint/restore protocol.
            turn.settle(None)?;
            logits.repeat(n * VOCAB * 4, self.logits, &mut self.scratch)?;
            states.repeat(n * WIDTH * 4, self.states, &mut self.scratch)?;
        }
        ensure!(
            target.position() == n && target.prefix_key() == self.key,
            "wrong C3 text history"
        );
        greedy.extend_from_slice(&self.greedy);
        Ok(if offset == 0 { self.compute_ns } else { 0 })
    }
}

#[test]
fn sharing_stops_before_media_cuts_and_prompt_decisions() {
    let plain = &[1, 2, 3, 4, 5][..];
    for (other, cut, expected) in [
        (&[1, 2, 3, IMAGE, 5][..], 0, 2),
        (&[1, 2, 3, PATCH, 5], 0, 2),
        (&[1, 2, 3, 6, 5], 0, 2),
        (&[1, 2], 0, 1),
        (plain, 3, 2),
        (plain, 0, 4),
        (&[9, 2], 0, 0),
    ] {
        let pair = [(plain, 0), (other, cut)];
        assert_eq!(common(pair.into_iter()), expected);
        assert_eq!(common(pair.into_iter().rev()), expected);
    }
}

#[test]
fn repeated_tape_keeps_suffix_and_rejects_changed_first_case() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut tape = Tape::create(&dir.path().join("prefix"))?;
    let row = [1., -0., 2.];
    tape.push(&row)?;
    let expected = tape.sha.clone().finalize().into();
    tape.push(&[3.])?;
    tape.repeat(12, expected, &mut [0; 5])?;
    let want = [1f32, -0., 2., 3., 1., -0., 2.];
    let mut got = [0u8; 28];
    tape.file.read_exact_at(&mut got, 0)?;
    assert_eq!(&got[..], bytemuck::cast_slice::<_, u8>(&want));
    assert_eq!(hex::encode(tape.sha.clone().finalize()), digest(&got));
    tape.file.write_all_at(&[0xff], 4)?;
    assert!(tape
        .repeat(12, expected, &mut [0; 5])
        .unwrap_err()
        .to_string()
        .contains("changed shared capture prefix"));
    Ok(())
}
