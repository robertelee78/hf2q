//! Exercise actual target publication with small deterministic BF16 inputs.
//! Projection quality and image decoding are separate V1/V2 controls.
use super::*;
use crate::{
    core::inkling_encoding::END as CLOSE, inference::models::inkling2_loop::forward::Trace,
};
use std::{os::unix::fs::MetadataExt, task::Poll};

fn fill(turn: &mut Turn<'_, '_>, ids: &[u32], images: &[ProjectedSpan]) -> Result<()> {
    for span in images {
        for &id in &ids[turn.target.position()..span.start] {
            turn.target.token(id)?;
        }
        turn.before_image()?;
        for row in span.rows.chunks_exact(WIDTH) {
            turn.target.begin_image_row(row, false)?;
            let step = turn
                .target
                .run(&mut Trace::default(), usize::MAX, None, Target::head)?;
            assert!(matches!(step.result, Poll::Ready(None)));
        }
    }
    turn.prefill(&ids[turn.target.position()..])?;
    turn.retain(ids)
}

pub(super) fn exercise(e: &mut Evidence, t: &mut Target<'_>) -> Result<()> {
    let before = t.state.pool.available.get();
    let root = e.root.join("media");
    let ids = [7, 11, IMAGE, PATCH, PATCH, CLOSE, 19, IMAGE, PATCH, CLOSE];
    let text = &ids[..2];
    let span = |start, n: usize, value, digest| ProjectedSpan {
        start,
        rows: vec![value; n * WIDTH].into(),
        digest: [digest; 32],
        identity: t.identity().to_owned(),
    };
    let images = [span(3, 2, 0.125, 1), span(8, 1, -0.25, 2)];
    let session = Some("ink");
    let mut owner = Recovery::new(t)?;
    owner.attach(Archive::open(&root, DISK, TEST_KEY)?);
    let mut turn = owner.resume(t, session, text)?;
    turn.prefill(text)?;
    turn.retain(text)?;
    assert!(turn.finish(&[])?.persisted);
    let mut turn = owner.resume_media(t, session, &ids, &images)?;
    assert_eq!(turn.cached(), text.len());
    turn.target.token(IMAGE)?;
    turn.before_image()?;
    turn.target
        .begin_image_row(&images[0].rows[..WIDTH], false)?;
    turn.target.cancel_row()?;
    drop(turn);
    let mut turn = owner.resume_media(t, session, &ids, &images)?;
    assert_eq!(
        (turn.receipt.source, turn.cached()),
        (Source::Ancestor, text.len())
    );
    fill(&mut turn, &ids, &images)?;
    let expected = state(turn.target, |_| {})?;
    let committed = turn.finish(&[])?;
    assert!(committed.persisted && committed.retained_bytes <= owner.quota);
    let mut more = ids.to_vec();
    more.push(23);
    assert_eq!(owner.rank_media(t, session, &more, &images).0, ids.len());
    let mut changed = images.clone();
    changed[1].digest[0] ^= 1;
    assert_eq!(owner.rank_media(t, session, &more, &changed).0, text.len());
    assert_eq!(owner.rank_media(t, Some("peer"), &more, &images).0, 0);
    // With ample replacement budget, displacement must not rewrite the
    // already durable image. A fresh owner below still authenticates it.
    let image = root.join("inkling2-loop-g3-v1/1.k1");
    let published = fs::metadata(&image)?;
    let displaced = owner.resume(t, Some("peer"), text)?;
    assert!(displaced.receipt().spilled);
    assert_eq!(fs::metadata(&image)?.ino(), published.ino());
    drop(displaced);
    drop(owner);

    let mut reopened = Recovery::new(t)?;
    reopened.attach(Archive::open(&root, DISK, TEST_KEY)?);
    assert_eq!(
        reopened
            .resume_media(t, Some("peer"), &more, &images)?
            .cached(),
        0
    );
    let fork = reopened.resume_media(t, session, &more, &changed)?;
    assert_eq!(
        (fork.receipt.source, fork.cached()),
        (Source::Disk, text.len())
    );
    drop(fork);
    let mut repeat = reopened.resume_media(t, session, &ids, &images)?;
    assert_eq!(
        (repeat.receipt.source, repeat.cached()),
        (Source::Disk, ids.len() - 1)
    );
    repeat.prefill(&[CLOSE])?;
    assert_eq!(state(repeat.target, |_| {})?, expected);
    repeat.retain(&ids)?;
    e.log(json!({"stage":"image_repeat","receipt":repeat.receipt(),"commit":committed}))?;
    drop(repeat);
    drop(reopened);

    // A first-turn image has no earlier committed text parent. Its marker
    // anchor must itself be cancellable, and undoable if the marker moves.
    let mut owner = Recovery::new(t)?;
    let mut cancelled = owner.resume_media(t, session, &ids, &images)?;
    cancelled.target.prefill(&ids[..3])?;
    cancelled.before_image()?;
    drop(cancelled);
    assert_eq!(t.state.pool.available.get(), before);
    let mut initial = owner.resume_media(t, session, &ids, &images)?;
    assert_eq!(initial.cached(), 0);
    fill(&mut initial, &ids, &images)?;
    let committed = initial.finish(&[])?;
    assert_eq!(committed.anchor, images[0].start);
    let mut shifted = ids.to_vec();
    shifted.insert(2, 13);
    for image in &mut changed {
        image.start += 1;
    }
    // Cancel before the first divergent write: even the old marker's global
    // row is now beyond the live cursor and must not be borrowed on retry.
    let fork = owner.resume_media(t, session, &shifted, &changed)?;
    assert_eq!(fork.cached(), text.len());
    drop(fork);
    let retry = owner.resume_media(t, session, &ids, &images)?;
    assert_eq!(retry.cached(), text.len());
    drop(retry);
    for cancel in [true, false] {
        let mut fork = owner.resume_media(t, session, &shifted, &changed)?;
        assert_eq!(
            (fork.receipt.source, fork.cached()),
            (Source::Ancestor, text.len())
        );
        assert!(fork.receipt.preserved);
        assert_eq!(
            fork.target.prefix_key(),
            text.iter().copied().fold(fork.target.state.origin, extend)
        );
        fill(&mut fork, &shifted, &changed)?;
        if cancel {
            drop(fork);
        } else {
            let commit = fork.finish(&[])?;
            assert_eq!(commit.anchor, text.len());
            assert!(commit.retained_bytes <= owner.quota);
        }
        assert_eq!(t.state.pool.available.get(), before - 1);
        assert_eq!(owner.rank_media(t, session, &ids, &images).0, text.len());
        let mut retry = owner.resume_media(t, session, &ids, &images)?;
        assert_eq!(
            (retry.receipt.source, retry.cached()),
            (Source::Ancestor, text.len())
        );
        fill(&mut retry, &ids, &images)?;
        assert_eq!(state(retry.target, |_| {})?, expected);
        drop(retry);
    }
    drop(owner);
    assert_eq!(t.state.pool.available.get(), before);

    // At four text rows the marker overwrites a live cell in every conv
    // ring. A cancelled replacement must undo it again on the next rewind.
    let ids = [7, 11, 13, 17, IMAGE, PATCH, CLOSE];
    let mut image = images[1].clone();
    image.start = 5;
    let spans = std::slice::from_ref(&image);
    let mut owner = Recovery::new(t)?;
    let mut original = owner.resume_media(t, session, &ids, spans)?;
    original.prefill(&ids[..4])?;
    let prefix = state(original.target, |_| {})?;
    fill(&mut original, &ids, spans)?;
    original.finish(&[])?;
    let mut fork = owner.resume(t, session, &[7, 11, 13, 17, 19])?;
    assert_eq!(fork.cached(), 4);
    fork.prefill(&[19])?;
    drop(fork);
    let retry = owner.resume_media(t, session, &ids, spans)?;
    assert_eq!(retry.cached(), 4);
    assert_eq!(state(retry.target, |_| {})?, prefix);
    drop(retry);
    drop(owner);
    durable_cue(e, t, spans)
}

/// The prompt ends on the first row after a local KV wrap. Saving the live
/// cue instead would make the original request too short for a disk hit.
fn durable_cue(e: &mut Evidence, t: &mut Target<'_>, spans: &[ProjectedSpan]) -> Result<()> {
    use crate::core::inkling_encoding::{ASSISTANT, TEXT, THINK};
    let root = e.root.join("media-cue");
    let session = Some("media-cue");
    let mut ids = vec![7, 11, 13, 17, IMAGE, PATCH, CLOSE];
    let reply = [ASSISTANT, THINK, CLOSE, ASSISTANT, TEXT, 11, CLOSE];
    let mut owner = Recovery::new(t)?;
    owner.attach(Archive::open(&root, DISK, TEST_KEY)?);
    // Leave room for the established cue but not both journals. The new
    // optional capture must yield first, and a cancelled turn writes nothing.
    let quota = owner.quota;
    let mut short = owner.resume_media(t, session, &ids, spans)?;
    fill(&mut short, &ids, spans)?;
    let free = short
        .owner
        .payload_quota(short.target, short.media.capacity())
        - short.anchor.as_ref().unwrap().bytes();
    // At seven rows only conv cells wrap. The cue needs four such rows
    // and one last-logit undo, the prompt journal one more.
    let row = size_of_val(short.target.state.undo.as_slice());
    let both = image::charge(short.target, 5 * row)? + image::charge(short.target, row)?;
    short.owner.quota -= free - (both - 1);
    short.retain_prompt_undo()?;
    assert!(short.pending.as_ref().unwrap().prompt_undo.is_some());
    short.token(ASSISTANT)?;
    short.retain_cue(12)?;
    let pending = short.pending.as_ref().unwrap();
    assert!(pending.cue.is_some() && pending.prompt_undo.is_none());
    drop(short);
    assert_eq!(fs::read_dir(root.join("inkling2-loop-g3-v1"))?.count(), 0);
    owner.quota = quota;
    ids.resize(1025, 19);
    let mut turn = owner.resume_media(t, session, &ids, spans)?;
    fill(&mut turn, &ids, spans)?;
    let prompt = state(turn.target, |_| {})?;
    let undo = turn.target.state.undo.clone();
    turn.retain_prompt_undo()?;
    turn.token(ASSISTANT)?;
    let cue = state(turn.target, |_| {})?;
    turn.retain_cue(12)?;
    for &id in &reply[1..] {
        turn.token(id)?;
    }
    let commit = turn.finish(&reply)?;
    assert!(commit.persisted && commit.retained_bytes <= owner.quota);
    assert_eq!(state(t, |_| {})?, cue);
    let mut append = ids.clone();
    append.extend([ASSISTANT, TEXT, 11, CLOSE]);
    assert_eq!(
        owner.rank_media(t, session, &append, spans).0,
        ids.len() + 1
    );
    drop(owner);

    let mut reopened = Recovery::new(t)?;
    reopened.attach(Archive::open(&root, DISK, TEST_KEY)?);
    let mut repeat = reopened.resume_media(t, session, &ids, spans)?;
    assert_eq!(
        (repeat.receipt.source, repeat.cached()),
        (Source::Disk, ids.len() - 1)
    );
    repeat.prefill(&ids[repeat.cached()..])?;
    assert_eq!(state(repeat.target, |_| {})?, prompt);
    assert_eq!(repeat.target.state.undo, undo);
    repeat.retain(&ids)?;
    e.log(
        json!({"stage":"image_cue_repeat","receipt":repeat.receipt(),"commit":commit,
        "prompt":hex::encode(prompt),"live":hex::encode(cue)}),
    )?;
    Ok(())
}
