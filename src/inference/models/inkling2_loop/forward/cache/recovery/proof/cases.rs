use super::*;
use std::io::{Seek, SeekFrom};

fn alter(field: &mut Value) {
    match field {
        Value::Null => *field = Value::Bool(true),
        Value::String(s) => s.replace_range(..1, if s.starts_with('x') { "y" } else { "x" }),
        Value::Array(v) => alter(&mut v[0]),
        Value::Number(n) => *field = json!(n.as_u64().unwrap() + 1),
        _ => panic!("unexpected profile field {field}"),
    }
}

pub(super) fn negative_images(e: &mut Evidence, t: &mut Target<'_>) -> Result<()> {
    // Use a real, short frame for every hostile-control cell. Even a *valid*
    // MAC from a differently configured writer must not authorize a restore.
    let ids = [7, 11];
    t.token(ids[0])?;
    let owner = Recovery::new(t)?;
    let quota = owner.payload_quota(t, 0);
    let input = Prefix {
        ids: &ids,
        media: &[],
    };
    let seed = input.through(1).unwrap();
    let session = Namespace::Named(Hash::from(Sha256::digest(b"original")));
    let expected = state(t, |_| {})?;
    let profile: Value = serde_json::from_slice(&owner.identity)?;
    let before = t.state.pool.available.get();
    for name in profile.as_object().unwrap().keys() {
        let mut forged = profile.clone();
        alter(&mut forged[name.as_str()]);
        let bytes = serde_json::to_vec(&forged)?;
        assert_eq!(bytes.len(), owner.identity.len());
        let dir = e.root.join(format!("forged-{name}"));
        let a = Archive::open(&dir, DISK, TEST_KEY)?;
        assert!(a.save(t, &bytes, session, seed, Snapshot::Live)?.is_some());
        let rejected = a
            .find(t, &owner.identity, session, input, quota, 0)?
            .is_none();
        e.log(json!({"stage":"authenticated_incompatible","field":name,"rejected":rejected}))?;
        assert!(rejected, "accepted incompatible {name}");
        assert_eq!(t.state.pool.available.get(), before);
    }
    let dir = e.root.join("damage");
    let archive = Archive::open(&dir, DISK, TEST_KEY)?;
    assert!(archive
        .save(t, &owner.identity, session, seed, Snapshot::Live)?
        .is_some());
    assert!(archive
        .find(t, &owner.identity, session, input, quota, 0)?
        .is_some());
    for (name, control, prompt, budget) in [
        ("conversation", Namespace::Named([8; 32]), ids, quota),
        ("changed_prefix", session, [8, 11], quota),
        ("insufficient_quota", session, ids, 1),
    ] {
        let candidate = Prefix {
            ids: &prompt,
            ..input
        };
        let rejected = archive
            .find(t, &owner.identity, control, candidate, budget, 0)?
            .is_none();
        e.log(json!({"stage":name,"rejected":rejected,"prompt":prompt}))?;
        assert!(rejected);
    }
    drop(archive);
    let foreign = Archive::open(&dir, DISK, [0x42; 32])?;
    assert!(foreign
        .find(t, &owner.identity, session, input, quota, 0)?
        .is_none());
    drop(foreign);
    let archive = Archive::open(&dir, DISK, TEST_KEY)?;
    let file = dir.join("inkling2-loop-g3-v1/0.k1");
    for _ in 0..4 {
        assert!(archive
            .save(t, &owner.identity, session, seed, Snapshot::Live)?
            .is_some());
    }
    assert_eq!(fs::read_dir(file.parent().unwrap())?.count(), 1);
    let original = fs::read(&file)?;
    let len = original.len();
    let mut out = File::options().write(true).open(&file)?;
    // Even a correctly signed file with the expected chain key and a
    // different embedded ledger must not be trusted over the rendered IDs.
    let mut forged = original.clone();
    forged[16 + owner.identity.len() + 64] ^= 1;
    archive::resign_fixture(&mut forged, &TEST_KEY);
    out.write_all(&forged)?;
    assert!(archive
        .find(t, &owner.identity, session, input, quota, 0)?
        .is_none());
    e.log(json!({"stage":"signed_wrong_ledger","ids":ids,"rejected":true}))?;
    out.rewind()?;
    out.write_all(&original)?;
    for (name, offset) in [
        ("header", 10),
        ("id", 16 + owner.identity.len() + 64),
        ("payload", len / 2),
        ("trailer", len - 1),
    ] {
        out.seek(SeekFrom::Start(offset as u64))?;
        out.write_all(&[original[offset] ^ 1])?;
        let rejected = archive
            .find(t, &owner.identity, session, input, quota, 0)?
            .is_none();
        e.log(json!({"stage":"corrupt","part":name,"byte":offset,"rejected":rejected}))?;
        assert!(rejected);
        out.seek(SeekFrom::Start(offset as u64))?;
        out.write_all(&original[offset..=offset])?;
        assert_eq!(t.state.pool.available.get(), before);
    }
    out.set_len((len - 33) as u64)?;
    drop(out);
    assert!(archive
        .find(t, &owner.identity, session, input, quota, 0)?
        .is_none());
    assert_eq!(state(t, |_| {})?, expected);
    let mut owner = owner;
    owner.attach(archive);
    let mut turn = owner.resume(t, Some("original"), &ids)?;
    assert_eq!((turn.receipt().source, turn.cached()), (Source::Cold, 0));
    let row = turn.prefill(&ids)?;
    e.row("after-partial", turn.target, &row)?;
    turn.retain(&ids)?;
    assert!(turn.finish(&[])?.persisted);
    let more = [7, 11, 13];
    let mut next = owner.resume(t, Some("original"), &more)?;
    assert_eq!(next.cached(), ids.len());
    let row = next.prefill(&more[ids.len()..])?;
    e.row("future-suffix", next.target, &row)?;
    e.log(json!({"stage":"partial-recovery","receipt":next.receipt(),"ids":more}))?;
    Ok(())
}

// The cue wraps the 1024-row local ring. Every later feedback row evicts
// live keys/values and the reply laps all four convolution rings.
pub(super) fn empty_frame(
    e: &mut Evidence,
    owner: &mut Recovery,
    t: &mut Target<'_>,
    prompt: &[u32],
) -> Result<()> {
    use crate::core::inkling_encoding::{ASSISTANT, END as CLOSE, TEXT, THINK};
    let reply = [ASSISTANT, THINK, CLOSE, ASSISTANT, TEXT, 19, CLOSE];
    let available = t.state.pool.available.get();
    for cancel in [true, false] {
        let mut turn = owner.resume(t, Some("cedar"), prompt)?;
        assert_eq!(turn.cached(), prompt.len() - 1);
        turn.prefill(&prompt[turn.cached()..])?;
        turn.retain(prompt)?;
        turn.retain_prompt_undo()?;
        turn.token(ASSISTANT)?;
        let before = state(turn.target, |_| {})?;
        let undo = turn.target.state.undo.clone();
        let previous = turn.target.state.previous;
        assert!(cue::Cue::capture(turn.target, prompt.len() + 12, 1)?.is_none());
        turn.retain_cue(12)?;
        assert!(turn.pending.as_ref().unwrap().cue.is_some());
        for &id in &reply[1..] {
            turn.token(id)?;
        }
        if cancel {
            drop(turn);
            assert_eq!(
                owner.rank_media(t, Some("cedar"), prompt, &[]).0,
                prompt.len() - 1
            );
            continue;
        }
        let commit = turn.finish(&reply)?;
        assert_eq!((commit.cursor, commit.anchor), (prompt.len() + 1, PRIME));
        assert_eq!(state(t, |_| {})?, before);
        assert_eq!(t.state.previous, previous);
        assert_eq!(t.state.undo, undo);
        assert_eq!(t.state.pool.available.get(), available);
        let mut echoed = prompt.to_vec();
        echoed.extend([ASSISTANT, TEXT, 19, CLOSE, EOS]);
        let next = owner.resume(t, Some("cedar"), &echoed)?;
        assert_eq!(
            (next.receipt().source, next.cached()),
            (Source::Live, commit.cursor)
        );
        e.log(
            json!({"stage":"empty_frame_wrap","commit":commit,"receipt":next.receipt(),
            "cue_state":hex::encode(before),"feedback":reply,"echo":&echoed[prompt.len()..]}),
        )?;
    }
    Ok(())
}

fn render(tok: &InklingTokenizer, messages: Value) -> Result<Vec<u32>> {
    let request = json!({"messages":messages,"reasoning_effort":"high"});
    Ok(tok
        .render(&serde_json::from_str(&request.to_string())?, &[])?
        .ids)
}

pub(super) fn bridges(
    e: &mut Evidence,
    tok: &InklingTokenizer,
    t: &mut Target<'_>,
    reference: &mut Target<'_>,
) -> Result<()> {
    let ask = json!({"role":"user","content":"1+1?"});
    let answer = json!({"role":"assistant","reasoning_content":"add","content":"2"});
    let visible = json!({"role":"assistant","content":"2"});
    let title = json!({"role":"user","content":"Title?"});
    let next = json!({"role":"user","content":"+1?"});
    let prompt = render(tok, json!([ask]))?;
    let echoed = render(tok, json!([ask, answer]))?;
    let generated = &echoed[prompt.len()..];
    assert_eq!(generated.last(), Some(&EOS));
    let prediction = render(tok, json!([ask, answer, title]))?;
    let real = render(tok, json!([ask, visible, next]))?;
    e.log(
        json!({"stage":"bridge_input","prompt":prompt,"teacher_forced":generated,
        "prediction":prediction,"omitted":real}),
    )?;
    let before = t.state.pool.available.get();
    let mut disabled = Recovery::with_quota(t, 1)?;
    let mut no_room = disabled.resume(t, Some("one"), &prompt)?;
    no_room.prefill(&prompt)?;
    no_room.retain(&prompt)?;
    assert_eq!(no_room.finish(&[])?.retained_bytes, 0);
    assert_eq!(t.state.pool.available.get(), before);
    let mut owner = Recovery::new(t)?;
    owner.attach(Archive::open(&e.root.join("refused"), 1, TEST_KEY)?);
    // An authentic prompt followed by a forged ledger must not publish.
    let mut cancelled = owner.resume(t, Some("one"), &prompt)?;
    cancelled.prefill(&prompt)?;
    assert!(cancelled.retain(&prompt[..prompt.len() - 1]).is_err());
    cancelled.retain(&prompt)?;
    assert!(cancelled.retain(&prompt).is_err());
    assert_eq!(cancelled.target.state.pool.available.get(), before - 1);
    cancelled.token(generated[0])?;
    assert!(cancelled.finish(&[7]).is_err());
    assert_eq!(t.state.pool.available.get(), before);
    let mut first = owner.resume(t, Some("one"), &prompt)?;
    assert_eq!(first.cached(), 0);
    first.prefill(&prompt)?;
    first.retain(&prompt)?;
    for &id in &generated[..generated.len() - 1] {
        first.token(id)?;
    }
    let committed = first.finish(generated)?;
    assert_eq!(committed.anchor, prompt.len());
    assert!(!committed.persisted);
    assert_eq!(t.state.pool.available.get(), before - 1);
    let with_image = json!({"reasoning_effort":"high","messages":[ask,answer,
        {"role":"user","content":[{"type":"image"}]}]});
    let inserted = tok.render(
        &serde_json::from_str(&with_image.to_string())?,
        &[crate::core::inkling_encoding::ImageSize {
            width: 80,
            height: 40,
        }],
    )?;
    assert!(owner.resume(t, Some("one"), &inserted.ids).is_err());
    e.log(json!({"stage":"unbound_image","ids":inserted.ids,"rejected":true}))?;
    for id in [IMAGE, PATCH] {
        let mut image = prediction.clone();
        image.push(id);
        assert!(owner.resume(t, Some("one"), &image).is_err());
    }
    assert_eq!(
        owner.rank_media(t, Some("one"), &prediction, &[]),
        (echoed.len() - 1, false)
    );
    for session in [None, Some("other")] {
        assert_eq!(owner.rank_media(t, session, &prediction, &[]), (0, false));
    }
    let mut branch = owner.resume(t, Some("one"), &prediction)?;
    e.log(json!({"stage":"echoed_prediction","receipt":branch.receipt()}))?;
    assert_eq!(
        (branch.receipt().source, branch.cached()),
        (Source::Live, echoed.len() - 1)
    );
    branch.prefill(&prediction[branch.cached()..])?;
    branch.retain(&prediction)?;
    assert!(branch.receipt().preserved);
    assert_eq!(branch.finish(&[])?.anchor, prompt.len());
    // A shared assistant cue after P must not evict P, either on cancel or
    // when the new answer successfully publishes and the spill is refused.
    let mut cancelled = owner.resume(t, Some("one"), &real)?;
    assert_eq!(cancelled.receipt().source, Source::Ancestor);
    assert_eq!(cancelled.receipt().live_lcp, prompt.len() + 1);
    cancelled.prefill(&real[cancelled.cached()..])?;
    cancelled.retain(&real)?;
    cancelled.token(generated[0])?;
    drop(cancelled);
    assert_eq!(t.state.pool.available.get(), before - 1);
    let mut main = owner.resume(t, Some("one"), &real)?;
    assert_eq!(
        (main.receipt().source, main.cached()),
        (Source::Ancestor, prompt.len())
    );
    e.log(json!({"stage":"omitted_after_cancel","receipt":main.receipt()}))?;
    let actual = main.prefill(&real[main.cached()..])?;
    let observed = e.row("omitted-cached", main.target, &actual)?;
    main.retain(&real)?;
    assert_eq!(main.finish(&[])?.anchor, prompt.len());
    reference.reset()?;
    reference.prefill(&prompt)?;
    let row = reference.prefill(&real[prompt.len()..])?;
    assert_eq!(observed, e.row("omitted-cold", reference, &row)?);
    assert_eq!(
        owner.rank_media(t, Some("one"), &prediction, &[]).0,
        prompt.len()
    );
    let returning = owner.resume(t, Some("one"), &prediction)?;
    assert_eq!(returning.cached(), prompt.len());
    drop(returning);
    let mut equal = owner.resume(t, Some("one"), &prompt)?;
    assert_eq!(equal.cached(), prompt.len() - 1);
    let row = equal.prefill(&prompt[equal.cached()..])?;
    e.row("equal-last-logit", equal.target, &row)?;
    equal.retain(&prompt)?;
    equal.finish(&[])?;
    assert_eq!(
        owner.rank_media(t, Some("one"), &prompt, &[]).0,
        prompt.len() - 1
    );
    let isolated = owner.resume(t, Some("other"), &prediction)?;
    assert_eq!(isolated.cached(), 0);
    drop(isolated);
    assert_eq!(t.state.pool.available.get(), before);
    // Admitted spill: a successful divergent child may promote, but return
    // must find the *longer* displaced live state, not the shorter parent.
    owner.attach(Archive::open(&e.root.join("displaced"), DISK, TEST_KEY)?);
    let mut prime = owner.resume(t, Some("one"), &prompt)?;
    prime.prefill(&prompt)?;
    prime.retain(&prompt)?;
    for &id in &generated[..generated.len() - 1] {
        prime.token(id)?;
    }
    assert!(prime.finish(generated)?.persisted);
    let mut fork = owner.resume(t, Some("one"), &real)?;
    assert!(fork.receipt().spilled);
    e.log(json!({"stage":"fork_spill","receipt":fork.receipt()}))?;
    fork.prefill(&real[fork.cached()..])?;
    fork.retain(&real)?;
    assert_eq!(fork.finish(&[])?.anchor, real.len());
    let mut returning = owner.resume(t, Some("one"), &prediction)?;
    assert_eq!(
        (returning.receipt().source, returning.cached()),
        (Source::Disk, echoed.len() - 1)
    );
    e.log(json!({"stage":"return_spill","receipt":returning.receipt()}))?;
    let row = returning.prefill(&prediction[returning.cached()..])?;
    e.row("restored-echo", returning.target, &row)?;
    Ok(())
}
