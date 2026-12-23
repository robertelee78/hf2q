use super::*;
use std::{
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

fn extend(cache: &mut Cache, end: usize, value: u8) -> Result<()> {
    let rows: Vec<_> = (cache.progress().target.physical..end)
        .map(|i| token(i as u32))
        .collect();
    for group in rows.chunks(32) {
        append(cache, group, &[], value)?;
    }
    Ok(())
}
fn ids(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| token(i).id).collect()
}
fn files(dir: &Path, suffix: &str) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir.join("qwen4-g4-v1"))? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == suffix) {
            paths.push(p);
        }
    }
    paths.sort();
    Ok(paths)
}

#[test]
fn disk_preserves_every_plane_through_append_and_cross_page_rewind() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir()?;
    let plan = tiny(&identity())?;
    let mut live = allocated(&plan, 2060)?;
    let mut prompt = Prompt::default();
    let mut older = Prompt::default();
    let limit = plan.prompt_bytes()?;
    extend(&mut live, 985, 0x21)?;
    older.save(&live, limit)?;
    let fork = live.snapshot(usize::MAX)?;
    extend(&mut live, 1112, 0x32)?;
    prompt.save(&live, limit)?;
    let repeated = live.snapshot(usize::MAX)?;
    extend(&mut live, 1117, 0x43)?;
    let turn = live.snapshot(usize::MAX)?;
    {
        let store = Archive::open(dir.path(), u64::MAX, [1; 32])?;
        let mut journal = store.journal();
        journal.save(&live, [&prompt, &older])?;
        assert!(Archive::open(dir.path(), u64::MAX, [1; 32]).is_err());
    }
    let page = files(dir.path(), "page")?.pop().unwrap();
    let inode = page.metadata()?.ino();
    let store = Archive::open(dir.path(), u64::MAX, [1; 32])?;
    let mut journal = store.journal();
    let mut loaded = allocated(&plan, 2060)?;
    let mut a = Prompt::default();
    let mut b = Prompt::default();
    assert!(journal.restore(&mut loaded, [&mut a, &mut b], &ids(1118), &[])?);
    assert_eq!(loaded.snapshot(usize::MAX)?.bytes, turn.bytes);
    extend(&mut loaded, 2048, 0x54)?;
    journal.save(&loaded, [&a, &b])?;
    assert_eq!(
        page.metadata()?.ino(),
        inode,
        "append rewrote a complete prefix page"
    );
    let exact = loaded.snapshot(usize::MAX)?;
    let mut replay = allocated(&plan, 2060)?;
    assert!(journal.restore(&mut replay, [&mut a, &mut b], &ids(2049), &[])?);
    assert_eq!(replay.snapshot(usize::MAX)?.bytes, exact.bytes);
    a.rewind_preserving(&mut replay, &mut b)?;
    assert_eq!(replay.snapshot(usize::MAX)?.bytes, repeated.bytes);
    b.rewind(&mut replay)?;
    assert_eq!(replay.snapshot(usize::MAX)?.bytes, fork.bytes);
    journal.retain(985);
    extend(&mut replay, 1025, 0x65)?;
    journal.save(&replay, [&a, &b])?;
    let mut changed = allocated(&plan, 2060)?;
    assert!(journal.restore(&mut changed, [&mut a, &mut b], &ids(1026), &[])?);
    assert_eq!(
        changed.snapshot(usize::MAX)?.bytes,
        replay.snapshot(usize::MAX)?.bytes
    );
    assert_eq!(a.rows(&changed), None);
    assert_eq!(b.rows(&changed), Some(985));
    Ok(())
}

#[test]
fn disk_rejects_untrusted_frame_or_wrong_plan_before_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let plan = tiny(&identity())?;
    let mut live = allocated(&plan, 1030)?;
    let mut a = Prompt::default();
    let mut b = Prompt::default();
    extend(&mut live, 1027, 0x35)?;
    a.save(&live, plan.prompt_bytes()?)?;
    extend(&mut live, 1029, 0x36)?;
    Archive::open(dir.path(), u64::MAX, [2; 32])?
        .journal()
        .save(&live, [&a, &b])?;
    let mut dst = allocated(&plan, 1030)?;
    let ticket = dst.ticket();
    let request = ids(1030);
    assert!(Archive::open(dir.path(), u64::MAX, [3; 32])?
        .journal()
        .restore(&mut dst, [&mut a, &mut b], &request, &[])
        .is_err());
    let mut journal = Archive::open(dir.path(), u64::MAX, [2; 32])?.journal();
    let mut other = identity();
    other.conversation = [7; 32];
    assert!(!journal.restore(
        &mut allocated(&tiny(&other)?, 1030)?,
        [&mut a, &mut b],
        &request,
        &[]
    )?);
    let mut edited = request.clone();
    edited[42] += 1;
    assert!(!journal.restore(&mut dst, [&mut a, &mut b], &edited, &[])?);
    assert!(!journal.restore(
        &mut allocated(&plan, 1027)?,
        [&mut a, &mut b],
        &request,
        &[]
    )?);
    let root = files(dir.path(), "root")?.pop().unwrap();
    let page = files(dir.path(), "page")?.pop().unwrap();
    for (path, where_) in [
        (&root, SeekFrom::Start(45)),
        (&root, SeekFrom::End(-1)),
        (&page, SeekFrom::End(-1)),
    ] {
        let mut file = fs::OpenOptions::new().read(true).write(true).open(path)?;
        let mut byte = [0];
        file.seek(where_)?;
        file.read_exact(&mut byte)?;
        file.seek(where_)?;
        file.write_all(&[byte[0] ^ 1])?;
        assert!(journal
            .restore(&mut dst, [&mut a, &mut b], &request, &[])
            .is_err());
        assert_eq!(ticket, dst.ticket());
        assert_eq!(dst.progress(), Progress::default());
        assert!(dst.read(Component::Recurrent(0))?.is_empty());
        assert_eq!(a.rows(&dst), None);
        assert_eq!(b.rows(&dst), None);
        file.seek(where_)?;
        file.write_all(&byte)?;
    }
    assert!(journal.restore(&mut dst, [&mut a, &mut b], &request, &[])?);
    assert_eq!(
        dst.snapshot(usize::MAX)?.bytes,
        live.snapshot(usize::MAX)?.bytes
    );
    Ok(())
}

#[test]
fn refused_first_save_leaves_every_existing_root_available_for_append() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir()?;
    let plan = tiny(&identity())?;
    let mut a = Prompt::default();
    let mut b = Prompt::default();
    let mut requests = Vec::new();
    {
        let store = Archive::open(dir.path(), u64::MAX, [4; 32])?;
        let mut lanes: Vec<_> = (0..4).map(|_| store.journal()).collect();
        for (i, lane) in lanes.iter_mut().enumerate() {
            let mut cache = allocated(&plan, 1026)?;
            let mut row = token(0);
            row.id += i as u32;
            let mut request = ids(1026);
            request[0] = row.id;
            requests.push(request);
            append(&mut cache, &[row], &[], 1)?;
            extend(&mut cache, 1024, 2)?;
            lane.save(&cache, [&a, &b])?;
        }
    }
    let roots = files(dir.path(), "root")?;
    let pages = files(dir.path(), "page")?;
    assert_eq!((roots.len(), pages.len()), (4, 4));
    let root = roots[0].metadata()?.len();
    let page = pages[0].metadata()?.len();
    let inodes = || {
        pages
            .iter()
            .map(|p| p.metadata().map(|m| m.ino()))
            .collect::<std::io::Result<Vec<_>>>()
    };
    let before = inodes()?;
    // Allow a new tail and several single-row appends, not another full page.
    let budget = 4 * (root + page) + root + page / 2;
    let store = Archive::open(dir.path(), budget, [4; 32])?;
    let mut refused = store.journal();
    let mut other = allocated(&plan, 1026)?;
    extend(&mut other, 1024, 3)?;
    assert!(refused.save(&other, [&a, &b]).is_err());
    for request in requests {
        let mut sibling = store.journal();
        let mut cache = allocated(&plan, 1026)?;
        assert!(sibling.restore(&mut cache, [&mut a, &mut b], &request, &[])?);
        extend(&mut cache, 1025, 4)?;
        sibling.save(&cache, [&a, &b])?;
    }
    assert_eq!(inodes()?, before);
    Ok(())
}

#[test]
fn four_roots_survive_reordering_and_peak_quota_refusal() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let plan = tiny(&identity())?;
    let mut a = Prompt::default();
    let mut b = Prompt::default();
    let mut expected = Vec::new();
    {
        let store = Archive::open(dir.path(), u64::MAX, [3; 32])?;
        let mut lanes: Vec<_> = (0..4).map(|_| store.journal()).collect();
        for (i, lane) in lanes.iter_mut().enumerate() {
            let mut c = allocated(&plan, 8)?;
            let mut row = token(0);
            row.id += i as u32;
            append(&mut c, &[row], &[], i as u8 + 1)?;
            lane.save(&c, [&a, &b])?;
            expected.push(c.snapshot(usize::MAX)?.key);
        }
    }
    let mut size = 0;
    for path in files(dir.path(), "root")? {
        size += path.metadata()?.len();
    }
    let store = Archive::open(dir.path(), size, [3; 32])?;
    let mut lanes: Vec<_> = (0..4).map(|_| store.journal()).collect();
    for (i, lane) in lanes.iter_mut().rev().enumerate() {
        let mut c = allocated(&plan, 8)?;
        let request = [token(0).id + i as u32, 12];
        assert!(lane.restore(&mut c, [&mut a, &mut b], &request, &[])?);
        assert_eq!(c.snapshot(usize::MAX)?.key, expected[i]);
        append(&mut c, &[token(1)], &[], 77)?;
        assert!(lane.save(&c, [&a, &b]).is_err());
        let mut cold = allocated(&plan, 8)?;
        assert!(lane.restore(&mut cold, [&mut a, &mut b], &request, &[])?);
        assert_eq!(cold.snapshot(usize::MAX)?.key, expected[i]);
    }
    Ok(())
}
