use super::*;
use std::{fs, time::SystemTime};

fn by_age(entries: &[Entry]) -> Vec<u8> {
    vec![2; entries.len()]
}

#[test]
fn authenticates_with_an_independent_key_not_a_payload_checksum() -> Result<()> {
    // RFC 4231 case 1, zero-padded to our fixed key length.
    let mut key = [0; 32];
    key[..20].fill(0x0b);
    let mut mac = Mac::new(&key);
    let mut file = tempfile::tempfile()?;
    mac.write(&mut file, b"Hi ")?;
    mac.write(&mut file, b"There")?;
    assert_eq!(
        hex::encode(mac.tag()),
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    );
    Ok(())
}

#[test]
fn interrupted_and_over_quota_writes_preserve_committed_files() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("inkling2-loop-g3-v1");
    let archive = Archive::open(root.path(), 11, [1; 32])?;
    assert!(archive
        .0
        .publish(6, |_| false, by_age, |file| Ok(file.write_all(b"parent")?))?
        .is_some());
    assert!(archive
        .0
        .publish(
            12,
            |_| false,
            by_age,
            |_| panic!("image over budget before payload")
        )
        .is_err());
    assert!(archive
        .0
        .publish(
            5,
            |_| false,
            by_age,
            |file| {
                file.write_all(b"ab")?;
                anyhow::bail!("interrupted")
            }
        )
        .is_err());
    assert_eq!(fs::read(path.join("0.k1"))?, b"parent");
    assert!(!path.join(PENDING).exists());
    drop(archive);
    fs::write(path.join(PENDING), b"torn")?;
    let archive = Archive::open(root.path(), 11, [1; 32])?;
    assert!(archive
        .0
        .publish(5, |_| false, by_age, |file| Ok(file.write_all(b"child")?))?
        .is_some());
    assert_eq!(fs::read(path.join("0.k1"))?, b"parent");
    assert_eq!(fs::read(path.join("1.k1"))?, b"child");
    assert!(archive
        .0
        .publish(
            6,
            |_| true,
            by_age,
            |_| panic!("protected replacement exceeds write peak")
        )?
        .is_none());
    File::options()
        .write(true)
        .open(path.join("0.k1"))?
        .set_modified(SystemTime::UNIX_EPOCH)?;
    assert!(archive
        .0
        .publish(5, |_| false, by_age, |file| Ok(file.write_all(b"newer")?))?
        .is_some());
    assert_eq!(fs::read(path.join("0.k1"))?, b"newer");
    assert_eq!(fs::read(path.join("1.k1"))?, b"child");
    assert_eq!(archive.0.entries()?.len(), 2);
    Ok(())
}

#[test]
fn live_receipt_expires_on_replacement_damage_or_eviction() -> Result<()> {
    let root = tempfile::tempdir()?;
    let archive = Archive::open(root.path(), 64, [1; 32])?;
    let peer = archive.clone();
    let publish = |archive: &Archive| -> Result<Publication> {
        archive
            .0
            .publish(5, |_| true, by_age, |file| Ok(file.write_all(b"frame")?))?
            .context("missing publication")
    };
    let first = publish(&archive)?;
    assert!(archive.current(&first));
    let replacement = publish(&peer)?;
    assert!(!archive.current(&first));
    assert!(archive.current(&replacement));
    let path = root
        .path()
        .join("inkling2-loop-g3-v1")
        .join(&replacement.name);
    fs::write(&path, b"wrong")?;
    File::options()
        .write(true)
        .open(&path)?
        .set_modified(SystemTime::UNIX_EPOCH)?;
    assert!(!archive.current(&replacement));
    let repaired = publish(&archive)?;
    fs::remove_file(path)?;
    assert!(!archive.current(&repaired));
    Ok(())
}

#[test]
fn spill_names_do_not_follow_links() -> Result<()> {
    let root = tempfile::tempdir()?;
    let archive = Archive::open(root.path(), 64, [1; 32])?;
    let other = root.path().join("unrelated");
    fs::write(&other, b"intact")?;
    std::os::unix::fs::symlink(&other, root.path().join("inkling2-loop-g3-v1").join("0.k1"))?;
    assert!(archive
        .0
        .publish(5, |_| false, by_age, |file| Ok(file.write_all(b"child")?))
        .is_err());
    assert_eq!(fs::read(other)?, b"intact");
    Ok(())
}
