use super::*;

#[test]
fn exact_padding_and_request_wide_binary_limits() {
    for (s, n) in [("AA==", 1), ("/w==", 1), ("AA8=", 2), ("A+//", 3)] {
        assert_eq!(binary_len(s), Ok(n));
    }
    for s in [
        "",
        "YQ",
        "YWJ=",
        "YR==",
        "YQ=+",
        "A===",
        "AAAA\nAAA",
        "abc-",
        "http://x?",
        "====",
    ] {
        assert_eq!(binary_len(s), Err(Refusal::Invalid), "{s:?}");
    }
    let mut sizes = Sizes::default();
    // One over and exactly at the limit differ by a single padding byte.
    let mut four = "AAAA".repeat((4 << 20) / 3) + "AAA=";
    assert_eq!(sizes.add(&four), Err(Refusal::Limit));
    four.replace_range(four.len() - 2.., "==");
    assert_eq!(sizes.add(&four), Ok(4 << 20));
    let mut mib = "AAAA".repeat((1 << 20) / 3) + "AAA=";
    assert_eq!(sizes.add(&mib), Err(Refusal::Limit));
    mib.replace_range(mib.len() - 2.., "==");
    assert_eq!(sizes.add(&mib), Ok(1 << 20));
    let mut small = Inputs::default();
    small.push("AAAA").unwrap();
    small.push("AAAA").unwrap();
    assert_eq!(small.push("AAAA"), Err(Refusal::Limit));
}

#[test]
fn source_clock_and_processor_caps_are_aggregate() {
    let m = Metadata {
        width: 1024,
        height: 1024,
        coded_width: 1024,
        coded_height: 1024,
        count: 24,
        timescale: 2,
        duration: 1,
    };
    let mut b = Budget::default();
    b.source(m).unwrap();
    b.processor(Grid {
        temporal: 12,
        height: 64,
        width: 64,
    })
    .unwrap();
    assert_eq!(
        b.staging(
            8192,
            &Sizes {
                count: 1,
                bytes: 1024
            }
        ),
        Ok(489_967_168)
    );
    assert_eq!(
        b.processor(Grid {
            temporal: 1,
            height: 2,
            width: 2
        }),
        Err(Refusal::Limit)
    );
    let mut b = Budget::default();
    b.processor(Grid {
        temporal: 61,
        height: 2,
        width: 2,
    })
    .unwrap();
    assert_eq!(
        b.processor(Grid {
            temporal: 1,
            height: 2,
            width: 2
        }),
        Err(Refusal::Limit)
    );
    let m = Metadata {
        count: 900,
        width: 64,
        height: 64,
        coded_width: 64,
        coded_height: 64,
        timescale: 30,
        duration: 1,
        ..m
    };
    for (d, expected) in [(1000, Ok(())), (1001, Err(Refusal::Limit))] {
        let mut b = Budget::default();
        b.source(m).unwrap();
        assert_eq!(
            b.source(Metadata {
                timescale: 30000,
                duration: d,
                ..m
            }),
            expected
        );
    }
    let mut b = Budget::default();
    b.source(m).unwrap();
    assert_eq!(
        b.source(Metadata {
            count: 901,
            timescale: 60,
            ..m
        }),
        Err(Refusal::Limit)
    );
    let mut b = Budget::default();
    let large = Metadata {
        coded_width: 640,
        coded_height: 480,
        ..m
    };
    b.source(large).unwrap();
    assert_eq!(
        b.source(Metadata {
            count: 100,
            ..large
        }),
        Err(Refusal::Limit)
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "HF2Q_QWEN4_WIRE_DIR: corrected ADR-069 B1 processor fixtures"]
fn cancel_and_release_private_backing_on_every_exit() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use std::{
        fs,
        os::unix::fs::PermissionsExt,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };
    let root = PathBuf::from(std::env::var_os("HF2Q_QWEN4_WIRE_DIR").unwrap());
    let bytes = fs::read(root.join("video-0-1.mp4")).unwrap();
    let data = STANDARD.encode(&bytes);
    let input = || {
        let mut i = Inputs::default();
        i.push(&data).unwrap();
        i
    };
    assert_eq!(
        inspect(data.len(), input(), &|| true).err(),
        Some((0, Refusal::Cancelled))
    );
    let mut bad = input();
    bad.push("AAAA").unwrap();
    assert_eq!(
        inspect(data.len() + 4, bad, &|| false).err(),
        Some((1, Refusal::Invalid))
    );
    let batch = inspect(data.len(), input(), &|| false).unwrap();
    let clip = &batch.clips[0];
    let path = clip.file.path().to_owned();
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(
        path.parent()
            .unwrap()
            .metadata()
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    let count = AtomicUsize::new(0);
    assert_eq!(
        clip.decode(&|| count.fetch_add(1, Ordering::Relaxed) >= 24)
            .err(),
        Some(Refusal::Cancelled)
    );
    assert_eq!(clip.decode(&|| false).unwrap().tokens(), 256);
    drop(batch);
    assert!(!path.parent().unwrap().exists());
}
