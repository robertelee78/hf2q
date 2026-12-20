use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn atom(tag: &Tag, parts: &[&[u8]]) -> Vec<u8> {
    let len = 8 + parts.iter().map(|part| part.len()).sum::<usize>();
    let mut bytes = (len as u32).to_be_bytes().to_vec();
    bytes.extend_from_slice(tag);
    for part in parts {
        bytes.extend_from_slice(part);
    }
    bytes
}

fn hex(data: &str) -> Vec<u8> {
    (0..data.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&data[i..i + 2], 16).unwrap())
        .collect()
}

// Two 4-fps IDRs, SPS and PPS from scripts/adr069_video_samples.py. Unlike
// the Python builder, split the samples into two chunks with 64-bit offsets.
fn movie() -> Vec<u8> {
    let a = hex("658884046898a0002fbf2727275d75d75d75d75d75d780");
    let b = hex("658882011a118a00029bf1c000439638000a3e49c9c9d75d75d75d75d75d75e0");
    let ftyp = atom(b"ftyp", &[b"mp42", &[0; 4], b"mp42"]);
    let start = ftyp.len() as u32 + 8;
    let (n, m) = (a.len() as u32, b.len() as u32);
    let mdat = atom(b"mdat", &[&words(&[n]), &a, &words(&[m]), &b]);
    let identity = words(&[65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30]);
    let mvhd = atom(b"mvhd", &[
        &words(&[0, 0, 0, 1000, 500, 65536, 1 << 24, 0, 0]),
        &identity, &[0; 24], &words(&[2]),
    ]);
    let tkhd = atom(b"tkhd", &[
        &words(&[3, 0, 0, 1, 0, 500]), &[0; 16], &identity, &words(&[64 << 16, 64 << 16]),
    ]);
    let mdhd = atom(b"mdhd", &[&words(&[0, 0, 0, 600, 300, 0x55c4_0000])]);
    let hdlr = atom(b"hdlr", &[&[0; 8], b"vide", &[0; 13]]);
    let vmhd = atom(b"vmhd", &[&words(&[1, 0, 0])]);
    let url = atom(b"url ", &[&words(&[1])]);
    let dinf = atom(b"dinf", &[&atom(b"dref", &[&words(&[0, 1]), &url])]);
    let sps = hex("6742c01fdc4269a810100a000003000200000300101e3067");
    let avcc = atom(b"avcC", &[
        &hex("0142c01fffe1"), &(sps.len() as u16).to_be_bytes(), &sps, &hex("01000468ce32c8"),
    ]);
    let colr = atom(b"colr", &[b"nclx", &[0, 1, 0, 1, 0, 1, 0]]);
    let avc1 = atom(b"avc1", &[
        &words(&[0, 1]), &[0; 16], &words(&[0x0040_0040, 72 << 16, 72 << 16, 0]),
        &[0, 1], &[0; 32], &words(&[0x0018_ffff]), &avcc, &colr,
    ]);
    let stbl = atom(b"stbl", &[
        &atom(b"stsd", &[&words(&[0, 1]), &avc1]),
        &atom(b"stts", &[&words(&[0, 2, 1, 150, 1, 150])]),
        &atom(b"stsc", &[&words(&[0, 1, 1, 1, 1])]),
        &atom(b"stsz", &[&words(&[0, 0, 2, n + 4, m + 4])]),
        &atom(b"co64", &[&words(&[0, 2, 0, start, 0, start + n + 4])]),
    ]);
    let minf = atom(b"minf", &[&vmhd, &dinf, &stbl]);
    let mdia = atom(b"mdia", &[&mdhd, &hdlr, &minf]);
    let trak = atom(b"trak", &[&tkhd, &mdia]);
    [ftyp, mdat, atom(b"moov", &[&mvhd, &trak])].concat()
}

fn change(mut file: Vec<u8>, tag: &Tag, offset: usize, value: &[u8]) -> Vec<u8> {
    let at = file.windows(4).position(|s| s == tag).unwrap() + 4 + offset;
    file[at..at + value.len()].copy_from_slice(value);
    file
}

#[test]
fn complete_chunks_and_exact_cross_timescale_duration() {
    let clip = movie();
    assert_eq!(
        inspect(&clip, &|| false),
        Ok(Metadata {
            width: 64,
            height: 64,
            coded_width: 64,
            coded_height: 64,
            count: 2,
            timescale: 600,
            duration: 150,
        })
    );
    for end in 0..clip.len() {
        assert!(inspect(&clip[..end], &|| false).is_err());
    }
}

#[test]
fn offsets_must_be_disjoint_and_inside_mdat() {
    for (tag, offset, value) in [
        (b"co64", 8, 1),     // high word past EOF
        (b"co64", 12, 24),   // box header
        (b"co64", 20, 29),   // first sample overlaps second
        (b"stsz", 16, 1000), // crosses into moov
        (b"stsc", 12, 2),    // more samples than declared
        (b"stts", 4, u32::MAX),
        (b"mdat", 0, u32::MAX),
    ] {
        let clip = change(movie(), tag, offset, &value.to_be_bytes());
        assert_eq!(inspect(&clip, &|| false), Err(Invalid));
    }
}

#[test]
fn exact_cadence_including_last_sample() {
    let vfr = change(movie(), b"stts", 12, &words(&[100, 1, 200]));
    assert_eq!(inspect(&vfr, &|| false), Err(Timing));
    for (tag, offset, value) in [(b"mdhd", 12, 0), (b"tkhd", 20, 499), (b"stts", 20, 0)] {
        let clip = change(movie(), tag, offset, &words(&[value]));
        assert_eq!(inspect(&clip, &|| false), Err(Timing));
    }
}

#[test]
fn rejects_external_data_transforms_codec_changes_and_ambiguous_color() {
    for (tag, offset, value) in [
        (b"url ", 3, 0),
        (b"tkhd", 3, 2),
        (b"tkhd", 40, 255),
        (b"avc1", 7, 2),
        (b"avc1", 25, 62),
        (b"avcC", 3, 42),
        (b"colr", 7, 16),
        (b"colr", 10, 128),
        (b"mdat", 4, 0x67), // in-band SPS
    ] {
        let clip = change(movie(), tag, offset, &[value]);
        assert_eq!(inspect(&clip, &|| false), Err(Unsupported));
    }
}

#[test]
fn rejects_extraneous_tracks_fragments_edits_and_composition_offsets() {
    let clip = movie();
    let track = clip.windows(4).position(|s| s == b"trak").unwrap() - 4;
    let mut duplicate = clip.clone();
    duplicate.extend_from_slice(&clip[track..]);
    let moov = clip.windows(4).position(|s| s == b"moov").unwrap() - 4;
    let size = (duplicate.len() - moov) as u32;
    duplicate[moov..moov + 4].copy_from_slice(&size.to_be_bytes());
    assert_eq!(inspect(&duplicate, &|| false), Err(Unsupported));

    let mut fragmented = clip.clone();
    fragmented.extend_from_slice(&atom(b"moof", &[]));
    assert_eq!(inspect(&fragmented, &|| false), Err(Unsupported));

    // Replace known child tags at their actual nesting depth.
    for (existing, feature) in [(b"mdia", b"edts"), (b"stts", b"ctts"), (b"avcC", b"sinf")] {
        let mut input = clip.clone();
        let at = input.windows(4).position(|s| s == existing).unwrap();
        input[at..at + 4].copy_from_slice(feature);
        assert_eq!(inspect(&input, &|| false), Err(Unsupported));
    }
}

#[test]
fn count_and_geometry_caps_precede_sample_expansion() {
    for count in [1, 1801, u32::MAX] {
        let clip = change(movie(), b"stsz", 8, &words(&[count]));
        assert_eq!(inspect(&clip, &|| false), Err(Limit));
    }
    for (width, height) in [(30, 64), (1922, 64), (1920, 1082), (65, 64)] {
        let clip = change(movie(), b"tkhd", 76, &words(&[width << 16, height << 16]));
        assert_eq!(inspect(&clip, &|| false), Err(Limit));
    }
}

#[test]
fn cancellation_during_preflight_and_inclusive_size_cap() {
    let mut clip = movie();
    let calls = AtomicUsize::new(0);
    let cancel = || calls.fetch_add(1, Ordering::Relaxed) >= 4;
    assert_eq!(inspect(&clip, &cancel), Err(Cancelled));
    let pad = 4 * 1024 * 1024 - clip.len();
    clip.extend_from_slice(&(pad as u32).to_be_bytes());
    clip.extend_from_slice(b"free");
    clip.resize(4 * 1024 * 1024, 0);
    assert!(inspect(&clip, &|| false).is_ok());
    clip.push(0);
    assert_eq!(inspect(&clip, &|| false), Err(Limit));
}
