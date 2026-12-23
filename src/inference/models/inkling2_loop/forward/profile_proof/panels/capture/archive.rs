//! Retain the original C3 states and byte-check one case at a time. Rewind
//! only the logit scratch: Shared::begin reads the seed with positional I/O
//! before overwriting the same bytes, then appends the new case's suffix.
use super::*;
use std::io::Seek;
use std::os::unix::fs::FileExt;

pub(super) fn check(
    target: &mut Target<'_>,
    logits: &mut Tape,
    states: &Tape,
    first: usize,
    count: usize,
    record: &mut Value,
) -> Result<()> {
    let bytes = count * VOCAB * 4;
    ensure!(
        logits.file.stream_position()? == bytes as u64
            && states.file.metadata()?.len() == ((first + count) * WIDTH * 4) as u64,
        "incomplete C3 case"
    );
    let mut head = Sha256::new();
    let mut scores = Sha256::new();
    let mut state = vec![0f32; WIDTH];
    let mut original = vec![0u8; VOCAB * 4];
    for i in 0..count {
        let raw = bytemuck::cast_slice_mut(&mut state);
        states
            .file
            .read_exact_at(raw, ((first + i) * WIDTH * 4) as u64)?;
        head.update(raw);
        let row = mlx_native::metal::objc::rc::autoreleasepool(|| target.project_head(&state))?;
        logits
            .file
            .read_exact_at(&mut original, (i * VOCAB * 4) as u64)?;
        ensure!(
            original.as_slice() == bytemuck::cast_slice::<_, u8>(&row),
            "head reconstruction changed logits at row {}",
            first + i
        );
        scores.update(&original);
    }
    record["head_input_sha256"] = json!(hex::encode(head.finalize()));
    record["logits_sha256"] = json!(hex::encode(scores.finalize()));
    logits.file.set_len(bytes as u64)?;
    logits.file.rewind()?;
    Ok(())
}

pub(super) fn window(capture: &Value, index: usize, rows: usize) -> Result<(usize, usize, &Value)> {
    let cases = capture["cases"].as_array().context("missing cases")?;
    let mut cursor = 0usize;
    let mut selected = None;
    for (i, case) in cases.iter().enumerate() {
        let n = usize::try_from(case["committed"].as_u64().context("missing count")?)?;
        ensure!(
            case["first_row"] == cursor && n > 0 && n <= rows - cursor,
            "noncontiguous archive"
        );
        if index == i {
            ensure!(
                case["head_input_sha256"].is_string() && case["logits_sha256"].is_string(),
                "missing archived case digests"
            );
            selected = Some((cursor, n, case));
        }
        cursor += n;
    }
    ensure!(cursor == rows, "incomplete archive");
    selected.context("unknown archive case")
}

#[test]
fn archive_window_checks_the_entire_partition() -> Result<()> {
    let mut capture = json!({"cases":[
        {"first_row":0,"committed":3,"head_input_sha256":"a","logits_sha256":"b"},
        {"first_row":3,"committed":2,"head_input_sha256":"c","logits_sha256":"d"}
    ]});
    let (start, len, case) = window(&capture, 1, 5)?;
    assert_eq!((start, len, &case["logits_sha256"]), (3, 2, &json!("d")));
    assert!(window(&capture, 2, 5).is_err());
    assert!(window(&capture, 0, 6).is_err());
    assert!(window(&capture, 0, 4).is_err());
    capture["cases"][1]["first_row"] = json!(2);
    assert!(window(&capture, 0, 5).is_err());
    Ok(())
}
