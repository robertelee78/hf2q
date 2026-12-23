use super::*;

fn span(start: usize, value: f32, digest: u8) -> ProjectedSpan {
    ProjectedSpan {
        start,
        rows: vec![value; WIDTH].into(),
        digest: [digest; 32],
        identity: "paired".into(),
    }
}

#[test]
fn equal_grid_forks_stop_before_the_changed_soft_rows() -> Result<()> {
    let origin = [9; 32];
    let ids = [42, IMAGE, PATCH, END, 7, IMAGE, PATCH, END];
    let images = [span(2, 0.5, 1), span(6, -1.0, 2)];
    let (expected, media) = prepare(origin, "paired", &ids, &images, true)?;
    let input = Prefix {
        ids: &ids,
        media: &media,
    };
    let text_key = ids.iter().copied().fold(origin, extend);
    assert_ne!(expected, text_key);
    let (previous, key) = input.keys(origin);
    assert_eq!(key, expected);
    assert_eq!(extend(previous, END), expected);
    assert_eq!(input.through(2).unwrap().binding(), None);
    assert!(input.through(3).is_none());
    assert!(input.through(7).is_none());

    // Different bytes can produce identical projected BF16 rows. The target
    // chain alone cannot decide either a live or an authenticated disk hit.
    let other = [span(2, 0.5, 1), span(6, -1.0, 3)];
    let (same_rows, changes) = prepare(origin, "paired", &ids, &other, true)?;
    let fork = Prefix {
        ids: &ids,
        media: &changes,
    };
    assert_eq!(same_rows, expected);
    assert_ne!(input.binding(), fork.binding());
    assert_eq!(
        input.through(5).unwrap().binding(),
        fork.through(5).unwrap().binding()
    );
    assert_eq!(input.common(&ids, |i, s| s.matches(&other[i])), 6);
    assert_eq!(input.common(&ids, |i, s| changes[i] == *s), 6);
    let mut shifted = images[1].clone();
    shifted.start += 1;
    assert!(!media[1].matches(&shifted));

    // A mismatched projection must not be trusted even under the same raw
    // digest. A separately allocated but equivalent span is reusable.
    let changed = [span(2, -0.5, 1), span(6, -1.0, 2)];
    let (wrong_rows, altered) = prepare(origin, "paired", &ids, &changed, true)?;
    assert_ne!(wrong_rows, expected);
    assert_eq!(input.common(&ids, |i, s| altered[i] == *s), 2);
    let repeat = [span(2, 0.5, 1), span(6, -1.0, 2)];
    let (repeated, stamps) = prepare(origin, "paired", &ids, &repeat, true)?;
    assert_eq!(input.common(&ids, |i, s| stamps[i] == *s), ids.len());
    assert_eq!(repeated, expected);
    Ok(())
}

#[test]
fn unbound_or_malformed_spans_fail_even_when_retention_is_disabled() {
    let ids = [42, IMAGE, PATCH, END, IMAGE, PATCH, END];
    let invalid = |ids: &[u32], spans: &[ProjectedSpan]| {
        assert!(prepare([0; 32], "paired", ids, spans, false).is_err());
    };
    let first = span(2, 1., 1);
    let last = span(5, 2., 2);
    invalid(&ids, &[]);
    invalid(&ids, std::slice::from_ref(&first));
    invalid(&ids, &[last.clone(), first.clone()]);
    invalid(&ids, &[first.clone(), first.clone()]);
    for bad in [0, 1, 3, usize::MAX] {
        invalid(&ids, &[span(bad, 1., 1), last.clone()]);
    }
    for bad in [f32::NAN, f32::INFINITY, 1.0001] {
        invalid(&ids, &[span(2, bad, 1), last.clone()]);
    }
    for count in [0, WIDTH - 1, WIDTH + 1, 2 * WIDTH] {
        let mut wrong = first.clone();
        wrong.rows = vec![0.; count].into();
        invalid(&ids, &[wrong, last.clone()]);
    }
    let mut wrong = first.clone();
    wrong.identity = "other".into();
    invalid(&ids, &[wrong, last.clone()]);
    for (index, token) in [
        (0, 200058),
        (0, PATCH),
        (1, END),
        (2, IMAGE),
        (3, 7),
        (6, IMAGE),
    ] {
        let mut broken = ids;
        broken[index] = token;
        invalid(&broken, &[first.clone(), last.clone()]);
    }
}
