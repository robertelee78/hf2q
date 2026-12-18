use std::fs;

use super::*;
use crate::core::split_artifact::{
    text_set_identity, BundleFileRecord, INKLING_PROFILE, INKLING_RECEIPT, INKLING_TEXT,
    MANIFEST_KIND, SPLIT_MANIFEST_FILE,
};
use serde_json::json;

fn tiny() -> Image<'static> {
    Image {
        bytes: &[1, 2, 3],
        height: 1,
        width: 1,
        channels: 3,
        grid: [1, 1, 1],
    }
}

#[test]
fn admission_is_per_image_not_aggregate() -> Result<()> {
    let wide = Image {
        width: 41,
        grid: [1, 1, 2],
        bytes: &[0; 123],
        ..tiny()
    };
    let images = [tiny(), wide];
    let amount = Batch::admit(&images, 3, usize::MAX)?.payload_bytes;
    assert!(Batch::admit(&images, 2, amount).is_err());
    assert!(Batch::admit(&images, 3, amount - 1).is_err());
    assert_eq!(Batch::admit(&images, 3, amount)?.tokens, 3);
    for bad in [
        Image {
            grid: [1, 2, 1],
            ..wide
        },
        Image {
            grid: [2, 1, 1],
            ..wide
        },
        Image {
            height: 0,
            grid: [1, 0, 2],
            ..wide
        },
        Image {
            width: usize::MAX,
            grid: [1, 1, usize::MAX.div_ceil(40)],
            ..wide
        },
        Image {
            channels: 1,
            ..wide
        },
        Image {
            bytes: &[0; 122],
            ..wide
        },
    ] {
        assert!(Batch::admit(&[tiny(), bad], 3, usize::MAX).is_err());
    }
    assert!(Batch::admit(&[], 3, amount).is_err());
    Ok(())
}

#[test]
fn serving_grant_covers_smaller_tiles_and_unmerged_ffn() -> Result<()> {
    // A smaller image can use more score storage when another query fits.
    let mut prior = serving_bytes(0);
    for tokens in 1..=4096 {
        let rows = 1 + 4 * tokens;
        let grant = serving_bytes(tokens);
        assert!(grant >= prior);
        prior = grant;
        let scores = OFFICIAL.heads * rows.next_multiple_of(32) * OFFICIAL.query_tile(rows);
        let largest = largest_buffer(tokens);
        assert!(largest >= 4 * scores);
        assert!(largest >= rows * 4096 * 4);
        assert!(largest >= 4096 * 4096 * 4);
    }
    let bytes = vec![0; 3 * (4095 * 40 + 1)];
    let wide = Image {
        width: 4095 * 40 + 1,
        grid: [1, 1, 4096],
        bytes: &bytes,
        ..tiny()
    };
    assert_eq!(Batch::admit(&[wide], 4096, prior)?.tokens, 4096);
    Ok(())
}

#[test]
fn class_and_block_major_patch_coordinates() -> Result<()> {
    let coords: Vec<_> = (0..=9).map(|i| image::position(i, 2)).collect();
    assert_eq!(
        coords,
        [
            [0, 0],
            [1, 1],
            [1, 2],
            [2, 1],
            [2, 2],
            [1, 3],
            [1, 4],
            [2, 3],
            [2, 4],
            [3, 1]
        ]
    );
    let mut rows = [0f32; 4];
    let source: Vec<_> = (0..1024).map(|i| (i / 32) as f32).collect();
    image::interpolate([1, 1, 1], &source, 1, &mut rows);
    assert_eq!(rows, [7.5, 7.5, 23.5, 23.5]);
    let mut large = [0f32; 4 * 17];
    image::interpolate([1, 17, 1], &source, 1, &mut large);
    assert_eq!([large[0], large[67]], [0., 31.]);
    let dims = Dimensions {
        width: 8,
        heads: 1,
        ..OFFICIAL
    };
    let rotary = Rotary::new([1, 1, 1], dims, &mut Trace(None))?;
    let mut query = [0.; 5 * 8];
    for head in query.chunks_exact_mut(8) {
        head[0] = 1.;
        head[4] = 1.;
    }
    rotary.rotate(&mut query);
    assert_eq!(&query[..8], &[1., 0., 0., 0., 1., 0., 0., 0.]);
    assert_eq!(
        &query[16..22],
        &[
            bf(2f32.cos()),
            bf(2f32.sin()),
            0.,
            0.,
            bf(1f32.cos()),
            bf(1f32.sin())
        ]
    );
    Ok(())
}

#[test]
fn padding_has_no_probability_mass() {
    let mut row = [-2., -2., -2., -2., -2., f32::NAN, 999., f32::INFINITY];
    attention::normalize(&mut row, 5, 0.125);
    assert_eq!(&row[..5], &[bf(0.2); 5]);
    assert_eq!(&row[5..], &[0.; 3]);
}

#[test]
fn auto_absence_is_not_image_admission() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let text = tmp.path().join(INKLING_TEXT);
    let projector = tmp.path().join("mmproj.gguf");
    fs::write(&text, b"x")?;
    let images = [tiny()];
    let batch = Batch::admit(&images, 1, usize::MAX)?;
    assert!(
        matches!(batch.bind(&text,None)?, Binding::TextOnly { reason } if reason.contains("unavailable"))
    );
    assert!(batch.bind(&text, Some(&projector)).is_err());
    // A similarly named neighboring file cannot grant vision capability.
    fs::write(&projector, b"x")?;
    assert!(matches!(batch.bind(&text, None)?, Binding::TextOnly { .. }));
    assert!(batch.bind(&text, Some(&projector)).is_err());
    Ok(())
}

#[test]
fn explicit_preflight_precedes_payload_and_ambiguous_sets_fail_closed() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let document = root.join(SPLIT_MANIFEST_FILE);
    let file = |name: &str| BundleFileRecord {
        name: name.into(),
        bytes: 1,
        sha256: "0".repeat(64),
    };
    let text = [file(INKLING_TEXT)];
    let identity = text_set_identity(&text)?;
    let companion = |role, arch, name| json!({"role":role,"architecture":arch,"embedding_length":2304,"file":file(name),"target_identity_sha256":identity});
    let projector = companion("vision-projector", "inkling2_vision", "mmproj.gguf");
    let draft = companion("dspark-drafter", "inkling2_mtp", "dspark.gguf");
    for leaf in [INKLING_TEXT, "mmproj.gguf", "dspark.gguf", INKLING_RECEIPT] {
        fs::write(root.join(leaf), b"x")?;
    }
    let write = |companions| {
        fs::write(&document, json!({
        "schema_version":1,"kind":MANIFEST_KIND,"generation":"fe0c0d92-e3a9-4426-b27a-d81305079ebf",
        "profile":INKLING_PROFILE,"text":{"architecture":"inkling2_loop","embedding_length":2304,
        "identity_sha256":identity,"shards":text},"companions":companions,"evidence":[file(INKLING_RECEIPT)]
    }).to_string())
    };
    let images = [tiny()];
    let batch = Batch::admit(&images, 1, usize::MAX)?;
    write(json!([projector, draft]))?;
    let wrong = root.join("dspark.gguf");
    let err = batch
        .bind(&document, Some(&wrong))
        .err()
        .context("wrong explicit admitted")?;
    assert!(err.to_string().contains("not the bound companion"), "{err}");
    for bad in [json!([draft]), json!([projector, projector])] {
        write(bad)?;
        assert!(batch.bind(&document, None).is_err());
        assert!(batch
            .bind(&document, Some(&root.join("mmproj.gguf")))
            .is_err());
    }
    Ok(())
}
