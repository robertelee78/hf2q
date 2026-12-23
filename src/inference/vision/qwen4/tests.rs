use image::{ImageFormat, Rgb, RgbImage};
use sha2::{Digest, Sha256};

use super::*;

fn pattern(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        Rgb([
            (71 * x + 13 * y) as u8,
            (9 * x + 5 * y) as u8,
            (7 * x + 41 * y) as u8,
        ])
    })
}

#[test]
fn resized_rgb_matches_torch_uint8_bicubic_antialias() {
    // torch.nn.functional.interpolate(mode='bicubic', align_corners=False,
    // antialias=True) on NCHW uint8. Hash the resulting interleaved RGB8.
    for (w, h, tw, th, expected) in [
        (
            211,
            137,
            320,
            224,
            "1e408e29d029e046c8ea99314ab91a5cee307b4bf736362a25571b47c66e0115",
        ),
        (
            336,
            240,
            320,
            256,
            "204ef9102c19159e46a67b7b8fe09c3df9e1ff20ad81612510fcf4bf6c162910",
        ),
        (
            55,
            75,
            64,
            64,
            "7d7ae93de9d5991a5623a0110a6e845bb437477f191a317cdc7d628f919f16ab",
        ),
    ] {
        let rgb = resize::Resize::new((w, h), tw, th).apply(pattern(w, h));
        assert_eq!(format!("{:x}", Sha256::digest(rgb.as_raw())), expected);
    }
}

#[test]
fn image_rounds_ties_even_and_repeats_each_channel() -> Result<()> {
    let mut bytes = std::io::Cursor::new(Vec::new());
    pattern(336, 240).write_to(&mut bytes, ImageFormat::Png)?;
    let image = prepare_image(bytes.get_ref())?;
    assert_eq!(
        image.grid(),
        Grid {
            temporal: 1,
            height: 16,
            width: 20
        }
    );
    assert_eq!(image.tokens(), 80);
    assert_eq!(image.frames()[0], image.frames()[1]);
    for channel in image.patches().chunks_exact(512) {
        assert_eq!(&channel[..256], &channel[256..]);
    }
    bytes.set_position(0);
    pattern(201, 1).write_to(&mut bytes, ImageFormat::Png)?;
    assert!(prepare_image(bytes.get_ref()).is_err());
    assert!(prepare_image(b"not an image").is_err());
    Ok(())
}

#[test]
fn samples_source_clock_and_keeps_odd_frame_identity() -> Result<()> {
    let plan = VideoPlan::new(64, 32, 10, 600, 150, 4.)?;
    assert_eq!(plan.indices(), [0, 2, 4, 7, 9]);
    assert_eq!(
        plan.timestamps(),
        ["<0.2 seconds>", "<1.4 seconds>", "<2.2 seconds>"]
    );
    let make = |i| Ok((i, RgbImage::from_pixel(64, 32, Rgb([i as u8, 0, 255]))));
    let data = plan.prepare(plan.indices().iter().copied().map(make))?;
    assert_eq!(data.tokens(), 6);
    assert_eq!(data.frames()[4], data.frames()[5]);
    assert_eq!(data.patches()[0], -1.);
    assert_eq!(data.patches()[256], (2. - 127.5) / 127.5);
    assert_eq!(data.patches()[1024], 1.);
    assert!(plan.prepare([0, 2, 4, 7].into_iter().map(make)).is_err());
    assert!(plan.prepare([0, 2, 5, 7, 9].into_iter().map(make)).is_err());
    assert!(plan
        .prepare([0, 2, 4, 7, 9, 9].into_iter().map(make))
        .is_err());
    assert!(plan.prepare([Ok((0, pattern(32, 64)))]).is_err());
    Ok(())
}

#[test]
fn rejects_bad_rates_and_geometry_before_decoding() {
    for fps in [0., f32::NAN, 24., f32::INFINITY] {
        assert!(VideoPlan::new(64, 64, 9, 600, 150, fps).is_err());
    }
    for (w, h, n) in [
        (64, 64, 1),
        (31, 64, 2),
        (64, 63, 5),
        (1920, 1082, 6),
        (64, 64, 241),
        (64, 64, usize::MAX),
    ] {
        assert!(VideoPlan::new(w, h, n, 600, 150, 4.).is_err());
    }
    assert!(VideoPlan::new(64, 64, 4, 600, 0, 4.).is_err());
    assert_eq!(
        VideoPlan::new(1024, 1024, 120, 2, 1, 2.).unwrap().grid(),
        Grid {
            temporal: 60,
            height: 28,
            width: 28
        }
    );
    assert_eq!(
        VideoPlan::new(32, 32, 2, 2, 1, 2.).unwrap().grid(),
        Grid {
            temporal: 1,
            height: 4,
            width: 4
        }
    );
    for (t, h, w) in [
        (1, 0, 2),
        (1, 4, 3),
        (0, 2, 2),
        (61, usize::MAX - 1, 4),
        (1, 1024, 1024),
    ] {
        assert!(Grid {
            temporal: t,
            height: h,
            width: w
        }
        .rows()
        .is_err());
    }
}

#[test]
fn learned_table_uses_endpoints_and_merge_order() {
    let grid = Grid {
        temporal: 1,
        height: 2,
        width: 4,
    };
    let mut out = [0.; 8];
    add_positions(Arithmetic::F32, grid, 1, 2, &[0., 3., 9., 12.], &mut out);
    for (actual, expected) in out.into_iter().zip([0., 1., 9., 10., 2., 3., 11., 12.]) {
        assert!((actual - expected).abs() < 1e-5);
    }
}
