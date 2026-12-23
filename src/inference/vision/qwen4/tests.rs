use image::{Rgb, RgbImage};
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
