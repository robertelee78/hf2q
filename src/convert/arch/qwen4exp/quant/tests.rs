use super::*;
use crate::convert::arch::qwen4exp::{layout::Layout, plan, Catalog};
use sha2::{Digest, Sha256};

#[test]
fn b2_scalar_bytes_and_quantized_plane_boundaries() -> Result<()> {
    // Same scalar input as adr069_oracle/codecs.py, exactly representable
    // in BF16. Includes zero, negative constant and signed half-way cases.
    let src: Vec<u8> = (0..256)
        .flat_map(|i| {
            bf16::from_f32(match i {
                0..=31 => 0.,
                32..=63 => -2.,
                64 => 127.,
                65..=95 => i as f32 - 79.5,
                _ => (i as f32 - 128.) / 16.,
            })
            .to_le_bytes()
        })
        .collect();
    let recipe: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scripts/fixtures/adr069-oracle.json"
    )))?;
    let mut wide = Vec::new();
    for (codec, key) in [
        (GgmlType::Q4_K, "codec.q4_K.bytes"),
        (GgmlType::Q8_0, "codec.q8_0.bytes"),
    ] {
        let bytes = encode(codec, 256, &src, &mut wide)?;
        assert_eq!(
            recipe["encoded_sha256"][key],
            hex::encode(Sha256::digest(&bytes))
        );
    }
    for codec in [GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q6_K] {
        let mut input = src.repeat(4);
        input.extend(src.chunks_exact(2).rev().flatten().copied());
        input.extend_from_slice(&src.repeat(3));
        let planes = encode(codec, 512, &input, &mut wide)?;
        for (i, plane) in input.chunks_exact(2048).enumerate() {
            let bytes = encode(codec, 512, plane, &mut wide)?;
            let stride = codec.row_size(512) * 2;
            assert_eq!(planes[i * stride..(i + 1) * stride], bytes);
        }
        assert!(encode(codec, 512, &src, &mut wide).is_err());
        assert!(encode(codec, 256, &[255; 512], &mut wide).is_err());
    }
    // Additional peer scalar vector for the Q4_K_M down-projection codec.
    let fixture = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ggml_quants/q6_k_512_noim_input.bin"
    ));
    let f32s: Vec<_> = fixture
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(
        q6_k::quantize(&f32s, 512, None).as_slice(),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ggml_quants/q6_k_512_noim_expected.bin"
        ))
    );
    Ok(())
}

#[test]
fn profile_layout_preserves_every_nonexpert_control_and_companion() -> Result<()> {
    for profile in [Profile::Q8, Profile::Q4] {
        let catalog = Catalog::for_profile(&plan(), profile)?;
        let layout = Layout::new(&catalog, "test", "hf2q test", vec![], Some("paired"))?;
        let mut planes = [0; 3];
        for member in layout.members() {
            for &dst in &member.outputs {
                let t = dst.tensor();
                let mut names = t.name.splitn(3, '.');
                let target = names.next() == Some("blk")
                    && names
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .is_some_and(|i| i < 40);
                let expected = match names.next().filter(|_| target) {
                    Some(
                        "ffn_gate_up_exps.weight" | "ffn_up_shexp.weight" | "ffn_gate_shexp.weight",
                    ) => {
                        planes[0] += 1;
                        if profile == Profile::Q4 {
                            GgmlType::Q4_K
                        } else {
                            GgmlType::Q8_0
                        }
                    }
                    Some("ffn_down_exps.weight" | "ffn_down_shexp.weight") => {
                        planes[1] += 1;
                        if profile == Profile::Q4 {
                            GgmlType::Q6_K
                        } else {
                            GgmlType::Q8_0
                        }
                    }
                    _ if t.name == "per_layer_token_embd.weight" => {
                        planes[2] += 1;
                        assert_eq!(dst.bytes(), 128 * 1_250_028 * 136);
                        GgmlType::Q8_0
                    }
                    _ => GgmlType::BF16,
                };
                assert_eq!(dst.codec, expected, "{}", t.name);
            }
        }
        assert_eq!(planes, [120, 80, 1]);
    }
    assert!(Profile::requested("qwen4exp-b2", "q8_0").is_err());
    Ok(())
}
