use super::*;
use anyhow::Context;
use mlx_native::gguf::GgufFile;
use safetensors::{Dtype, SafeTensors};
use std::{fs, path::PathBuf};

fn compare(
    name: &str,
    expected: &SafeTensors<'_>,
    output: impl Iterator<Item = bf16>,
) -> Result<usize> {
    let reference = expected.tensor(name)?;
    ensure!(reference.dtype() == Dtype::BF16, "expected BF16 {name}");
    let mut count = 0;
    let mut wrong = 0;
    let mut first = None;
    let mut max = 0f32;
    for (i, x) in output.enumerate() {
        let off = 2 * i;
        let bits = reference
            .data()
            .get(off..off + 2)
            .context("extra output elements")?;
        let y = bf16::from_le_bytes(bits.try_into().unwrap());
        if x.to_bits() != y.to_bits() {
            wrong += 1;
            first.get_or_insert((i, x, y));
            max = max.max((x.to_f32() - y.to_f32()).abs());
        }
        count += 1;
    }
    ensure!(count * 2 == reference.data().len(), "truncated {name}");
    eprintln!("{name}: {wrong}/{count} differing, max_abs={max}, first={first:?}");
    Ok(wrong)
}

#[test]
#[ignore = "requires C9a projector, Metal and the independently captured V2 reference"]
fn converted_vision_oracle() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("HF2Q_V2_REPLAY").context("set HF2Q_V2_REPLAY")?);
    let file =
        PathBuf::from(std::env::var_os("HF2Q_V2_PROJECTOR").context("set HF2Q_V2_PROJECTOR")?);
    let _guard = crate::inference::hf2q_gpu_test_lock();
    let gguf = GgufFile::open(&file)?;
    let projector = ValidatedProjector::new(&gguf)?;
    let mut encoder = VisionEncoder::load(&projector)?;
    let mut mismatches = 0;
    for case in ["tiny", "odd", "boundary", "ordinary"] {
        let data = fs::read(root.join(format!("{case}.safetensors")))?;
        let (_, meta) = SafeTensors::read_metadata(&data)?;
        let keys = meta.metadata().as_ref().context("missing V2 metadata")?;
        ensure!(
            keys["source_revision"] == "08c8657f02291e11b6f6b63e0e16014f8e748518",
            "wrong V2 oracle"
        );
        let vit_h: usize = keys["vit_h"].parse()?;
        let vit_w: usize = keys["vit_w"].parse()?;
        let expected = SafeTensors::deserialize(&data)?;
        let patches = expected.tensor("patches")?;
        ensure!(
            patches.dtype() == Dtype::BF16 && patches.shape() == [vit_h * vit_w, 3, 14, 14],
            "wrong input"
        );
        let types = expected.tensor("types")?;
        ensure!(types.dtype() == Dtype::I64, "wrong V2 token type");
        let image = PreparedImage {
            vit_h,
            vit_w,
            llm_h: vit_h.div_ceil(3),
            llm_w: vit_w.div_ceil(3),
            patches: patches
                .data()
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            types: types
                .data()
                .chunks_exact(8)
                .map(|b| u8::try_from(i64::from_le_bytes(b.try_into().unwrap())))
                .collect::<Result<_, _>>()?,
        };
        eprintln!("vision {case}: {vit_h}x{vit_w}");
        let mut block = 0;
        let out = encoder.encode_with(&image, |stage, buffer| {
            let name = match stage {
                Stage::Patch => "vision.patch_embed".to_owned(),
                Stage::Block => {
                    let name = format!("vision.blocks.{block}");
                    block += 1;
                    name
                }
                Stage::Tower => "tower".to_owned(),
                Stage::Aligner => "aligner".to_owned(),
            };
            mismatches += compare(
                &name,
                &expected,
                buffer
                    .as_logical_slice::<f32>()?
                    .iter()
                    .copied()
                    .map(bf16::from_f32),
            )?;
            Ok(())
        })?;
        ensure!(block == 32, "incomplete vision tower");
        mismatches += compare("merged", &expected, out.into_iter())?;
    }
    ensure!(
        mismatches == 0,
        "V2 official replay: {mismatches} differing BF16 elements"
    );
    Ok(())
}
