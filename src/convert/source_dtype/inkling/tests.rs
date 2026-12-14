use super::*;
use mlx_native::GgufFile;
use safetensors::tensor::{serialize, TensorView};

const SHAPE: [usize; 3] = [2, 4, 64];
type Field = (&'static str, Dtype, Vec<usize>, Vec<u8>);

fn fields(nv: bool) -> Vec<Field> {
    // Distinct signs, values and scales on every source row. The first high
    // nibble is negative zero; the first value of each MX block is too.
    let mut fields = if nv {
        vec![
            (
                "",
                Dtype::U8,
                vec![2, 4, 32],
                (0..8).flat_map(|r| [0x80 | r; 32]).collect(),
            ),
            (
                "_scale",
                Dtype::F8_E4M3,
                vec![2, 4, 4],
                (0..8).flat_map(|r| [56 + r; 4]).collect(),
            ),
            (
                "_amax",
                Dtype::F32,
                vec![2],
                [3.0f32, 1.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            (
                "_outer_scale_denominator",
                Dtype::F32,
                vec![1],
                7.0f32.to_le_bytes().to_vec(),
            ),
        ]
    } else {
        vec![
            (
                "",
                Dtype::F8_E4M3,
                vec![2, 4, 64],
                (0..8).flat_map(|r| [56 + r; 64]).collect(),
            ),
            (
                "_scale",
                Dtype::U8,
                vec![2, 4, 2],
                (0..8).flat_map(|r| [127 + r; 2]).collect(),
            ),
        ]
    };
    if !nv {
        for block in fields[0].3.chunks_exact_mut(32) {
            block[0] = 128;
        }
    }
    fields
}

fn fixture(layer: usize, projection: Projection, fields: &[Field]) -> Vec<u8> {
    let name = if projection == Projection::GateUp {
        "w13"
    } else {
        "w2"
    };
    let views = fields.iter().map(|(suffix, dtype, shape, data)| {
        (
            format!("model.llm.layers.{layer}.mlp.experts.{name}_weight{suffix}"),
            TensorView::new(*dtype, shape.clone(), data).unwrap(),
        )
    });
    serialize(views, None).unwrap()
}

fn convert(
    layer: usize,
    projection: Projection,
    fields: &[Field],
    storage: Storage,
) -> Result<GgufFile> {
    let bytes = fixture(layer, projection, fields);
    let source = SafeTensors::deserialize(&bytes)?;
    let matrix = Matrix::read(&source, layer, projection, SHAPE)?;
    let mut writer = GgufWriter::new(tempfile::tempfile()?);
    let marker = storage.encoding();
    writer.write_header(
        matrix.tensor_count(storage),
        1 + u64::from(marker.is_some()),
    )?;
    writer.write_metadata_kv(
        "general.architecture",
        &MetaValue::String("inkling2_loop".into()),
    )?;
    if let Some((key, value)) = marker {
        writer.write_metadata_kv(key, &value)?;
    }
    let reserved = matrix.reserve(&mut writer, storage)?;
    writer.pad_to_alignment()?;
    reserved.stream(&mut writer)?;
    writer.finalize()?;
    let mut file = writer.into_inner();
    file.rewind()?;
    Ok(GgufFile::from_file(file)?)
}

#[test]
fn both_encodings_and_portable_expansion_follow_source_planes() -> Result<()> {
    for layer in [19, 20] {
        for projection in [Projection::GateUp, Projection::Down] {
            for storage in [Storage::SourcePreserved, Storage::PortableF32] {
                let nv = layer < 20;
                let file = convert(layer, projection, &fields(nv), storage)?;
                let proj = if projection == Projection::GateUp {
                    "gate_up"
                } else {
                    "down"
                };
                let base = format!("blk.{layer}.ffn_{proj}_exps");
                let name = format!("{base}.weight");
                let kind = file.tensor_info(&name).unwrap().ggml_type;
                if storage == Storage::PortableF32 {
                    assert_eq!(kind, mlx_native::GgmlType::F32);
                    assert!(file.inkling_expert_rows(&name).is_err());
                } else if nv {
                    assert_eq!(kind, mlx_native::GgmlType::NVFP4);
                    assert_eq!(
                        file.read_tensor_f32_host(&format!("{base}.scale"))?,
                        [3. / 7., 1. / 7.]
                    );
                    assert_eq!(
                        file.read_tensor_f32_host(&format!("{base}.amax"))?,
                        [3., 1.]
                    );
                    assert_eq!(
                        file.read_tensor_f32_host(&format!("{base}.outer_scale_denominator"))?,
                        [7.]
                    );
                } else {
                    assert_eq!(kind, mlx_native::GgmlType::MXFP8);
                }
                let values = file.read_tensor_f32_host(&name)?;
                for (i, row) in values.chunks_exact(64).enumerate() {
                    let src = if projection == Projection::GateUp {
                        [0, 2, 1, 3, 4, 6, 5, 7][i]
                    } else {
                        i
                    };
                    let mantissa = 1. + src as f32 / 8.;
                    for (j, value) in row.iter().enumerate() {
                        let expected: f32 = if nv {
                            if j % 2 == 1 {
                                -0.
                            } else {
                                [0., 0.5, 1., 1.5, 2., 3., 4., 6.][src]
                                    * mantissa
                                    * ([3., 1.][i / 4] / 7.)
                            }
                        } else if j % 32 == 0 {
                            -0.
                        } else {
                            mantissa * (1 << src) as f32
                        };
                        assert_eq!(
                            value.to_bits(),
                            expected.to_bits(),
                            "{layer} {projection:?} {storage:?} {i} {j}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn malformed_companions_layouts_and_invalid_values_do_not_convert() {
    for storage in [Storage::SourcePreserved, Storage::PortableF32] {
        let refuse = |layer, f: Vec<Field>| {
            assert!(convert(layer, Projection::GateUp, &f, storage).is_err())
        };
        for layer in [0, 23] {
            let original = fields(layer == 0);
            for index in 0..original.len() {
                let mut f = original.clone();
                f.remove(index);
                refuse(layer, f);
                let mut f = original.clone();
                f[index].2.push(1);
                refuse(layer, f);
            }
            let mut f = original.clone();
            f[1].1 = f[0].1;
            refuse(layer, f);
            let mut f = original.clone();
            *f[1].3.last_mut().unwrap() = 255;
            refuse(layer, f);
            refuse(layer, fields(layer != 0));
        }
        for (index, bad) in [
            (2, -1.),
            (2, f32::NAN),
            (2, f32::INFINITY),
            (3, 0.),
            (3, -1.),
            (3, f32::NAN),
            (3, f32::INFINITY),
            (3, f32::from_bits(1)),
        ] {
            let mut f = fields(true);
            f[index].3[..4].copy_from_slice(&bad.to_le_bytes());
            refuse(0, f);
        }
        for index in [2, 3] {
            let mut f = fields(false);
            f.push(fields(true).remove(index));
            refuse(20, f);
        }
        for bad in [127, 255] {
            let mut f = fields(false);
            f[0].3[4] = bad;
            refuse(20, f);
        }
        let mut f = fields(false);
        f[0].3[1] = 126;
        f[1].3[0] = 254;
        refuse(20, f);
    }
    assert!(GgmlType::from_name("nvfp4").is_none());
    assert!(GgmlType::try_from(40).is_err());
    assert!(GgmlType::try_from(43).is_err());
}

#[test]
#[ignore = "requires pinned Inkling checkpoint; only header, factors and selected rows are read"]
fn pinned_physical_headers_and_sampled_rows() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("HF2Q_INKLING_SOURCE")?);
    let file = std::fs::File::open(root.join("model-00001-of-00001.safetensors"))?;
    // SAFETY: this opt-in oracle requires an immutable pinned source throughout.
    let checkpoint = unsafe { memmap2::Mmap::map(&file)? };
    let config = std::fs::read(root.join("hf_quant_config.json"))?;
    assert!(Experts::bind("main", &config, &checkpoint).is_err());
    assert!(Experts::bind(REVISION, b"{}", &checkpoint).is_err());
    assert!(Experts::bind(REVISION, &config, &checkpoint[..148_408]).is_err());
    let mut changed = checkpoint[..148_416].to_vec();
    changed[20] ^= 1;
    assert!(Experts::bind(REVISION, &config, &changed).is_err());
    let source = Experts::bind(REVISION, &config, &checkpoint)?;
    let mut digests = [Sha256::new(), Sha256::new()];
    for layer in 0..24 {
        for projection in [Projection::GateUp, Projection::Down] {
            let matrix = source.matrix(layer, projection)?;
            if ![0, 19, 20, 23].contains(&layer) {
                continue;
            }
            let width = matrix.shape[2];
            let mut wire = vec![0; matrix.kind().row_size(width)];
            let mut dst = vec![0.; width];
            for expert in [0, 127] {
                let second = if projection == Projection::GateUp {
                    1152
                } else {
                    1
                };
                for row in [0, second] {
                    matrix
                        .pack(expert, row, &mut wire)?
                        .decode_row(&wire, &mut dst)?;
                    digests[0].update(&wire);
                    for value in &dst {
                        digests[1].update(value.to_le_bytes());
                    }
                }
            }
        }
    }
    // Independent B2 control.npz, ordered layer / projection / expert / source row.
    // Wire digest uses the independent [4,16] even/odd -> half-block permutation.
    let [wire, values] = digests.map(|d| hex::encode(d.finalize()));
    assert_eq!(
        wire,
        "23a5404760f6dfb0bf9be66b4cde05bf35df32a0b309f1c3757a04a478b70daf"
    );
    assert_eq!(
        values,
        "e704c8d0b21a349fb30650c4bf03bad02a670d7140e07351fe11cbf44ad2b2f6"
    );
    Ok(())
}
