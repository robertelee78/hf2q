use super::*;
use mlx_native::{GgmlType, GgufFile};
use std::collections::HashMap;

pub(super) mod public;

pub(super) struct Weights {
    width: usize,
    physical: Option<usize>,
    pub(super) dense: HashMap<String, MlxBuffer>,
    pub(super) classifier: Option<Box<state::PackedHead>>,
    pub(super) inputs: Option<Box<[state::PackedInput; 2]>>,
    pub(super) output: Option<Box<state::PackedOutput>>,
    pub(super) expert: Option<experts::Layer>,
    pub(super) public_expert: Option<experts::public::Layer>,
    pub(super) matrices: HashMap<String, public::Matrix>,
    pub(super) packed: Vec<packed::Matrix>,
}

impl Weights {
    pub(super) fn width(&self) -> usize {
        self.width
    }
    pub(super) fn physical(&self) -> usize {
        self.physical.expect("not shared weights")
    }
    pub(super) fn get(&self, suffix: &str) -> Result<&MlxBuffer> {
        self.dense
            .get(suffix)
            .with_context(|| format!("missing {suffix} on {:?}", self.physical))
    }
    pub(super) fn attention_inputs(&self) -> Result<&[state::PackedInput; 2]> {
        self.inputs
            .as_deref()
            .context("missing Q and gate projections")
    }
    pub(super) fn project_output(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        y: &MlxBuffer,
    ) -> Result<()> {
        if let Some(matrix) = self.matrices.get("attn_output.weight") {
            return matrix.dispatch(e, r, d, x, y, x);
        }
        if let Some(matrix) = self.matrix("attn_output.weight") {
            return matrix.dense(e, r, d, x, y);
        }
        self.output
            .as_deref()
            .context("missing output projection")?
            .dispatch(e, r, d, x, y)?;
        Ok(())
    }
    pub(super) fn matrix(&self, name: &str) -> Option<&packed::Matrix> {
        self.packed.iter().find(|m| m.spec.suffix() == name)
    }
    pub(super) fn project_input(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        name: &str,
        x: &MlxBuffer,
        y: &MlxBuffer,
        widening: &MlxBuffer,
    ) -> Result<()> {
        if let Some(matrix) = self.matrices.get(name) {
            return matrix.dispatch(e, r, d, x, y, widening);
        }
        if !self.packed.is_empty() {
            if let Some(matrix) = self.matrix(name) {
                return matrix.dense(e, r, d, x, y);
            }
            // Gate, sink, relative and dynamic projections retain the source rows.
            state::dispatch_ordered_projection(e, r, d, x, self.get(name)?, y)?;
            return Ok(());
        }
        match name {
            "attn_q.weight" => self.attention_inputs()?[0].dispatch(e, r, d, x, y)?,
            "attn_gate.weight" => self.attention_inputs()?[1].dispatch(e, r, d, x, y)?,
            _ => state::dispatch_ordered_projection(e, r, d, x, self.get(name)?, y)?,
        }
        Ok(())
    }
    pub(super) fn taps(&self, suffix: &str) -> Result<&MlxBuffer> {
        let t = self.get(suffix)?;
        ensure!(matches!(t.shape(), [4, _]), "invalid convolution taps");
        Ok(t)
    }

    pub(super) fn read(
        d: &MlxDevice,
        file: &GgufFile,
        physical: Option<usize>,
        width: usize,
        expert: Option<experts::Layer>,
    ) -> Result<Self> {
        Self::read_bank(d, file, physical, width, expert, false, Vec::new())
    }

    fn read_bank(
        d: &MlxDevice,
        file: &GgufFile,
        physical: Option<usize>,
        width: usize,
        expert: Option<experts::Layer>,
        pack_head: bool,
        packed: Vec<packed::Matrix>,
    ) -> Result<Self> {
        let source_pack = expert.is_some() && packed.is_empty();
        let mut classifier = None;
        let (mut query, mut gate) = (None, None);
        let mut output = None;
        let mut dense = HashMap::new();
        let prefix = physical.map(|p| format!("blk.{p}."));
        for name in file.tensor_names() {
            let suffix = match &prefix {
                Some(key) => match name.strip_prefix(key) {
                    Some(s) => s,
                    None => continue,
                },
                None if name.starts_with("blk.") => continue,
                None => name,
            };
            if packed.iter().any(|m| m.spec.suffix() == suffix) {
                continue;
            }
            // The packed bank owns both routing tensors, not just the expert matrices.
            if expert.is_some()
                && ["ffn_gate_inp.", "ffn_gate_up_exps.", "ffn_down_exps."]
                    .iter()
                    .any(|p| suffix.starts_with(p))
            {
                continue;
            }
            let src = file.tensor_source(name)?;
            let info = src.tensor_info();
            let shape = &info.shape;
            if source_pack && matches!(suffix, "attn_q.weight" | "attn_gate.weight") {
                ensure!(
                    info.ggml_type == GgmlType::BF16 && shape.as_slice() == [3072, WIDTH],
                    "invalid Inkling attention matrix {name}"
                );
                let slot = if suffix == "attn_q.weight" {
                    &mut query
                } else {
                    &mut gate
                };
                ensure!(slot.is_none(), "duplicate {name}");
                let start = src.range().start;
                *slot = Some(state::PackedInput::load(d, |row, dst| {
                    src.read_exact_at(
                        start + (row * WIDTH * 2) as u64,
                        bytemuck::cast_slice_mut(dst),
                    )
                })?);
                continue;
            }
            if source_pack && suffix == "attn_output.weight" {
                ensure!(
                    info.ggml_type == GgmlType::BF16 && shape.as_slice() == [WIDTH, 3072],
                    "invalid Inkling attention matrix {name}"
                );
                ensure!(output.is_none(), "duplicate {name}");
                let start = src.range().start;
                output = Some(Box::new(state::PackedOutput::load(d, |row, dst| {
                    src.read_exact_at(
                        start + (row * 3072 * 2) as u64,
                        bytemuck::cast_slice_mut(dst),
                    )
                })?));
                continue;
            }
            if pack_head && suffix == "output.weight" {
                ensure!(
                    info.ggml_type == GgmlType::BF16 && shape.as_slice() == [201_024, WIDTH],
                    "invalid Inkling output matrix"
                );
                let start = src.range().start;
                classifier = Some(Box::new(state::PackedHead::load(
                    d,
                    shape[0],
                    |row, dst| {
                        src.read_exact_at(
                            start + (row * WIDTH * 2) as u64,
                            bytemuck::cast_slice_mut(dst),
                        )
                    },
                )?));
                continue;
            }
            let x = match info.ggml_type {
                GgmlType::F32 => {
                    let mut x = alloc(d, DType::F32, shape)?;
                    src.read_exact_at(
                        src.range().start,
                        bytemuck::cast_slice_mut(x.as_mut_slice::<f32>()?),
                    )?;
                    x
                }
                GgmlType::BF16 if suffix.ends_with("_sconv.weight") => {
                    let &[channels, 1, 4] = shape.as_slice() else {
                        anyhow::bail!("{name}: wrong static taps")
                    };
                    let mut raw = vec![0u16; channels * 4];
                    src.read_exact_at(src.range().start, bytemuck::cast_slice_mut(&mut raw))?;
                    let mut x = alloc(d, DType::BF16, &[4, channels])?;
                    let dest = x.as_mut_slice::<u16>()?;
                    for (i, &v) in raw.iter().enumerate() {
                        dest[i % 4 * channels + i / 4] = v;
                    }
                    x
                }
                GgmlType::BF16 => {
                    let mut x = alloc(d, DType::BF16, shape)?;
                    src.read_exact_at(
                        src.range().start,
                        bytemuck::cast_slice_mut(x.as_mut_slice::<u16>()?),
                    )?;
                    x
                }
                ty => anyhow::bail!("{name}: unexpected dense storage {ty:?}"),
            };
            ensure!(dense.insert(suffix.into(), x).is_none(), "duplicate {name}");
        }
        ensure!(
            !source_pack || output.is_some(),
            "missing output projection"
        );
        Ok(Self {
            width,
            physical,
            dense,
            output,
            packed,
            inputs: if source_pack {
                Some(Box::new([
                    query.context("missing Q projection")?,
                    gate.context("missing gate projection")?,
                ]))
            } else {
                None
            },
            classifier,
            expert,
            public_expert: None,
            matrices: HashMap::new(),
        })
    }
}

pub(super) fn physical_weights(
    d: &MlxDevice,
    set: &VerifiedSet,
    bundled: bool,
) -> Result<(Weights, Vec<Weights>)> {
    place(d, set, bundled, None)
}

pub(super) fn place(
    d: &MlxDevice,
    set: &VerifiedSet,
    bundled: bool,
    overlay: Option<&profile::Overlay>,
) -> Result<(Weights, Vec<Weights>)> {
    ensure!(!bundled || overlay.is_none(), "C3 does not include a draft");
    // The bundled Markov head reads BF16 rows directly during preparation
    // and prediction. Keep one dense bank there, never both representations.
    let mut shared = Weights::read_bank(d, &set.text, None, WIDTH, None, !bundled, Vec::new())?;
    let q = shared
        .dense
        .remove("loop_queries")
        .context("missing Q/MLP queries")?;
    let kv = shared
        .dense
        .remove("loop_kv_queries")
        .context("missing KV queries")?;
    let mut layers = Vec::with_capacity(24);
    for p in 0..24 {
        let packed = if let Some(overlay) = overlay {
            overlay
                .profile
                .plan()
                .filter(|m| m.physical == p)
                .map(|m| packed::Matrix::load(d, &overlay.file, m))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let bank = if packed.iter().any(|m| m.spec.suffix() == profile::DOWN) {
            experts::Layer::place(d, &set.text, p, true)?
        } else {
            experts::Layer::load(d, &set.text, p, experts::Layer::bytes(p)?)?
        };
        let mut layer =
            Weights::read_bank(d, &set.text, Some(p), WIDTH, Some(bank), false, packed)?;
        if (6..18).contains(&p) {
            let mut query = alloc(d, DType::F32, &[4, WIDTH])?;
            let dest = query.as_mut_slice::<f32>()?;
            let start = 2 * (p - 6) * WIDTH;
            let q = &q.as_slice::<f32>()?[start..start + 2 * WIDTH];
            dest[..WIDTH].copy_from_slice(&q[..WIDTH]);
            dest[WIDTH..3 * WIDTH]
                .copy_from_slice(&kv.as_slice::<f32>()?[start..start + 2 * WIDTH]);
            dest[3 * WIDTH..].copy_from_slice(&q[WIDTH..]);
            layer.dense.insert("message_query".into(), query);
        }
        layers.push(layer);
    }
    set.validate()?;
    if let Some(overlay) = overlay {
        overlay.validate()?;
    }
    Ok((shared, layers))
}
