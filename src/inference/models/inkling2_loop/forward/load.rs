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
    /// The source bundle's matrices take BF16 rows, others take F32.
    pub(super) fn narrow(&self) -> bool {
        self.expert.is_some()
    }
    /// One matrix by the rows of a wide prompt tile, without a barrier. False
    /// if there is no fast kernel for its storage; nothing is encoded then.
    pub(super) fn project_tile(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        name: &str,
        x: &MlxBuffer,
        y: &MlxBuffer,
        status: &MlxBuffer,
    ) -> Result<bool> {
        match self.matrices.get(name) {
            Some(matrix) => matrix.tile(e, r, d, x, y, status),
            None => Ok(false),
        }
    }
    /// Whether `project_tile` has a kernel for this matrix.
    pub(super) fn has_tile(&self, name: &str) -> bool {
        self.matrices.get(name).is_some_and(public::Matrix::has_tile)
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
        self.output
            .as_deref()
            .context("missing output projection")?
            .dispatch(e, r, d, x, y)?;
        Ok(())
    }
    /// Scores, before the cap, of [rows, WIDTH] F32 rows.
    pub(super) fn project_head(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        x: &MlxBuffer,
        y: &MlxBuffer,
    ) -> Result<()> {
        if let Some(matrix) = self.matrices.get("output.weight") {
            return matrix.dispatch(e, r, d, x, y, x);
        }
        let head = self.classifier.as_deref().context("missing Inkling head")?;
        Ok(head.dispatch(e, r, d, x, y)?)
    }
    pub(super) fn head_columns(&self) -> Result<usize> {
        if let Some(matrix) = self.matrices.get("output.weight") {
            return Ok(matrix.shape().0);
        }
        let head = self.classifier.as_deref().context("missing Inkling head")?;
        Ok(head.columns())
    }
    /// The caller puts a barrier after a group of independent projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_row(
        &self,
        e: &mut mlx_native::CommandEncoder,
        r: &mut KernelRegistry,
        d: &MlxDevice,
        name: &str,
        x: &MlxBuffer,
        y: &MlxBuffer,
        widening: &MlxBuffer,
    ) -> Result<()> {
        match self.matrices.get(name) {
            Some(matrix) => matrix.encode(e, r, d, x, y, widening),
            None => self.project_input(e, r, d, name, x, y, widening),
        }
    }
    #[allow(clippy::too_many_arguments)]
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

    fn read_bank(
        d: &MlxDevice,
        file: &GgufFile,
        physical: Option<usize>,
        width: usize,
        expert: Option<experts::Layer>,
        pack_head: bool,
    ) -> Result<Self> {
        let source_pack = expert.is_some();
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

/// Queries, keys and the relative vectors are clipped. Only this table could
/// push a score to minus infinity, and a softmax would hide that.
fn bounded(layers: &[Weights]) -> Result<()> {
    for (p, layer) in layers.iter().enumerate() {
        let name = "attn_rel_logits.weight";
        let table = layer.get(name)?.as_slice::<bf16>()?;
        ensure!(
            table.iter().all(|x| x.to_f32().abs() < 1e30),
            "blk.{p}.{name}: damaged values"
        );
    }
    Ok(())
}

pub(super) fn place(d: &MlxDevice, set: &VerifiedSet) -> Result<(Weights, Vec<Weights>)> {
    let mut shared = Weights::read_bank(d, &set.text, None, WIDTH, None, true)?;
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
        let bank = experts::Layer::load(d, &set.text, p, experts::Layer::bytes(p)?)?;
        let mut layer = Weights::read_bank(d, &set.text, Some(p), WIDTH, Some(bank), false)?;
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
    bounded(&layers)?;
    Ok((shared, layers))
}
