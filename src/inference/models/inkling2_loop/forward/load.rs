use super::*;
use mlx_native::{GgmlType, GgufFile};
use std::collections::HashMap;

pub(super) struct Weights {
    width: usize,
    physical: Option<usize>,
    pub(super) dense: HashMap<String, MlxBuffer>,
    pub(super) expert: Option<experts::Layer>,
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
        Self::read_body(d, file, physical, width, expert, Vec::new())
    }

    fn read_body(
        d: &MlxDevice,
        file: &GgufFile,
        physical: Option<usize>,
        width: usize,
        expert: Option<experts::Layer>,
        packed: Vec<packed::Matrix>,
    ) -> Result<Self> {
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
        Ok(Self {
            width,
            physical,
            dense,
            expert,
            packed,
        })
    }
}

pub(super) fn physical_weights(
    d: &MlxDevice,
    set: &VerifiedSet,
) -> Result<(Weights, Vec<Weights>)> {
    place(d, set, None)
}

pub(super) fn place(
    d: &MlxDevice,
    set: &VerifiedSet,
    overlay: Option<&profile::Overlay>,
) -> Result<(Weights, Vec<Weights>)> {
    let mut shared = Weights::read(d, &set.text, None, WIDTH, None)?;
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
        let mut layer = Weights::read_body(d, &set.text, Some(p), WIDTH, Some(bank), packed)?;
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
