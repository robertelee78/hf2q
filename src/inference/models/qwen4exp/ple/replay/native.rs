use super::*;
use cache::{Payload, Request};
use half::bf16;
use mlx_native::ops::grouped_delta::{self as gd, Rows};
use mlx_native::{DType, KernelRegistry, MlxBuffer};
use safetensors::tensor::TensorView;
use std::collections::HashMap;

fn empty(device: &MlxDevice, d: DType, shape: &[usize]) -> Result<MlxBuffer> {
    Ok(device.alloc_buffer(
        shape.iter().product::<usize>() * d.size_of(),
        d,
        shape.to_vec(),
    )?)
}

fn bytes(b: &MlxBuffer) -> Result<&[u8]> {
    Ok(match b.dtype() {
        DType::BF16 => bytemuck::cast_slice(b.as_logical_slice::<u16>()?),
        DType::F32 => bytemuck::cast_slice(b.as_logical_slice::<f32>()?),
        d => anyhow::bail!("unexpected native PLE dtype {d:?}"),
    })
}

fn upload(device: &MlxDevice, d: DType, shape: &[usize], src: &[u8]) -> Result<MlxBuffer> {
    let mut b = empty(device, d, shape)?;
    let out: &mut [u8] = match d {
        DType::BF16 => bytemuck::cast_slice_mut(b.as_logical_mut_slice::<u16>()?),
        DType::F32 => bytemuck::cast_slice_mut(b.as_logical_mut_slice::<f32>()?),
        _ => anyhow::bail!("unexpected upload dtype"),
    };
    if src.is_empty() {
        out.fill(0)
    } else {
        ensure!(
            src.len() == out.len(),
            "invalid native input size {shape:?}"
        );
        out.copy_from_slice(src);
    }
    Ok(b)
}

fn scalar(d: DType, b: &[u8]) -> f64 {
    match d {
        DType::BF16 => bf16::from_le_bytes(b.try_into().unwrap()).to_f64(),
        DType::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
        _ => unreachable!(),
    }
}

fn compare(site: &str, actual: &[u8], kind: DType, reference: &[u8]) -> Result<()> {
    ensure!(
        actual.len() == reference.len(),
        "stage={site} wrong byte count"
    );
    if actual == reference {
        return Ok(());
    }
    let stride = kind.size_of();
    let (mut error, mut norm, mut max, mut peak) = (0f64, 0f64, 0f64, 0f64);
    let mut first = None;
    for (i, (x, y)) in actual
        .chunks_exact(stride)
        .zip(reference.chunks_exact(stride))
        .enumerate()
    {
        let (a, b) = (scalar(kind, x), scalar(kind, y));
        ensure!(
            a.is_finite() && b.is_finite(),
            "stage={site} nonfinite index={i}: {a} {b}"
        );
        let delta = (a - b).abs();
        if delta != 0. && first.is_none() {
            first = Some((i, a, b));
        }
        max = max.max(delta);
        peak = peak.max(b.abs());
        error += delta * delta;
        norm += b * b;
    }
    println!(
        "{}",
        json!({"stage":site,"first_difference_index_actual_reference":first,"max_abs":max,"error_l2":error.sqrt(),"reference_l2":norm.sqrt(),"reference_peak":peak})
    );
    ensure!(
        error.sqrt() <= 0.001 * norm.sqrt() && max <= 0.003 * peak,
        "stage={site} first difference (index, actual, expected)={first:?}, max abs={max}"
    );
    Ok(())
}

/// Independent learned residual read. B2 contains a complete decoder-0 input;
/// real.safetensors contains an isolated trained decoder-1 attention input.
/// Neither consumes the current lookup or pretends to be a full model pass.
pub(super) struct Layer {
    pub site: String,
    input: MlxBuffer,
    norm: MlxBuffer,
    down: MlxBuffer,
    up: MlxBuffer,
    inject: MlxBuffer,
    coeff: MlxBuffer,
    normalized: MlxBuffer,
    low: MlxBuffer,
    mixed: MlxBuffer,
    registry: KernelRegistry,
}

impl Layer {
    pub fn new(
        gguf: &GgufFile,
        device: &MlxDevice,
        data: &SafeTensors<'_>,
        full: bool,
    ) -> Result<Self> {
        let (i, input) = if full {
            (1, "1.attn.input")
        } else {
            (0, "0.input")
        };
        let view = data.tensor(input)?;
        let [1, n, width] = view.shape()[..] else {
            anyhow::bail!("wrong B2 attention input")
        };
        let device_buffer =
            |suffix| gguf.load_tensor(&format!("blk.{i}.hc_attn_{suffix}.weight"), device);
        let down = device_buffer("down")?;
        let rank = down.shape()[0];
        let d = DType::BF16;
        Ok(Self {
            site: format!("{i}.attn.mixed"),
            input: upload(device, d, &[n, width], view.data())?,
            norm: device_buffer("norm")?,
            down,
            up: device_buffer("up")?,
            inject: device_buffer("inject")?,
            coeff: empty(device, d, &[n, 4])?,
            normalized: empty(device, d, &[n, width])?,
            low: empty(device, d, &[n, rank])?,
            mixed: empty(device, d, &[n, width / 4])?,
            registry: KernelRegistry::new(),
        })
    }

    pub fn input_bytes(&self) -> Result<&[u8]> {
        bytes(&self.input)
    }

    pub fn run(&mut self, device: &MlxDevice) -> Result<()> {
        self.mixed
            .as_logical_mut_slice::<u16>()?
            .fill(bf16::NAN.to_bits());
        let mut enc = device.command_encoder()?;
        gd::dispatch_residual_read(
            &mut enc,
            &mut self.registry,
            device,
            Rows::full(self.input.shape()[0] as u32),
            gd::ResidualRead {
                input: &self.input,
                norm: &self.norm,
                down: &self.down,
                up: &self.up,
                injection: Some((&self.inject, &self.coeff)),
                normalized: &self.normalized,
                low: &self.low,
                mixed: &self.mixed,
            },
        )?;
        enc.commit_and_wait()?;
        Ok(())
    }

    pub fn check(&self, data: &SafeTensors<'_>) -> Result<()> {
        compare(
            &self.site,
            bytes(&self.mixed)?,
            DType::BF16,
            data.tensor(&self.site)?.data(),
        )
    }
}

// For this isolated gate probe only, compute the two pre-gate projections
// independently of the native dispatch, from the actual gathered rows. No
// captured PLE values, keys, queries after normalization, or tails are inputs.
fn project(device: &MlxDevice, d: DType, batch: &Batch<'_>, weights: &[f32]) -> Result<MlxBuffer> {
    let n = batch.tokens.len();
    let h = batch.values.len() / n;
    let channels = weights.len() / h;
    let mut b = empty(device, d, &[n, channels])?;
    let projected = batch.values.chunks_exact(h).flat_map(|row| {
        weights.chunks_exact(h).map(move |w| {
            row.iter()
                .zip(w)
                .map(|(&x, &y)| bf16::from_bits(x).to_f64() * y as f64)
                .sum::<f64>() as f32
        })
    });
    if d == DType::BF16 {
        for (out, v) in b.as_logical_mut_slice::<u16>()?.iter_mut().zip(projected) {
            *out = bf16::from_f32(v).to_bits();
        }
    } else {
        for (out, v) in b.as_logical_mut_slice::<f32>()?.iter_mut().zip(projected) {
            *out = v;
        }
    }
    Ok(b)
}

struct Gate {
    key: Vec<f32>,
    value: Vec<f32>,
    nk: MlxBuffer,
    nq: MlxBuffer,
    nc: MlxBuffer,
    conv: MlxBuffer,
    registry: KernelRegistry,
}

impl Gate {
    fn new(gguf: &GgufFile, device: &MlxDevice, d: DType) -> Result<Self> {
        let weight = |suffix| {
            let name = format!("blk.1.ple_{suffix}.weight");
            if d == DType::BF16 {
                gguf.load_tensor(&name, device)
            } else {
                gguf.load_tensor_f32(&name, device)
            }
        };
        Ok(Self {
            key: gguf.read_tensor_f32_host("blk.1.ple_key.weight")?,
            value: gguf.read_tensor_f32_host("blk.1.ple_value.weight")?,
            nk: weight("norm_key")?,
            nq: weight("norm_query")?,
            nc: weight("norm_conv")?,
            conv: weight("conv1d")?,
            registry: KernelRegistry::new(),
        })
    }

    fn run(
        &mut self,
        device: &MlxDevice,
        batch: &Batch<'_>,
        slot: &Cache,
        query: &[u8],
    ) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer)> {
        let d = self.nk.dtype();
        let n = batch.tokens.len();
        let channels = 4 * batch.values.len() / n;
        let shape = [n, channels];
        let key = project(device, d, batch, &self.key)?;
        let value = project(device, d, batch, &self.value)?;
        let query = upload(device, d, &shape, query)?;
        let history = upload(device, d, &[channels, TAIL], batch.history(slot)?)?;
        let (norm, gated, out, next) = (
            empty(device, d, &shape)?,
            empty(device, d, &shape)?,
            empty(device, d, &shape)?,
            empty(device, d, &[channels, TAIL])?,
        );
        let mut enc = device.command_encoder()?;
        let rows = Rows::full(n as u32);
        gd::dispatch_ple_gate(
            &mut enc,
            &mut self.registry,
            device,
            rows,
            gd::PleGate {
                key: &key,
                query: &query,
                value: &value,
                norm_key: &self.nk,
                norm_query: &self.nq,
                norm_conv: &self.nc,
                gated: &gated,
                normalized: &norm,
            },
        )?;
        enc.memory_barrier();
        gd::dispatch_causal_conv(
            &mut enc,
            &mut self.registry,
            device,
            rows,
            gd::CausalConv {
                input: &norm,
                weight: &self.conv,
                ple_gated: Some(&gated),
                history: &history,
                next_history: &next,
                output: &out,
            },
        )?;
        enc.commit_and_wait()?;
        Ok((norm, out, next))
    }
}

type Sites<'a> = HashMap<String, TensorView<'a>>;

fn other<'a>(sites: &'a Sites<'_>, at: usize, r: Request) -> Result<Payload<'a>> {
    let name = match r.plane.component {
        Component::Recurrent(i) => format!("{i}.state"),
        Component::Convolution(i) => format!("{i}.conv0"),
        Component::Keys(i) => format!("{i}.keys"),
        Component::Values(i) => format!("{i}.values"),
        Component::Pools(i) => format!("{i}.pools"),
        Component::RawTail(i) => format!("{i}.tail"),
        c => anyhow::bail!("unexpected B2 cache component {c:?}"),
    };
    let src = sites
        .get(&format!("cache.{at}.{name}"))
        .context("missing B2 target plane")?
        .data();
    Ok(Payload::Host(&src[r.first_row * r.plane.row_bytes..]))
}

fn chunks(
    source: &Descriptor,
    gate: &mut Gate,
    device: &MlxDevice,
    budget: Budget,
    data: &SafeTensors<'_>,
    schedule: &str,
) -> Result<()> {
    let oracle = Oracle::new(data, false)?;
    let n = oracle.tokens.len();
    let d = gate.nk.dtype();
    let precision = if d == DType::BF16 {
        Precision::Bf16
    } else {
        Precision::F32
    };
    let envelope = Envelope {
        budget,
        tokens: n,
        boundaries: 1,
        precision,
    };
    let mut cache = slot(source, n, precision)?;
    let cancel = AtomicBool::new(false);
    let mut reader = source.load(Placement::SsdPrefetch, envelope, None, &cancel)?;
    let stride = 4 * source.embedding_width() * d.size_of();
    let sites: Sites<'_> = data.tensors().into_iter().collect();
    let full = source.width == 128;
    let mut begin = 0;
    for end in 1..=n {
        let tail = if full {
            "cache.1.conv1".into()
        } else {
            format!("cache.{end}.1.conv1")
        };
        let Some(expected) = sites.get(&tail) else {
            continue;
        };
        let batch = reader.gather(&cache, &oracle.tokens[begin..end], &cancel, || Ok(()))?;
        oracle.compare(&batch, begin)?;
        let range = begin * stride..end * stride;
        let (norm, out, next) = gate.run(
            device,
            &batch,
            &cache,
            &sites["1.input"].data()[range.clone()],
        )?;
        compare("1.ple", bytes(&out)?, d, &sites["1.ple"].data()[range])?;
        compare(&tail, bytes(&next)?, d, expected.data())?;
        if !full {
            let cuts = [end - begin];
            batch
                .roll(&cache, bytes(&norm)?, &cuts)?
                .prepare(&mut cache, &[], 1 << 20, end - begin, |_, r| {
                    other(&sites, end, r)
                })?
                .publish();
            ensure!(
                cache.read(Component::PleConvolution)? == bytes(&next)?,
                "stage=rolled-tail schedule={schedule} end={end}"
            );
            ensure!(
                cache.read(Component::PleHashes)?
                    == bytemuck::cast_slice::<_, u8>(&oracle.hashes[..end * HEADS]),
                "stage=committed-hash end={end}"
            );
            let ids = ints(data, &format!("cache.{end}.1.conv2"))?;
            ensure!(
                cache.progress().target.lookback.map(u64::from).as_slice() == ids,
                "stage=committed-ids end={end}"
            );
        }
        println!(
            "{}",
            json!({"stage":"native-ple", "schedule":schedule,"start":begin,"end":end,"width":source.embedding_width(),
            "output_sha256":hex::encode(Sha256::digest(bytes(&out)?)), "tail_sha256":hex::encode(Sha256::digest(bytes(&next)?)),
            "cache_committed":!full, "charge":reader.charge()})
        );
        begin = end;
    }
    ensure!(begin == n, "missing final B2 PLE capture");
    Ok(())
}

pub(super) fn replay(
    set: &VerifiedSet,
    source: &Descriptor,
    device: &MlxDevice,
    cap: usize,
    reserve: usize,
    initial: &SafeTensors<'_>,
) -> Result<()> {
    let before = observe(device)?;
    for (precision, d) in [("bf16", DType::BF16), ("f32", DType::F32)] {
        let mut gate = Gate::new(set.text(), device, d)?;
        let budget = Budget::observe(Some(device), reserve)?.cap(cap, cap);
        if source.width == 128 {
            chunks(source, &mut gate, device, budget, initial, "real.isolated")?;
            break;
        }
        for schedule in ["serial", "split", "prefill"] {
            let name = format!("{precision}.{schedule}");
            let proof = checked(&format!("{name}.safetensors"))?;
            chunks(
                source,
                &mut gate,
                device,
                budget,
                &SafeTensors::deserialize(&proof)?,
                &name,
            )?;
        }
    }
    let after = observe(device)?;
    println!(
        "{}",
        json!({"stage":"native-replay-resources","before":before,"after":after,
        "process_disk_read_bytes":after.disk_read_bytes-before.disk_read_bytes})
    );
    Ok(())
}
