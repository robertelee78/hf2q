//! ADR-066 G6 and R12. What the served Flash-1214 graph can run on, and the
//! memory it allocates while it runs. Capacity checks stay with the plan.
use super::ResourcePlan;
use crate::inference::models::deepseek4::{
    engram::{reader::EngramReaderConfig, EngramInputs},
    resource_admission::{add, product, ScratchBasis},
    Deepseek4Config, Deepseek4Variant,
};
use crate::serve::gpu::GpuContext;
use anyhow::Result;
use mlx_native::ops::flash_attn_prefill_tensor::flash_attn_prefill_tensor_available;

/// The kernels a GPU can run, not which Mac it sits in.
#[derive(Clone, Copy, Default)]
pub(super) struct Gpu {
    /// Served kernels need the Metal tensor API and the M5 register layout,
    /// the only one mlx-native compiles them for.
    pub served: bool,
    /// mlx-native accepts grouped prompts of up to 8192 rows only here.
    pub wide: bool,
    /// The GPU could run the served kernels, but this macOS cannot.
    pub needs_macos: bool,
}

impl Gpu {
    /// Ask the device itself, before anything is mapped.
    pub fn probe(ctx: &mut GpuContext) -> Result<Self> {
        let device = ctx.device().clone();
        let mut gpu = Self::named(&device.name());
        if gpu.served && !flash_attn_prefill_tensor_available(ctx.split().1, &device, 512)? {
            gpu = Self::OLD_MACOS;
        }
        Ok(gpu)
    }

    /// The same answer without opening Metal, for `info` and downloads.
    pub fn expected() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use sysctl::Sysctl;
            let read = |name| sysctl::Ctl::new(name).and_then(|c| c.value_string()).ok();
            // mlx-native runs the tensor kernels from macOS 26.2 on.
            let version = read("kern.osproductversion").and_then(|v| {
                let mut parts = v.trim().split('.').map(str::parse::<u32>);
                Some((parts.next()?.ok()?, parts.next().and_then(Result::ok).unwrap_or(0)))
            });
            if let (Some(version), Some(chip)) = (version, read("machdep.cpu.brand_string")) {
                let gpu = Self::named(chip.trim());
                return if gpu.served && version < (26, 2) { Self::OLD_MACOS } else { gpu };
            }
        }
        Self::default()
    }

    const OLD_MACOS: Self = Self { served: false, wide: false, needs_macos: true };

    fn named(chip: &str) -> Self {
        Self {
            served: chip.starts_with("Apple M5"),
            wide: chip == "Apple M5 Ultra",
            needs_macos: false,
        }
    }
}

pub(super) fn retained() -> bool {
    std::env::var_os("MLX_UNRETAINED_REFS").is_none()
        && std::env::var_os("MLX_NO_RESIDENCY_SET").is_none()
}

/// Replace the synthetic scratch bound by what the served graph allocates.
/// `loading` is memory that only exists before the first request.
pub(super) fn plan(
    plan: &mut ResourcePlan,
    cfg: &Deepseek4Config,
    wide: bool,
    loading: u64,
) -> Result<()> {
    let Deepseek4Variant::V41Flash1017(extra) = &cfg.variant else {
        unreachable!()
    };
    let slots = u64::from(plan.envelope.slots);
    // Lanes score one after another in the same tile: 256 queries against
    // every key, F32 scores plus two I32 merge banks, in power-of-two buckets.
    let index = product(
        &[256 * 12, plan.envelope.context_tokens.next_power_of_two()],
        "index score tile",
    )?;
    // Layer buffers, which the steps of a layer share. With 2048 rows a prompt
    // of 85K tokens took 1.68 GB, index tile included; this allows 2.0 GB.
    let pass = |rows: u64| add(product(&[rows, 800_000], "layer buffers")?, index, "one pass");
    let joint = plan.envelope.prefill_rows;
    if wide {
        plan.envelope.prefill_rows = 8192;
        let staging = u64::try_from(EngramInputs::planned_staging(
            &extra.engram,
            8192,
            EngramReaderConfig::FLASH1017_WORKERS,
            EngramReaderConfig::default().io_policy,
        )?)?;
        // Sliced prefill adds the span in use, the one read ahead of it and
        // one for a short prompt that passes.
        plan.engram_staging_bytes = 4 * staging;
    }
    let rows = plan.envelope.prefill_rows;
    let mut scratch = pass(rows)?;
    if slots > 1 {
        // A parked prompt, or buffers carried into the next step, stay alive
        // while the other conversations run a pass of their own.
        scratch = add(scratch, pass(joint)?, "overlapping pass")?;
    }
    // ForwardArena: two HC mixes, compressed rows, keys, picks and blocks.
    let arenas = product(&[rows, 11_552, slots], "slot arenas")?;
    plan.prefill_scratch_bytes = Some(add(scratch.max(loading), arenas, "served scratch")?);
    plan.scratch_basis = ScratchBasis::Flash1214Served { wide };
    // For what no term names. One conversation of 85K tokens stayed 0.7 GB
    // below its plan on a 128 GB shape; three more each add a part.
    plan.runtime_reserve_bytes = (768 + 427 * (slots - 1)) << 20;
    Ok(())
}

/// Both graphs count every term, so the system keeps a sixteenth, as Metal's
/// own limit does on large hosts, and never less than 22 GiB. With 20 GiB
/// swap grew on a 128 GiB Mac; with 22 it did not in 30 minutes of work.
pub(super) fn os_reserve(physical: u64) -> u64 {
    (physical / 16).max(22 << 30)
}
