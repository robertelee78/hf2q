//! Allocation bounds, not H payload estimates. Shared Metal storage counts
//! once in unified memory. The pread page cache is distinct from those roots.
use super::super::{graph, state, VisitPlan, WIDTH};
use super::{super::wide::Reading, experts, Context, VerifiedSet};
use crate::serve::resident_memory::Commitment;
use anyhow::{ensure, Result};
use mlx_native::{GgmlType, GgufFile};
use serde::Serialize;

const W: u64 = WIDTH as u64;
const K: u64 = 8 * 128;
const WINDOW: u64 = 1024;
const PADDED: u64 = 201_024;
const METADATA: u64 = 4096;

fn sum(parts: &[u64]) -> Result<u64> {
    parts.iter().try_fold(0_u64, |n, &part| {
        n.checked_add(part).context("Inkling commitment overflow")
    })
}

fn times(n: u64, bytes: u64) -> Result<u64> {
    n.checked_mul(bytes).context("Inkling allocation overflow")
}

fn round(bytes: u64, page: u64) -> Result<u64> {
    bytes
        .checked_next_multiple_of(page)
        .context("Inkling page rounding overflow")
}

// The artifact is authenticated before planning. The loader materializes
// dense and packed roots directly, not a mapping and not decoded experts.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bank {
    pub(super) columns: usize,
    pub(super) weights: u64,
    pub(super) head: u64,
    pub(super) page_cache: u64,
    pub(super) staging: u64,
    pub(super) largest: u64,
    /// The projections of all visits have a kernel for tiles.
    pub(super) tiles: bool,
}

impl Bank {
    fn read(set: &VerifiedSet, page: u64) -> Result<Self> {
        let mut bank = Self { columns: PADDED as usize, ..Default::default() };
        // The C2 integrity pass reads all three members, even on the text-only
        // route. Count their entire possible file cache without reclaim credit.
        for file in [&set.text, &set.projector, &set.draft] {
            let length = file
                .shard_info(0)
                .context("missing Inkling member")?
                .file_len;
            bank.page_cache = sum(&[bank.page_cache, round(length, page)?])?;
        }
        {
            let file = &set.text;
            for name in file.tensor_names() {
                // ExpertCodec checks the raw operands in the file; Layer::load
                // uploads only the derived .scale, in addition to packed rows.
                if name.ends_with(".amax") || name.ends_with(".outer_scale_denominator") {
                    continue;
                }
                let tensor = file.tensor_info(name).context("missing Inkling tensor")?;
                let bytes = u64::try_from(tensor.byte_len)?;
                let roots = if name.ends_with(".ffn_gate_up_exps.weight") {
                    2 // separate gate and up allocations
                } else {
                    1
                };
                ensure!(bytes > 0 && bytes % roots == 0, "invalid extent: {name}");
                let root = bytes / roots;
                bank.largest = bank.largest.max(root);
                let owner = match name {
                    "output.weight" => &mut bank.head,
                    "loop_queries" | "loop_kv_queries" => &mut bank.staging,
                    _ => &mut bank.weights,
                };
                *owner = sum(&[*owner, times(roots, round(root, page)?)?])?;
            }
        }
        // All-literal banks fit the original extents. Charge one index root
        // per Q, gate and output matrix. The output has the widest input
        // strip; all loads are serial.
        bank.weights = sum(&[
            bank.weights,
            times(24 * 2, round(4 * 3072, page)?)?,
            times(24, round(4 * W, page)?)?,
        ])?;
        let staging = state::PackedOutput::STAGING_BYTES;
        bank.staging = sum(&[bank.staging, round(staging as u64, page)?])?;
        bank.head = sum(&[bank.head, round(4 * PADDED, page)?])?;
        Ok(bank)
    }

    pub(super) fn public(file: &GgufFile, page: u64, buffer_limit: u64) -> Result<Self> {
        use crate::convert::arch::inkling2_loop::{
            catalog::{catalog, Component, Storage},
            public_tensor_name,
        };

        let mapped = file.mapped_tensor_storage_plan_with_limits(
            usize::try_from(page)?,
            usize::try_from(buffer_limit)?,
        )?;
        let mut bank = Self {
            columns: file.tensor_info("output.weight").context("missing output.weight")?.shape[0],
            tiles: true,
            // These are the actual shared Metal roots, including their page
            // prefixes and tails. Their file-backed pages are NOT a second
            // filesystem-cache charge.
            weights: u64::try_from(mapped.storage_plan().physical_byte_len())?,
            ..Default::default()
        };
        for segment in mapped.segments() {
            bank.largest = bank.largest.max(u64::try_from(segment.root_byte_len())?);
        }
        for spec in catalog()
            .values()
            .filter(|t| t.component == Component::Text && matches!(t.storage, Storage::Dense))
        {
            let internal = spec.destination.as_str();
            let suffix = if let Some(rest) = internal.strip_prefix("blk.") {
                rest.split_once('.')
                    .context("invalid Inkling catalog name")?
                    .1
            } else {
                internal
            };
            if internal.ends_with(".amax")
                || internal.ends_with(".outer_scale_denominator")
                || matches!(internal, "loop_queries" | "loop_kv_queries")
                || suffix.starts_with("ffn_gate_inp.")
                || super::super::load::public::projection(suffix)
            {
                if suffix.starts_with("attn_") {
                    let info = file.tensor_info(&public_tensor_name(internal));
                    bank.tiles &= info.is_some_and(|t| t.ggml_type == GgmlType::Q8_0);
                }
                continue;
            }
            let name = public_tensor_name(internal);
            let info = file
                .tensor_info(&name)
                .with_context(|| format!("missing {name}"))?;
            // Public small state/controller tensors are decoded and uploaded
            // in the catalog dtype, not retained in their on-disk scalar dtype.
            let bytes = spec.byte_len();
            bank.weights = sum(&[bank.weights, round(bytes, page)?])?;
            bank.largest = bank.largest.max(bytes);
            let floats = spec
                .shape
                .iter()
                .try_fold(4, |n, &v| times(n, u64::from(v)))?;
            // Decode can retain encoded input plus F32 output; a layout
            // transpose can instead retain two F32 vectors.
            bank.staging = bank.staging.max(round(
                sum(&[floats, floats.max(u64::try_from(info.byte_len)?)])?,
                page,
            )?);
        }
        for physical in 6..18 {
            let name = format!("blk.{physical}.loop_msg_query.weight");
            let info = file
                .tensor_info(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                info.shape == [4, WIDTH],
                "{name}: invalid message query shape"
            );
            let bytes = 4 * 4 * W;
            bank.weights = sum(&[bank.weights, round(bytes, page)?])?;
            bank.largest = bank.largest.max(bytes);
            bank.staging = bank
                .staging
                .max(round(sum(&[bytes, u64::try_from(info.byte_len)?])?, page)?);
        }
        for name in file.tensor_names() {
            let info = file.tensor_info(name).context("missing public tensor")?;
            if info.ggml_type == GgmlType::NVFP4 && name.ends_with("_exps.weight") {
                let scale = format!(
                    "{}.scale",
                    name.strip_suffix(".weight")
                        .context("expert weight suffix")?
                );
                if file.tensor_info(&scale).is_none() {
                    // Layer::load owns unity outer factors only when no
                    // public scale tensor exists. Joined half views share it.
                    bank.weights = sum(&[bank.weights, round(4 * 128, page)?])?;
                    bank.largest = bank.largest.max(4 * 128);
                }
            }
        }
        Ok(bank)
    }
}

/// Directory-only description of the canonical three-layer DSpark loader.
/// No file borrow, decoded weights, mmap or Metal owner survives preflight.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Drafter {
    pub(super) weights: u64,
    pub(super) staging: u64,
    pub(super) largest: u64,
}

impl Drafter {
    pub(super) fn read(file: &GgufFile, page: u64, buffer_limit: u64) -> Result<Self> {
        const RANK: u64 = 256;
        const VOCAB: u64 = super::super::VOCAB as u64;
        ensure!(super::super::draft::matches(file), "not a canonical Inkling drafter");
        let mapped = file.mapped_tensor_storage_plan_with_limits(
            usize::try_from(page)?,
            usize::try_from(buffer_limit)?,
        )?;
        let mut resources = Self {
            weights: u64::try_from(mapped.storage_plan().physical_byte_len())?,
            ..Default::default()
        };
        for segment in mapped.segments() {
            resources.largest = resources.largest.max(u64::try_from(segment.root_byte_len())?);
        }
        let extent = |name: &str, shape: &[u64]| -> Result<u64> {
            let info = file.tensor_info(name).with_context(|| format!("missing {name}"))?;
            ensure!(
                info.shape.iter().map(|&n| n as u64).eq(shape.iter().copied()),
                "{name}: noncanonical drafter shape"
            );
            Ok(u64::try_from(info.byte_len)?)
        };
        let mut decode_peak = 0;
        let mut vector = |name: &str, n: u64| -> Result<()> {
            let info = file.tensor_info(name).with_context(|| format!("missing {name}"))?;
            let elements = info.shape.iter().try_fold(1, |total, &dim| {
                times(total, dim as u64)
            })?;
            ensure!(elements == n, "{name}: noncanonical drafter vector size");
            let encoded = u64::try_from(info.byte_len)?;
            let bytes = times(4, n)?;
            resources.weights = sum(&[resources.weights, round(bytes, page)?])?;
            resources.largest = resources.largest.max(bytes);
            decode_peak = decode_peak.max(sum(&[round(encoded, page)?, round(bytes, page)?])?);
            Ok(())
        };
        for layer in 0..3 {
            for (name, n) in [
                ("ctx_mix", 4), ("ctx_norm", W), ("attn_norm", W), ("ffn_norm", W),
                ("attn_q_norm", 128), ("attn_k_norm", 128), ("attn_k_ctx_norm", 128),
            ] {
                vector(&format!("blk.{layer}.{name}.weight"), n)?;
            }
        }
        for (name, n) in [
            ("output_norm.weight", W), ("markov_ctx_mix.weight", 4),
            ("markov_ctx_norm.weight", W), ("joint_proj.bias", 3 * RANK),
            ("markov_w2.bias", VOCAB),
        ] {
            vector(name, n)?;
        }
        for layer in 0..3 {
            for (name, rows, columns) in [
                ("attn_q", 3072, W), ("attn_k", K, W), ("attn_v", K, W),
                ("attn_k_ctx", K, W), ("attn_v_ctx", K, W),
                ("attn_output", W, 3072), ("ffn_gate", 4 * W, W),
                ("ffn_up", 4 * W, W), ("ffn_down", W, 4 * W),
            ] {
                extent(&format!("blk.{layer}.{name}.weight"), &[rows, columns])?;
            }
        }
        extent("joint_proj.weight", &[3 * RANK, 2 * (RANK + W)])?;
        extent("markov_w2.weight", &[VOCAB, RANK])?;
        let mask_encoded = round(extent("mask_embd.weight", &[7, W])?, page)?;
        let lookup_encoded = round(extent("markov_w1.weight", &[VOCAB, RANK])?, page)?;
        let masks = round(4 * 7 * W, page)?;
        let lookup = round(4 * VOCAB * RANK, page)?;
        // The masks and F32 lookup remain host locals until load returns.
        // Decoding owns encoded bytes plus the widened F32 result; upload
        // writes directly into its final typed buffer, without a second copy.
        resources.staging = sum(&[
            masks,
            lookup,
            mask_encoded.max(lookup_encoded).max(decode_peak),
            round(4 * 64, page)?, // frequency host vector
        ])?;
        resources.weights = sum(&[
            resources.weights,
            round(2 * VOCAB * RANK, page)?, // uploaded BF16 lookup
            round(4 * 64, page)?, // uploaded frequency
        ])?;
        resources.largest = resources.largest.max(2 * VOCAB * RANK);
        Ok(resources)
    }
}

// Exact B3 owner names. Only image-capable serving places the projector.
#[derive(Debug, Default, Serialize)]
pub(super) struct Owners {
    pub(super) weights: u64,
    projector: u64,
    head: u64,
    pub(super) target_kv: u64,
    pub(super) conv: u64,
    depth_messages: u64,
    pub(super) routing: u64,
    pub(super) checkpoints: u64,
    pub(super) pending: u64,
    grammar: u64,
    modifiers: u64,
    media: u64,
    staging: u64,
    pub(super) scratch: u64,
    prepared: u64,
    allocator: u64,
}

impl Owners {
    pub(super) fn commitment(&self) -> Result<Commitment> {
        Ok(Commitment {
            model_file_bytes: sum(&[self.weights, self.projector, self.head])?,
            plane_bytes: self.prepared,
            kv_budget_bytes: sum(&[self.target_kv, self.conv])?,
            scratch_bytes: sum(&[
                self.depth_messages,
                self.routing,
                self.checkpoints,
                self.pending,
                self.grammar,
                self.modifiers,
                self.media,
                self.staging,
                self.scratch,
                self.allocator,
            ])?,
            ..Default::default()
        })
    }
}

/// Per-lane subsets of the owner totals, not additional charges.
#[derive(Debug, Serialize)]
struct Lane {
    global_kv: u64,
    local_kv: u64,
    conv: u64,
    undo_journals: u64,
    prompt_scratch: u64,
    checkpoint: u64,
}

impl Lane {
    fn new(capacity: u32, page: u64, public: bool, prompt_rows: usize) -> Result<Self> {
        let visits = VisitPlan::reference().0;
        let n = visits.len() as u64;
        let globals = visits.iter().filter(|v| v.global).count() as u64;
        let locals = n - globals;
        let b = |width| round(2 * width, page);
        let f = |width| round(4 * width, page);
        let global_kv = times(2 * globals, b(K * u64::from(capacity))?)?;
        let local_kv = times(2 * locals, b(K * WINDOW)?)?;
        let conv = times(2 * n, sum(&[b(4 * K)?, b(4 * W)?])?)?;
        // Planes of one row of a prompt tile: projected Q/relative/sink/gate,
        // raw K,V and two writers, normalized Q/relative/K/V, gated output.
        let q = 24 * 128;
        let rel = 24 * 16;
        let row = sum(&[
            f(q)?,
            f(rel)?,
            f(24)?,
            f(q)?,
            f(K)?,
            f(K)?,
            f(W)?,
            f(W)?,
            b(q)?,
            b(rel)?,
            b(K)?,
            b(K)?,
            f(q)?,
        ])?;
        // The journal of the row or tile under way, and the one that can
        // take back the last committed row.
        let undo_journals = times(2, b(n * (4 * K + 2 * W))?)?;
        // A suspended prompt tile retains two row sets (local/global), one
        // expert workspace pair, loop state, stream uploads and a compact
        // undo. Round rows separately to upper-bound every ragged tail.
        // Only local KV can wrap. One global prompt plane is shared across
        // visits; a split tile needs at least two rows after the first block.
        // Tensor operands are allocated in blocks of 64 rows.
        let rows = match u64::from(capacity).min(prompt_rows as u64) {
            rows if public => rows.next_multiple_of(64),
            rows => rows,
        };
        let prompt_scratch = if rows == 1 {
            0
        } else {
            let tile = times(
                rows,
                sum(&[
                    times(2, row)?,
                    times(2, f(8 * 4)?)?,
                    if public { 0 } else { routing(page)? },
                    // Four blocks, bank, live, taps, messages, normalized
                    // inputs, residuals, controller work and writer scratch.
                    times(40, f(W)?)?,
                ])?,
            )?;
            // No visit displaces more keys and values than its ring holds.
            let saved = b(2 * locals * K * rows.min(WINDOW) + 8 * n * (K + W))?;
            let grouped = if public {
                // One F32 public workspace belongs to each suspended tile.
                public_routing(rows, page)?.0
            } else {
                match experts::grouped_words(rows as usize) {
                    // NV and MX each retain one map and one reusable activation plane.
                    Some([map, pairs]) => times(2, sum(&[f(map as u64)?, f(pairs as u64)?])?)?,
                    None => 0,
                }
            };
            // Four persistent prompt gates: input, message, paired rows,
            // bottleneck, forget, gain and BF16 result per stream.
            let gates = times(
                4,
                sum(&[
                    times(4, f(rows * W)?)?,
                    f(2 * rows * W)?,
                    f(rows * 64)?,
                    b(rows * W)?,
                ])?,
            )?;
            let partitions = if u64::from(capacity) > WINDOW + 1 {
                (rows * u64::from(capacity).div_ceil(WINDOW))
                    .min(super::super::Target::PREFILL_PARTITIONS as u64)
            } else {
                0
            };
            sum(&[
                tile,
                saved,
                f(partitions * 24 * 130)?,
                grouped,
                gates,
                f(rows * 10)?,
                // One row of each visit, and the flags of the three blends.
                b(2 * n * (2 * K + W))?,
                times(3, f(1)?)?,
            ])?
        };
        // A full host snapshot per lane, including the four histories. Allow
        // separate rounded allocations even when the codec packs them tighter.
        let checkpoint = sum(&[global_kv, local_kv, conv, round(METADATA, page)?])?;
        Ok(Self {
            global_kv,
            local_kv,
            conv,
            undo_journals,
            prompt_scratch,
            checkpoint,
        })
    }
}

/// A resource plan is not a reservation. Both graphs acquire one cohort
/// lease covering all selected weights, prepared views and lane owners.
#[derive(Debug, Serialize)]
pub(crate) struct Plan {
    pub(crate) capacity: usize,
    pub(crate) slots: usize,
    /// Rows of a full prompt tile, and the kernels that run it.
    pub(crate) prompt_rows: usize,
    /// Rows of the tile for a conversation that reads alone, one at a time.
    pub(crate) widest_rows: usize,
    pub(crate) reading: Reading,
    /// Whether a tile can keep positions on its way.
    pub(crate) tall: bool,
    pub(crate) page: u64,
    head_columns: usize,
    pub(crate) largest_buffer: u64,
    pub(crate) charge: u64,
    pub(super) owners: Owners,
    page_cache_in_staging: u64,
    target_per_lane: Lane,
}

impl Plan {
    pub(super) fn add_drafter(&mut self, resources: Drafter) -> Result<()> {
        let page = self.page;
        let p = |bytes| round(bytes, page);
        let vocab = super::super::VOCAB as u64;
        let kv = times(self.slots as u64, sum(&[
            times(4, p(2 * K * WINDOW)?)?,
            times(2, p(2 * K * self.capacity as u64)?)?,
        ])?)?;
        let prompt_rows = self.widest_rows as u64;
        let lanes = self.slots.min(graph::LANES) as u64;
        let rows = 8 * lanes;
        let context_rows = prompt_rows.max(3 * graph::ROWS as u64).max(rows);
        let guesses = 7.max(graph::ROWS as u64);
        // Memory::feature, output token IDs and their chances, five independent
        // prompt captures (three taps, terminal mix, normalized terminal),
        // the BF16 normalization producer, controller stats and U32 status. These survive
        // suspended prompt tiles.
        // Writing-window captures already live in Graph::sizes(graph::ROWS).
        let lane = sum(&[
            p(4 * W)?, times(2, p(4 * 7)?)?,
            times(5, p(4 * prompt_rows * W)?)?,
            p(2 * prompt_rows * W)?, p(4 * prompt_rows * 10)?, p(4)?,
        ])?;
        let mut scratch = times(self.slots as u64, lane)?;
        let mut largest = resources.largest.max(2 * K * WINDOW.max(self.capacity as u64));
        // Each entry is one actual Drafter::load root, not a summed payload.
        for bytes in [
            4 * context_rows * W,
            4 * rows * W, 4 * rows * W, 4 * rows * W, 4 * rows * W,
            4 * rows * 3072, 4 * context_rows * K, 4 * context_rows * K,
            2 * rows * 3072, 2 * rows * K, 2 * rows * K,
            4 * rows * 3072, 4 * rows * 4 * W, 4 * rows * 4 * W,
            4 * guesses * self.head_columns as u64,
            4 * lanes * 2 * (256 + W), 4 * lanes * 3 * 256,
            4 * lanes * 256, 4 * lanes * 256, 4 * lanes * vocab,
            4 * lanes * vocab.div_ceil(1024) * 4,
            // Attention parts of the conversations after the first.
            4 * (lanes - 1) * 8 * 24 * 128 * 130,
        ] {
            scratch = sum(&[scratch, p(bytes)?])?;
            largest = largest.max(bytes);
        }
        self.charge = sum(&[self.charge, resources.weights, kv, scratch, resources.staging])?;
        self.owners.weights = sum(&[self.owners.weights, resources.weights])?;
        self.owners.target_kv = sum(&[self.owners.target_kv, kv])?;
        self.owners.scratch = sum(&[self.owners.scratch, scratch])?;
        self.owners.staging = sum(&[self.owners.staging, resources.staging])?;
        self.largest_buffer = self.largest_buffer.max(largest);
        Ok(())
    }

    pub(super) fn add_glp(&mut self) -> Result<()> {
        // One bounded GGUF, 48 shared F32 vectors, one boundary save per lane.
        let plane = |rows: usize| round(4 * W * self.capacity.min(rows) as u64, self.page);
        let (plane, widest) = (plane(self.prompt_rows)?, plane(self.widest_rows)?);
        self.owners.modifiers = sum(&[
            round(1 << 20, self.page)?,
            times(48, round(4 * W, self.page)?)?,
            times(self.slots as u64, plane)?,
            widest - plane,
        ])?;
        self.charge = sum(&[self.charge, self.owners.modifiers])?;
        self.largest_buffer = self.largest_buffer.max(widest);
        Ok(())
    }

    pub(super) fn add_vision(&mut self, queue: usize) -> Result<()> {
        use crate::inference::models::inkling2_loop::{vision, MAX_IMAGE_TOKENS};
        let tokens = self.capacity.min(MAX_IMAGE_TOKENS);
        // Only one tower and one in-flight layer across the whole cohort.
        let tower = round(vision::serving_bytes(tokens) as u64, self.page)?;
        let media = media_bytes(queue, self.slots, tokens, self.page)?;
        self.charge = sum(&[self.charge, tower, media])?;
        self.owners.projector = tower;
        self.owners.media = media;
        self.largest_buffer = self
            .largest_buffer
            .max(round(vision::largest_buffer(tokens) as u64, self.page)?);
        Ok(())
    }

    pub(crate) fn checkpoint_bytes(&self) -> u64 {
        self.target_per_lane.checkpoint
    }

    /// All slots are already allocated; the scheduler need not grow them.
    pub(crate) fn fixed_kv_budget(&self) -> Result<u64> {
        Ok(self.owners.commitment()?.kv_budget_bytes)
    }

    pub(crate) fn for_set(
        set: &VerifiedSet,
        capacity: usize,
        slots: usize,
        page: u64,
    ) -> Result<Self> {
        ensure!(page.is_power_of_two(), "invalid Inkling page size");
        Self::build(Bank::read(set, page)?, capacity, slots, page)
    }

    pub(super) fn public_from_bank(
        bank: Bank,
        capacity: usize,
        slots: usize,
        page: u64,
        queue: usize,
        projector: Option<&GgufFile>,
        wide_rows: Option<usize>,
    ) -> Result<Self> {
        use crate::inference::models::inkling2_loop::{vision, MAX_IMAGE_TOKENS};

        let mut plan = Self::build_mode(bank, capacity, slots, page, true, wide_rows)?;
        if let Some(file) = projector {
            let tokens = capacity.min(MAX_IMAGE_TOKENS);
            plan.add_public_projector(file, vision::Tower::public_resources(file, tokens)?)?;
            let media = media_bytes(queue, slots, tokens, page)?;
            plan.owners.media = media;
            plan.charge = sum(&[plan.charge, media])?;
        }
        Ok(plan)
    }

    fn add_public_projector(
        &mut self,
        file: &GgufFile,
        resources: crate::inference::models::inkling2_loop::vision::storage::PublicResources,
    ) -> Result<()> {
        // Companion resources include logical mapped matrices and decoded
        // constants. Each matrix is currently mapped separately: allow both a
        // page prefix and tail per tensor, not a duplicate whole-file cache.
        let padding = times(u64::try_from(file.tensor_count())?, times(2, self.page)?)?;
        let resident = sum(&[u64::try_from(resources.resident_bytes)?, padding])?;
        let scratch = round(u64::try_from(resources.scratch_bytes)?, self.page)?;
        self.owners.projector = sum(&[self.owners.projector, resident])?;
        self.owners.scratch = sum(&[self.owners.scratch, scratch])?;
        self.charge = sum(&[self.charge, resident, scratch])?;
        let largest = round(
            sum(&[u64::try_from(resources.largest_buffer)?, self.page - 1])?,
            self.page,
        )?;
        self.largest_buffer = self.largest_buffer.max(largest);
        Ok(())
    }

    pub(super) fn build(bank: Bank, capacity: usize, slots: usize, page: u64) -> Result<Self> {
        Self::build_mode(bank, capacity, slots, page, false, None)
    }

    fn build_mode(
        bank: Bank,
        capacity: usize,
        slots: usize,
        page: u64,
        public: bool,
        wide_rows: Option<usize>,
    ) -> Result<Self> {
        let widest_rows = wide_rows.unwrap_or(super::super::Target::PREFILL_ROWS);
        let prompt_rows = widest_rows.min(super::super::Target::SHARED_ROWS);
        ensure!((1..=1 << 20).contains(&capacity), "invalid Inkling context");
        ensure!((1..=8).contains(&slots), "invalid Inkling slot count");
        ensure!(page.is_power_of_two(), "invalid Inkling page size");
        let lane = Lane::new(capacity as u32, page, public, prompt_rows)?;
        let widest = Lane::new(capacity as u32, page, public, widest_rows)?;
        let count = slots as u64;
        let p = |bytes| round(bytes, page);
        let owners = Owners {
            weights: bank.weights,
            head: bank.head,
            target_kv: times(count, sum(&[lane.global_kv, lane.local_kv])?)?,
            conv: times(count, lane.conv)?,
            checkpoints: times(count, lane.checkpoint)?,
            pending: times(count, lane.undo_journals)?,
            // The embedding of the next row and other small host rows.
            depth_messages: times(4 * count, p(4 * W)?)?,
            // Every target row count is cached, even with one serving lane.
            routing: (1..=graph::ROWS).try_fold(0, |total, rows| {
                sum(&[total, graph_routing(rows, page, public)?])
            })?,
            // One transpose at load. One physical four-stream query per
            // middle layer coexists with the original two query matrices.
            staging: sum(&[
                bank.page_cache,
                bank.staging,
                if public { 0 } else { p(4 * W * 2)? },
                if public {
                    0
                } else {
                    p(experts::PANEL_STAGING as u64)?
                },
            ])?,
            prepared: sum(&[
                if public { 0 } else { times(12, p(4 * W * 4)?)? },
                p(state::ordered::Depth::TABLE_BYTES as u64)?,
                p(state::ordered::gate::Controller::GATE_TABLE_BYTES as u64)?,
            ])?,
            // The planes of the writing graph, once for all conversations, a
            // returned row of scores for each, and the prompt tiles.
            scratch: sum(&[
                graph::Graph::sizes(graph::ROWS, bank.columns)
                    .into_iter()
                    .try_fold(0, |total, bytes| sum(&[total, p(bytes as u64)?]))?,
                times(count, sum(&[p(4 * bank.columns as u64)?, lane.prompt_scratch])?)?,
                widest.prompt_scratch - lane.prompt_scratch,
            ])?,
            // Separate provisional margin for driver, allocator caches,
            // pipeline registries, descriptors, metadata and host containers.
            allocator: p(super::ALLOCATOR_MARGIN)?,
            ..Default::default()
        };
        // No individual scratch/preparation root approaches the authenticated
        // padded head. Host snapshots are not individual Metal allocations.
        let graph_largest = graph::Graph::sizes(graph::ROWS, bank.columns)
            .into_iter().max().unwrap_or(0) as u64;
        let mut largest_buffer = bank.largest
            .max(2 * K * WINDOW.max(capacity as u64))
            .max(graph_largest);
        if public {
            let rows = capacity.min(widest_rows) as u64;
            largest_buffer = largest_buffer
                .max(public_routing(rows, page)?.1)
                .max(public_routing(graph::ROWS as u64, page)?.1);
        }
        let c = owners.commitment()?;
        // Ledger totals intentionally saturate. Reject unrepresentable input
        // here, before the comparison, including at a u64::MAX ceiling.
        let charge = sum(&[
            c.model_file_bytes,
            c.plane_bytes,
            c.kv_budget_bytes,
            c.scratch_bytes,
        ])?;
        Ok(Self {
            capacity,
            slots,
            prompt_rows,
            widest_rows,
            reading: wide_rows.map_or(Reading::Narrow, |_| Reading::Wide),
            tall: false,
            page,
            head_columns: bank.columns,
            largest_buffer,
            charge,
            owners,
            page_cache_in_staging: bank.page_cache,
            target_per_lane: lane,
        })
    }
}

fn media_bytes(queue: usize, slots: usize, tokens: usize, page: u64) -> Result<u64> {
    use crate::inference::vision::preprocess::MAX_DECODED_IMAGE_PIXELS;

    sum(&[
        // Requests with their encoded pictures, 16 MiB each on average.
        times(
            sum(&[u64::try_from(queue)?, u64::try_from(slots)?])?,
            16 << 20,
        )?,
        128 << 20, // tokenizer and renderer
        // One picture file is decoded at a time: 16-bit pixels, their 8-bit
        // copy and codec scratch.
        sum(&[12 * MAX_DECODED_IMAGE_PIXELS, 112 << 20])?,
        // The tower reads the pixels of one picture.
        times(4 * 1600, u64::try_from(tokens)?)?,
        // Each lane has the rows of the picture it reads.
        times(
            u64::try_from(slots)?,
            round(times(4 * W, u64::try_from(tokens)?)?, page)?,
        )?,
    ])
}

pub(super) fn graph_routing(rows: usize, page: u64, public: bool) -> Result<u64> {
    let rows = rows as u64;
    if public {
        Ok(public_routing(rows, page)?.0)
    } else {
        times(rows, sum(&[routing(page)?, round(NV_W2, page)?])?)
    }
}

// Public MoE retains nine F32/U32 planes and two pooled schedule roots,
// plus the caller's BF16 input and U32 status. No C2 activation codec, panel,
// singleton W2 or grouped packed-activation map exists on this route.
fn public_routing(rows: u64, page: u64) -> Result<(u64, u64)> {
    let s = experts::S as u64;
    let h = W / 2;
    let payload = u64::try_from(experts::public::Workspace::bytes(
        u32::try_from(rows)?,
        &[u32::try_from(rows)?],
    )?)?;
    let mut remaining = payload;
    let mut total = sum(&[round(times(2 * W, rows)?, page)?, round(4, page)?])?;
    let mut largest = 2 * W * rows;
    for width in [W, 128, s, s, s * h, s * h, s * h, s * W, W] {
        let bytes = times(4 * width, rows)?;
        remaining = remaining
            .checked_sub(bytes)
            .context("public workspace geometry mismatch")?;
        total = sum(&[total, round(bytes, page)?])?;
        largest = largest.max(bytes);
    }
    // Workspace::bytes includes both IdMmScratch roots and the order of the
    // picks. Rounding their sum plus two pages bounds independent rounding
    // without copying native policy.
    total = sum(&[total, round(remaining, page)?, page, page])?;
    largest = largest.max(remaining);
    Ok((total, largest))
}

const NV_W2: u64 = 4 * experts::S as u64 * (W / 2);

// Per-row bound for packed and tiled work. Singleton W2 is charged separately.
fn routing(page: u64) -> Result<u64> {
    let s = experts::S as u64;
    let mut total = sum(&[round(2 * W, page)?, round(4, page)?])?; // input and status
    for physical in [0, 20] {
        let mut payload = 0;
        let mut root = |bytes| -> Result<()> {
            payload = sum(&[payload, bytes])?;
            total = sum(&[total, round(bytes, page)?])?;
            Ok(())
        };
        // Router logits, IDs, selected weights, W13, mid, down, accumulation
        // and output. Both workspaces stay live even on a single serial lane.
        for bytes in [
            4 * 128,
            4 * s,
            4 * s,
            2 * s * W,
            s * W,
            2 * s * W,
            4 * W,
            2 * W,
        ] {
            root(bytes)?;
        }
        for (rows, width) in [(1, W), (s, W / 2)] {
            if physical == 0 {
                root(rows * width / 2)?;
                root(rows * width / 16)?;
                root(4 * rows)?;
            } else {
                root(rows * width)?;
                root(rows * width / 32)?;
            }
        }
        let singleton = if physical == 0 { NV_W2 } else { 0 };
        ensure!(
            sum(&[payload, singleton])? == experts::Workspace::bytes(physical, 1, &[1])? as u64,
            "Inkling routing workspace geometry mismatch"
        );
    }
    Ok(total)
}
