//! Allocation bounds, not H payload estimates. Shared Metal storage counts
//! once in unified memory. The pread page cache is distinct from those roots.
use super::super::{sequence::native::chain, state, VisitPlan, WIDTH};
use super::{experts, Commitment, Context, VerifiedSet};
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
#[derive(Debug, Default)]
pub(super) struct Bank {
    pub(super) weights: u64,
    pub(super) head: u64,
    pub(super) draft: u64,
    pub(super) page_cache: u64,
    pub(super) staging: u64,
    pub(super) largest: u64,
}

impl Bank {
    fn read(set: &VerifiedSet, page: u64, bundled: bool, pack_attention: bool) -> Result<Self> {
        let mut bank = Self::default();
        // The C2 integrity pass reads all three members, even on the text-only
        // route. Count their entire possible file cache without reclaim credit.
        for file in [&set.text, &set.projector, &set.draft] {
            let length = file
                .shard_info(0)
                .context("missing Inkling member")?
                .file_len;
            bank.page_cache = sum(&[bank.page_cache, round(length, page)?])?;
        }
        for (file, draft) in [(&set.text, false), (&set.draft, true)] {
            if draft && !bundled {
                continue;
            }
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
                    _ if draft => &mut bank.draft,
                    _ => &mut bank.weights,
                };
                *owner = sum(&[*owner, times(roots, round(root, page)?)?])?;
            }
        }
        if pack_attention {
            // All-literal banks fit the original extents. Charge one index
            // root per Q, gate and output matrix, even on the bundled route.
            // The output has the widest input strip; all loads are serial.
            bank.weights = sum(&[
                bank.weights,
                times(24 * 2, round(4 * 3072, page)?)?,
                times(24, round(4 * W, page)?)?,
            ])?;
        }
        let staging = if pack_attention {
            state::PackedOutput::STAGING_BYTES
        } else {
            state::PackedHead::STAGING_BYTES
        };
        bank.staging = sum(&[bank.staging, round(staging as u64, page)?])?;
        if !bundled {
            bank.head = sum(&[bank.head, round(4 * PADDED, page)?])?;
        }
        Ok(bank)
    }

    fn public(file: &GgufFile, page: u64, buffer_limit: u64) -> Result<Self> {
        use crate::convert::arch::inkling2_loop::{
            catalog::{catalog, Component, Storage},
            public_tensor_name,
        };

        let mapped = file.mapped_tensor_storage_plan_with_limits(
            usize::try_from(page)?,
            usize::try_from(buffer_limit)?,
        )?;
        let mut bank = Self {
            // These are the actual shared Metal roots, including their page
            // prefixes and tails. Their file-backed pages are NOT a second
            // filesystem-cache charge.
            weights: u64::try_from(mapped.storage_plan().physical_byte_len())?,
            ..Default::default()
        };
        for segment in mapped.segments() {
            bank.largest = bank.largest.max(u64::try_from(segment.root_byte_len())?);
        }
        for spec in catalog().values().filter(|t| {
            t.component == Component::Text && matches!(t.storage, Storage::Dense)
        }) {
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
                || matches!(
                    suffix,
                    "token_embd.weight"
                        | "output.weight"
                        | "attn_q.weight"
                        | "attn_k.weight"
                        | "attn_v.weight"
                        | "attn_gate.weight"
                        | "attn_output.weight"
                        | "attn_rel.weight"
                        | "attn_sink.weight"
                        | "attn_k_sconv.weight_proj"
                        | "attn_v_sconv.weight_proj"
                )
            {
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
            let floats = spec.shape.iter().try_fold(4, |n, &v| times(n, u64::from(v)))?;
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
            ensure!(info.shape == [4, WIDTH], "{name}: invalid message query shape");
            let bytes = 4 * 4 * W;
            bank.weights = sum(&[bank.weights, round(bytes, page)?])?;
            bank.largest = bank.largest.max(bytes);
            bank.staging = bank.staging.max(round(
                sum(&[bytes, u64::try_from(info.byte_len)?])?,
                page,
            )?);
        }
        for name in file.tensor_names() {
            let info = file.tensor_info(name).context("missing public tensor")?;
            if info.ggml_type == GgmlType::NVFP4 && name.ends_with("_exps.weight") {
                let scale = format!(
                    "{}.scale",
                    name.strip_suffix(".weight").context("expert weight suffix")?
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

// Exact B3 owner names. Only image-capable serving places the projector.
#[derive(Debug, Default, Serialize)]
pub(super) struct Owners {
    pub(super) weights: u64,
    projector: u64,
    head: u64,
    pub(super) draft: u64,
    pub(super) target_kv: u64,
    pub(super) draft_kv: u64,
    pub(super) conv: u64,
    depth_messages: u64,
    routing: u64,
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
            drafter_bytes: self.draft,
            plane_bytes: self.prepared,
            kv_budget_bytes: sum(&[self.target_kv, self.draft_kv, self.conv])?,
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
    row_buffers: u64,
    undo_journals: u64,
    attention_scratch: u64,
    prompt_scratch: u64,
    checkpoint: u64,
}

impl Lane {
    fn new(capacity: u32, page: u64, public: bool) -> Result<Self> {
        let visits = VisitPlan::reference().0;
        let n = visits.len() as u64;
        let globals = visits.iter().filter(|v| v.global).count() as u64;
        let locals = n - globals;
        let b = |width| round(2 * width, page);
        let f = |width| round(4 * width, page);
        let global_kv = times(2 * globals, b(K * u64::from(capacity))?)?;
        let local_kv = times(2 * locals, b(K * WINDOW)?)?;
        let conv = times(2 * n, sum(&[b(4 * K)?, b(4 * W)?])?)?;
        // sequence::Row: projected Q/relative/sink/gate, raw K,V and two
        // writers, normalized Q/relative/K/V, gated output. Global adds dk,dv.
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
        let row_buffers = sum(&[times(n, row)?, times(2 * globals, f(8 * 4)?)?])?;
        // The retained predecessor and a displaced journal for each of
        // eight tentative verification inputs. No full-history block copy.
        let undo_journals = times(
            1 + super::super::cache::verify::LIMIT as u64,
            b(n * (4 * K + 2 * W))?,
        )?;
        // The final legal position maximizes native split count. All global
        // visits retain scratch; one replacement may coexist during growth.
        let batch = state::Batch::new(
            state::Attention::Global { capacity },
            1,
            &[state::Lane {
                start: capacity - 1,
                valid: 1,
            }],
        )?;
        let attention_scratch = match batch.attention_scratch_shape() {
            Some(shape) => {
                let bytes = shape.into_iter().try_fold(4, |v, x| times(v, x as u64))?;
                times(globals + 1, round(bytes, page)?)?
            }
            None => 0,
        };
        // A suspended prompt tile retains two row sets (local/global), one
        // expert workspace pair, loop state, stream uploads and a compact
        // undo. Round rows separately to upper-bound every ragged tail.
        // Only local KV can wrap. One global prompt plane is shared across
        // visits; a split tile needs at least two rows after the first block.
        let rows = u64::from(capacity).min(super::super::Target::PREFILL_ROWS as u64);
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
            let saved = b(2 * locals * K * rows + 8 * n * (K + W))?;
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
            ])?
        };
        // A full host snapshot per lane, including the four histories. Allow
        // separate rounded allocations even when the codec packs them tighter.
        let checkpoint = sum(&[global_kv, local_kv, conv, round(METADATA, page)?])?;
        Ok(Self {
            global_kv,
            local_kv,
            conv,
            row_buffers,
            undo_journals,
            attention_scratch,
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
    pub(crate) bundled: bool,
    pub(crate) page: u64,
    pub(crate) largest_buffer: u64,
    pub(crate) charge: u64,
    pub(super) owners: Owners,
    page_cache_in_staging: u64,
    target_per_lane: Lane,
}

impl Plan {
    pub(super) fn add_glp(&mut self) -> Result<()> {
        // One bounded GGUF, 48 shared F32 vectors, one boundary save per lane.
        let rows = self.capacity.min(super::super::Target::PREFILL_ROWS) as u64;
        let plane = round(4 * W * rows, self.page)?;
        self.owners.modifiers = sum(&[
            round(1 << 20, self.page)?,
            times(48, round(4 * W, self.page)?)?,
            times(self.slots as u64, plane)?,
        ])?;
        self.charge = sum(&[self.charge, self.owners.modifiers])?;
        self.largest_buffer = self.largest_buffer.max(plane);
        Ok(())
    }

    pub(super) fn add_vision(&mut self, queue: usize) -> Result<()> {
        use crate::inference::models::inkling2_loop::{vision, MAX_IMAGE_TOKENS};
        let tokens = self.capacity.min(MAX_IMAGE_TOKENS);
        // Only one tower and one in-flight layer across the whole cohort.
        let tower = round(vision::serving_bytes(tokens) as u64, self.page)?;
        // Decoding retains a queue permit, even on disconnect. Include the
        // compressed body, decoder scratch and decoded pixels per permit.
        // Each active lane can own both the last published soft spans and
        // an incoming set, plus its own unprojected pixels.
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
        bundled: bool,
    ) -> Result<Self> {
        ensure!(page.is_power_of_two(), "invalid Inkling page size");
        Self::build(Bank::read(set, page, bundled, true)?, capacity, slots, page)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn for_public(
        file: &GgufFile,
        capacity: usize,
        slots: usize,
        page: u64,
        buffer_limit: u64,
        queue: usize,
        projector: Option<&GgufFile>,
        drafter: Option<&GgufFile>,
    ) -> Result<Self> {
        use crate::inference::models::inkling2_loop::{vision, MAX_IMAGE_TOKENS};

        ensure!(page.is_power_of_two(), "invalid Inkling page size");
        let bank = Bank::public(file, page, buffer_limit)?;
        let mut plan = Self::build_mode(bank, capacity, slots, page, true)?;
        if let Some(file) = projector {
            let tokens = capacity.min(MAX_IMAGE_TOKENS);
            plan.add_public_companion(
                file,
                vision::Tower::public_resources(file, tokens)?,
                false,
            )?;
            let media = media_bytes(queue, slots, tokens, page)?;
            plan.owners.media = media;
            plan.charge = sum(&[plan.charge, media])?;
        }
        if let Some(file) = drafter {
            plan.add_public_companion(file, super::super::draft::Public::resources(file)?, true)?;
        }
        Ok(plan)
    }

    fn add_public_companion(
        &mut self,
        file: &GgufFile,
        resources: crate::inference::models::inkling2_loop::vision::storage::PublicResources,
        draft: bool,
    ) -> Result<()> {
        // Companion resources include logical mapped matrices and decoded
        // constants. Each matrix is currently mapped separately: allow both a
        // page prefix and tail per tensor, not a duplicate whole-file cache.
        let padding = times(u64::try_from(file.tensor_count())?, times(2, self.page)?)?;
        let resident = sum(&[u64::try_from(resources.resident_bytes)?, padding])?;
        let scratch = round(u64::try_from(resources.scratch_bytes)?, self.page)?;
        if draft {
            // A retained public adapter does not enable C2 speculation.
            self.owners.draft = sum(&[self.owners.draft, resident])?;
        } else {
            self.owners.projector = sum(&[self.owners.projector, resident])?;
        }
        self.owners.scratch = sum(&[self.owners.scratch, scratch])?;
        self.charge = sum(&[self.charge, resident, scratch])?;
        let largest = round(
            sum(&[u64::try_from(resources.largest_buffer)?, self.page - 1])?,
            self.page,
        )?;
        self.largest_buffer = self.largest_buffer.max(largest);
        Ok(())
    }

    pub(super) fn for_overlay(
        set: &VerifiedSet,
        overlay: &super::super::profile::Overlay,
        capacity: usize,
        page: u64,
    ) -> Result<Self> {
        let mut bank = Bank::read(set, page, false, false)?;
        let length = overlay
            .file
            .shard_info(0)
            .context("missing C3 overlay")?
            .file_len;
        bank.page_cache = sum(&[bank.page_cache, round(length, page)?])?;
        let mut scratch = 0;
        for matrix in overlay.profile.plan() {
            let bytes = u64::try_from(matrix.bytes())?;
            // Each replacement drops one source allocation. The C2 page cache
            // remains fully charged because its payload is still authenticated.
            let original = set
                .text
                .tensor_info(&matrix.name())
                .context("missing C2 root")?;
            let retained = bank
                .weights
                .checked_sub(round(u64::try_from(original.byte_len)?, page)?)
                .context("C3 replacement exceeds source bank")?;
            bank.weights = sum(&[retained, round(bytes, page)?])?;
            bank.largest = bank.largest.max(bytes);
            if matrix.experts() > 1 {
                // One serial W2 at a time: padded inputs, sorted IDs and F32 output.
                let rows = experts::S as u64;
                scratch = scratch.max(sum(&[
                    round(4 * rows * matrix.stride() as u64, page)?,
                    round(4 * rows, page)?,
                    round(4 * rows * W, page)?,
                ])?);
            }
        }
        // The three normalized Q/K/V rows are widened once per visit for GGML.
        bank.staging = sum(&[bank.staging, scratch, times(3, round(4 * W, page)?)?])?;
        Self::build(bank, capacity, 1, page)
    }

    pub(super) fn build(bank: Bank, capacity: usize, slots: usize, page: u64) -> Result<Self> {
        Self::build_mode(bank, capacity, slots, page, false)
    }

    fn build_mode(
        bank: Bank,
        capacity: usize,
        slots: usize,
        page: u64,
        public: bool,
    ) -> Result<Self> {
        ensure!((1..=1 << 20).contains(&capacity), "invalid Inkling context");
        ensure!((1..=4).contains(&slots), "invalid Inkling slot count");
        ensure!(page.is_power_of_two(), "invalid Inkling page size");
        let lane = Lane::new(capacity as u32, page, public)?;
        let count = slots as u64;
        let p = |bytes| round(bytes, page);
        let mut owners = Owners {
            weights: bank.weights,
            head: bank.head,
            draft: bank.draft,
            target_kv: times(count, sum(&[lane.global_kv, lane.local_kv])?)?,
            conv: times(count, lane.conv)?,
            checkpoints: times(count, lane.checkpoint)?,
            pending: times(count, sum(&[lane.row_buffers, lane.undo_journals])?)?,
            // Upper bound for depth stack, bank, normalization, mix/upload
            // temporaries, terminal, four taps and residuals (all F32 rows).
            depth_messages: times(64 * count, p(4 * W)?)?,
            // Individual controls plus a single width-N workspace. Rounding
            // each row separately bounds each contiguous packed allocation.
            routing: if public {
                // Every lane retains its solo workspace. A multi-lane bank
                // also retains one joint workspace, independently of tiles.
                sum(&[
                    times(count, public_routing(1, page)?.0)?,
                    if count == 1 {
                        0
                    } else {
                        public_routing(count, page)?.0
                    },
                ])?
            } else {
                sum(&[
                    times(if count == 1 { 1 } else { 2 * count }, routing(page)?)?,
                    // Cohorts and prompt tiles use at least two rows; only serial lanes stage W2.
                    times(count, p(NV_W2)?)?,
                ])?
            },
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
                if public {
                    0
                } else {
                    times(12, p(4 * W * 4)?)?
                },
                p(state::ordered::Depth::TABLE_BYTES as u64)?,
                p(state::ordered::gate::Controller::GATE_TABLE_BYTES as u64)?,
            ])?,
            // Packed attention retains a depth workspace across waves.
            // Its extra gated and output planes (3072 and W floats per lane)
            // fit in the two padded logits planes used only during the head.
            // A previous returned row can coexist with either wave.
            scratch: times(
                count,
                sum(&[
                    lane.attention_scratch,
                    // Packed input projection wave: Q, relative, K, V, sink,
                    // gate and both global dynamic convolution projections.
                    // Each contiguous root costs at most the per-lane sum.
                    times(2, p(4 * 24 * 128)?)?,
                    p(4 * 24 * 16)?,
                    times(2, p(4 * K)?)?,
                    p(4 * 24)?,
                    times(2, p(4 * 8 * 4)?)?,
                    // Four F32 depth blocks and five (inverse RMS, score) pairs.
                    p(4 * W * 4)?,
                    p(5 * 2 * 4)?,
                    times(4, p(4 * W)?)?,
                    p(4 * 2 * W)?,
                    p(4 * 64)?,
                    // A solo row may prepare the following window in a second
                    // bank while the current bank still awaits validation.
                    times(
                        2 * chain::VISITS as u64,
                        sum(&[
                            p(4 * chain::FLOATS as u64)?,
                            p(2 * chain::HALVES as u64)?,
                            p(4)?,
                        ])?,
                    )?,
                    // Initial live row, four saved blocks and two previous-pass rows,
                    // plus a contiguous input slab for the unsubmitted window.
                    times(7, p(4 * W)?)?,
                    p(7 * 4 * W)?,
                    lane.prompt_scratch,
                    // Joint depth producer: seven source planes, two mixes
                    // (values and stats each), plus the joined FFN residual,
                    // mix and fourth gate kept through the same fence.
                    times(2, p(4 * W)?)?,
                    p(4 * 2 * 5)?,
                    times(7, p(4 * W)?)?,
                    p(4 * 3 * W)?,
                    p(4 * 3 * 2 * 5)?,
                    p(4 * 4 * W)?,
                    p(4 * 4 * 2 * 2)?,
                    times(
                        4,
                        sum(&[p(4 * 2 * W)?, p(4 * 64)?, times(2, p(4 * W)?)?, p(2 * W)?])?,
                    )?,
                    times(3, p(4 * W)?)?.max(p(4 * 24 * 128)?),
                    times(3, p(4 * PADDED)?)?,
                ])?,
            )?,
            // Separate provisional margin for driver, allocator caches,
            // pipeline registries, descriptors, metadata and host containers.
            allocator: p(super::ALLOCATOR_MARGIN)?,
            ..Default::default()
        };
        let bundled = !public && bank.draft != 0;
        if bundled {
            owners.add_draft(capacity as u64, count, page)?;
        }
        // No individual scratch/preparation root approaches the authenticated
        // padded head. Host snapshots are not individual Metal allocations.
        let mut largest_buffer = bank.largest.max(2 * K * WINDOW.max(capacity as u64));
        if public {
            let rows = capacity.min(super::super::Target::PREFILL_ROWS) as u64;
            largest_buffer = largest_buffer
                .max(public_routing(rows, page)?.1)
                .max(public_routing(count, page)?.1);
        }
        let c = owners.commitment()?;
        // Ledger totals intentionally saturate. Reject unrepresentable input
        // here, before the comparison, including at a u64::MAX ceiling.
        let charge = sum(&[
            c.model_file_bytes,
            c.drafter_bytes,
            c.plane_bytes,
            c.kv_budget_bytes,
            c.scratch_bytes,
        ])?;
        Ok(Self {
            capacity,
            slots,
            bundled,
            page,
            largest_buffer,
            charge,
            owners,
            page_cache_in_staging: bank.page_cache,
            target_per_lane: lane,
        })
    }
}

fn media_bytes(queue: usize, slots: usize, tokens: usize, page: u64) -> Result<u64> {
    use crate::inference::models::inkling2_loop::MAX_IMAGE_PIXELS;

    sum(&[
        times(u64::try_from(queue)?, 128 << 20)?,
        times(
            u64::try_from(slots)?,
            sum(&[
                4 * MAX_IMAGE_PIXELS as u64,
                times(2, round(times(4 * W, u64::try_from(tokens)?)?, page)?)?,
            ])?,
        )?,
    ])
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
    // Workspace::bytes includes both IdMmScratch roots. Rounding their sum
    // plus one page bounds independent rounding without copying native policy.
    total = sum(&[total, round(remaining, page)?, page])?;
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

impl Owners {
    fn add_draft(&mut self, capacity: u64, count: u64, page: u64) -> Result<()> {
        const BLOCK: u64 = 8;
        const RANK: u64 = 256;
        let p = |bytes| round(bytes, page);
        // Project each committed capture into context KV immediately. Never
        // truncate layer 1, or alias either local ring with the block KV.
        let global = times(2, p(2 * K * capacity)?)?;
        let local = times(4, p(2 * K * WINDOW)?)?;
        let kv = sum(&[global, local])?;
        self.draft_kv = times(count, kv)?;
        // Last four target taps, fused Markov feature, recurrent state and
        // position/anchor metadata survive a cache cut, as does all draft KV.
        let carry = sum(&[times(5, p(4 * W)?)?, p(4 * RANK)?, p(METADATA)?])?;
        self.checkpoints = sum(&[self.checkpoints, times(count, sum(&[kv, carry])?)?])?;
        self.depth_messages = sum(&[self.depth_messages, times(count, carry)?])?;
        // Context and proposal K/V, verification taps and all undo cuts.
        let pending = sum(&[
            times(12, p(BLOCK * K * 2)?)?,
            times(BLOCK, carry)?,
            times(BLOCK, p(48 * (4 * K + 2 * W) * 2)?)?,
        ])?;
        self.pending = sum(&[self.pending, times(count, pending)?])?;
        // C2 BF16 originals plus a conservative upper bound on all widened
        // ordered matrix weights, even during placement. The recurrent and
        // context slices have distinct page boundaries. No duplicate head.
        self.prepared = sum(&[
            self.prepared,
            times(2, self.draft)?,
            page,
            p(2 * PADDED * RANK)?,
            p(2 * PADDED)?,
        ])?;
        // F64 projection, bias and bounded accumulators for the shared fold.
        self.staging = sum(&[self.staging, p(8 * W * RANK)?, p(8 * RANK * (W + RANK))?])?;
        // One full softmax row, one transient F32 head tile, QKV/RoPE, FFN,
        // recurrence, plus full target, draft, correction and sampler logits.
        let work = sum(&[
            p(4 * (capacity + BLOCK))?,
            p(4 * super::super::draft::HEAD_TILE as u64 * W)?,
            times(32, p(4 * BLOCK * 4 * W)?)?,
            times(4, p(4 * BLOCK * PADDED)?)?,
        ])?;
        self.scratch = sum(&[self.scratch, times(count, work)?])?;
        Ok(())
    }
}
