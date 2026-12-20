//! Explicit test-only SAME-producer routing witnesses. Requires the exact
//! published native named by [`WITNESS_NATIVE_VERSION`].
//! No CPU softmax, extra submission/wait, inferred selector or default activation.
use super::{acquisition::Acquisition, receipt::Identity};
use anyhow::{ensure, Context, Result};
use mlx_native::ops::routing_selection_witness::{
    dispatch_gemma_batch_with_witness, dispatch_gemma_with_witness, read_after_checked_drain,
    SelectionBoundary, SelectionWitness,
};
use mlx_native::{CommandEncoder, DType, KernelRegistry, MlxBuffer, MlxDevice};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
};
const LAYERS: usize = 30;
const K: usize = 8;
const E: usize = 128;
// T5: four*(initial128 + actual full-prefix verifier132 + at most16 continuation).
// T6: four*(canonical144 + unpublished64), smaller. No retired-owner refund.
const ROW_CAP: usize = 4 * (128 + 132 + 16);
const ENTRY_CAP: usize = ROW_CAP * LAYERS;
pub const PAYLOAD_BYTES: u64 = (ENTRY_CAP * 84) as u64;
pub const METADATA_BYTES: u64 = 64 * 1024 * 1024;
pub const CPU_LEDGER_BYTES: u64 = 16 * 1024 * 1024;
/// Exact published native this witness (and the routing-recipe prep) runs on.
/// Re-reviewed 0.15.11 -> 0.15.15 (registry crates `7d689ee` -> `9c67e1f`,
/// 4 commits): `src/ops/routing_selection_witness.rs` is byte-identical
/// (sha256 6d086d61...4d16a17 in both); `src/ops/**`, `src/shaders/**`,
/// `kernel_registry.rs`, `device.rs`, `build.rs` and `build_support/**` are
/// unchanged. The only changes are additive: bounded GGUF header/map-plan
/// entries (legacy `GgufFile::from_file` now calls the shared parser with the
/// same 100k/1M/256 MiB/64M caps and alignment), buffer backing descriptors,
/// `command_buffer_uses_unretained_references`, opt-in completed-GPU
/// timestamps (off unless the new `install_..._with_gpu_timestamps` is used)
/// and read-only page observation. `CommandEncoder`, `KernelRegistry`,
/// `MlxBuffer`, `MlxDevice`, `blit_copy_bytes` and the witness dispatch keep
/// their semantics, so the route label `native-routing1511-v1` (the witness
/// protocol introduced in 0.15.11) is kept.
/// Re-reviewed 0.15.15 -> 0.15.16 (`9c67e1f` -> `20540a51`): the witness
/// shaders gain the threadgroup barrier after the softmax-max broadcast read
/// (the same WAR race fix as the production decode routing kernels), with no
/// arithmetic change; `src/ops/routing_selection_witness.rs` is unchanged.
/// Re-reviewed 0.15.16 -> 0.15.18 (0.15.17 was never pinned): the changes are
/// the registry's runtime-source fallbacks and IQ4_XS sources, the precise
/// flash-attention prefill variants, IQ2_XXS matmuls and the partial-rotary
/// `rope_multi` pairing fix. `src/ops/routing_selection_witness.rs`, the
/// routing and routing-witness shaders are unchanged, and the witness kernels
/// are not registration fallbacks, so their pipeline resolution is unchanged.
/// Re-reviewed 0.15.18 -> 0.16.0 (`dc236dc` -> `1a5fc09`, tag `v0.16.0`): the changes are the
/// compact expert-matmul tile schedule (`map0c`, `mm_id` `_c` kernels,
/// `IdMmScratch` accessors, routing-policy field `expert_mm_schedule`) and the
/// ring-bytes KV restore. `src/ops/routing_selection_witness.rs` and the
/// routing and routing-witness shaders are unchanged.
/// Re-reviewed 0.16.0 -> 0.17.0 (`1a5fc09` -> `50ed326`): the changes are the
/// tile-fastest `mm_id` compact schedule, grouped GeGLU expert decode
/// (`quantized_matmul_id_ggml_mv_grouped_geglu`), GQA `flash_attn_vec_hybrid`,
/// the opt-in SIMD MoE top-k kernel (`dispatch_moe_softmax_topk_simd`; the
/// existing `dispatch_moe_softmax_topk` is unchanged), an internal
/// `atomic_update` helper and submission-observer bookkeeping.
/// `src/ops/routing_selection_witness.rs` and the routing and routing-witness
/// shaders are unchanged, so the route label is kept.
/// Re-reviewed 0.17.0 -> 0.18.0 (`50ed326` -> `82bcb3a`, tag `v0.18.0`): the changes are new
/// opt-in ops (row-exact few-row mat-vecs incl. the stock-order and K-quant
/// families, DeepSeek rows kernels, tensor prefill flash attention, NE
/// head-split vec-hybrid attention, column-invariant few-row MMA, dense F32
/// rows mat-vec, fused head norm + RoPE, GDN decode addressing), the
/// branch-free and token-parallel `map0c`, the routing-policy field
/// `q5_0_tensor_mm` (default off) and their kernel registrations.
/// `src/ops/routing_selection_witness.rs` and the routing and routing-witness
/// shaders are unchanged, so the route label is kept.
/// Re-reviewed 0.18.0 -> 0.21.3 (`82bcb3a` -> `3b1a15e`, tag `v0.21.3`):
/// the routing-witness op and routing shaders are unchanged. The intervening
/// releases add opt-in decode, DFlash2, expert-matmul, cache and observation
/// kernels without changing this witness route, so the route label is kept.
/// Re-reviewed 0.21.3 -> 0.21.6 (`3b1a15e` -> `a02890b`): the witness op and
/// all routing/routing-witness shaders are byte-identical. Registry additions
/// for prepared dense and grouped expert kernels do not alter this route.
/// Re-reviewed 0.21.6 -> 0.21.7 (`a02890b` -> `0905b9d`): the witness op and
/// routing-witness shaders are byte-identical. The compact expert schedule
/// gained a masked-route mode that is off unless a caller passes it; the
/// unmasked schedule's validation and output are unchanged.
/// Re-reviewed 0.21.7 -> 0.21.8 (`0905b9d` -> `3cfe0ad`): the witness op and
/// all routing/routing-witness shaders are byte-identical. The release adds
/// opt-in kernels (prepared projections at any row count, staged draft
/// projections, ring draft attention, tiled verify attention, MoE live tiles),
/// makes forced Q4 routes exact at 32 rows without changing ordinary dispatch,
/// and requires the rows a grouped M8 tile reads past its route list.
/// Re-reviewed 0.21.8 -> 0.21.9 (`3cfe0ad` -> `adb54f8`): the witness op and
/// all routing/routing-witness shaders are byte-identical. The release adds
/// opt-in kernels (fused DeltaNet window, one-pass prepared product, BF16
/// norm output, fused MoE expert tiles, router blocks), makes the tiled verify
/// attention independent of the window alignment, adds an opt-in command
/// timeline, and rounds the stock norm's bound threadgroup memory up to 16
/// bytes without changing its output.
/// Re-reviewed 0.21.9 -> 0.22.0 (`adb54f8` -> `2bb248c`): the published archive's
/// two witness op files and four selection shaders are byte-identical. Other
/// K-quant arithmetic and command/mapping ownership changed; this is not global
/// numeric-equivalence evidence. Model qualification must use the new pin.
/// Re-reviewed 0.22.0 -> 0.22.2 (registry sources `2bb248c` -> `70a55f1`):
/// the same two witness op files and four selection shaders are byte-identical.
/// D128 attention and the GDN bank-split implementation changed; qualification
/// of model arithmetic and serving must use the new pin, not inherited results.
/// Re-reviewed 0.22.2 -> 0.23.0 (registry sources `70a55f1` -> `d036777`):
/// both witness op files and all four selection shaders are byte-identical.
/// AF4 producer precision/scratch and buffer-view contracts changed elsewhere;
/// this preserves the witness protocol, not global numerical equivalence.
/// Model arithmetic, memory and serving qualification must use the new pin.
/// Re-reviewed 0.23.0 -> 0.23.1 (registry sources `d036777` -> `d365e35`):
/// the same two witness ops and four selection shaders are byte-identical.
/// Direct BF16 AF4 register inputs and the reference decode-plan getter are
/// additive elsewhere. This preserves the witness protocol only; model,
/// memory and serving qualification still require the exact new pin.
/// Re-reviewed 0.23.1 -> 0.23.2 (registry sources `d365e35` -> `17781c1`):
/// both witness ops and all four selection shaders are byte-identical. The
/// additive ordinary DFlash2 RMS producer does not change this protocol;
/// model, memory and serving qualification still require the exact new pin.
/// Re-reviewed 0.23.2 -> 0.24.0 (registry sources `17781c1` -> `51e68cf`):
/// both witness ops and all four selection shaders are byte-identical.
/// The exact-pin admission remains enabled. This preserves this protocol only;
/// model arithmetic, memory and serving require qualification at the new pin.
/// Re-reviewed 0.24.0 -> 0.26.0 (registry sources `51e68cf` -> `04c6829`):
/// both witness ops and all four selection shaders are byte-identical.
/// The additive V4.1 primitives and microscaling storage do not change this
/// witness protocol; model, memory and serving qualification still require
/// the exact new pin.
/// Re-reviewed 0.27.1 -> 0.27.2 (registry sources `d736c31` -> `8b97a89`):
/// both witness ops and all four selection shaders are byte-identical.
/// Additive retained shard descriptors do not change this witness protocol;
/// model, memory and serving qualification still require the exact new pin.
/// Re-reviewed 0.27.2 -> 0.28.0 (`8b97a89` -> `0692477`): both witness
/// ops and all four selection shaders are byte-identical. IQ expert kernels
/// and changed native enum discriminants do not qualify other model paths.
/// Re-reviewed 0.28.0 -> 0.28.1 (`0692477` -> `43e4ddb`): both witness
/// ops and all four selection shaders remain byte-identical. The new IQ
/// formats do not change the Gemma routing witness protocol.
/// Re-reviewed 0.28.1 -> 0.28.2 (`43e4ddb` -> `e6cb27c`): the new V4.1
/// candidate and Engram kernels leave both witness ops and all four selection
/// shaders byte-identical.
/// Re-reviewed 0.28.2 -> 0.29.0 (`e6cb27c` -> `1f8286a`): both witness
/// ops and all four selection shaders remain byte-identical. NVFP4 storage
/// does not change the witness protocol or qualify other model paths.
/// Re-reviewed 0.29.0 -> 0.29.1 (`1f8286a` -> `cd13fce`): the new Qwen4
/// and Inkling primitives leave both witness ops and all four selection
/// shaders byte-identical.
/// Re-reviewed 0.29.1 -> 0.29.4 (`cd13fce` -> `ccc1de1`): both witness
/// ops and all four selection shaders remain byte-identical. This does not
/// qualify other model paths or the new packed expert operations.
/// Re-reviewed 0.29.4 -> 0.29.6 (`ccc1de1` -> `b4b2f94`): ordered matrix
/// operations and V4.1 query changes leave both witness ops and all four
/// selection shaders byte-identical. This preserves only the routing protocol.
/// Re-reviewed 0.29.6 -> 0.29.7 (`b4b2f94` -> `48dfe69`): only Inkling
/// expert operations, their shader, tests and the version pair changed.
/// Neither Gemma witness operation nor its selection shaders changed.
/// Re-reviewed 0.29.7 -> 0.29.18 (`48dfe69` -> `938ba32`): both witness
/// operations and all four selection shaders remain byte-identical. Shared
/// graph fencing and buffer reuse changed; this preserves only the protocol.
/// Re-reviewed 0.29.18 -> 0.29.20 (`938ba32` -> `c280924`): both witness
/// operations and all four selection shaders remain byte-identical.
/// Re-reviewed 0.29.20 -> 0.29.23 (`c280924` -> `bc55b7f`): both witness
/// operations and all four selection shaders remain byte-identical.
/// Re-reviewed 0.29.23 -> 0.29.25 (`bc55b7f` -> `c443956`): both witness
/// operations and all four selection shaders remain byte-identical.
/// Re-reviewed 0.29.25 -> 0.29.26 (`c443956` -> `7c8dfdb`): only Inkling
/// operations, its state shader, tests and the version pair changed.
/// Re-reviewed 0.29.26 -> 0.29.28 (`7c8dfdb` -> `5231943`): the DeepSeek
/// attention bank and Inkling changes leave Gemma routing and selection unchanged.
/// Re-reviewed 0.29.28 -> 0.29.29 (`5231943` -> `36647aa`): only Inkling
/// expert staging, its tests and the version pair changed.
/// Re-reviewed 0.29.29 -> 0.29.30 (`36647aa` -> `12c96d2`): only Inkling
/// state validation, its shader and tests, and the version pair changed.
/// Re-reviewed 0.29.30 -> 0.29.31 (`12c96d2` -> `4b64297`): only the Inkling
/// serial tile constructor, its tests and the version pair changed.
/// Re-reviewed 0.29.31 -> 0.29.32 (`4b64297` -> `dd63a79`): only the Inkling
/// classifier, its shader and tests, and the version pair changed.
/// Re-reviewed 0.29.32 -> 0.29.33 (`dd63a79` -> `ea46d17`): only the Inkling
/// attention projections, expert repair loop, tests and version pair changed.
/// Re-reviewed 0.29.33 -> 0.29.34 (`ea46d17` -> `44a5972`): only Inkling
/// projections, expert and activation kernels, tests and version pair changed.
/// Re-reviewed 0.29.34 -> 0.29.36 (`44a5972` -> `2225723`): DeepSeek index
/// selection and Inkling kernels leave Gemma routing and selection unchanged.
/// Re-reviewed 0.29.36 -> 0.29.38 (`2225723` -> `7c7492e`): DeepSeek radix
/// selection and Inkling attention and expert checks leave Gemma routing unchanged.
/// Re-reviewed 0.29.38 -> 0.29.39 (`7c7492e` -> `4eed6b1`): Qwen4 grouped delta
/// and QSA pipelines do not change Gemma routing or selection.
/// Re-reviewed 0.29.39 -> 0.29.48 (`4eed6b1` -> `00eb4ea`): DeepSeek dispatch,
/// opt-in residency preparation and Inkling expert panels leave both Gemma
/// routing witness ops and all four selection shaders unchanged.
pub const WITNESS_NATIVE_VERSION: &str = "0.29.48";
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub payload_bytes: u64,
    pub metadata_bytes: u64,
    pub cpu_ledger_bytes: u64,
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Mode {
    Ordinary,
    Cancelled,
    Transaction,
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum Namespace {
    Canonical,
    UnpublishedCancelled,
    T5Initial,
    T5Verify,
    T5Continuation,
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct Row {
    pub lane: usize,
    pub position: usize,
}
#[derive(Clone, Debug, Serialize)]
struct Record {
    invocation: u64,
    namespace: Namespace,
    layer: usize,
    row: Row,
    kernel: &'static str,
    native_variant: &'static str,
    domain: &'static str,
    entry: usize,
    source_row: usize,
    producer_row: usize,
    producer_rows: usize,
}
struct Call {
    id: u64,
    namespace: Namespace,
    rows: Vec<Row>,
    seen: BTreeSet<(usize, usize)>,
}
struct Bank {
    scores: MlxBuffer,
    ids: MlxBuffer,
    status: MlxBuffer,
    selected: MlxBuffer,
    weights: MlxBuffer,
}
struct Active {
    bank: Bank,
    records: Vec<Record>,
    call: Option<Call>,
    seen: BTreeSet<(Namespace, usize, usize, usize)>,
    mode: Mode,
    next: u64,
    read: usize,
    pending: bool,
    meta: File,
    metadata: u64,
}
thread_local! {static ACTIVE:RefCell<Option<Active>>=const{RefCell::new(None)};}
pub struct Scope {
    _same_thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|s| {
            if let Some(a) = s.borrow_mut().take() {
                // No checked callback after failure => cannot promise GPU no longer references
                // bank. Retain its real payload/metadata until fresh supervised process exits.
                if a.pending {
                    std::mem::forget(a);
                }
            }
        });
    }
}
pub fn validate_budget(b: Option<&Budget>) -> Result<()> {
    if let Some(b) = b {
        ensure!(
            b.payload_bytes == PAYLOAD_BYTES
                && b.metadata_bytes == METADATA_BYTES
                && b.cpu_ledger_bytes == CPU_LEDGER_BYTES,
            "exact routing bank+metadata+CPU ledger admission"
        );
        ensure!(
            env!("HF2Q_MLX_NATIVE_VERSION") == WITNESS_NATIVE_VERSION,
            "exact published routing-witness native pin required BEFORE model load"
        );
    }
    Ok(())
}
fn rows_ok(rows: &[Row]) -> Result<()> {
    ensure!(
        !rows.is_empty() && rows.len() <= 512,
        "bounded actual row map"
    );
    let mut seen = BTreeSet::new();
    ensure!(
        rows.iter()
            .all(|r| r.lane < 4 && r.position < 144 && seen.insert((r.lane, r.position))),
        "duplicate/out-of-range routing owner/position"
    );
    Ok(())
}
fn event(a: &mut Active, v: serde_json::Value) -> Result<()> {
    let data = serde_json::to_vec(&v)?;
    ensure!(
        data.len() <= 65536
            && a.metadata
                .checked_add(data.len() as u64 + 1)
                .is_some_and(|n| n <= METADATA_BYTES),
        "routing metadata quota"
    );
    a.meta.write_all(&data)?;
    a.meta.write_all(b"\n")?;
    a.metadata += data.len() as u64 + 1;
    Ok(())
}
#[path = "gemma_routing_witness/allocation.rs"]
mod allocation;
pub use allocation::install;
fn namespace_rows(mode: Mode, ns: Namespace, rows: &[Row]) -> Result<()> {
    rows_ok(rows)?;
    let serial_span = |start: usize, end: usize| {
        rows.len() == end - start
            && rows
                .iter()
                .enumerate()
                .all(|(i, r)| r.lane == rows[0].lane && r.position == start + i)
    };
    ensure!(
        match (mode, ns) {
            (Mode::Ordinary, Namespace::Canonical) | (Mode::Cancelled, Namespace::Canonical) =>
                true,
            (Mode::Cancelled, Namespace::UnpublishedCancelled) => serial_span(64, 128),
            (Mode::Transaction, Namespace::T5Initial) => serial_span(0, 128),
            (Mode::Transaction, Namespace::T5Verify) => serial_span(0, 132),
            (Mode::Transaction, Namespace::T5Continuation) =>
                rows.len() == 1 && (129..144).contains(&rows[0].position),
            _ => false,
        },
        "namespace/source spans incompatible with actual trajectory"
    );
    Ok(())
}
pub fn begin(namespace: Namespace, rows: Vec<Row>) -> Result<()> {
    ACTIVE.with(|s| {
        let mut s = s.borrow_mut();
        let Some(a) = s.as_mut() else { return Ok(()) };
        rows_ok(&rows)?;
        ensure!(
            a.call.is_none() && !a.pending,
            "previous routing invocation not checked"
        );
        namespace_rows(a.mode, namespace, &rows)?;
        ensure!(
            a.records
                .len()
                .checked_add(rows.len() * LAYERS)
                .is_some_and(|n| n <= ENTRY_CAP),
            "preallocated routing bank exhausted before encode"
        );
        a.next = a.next.checked_add(1).context("invocation overflow")?;
        a.call = Some(Call {
            id: a.next,
            namespace,
            rows,
            seen: BTreeSet::new(),
        });
        Ok(())
    })
}
pub fn serial(namespace: Namespace, lane: usize, start: usize, count: usize) -> Result<()> {
    ensure!(
        start.checked_add(count).is_some_and(|n| n <= 144),
        "bounded source span"
    );
    begin(
        namespace,
        (start..start + count)
            .map(|position| Row { lane, position })
            .collect(),
    )
}
fn views(
    b: &Bank,
    start: usize,
    rows: usize,
) -> Result<(MlxBuffer, MlxBuffer, MlxBuffer, MlxBuffer, MlxBuffer)> {
    let v = |b: &MlxBuffer, width: usize| {
        b.slice_view((start * width * 4) as u64, rows * width)
            .with_shape(vec![rows, width])
    };
    Ok((
        v(&b.scores, 2)?,
        v(&b.ids, 2)?,
        v(&b.status, 1)?,
        v(&b.selected, K)?,
        v(&b.weights, K)?,
    ))
}
fn check_rows(
    c: &Call,
    global: &BTreeSet<(Namespace, usize, usize, usize)>,
    used: usize,
    layer: usize,
    actual: &[Row],
    source_start: usize,
) -> Result<()> {
    ensure!(
        layer < LAYERS
            && source_start
                .checked_add(actual.len())
                .is_some_and(|n| n <= c.rows.len())
            && c.rows[source_start..source_start + actual.len()] == *actual,
        "actual producer geometry/owner map differs"
    );
    ensure!(
        used.checked_add(actual.len())
            .is_some_and(|n| n <= ENTRY_CAP),
        "routing capacity before producer"
    );
    for (i, r) in actual.iter().enumerate() {
        ensure!(
            !c.seen.contains(&(layer, source_start + i))
                && !global.contains(&(c.namespace, r.lane, r.position, layer)),
            "duplicate logical routing row/layer"
        );
    }
    Ok(())
}
fn reserve(a: &mut Active, layer: usize, actual: &[Row], source_start: usize) -> Result<usize> {
    let c = a
        .call
        .as_ref()
        .context("active routing bank lacks explicit invocation row map")?;
    check_rows(c, &a.seen, a.records.len(), layer, actual, source_start)?;
    Ok(a.records.len())
}
#[allow(clippy::too_many_arguments)]
fn encode(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    ids: &MlxBuffer,
    weights: &MlxBuffer,
    scales: &MlxBuffer,
    experts: u32,
    k: u32,
    layer: usize,
    actual: Vec<Row>,
    source_start: usize,
    batch: bool,
) -> Result<bool> {
    ACTIVE.with(|s|{let mut s=s.borrow_mut();let Some(a)=s.as_mut()else{return Ok(false)};
    ensure!(experts as usize==E&&k as usize==K,"selected actual Gemma expert geometry only");
    let start=reserve(a,layer,&actual,source_start)?;let n=actual.len();let (scores,bids,status,selected,stable_weights)=views(&a.bank,start,n)?;
    let witness=SelectionWitness{scores:&scores,ids:&bids,status:&status};a.pending=true;
    let dispatch=if batch {dispatch_gemma_batch_with_witness(enc,reg,device,logits,ids,weights,scales,experts,k,n as u32,Some(witness))?}
        else {ensure!(n==1,"scalar routing is one actual row");dispatch_gemma_with_witness(enc,reg,device,logits,ids,weights,scales,experts,k,Some(witness))?};
    ensure!(dispatch.witness_encoded&&matches!(dispatch.domain,mlx_native::ops::routing_selection_witness::SelectionDomain::SoftmaxBeforeTopKRenorm),"actual native producer/domain receipt");
    // Copies use SAME original IDs/weights that the following experts consume.
    // Blit transitions/barriers are native ordering; never commit or wait here.
    enc.blit_copy_bytes(ids,0,&selected,0,(n*K*4)as u64)?;
    enc.blit_copy_bytes(weights,0,&stable_weights,0,(n*K*4)as u64)?;
    let native_variant=match dispatch.variant {
        mlx_native::ops::routing_selection_witness::RoutingSelectionVariant::GemmaV1=>"GemmaV1",
        mlx_native::ops::routing_selection_witness::RoutingSelectionVariant::GemmaV2=>"GemmaV2",
        mlx_native::ops::routing_selection_witness::RoutingSelectionVariant::GemmaV3=>"GemmaV3",
        _=>anyhow::bail!("wrong actual native family producer"),
    };
    ensure!(!batch||native_variant!="GemmaV2","no scalar V2 approximation for batch");
    let c=a.call.as_mut().unwrap();
    for (i,r) in actual.into_iter().enumerate(){c.seen.insert((layer,source_start+i));a.seen.insert((c.namespace,r.lane,r.position,layer));
        a.records.push(Record{invocation:c.id,namespace:c.namespace,layer,row:r,kernel:dispatch.kernel,native_variant,
            domain:"SoftmaxBeforeTopKRenorm",entry:start+i,source_row:source_start+i,producer_row:i,producer_rows:n});}
    Ok(true)
})
}
#[allow(clippy::too_many_arguments)]
pub fn scalar(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    ids: &MlxBuffer,
    weights: &MlxBuffer,
    scales: &MlxBuffer,
    e: u32,
    k: u32,
    layer: usize,
    position: usize,
    slot: Option<usize>,
    source_row: usize,
) -> Result<bool> {
    let row = ACTIVE.with(|s| {
        let s = s.borrow();
        let Some(a) = s.as_ref() else { return Ok(None) };
        let c = a.call.as_ref().context("missing scalar invocation")?;
        ensure!(
            slot.is_some() || (c.rows.len() == 1 && source_row == 0),
            "scalar source lacks actual packed slot descriptor"
        );
        let r = *c.rows.get(source_row).context("physical row missing")?;
        ensure!(
            r.position == position && slot.is_none_or(|slot| slot == r.lane),
            "actual scalar cursor/slot differs"
        );
        Ok(Some(r))
    })?;
    let Some(row) = row else { return Ok(false) };
    encode(
        enc,
        reg,
        device,
        logits,
        ids,
        weights,
        scales,
        e,
        k,
        layer,
        vec![row],
        source_row,
        false,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn batch(
    enc: &mut CommandEncoder,
    reg: &mut KernelRegistry,
    device: &MlxDevice,
    logits: &MlxBuffer,
    ids: &MlxBuffer,
    weights: &MlxBuffer,
    scales: &MlxBuffer,
    e: u32,
    k: u32,
    layer: usize,
    start: usize,
    rows: usize,
    layout: Option<Vec<(u32, usize, usize, usize)>>,
) -> Result<bool> {
    let actual = ACTIVE.with(|s| {
        let s = s.borrow();
        let Some(a) = s.as_ref() else { return Ok(None) };
        let c = a.call.as_ref().context("missing batch invocation")?;
        let actual = if let Some(layout) = layout {
            let mut out = Vec::new();
            for (slot, pos, len, offset) in layout {
                ensure!(offset == out.len(), "actual packed row gap");
                out.extend((pos..pos + len).map(|position| Row {
                    lane: slot as usize,
                    position,
                }));
            }
            out
        } else {
            let lane = c.rows.first().context("empty scope")?.lane;
            (start..start + rows)
                .map(|position| Row { lane, position })
                .collect()
        };
        ensure!(actual.len() == rows, "actual batch geometry length");
        rows_ok(&actual)?;
        Ok(Some(actual))
    })?;
    let Some(actual) = actual else {
        return Ok(false);
    };
    encode(
        enc, reg, device, logits, ids, weights, scales, e, k, layer, actual, 0, true,
    )
}
#[path = "gemma_routing_witness/output.rs"]
mod output;
pub use output::{end_checked, finish};
#[cfg(test)]
#[path = "gemma_routing_witness_controls.rs"]
mod controls;

#[path = "gemma_routing_witness/gpu_control.rs"]
mod gpu_control;
