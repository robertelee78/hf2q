//! Test-only production controller custody. CPU buffers are Send; no matrix Session.
//! Hook placement requires the real returned checked completion boundary:
//! forward_gpu_impl settles original submitted owners; joint MTP completes
//! CatchupTransaction::finish; DFlash finishes target replay/context owners;
//! anchor snapshot/restore waits its owning encoder. Mapping itself never
//! synchronizes. No fresh-empty-encoder substitute joins a live session.
use super::*;
use crate::serve::api::engine::{Qwen35KvGuard, Qwen35Slot, Qwen35SlotWork, Qwen35RetainedPrefix};
use crate::serve::scheduler::SlotHandle;
use crate::inference::models::qwen35::kv_cache::HybridKvSlotAnchor;
use super::super::{state_layout, trace};
#[path = "controller_state_anchor.rs"]
mod saved;
#[path = "controller_state_authority.rs"]
mod authority;
const KINDS: [&str; 8] = ["AnchorImage", "RestoreBefore", "RestoreAfter", "MixedBefore", "DecodeService", "PrefillAfter", "SettlementBefore", "SettlementAfter"];
// Match c2_matrix_io.META_LIMIT for child plans/traces and each index share.
// The larger general-Q1 bound remains reserved for live metadata ownership.
const DOCUMENT_BYTES: u64 = 16 * 1024 * 1024;
#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Limits { events: usize, readback_bytes: u64, live_bytes: u64, disk_bytes: u64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    schema: String, execution_approved: bool, owner_decision: acquisition::FileBinding,
    registration: acquisition::FileBinding, identity: Identity, creation_cell: [usize; 2],
    restore_cell: [usize; 2], checkpoint_prefix: acquisition::FileBinding, limits: Limits,
}
struct Child {
    slot: u32, role: &'static str, layout: state_layout::StateLayout, expected: Vec<ExpectedTensor>,
    state: trace::State, ledger: Vec<u32>, actual: Option<Vec<u32>>, root: PathBuf,
}
struct Event { value: Value, children: Vec<Child> }
pub(super) struct Capture {
    config: Config, binding: acquisition::FileBinding, prefix: Vec<u32>,
    acquisition: Option<acquisition::Acquisition>, events: Vec<Event>,
    readback: u64, live: u64, disk: u64, peak: u64,
    mixed_sequence: u64, mixed: Option<Value>, mixed_handle: Option<SlotHandle>,
    active_mixed: bool, pending_prefill: bool,
    selected_ticket: Option<String>, selected_handle: Option<SlotHandle>,
    joins: Vec<Value>, saved_metadata: Option<Value>, restore_identity: Option<Value>,
    publications: Vec<Value>,
    required_publications: Vec<[usize;2]>,
}
fn same_binding(a:&acquisition::FileBinding,b:&acquisition::FileBinding)->bool {
    a.path==b.path && a.sha256==b.sha256
}
pub(super) fn prepare(packet: &Packet, registered: Option<&reference::Validated>, owner_decision:Value) -> Result<Option<Capture>> {
    let Some(binding) = &packet.controller_state else { return Ok(None) };
    let config: Config = serde_json::from_slice(&acquisition::checked_file(binding, 4*1024*1024)?)?;
    ensure!(config.schema == "hf2q.c2.controller-state-config.v1" && config.execution_approved,
        "controller-state approval/schema");
    ensure!(packet.mode == Mode::Replay && packet.arm == "resumed" && packet.keep == 4,
        "controller-state requires registered resumed K4 replay");
    reference::validate_current_identity(&config.identity)?;
    ensure!(config.identity == packet.identity && same_binding(&config.owner_decision, &packet.owner_decision)
        && same_binding(&config.registration, packet.registration.as_ref().context("registration missing")?), "controller source/authority binding differs");
    ensure!(packet.selected_cell == Some(config.restore_cell) && config.creation_cell[0] == config.restore_cell[0]
        && config.creation_cell[1] < config.restore_cell[1], "independent creation/restore cells invalid");
    let registered = registered.context("controller-state requires existing independently validated replay registration")?;
    ensure!(registered.capture.inputs.sha256 == packet.inputs.sha256, "original inputs changed");
    authority::validate(packet,&config,owner_decision)?;
    let prefix: Vec<u32> = serde_json::from_slice(&acquisition::checked_file(&config.checkpoint_prefix, 16*1024*1024)?)?;
    ensure!(!prefix.is_empty(), "independent prefix empty");
    for cell in [config.creation_cell, config.restore_cell] {
        let observation = registered.observations.get(cell[0]).and_then(|v| v.get(cell[1])).context("cell outside original registration")?;
        ensure!(observation.prepared.prompt.starts_with(&prefix), "independent prefix not registered prepared prompt prefix");
    }
    let required_publications=registered.observations.iter().enumerate().flat_map(|(lane, turns)|
        (0..turns.len().min(config.restore_cell[1]+1)).map(move |turn|[lane,turn])).collect();
    ensure!((1..=128).contains(&config.limits.events) && config.limits.readback_bytes > 0
        && config.limits.live_bytes > 0 && config.limits.disk_bytes > 0
        && config.limits.disk_bytes <= packet.payload_limit, "finite aggregate controller grants required");
    Ok(Some(Capture { config, binding: binding.clone(), prefix, acquisition: None, events: Vec::new(),
        readback: 0, live: 0, disk: 0, peak: 0, mixed_sequence: 0, mixed: None, mixed_handle: None,
        active_mixed: false, pending_prefill: false,
        publications: Vec::new(),
        required_publications,
        selected_ticket: None, selected_handle: None, joins: Vec::new(), saved_metadata: None, restore_identity: None }))
}
pub(super) fn admitted(run: &mut Run, observed: &acquisition::Acquisition) -> Result<()> {
    let Some(mut capture) = run.controller_state.take() else { return Ok(()) };
    let result = (|| {
        if let Some(first) = &capture.acquisition { ensure!(first.nonce == observed.nonce, "controller acquisition nonce changed"); }
        else { capture.acquisition = Some(observed.clone()); }
        for r in &run.requests {
            if r.generation > 0 && r.slot.is_some_and(|slot|run.owners.active.get(&slot).is_some_and(|(ticket,generation)|ticket==&r.ticket && *generation==r.generation)) {
                if capture.joins.iter().any(|old|old["ticket"]==r.ticket && old["native_generation"].as_u64()==Some(r.generation)) {continue}
                ensure!(capture.joins.len()<capture.config.limits.events,"admission join cap exceeded");
                let name=u64::try_from(r.ticket.len())?;
                capture.reserve(0,name.checked_mul(4).and_then(|n|n.checked_add(4096)).context("join live overflow")?,
                    name.checked_mul(2).and_then(|n|n.checked_add(4096)).context("join disk overflow")?)?;
                capture.joins.try_reserve(1).context("admission join allocation failed")?;
                capture.joins.push(serde_json::json!({"ticket":r.ticket,"lane":r.lane,"turn":r.turn,"slot":r.slot,"native_generation":r.generation}));
            }
        }
        Ok(())
    })(); run.controller_state = Some(capture); result
}
fn phase(work: &Qwen35SlotWork) -> &'static str { match work { Qwen35SlotWork::Prefill(_) => "Prefill", Qwen35SlotWork::Decode(_) => "Decode" } }
fn handle_value(h: SlotHandle) -> Value { serde_json::json!({"slot":h.slot_id.0,"scheduler_generation":h.generation}) }
fn workers(slots: &[Option<Qwen35Slot>]) -> Result<Value> {
    ensure!(slots.len() == 4, "controller worker allocation differs");
    for (slot, entry) in slots.iter().enumerate() {
        if let Some((_, _, handle))=entry { ensure!(handle.slot_id.0 as usize==slot, "worker tuple physical handle mismatch"); }
    }
    Ok(Value::Array(slots.iter().enumerate().map(|(slot, entry)| match entry {
        Some((work, _, handle)) => serde_json::json!({"slot":slot,"scheduler_generation":handle.generation,"phase":phase(work)}),
        None => serde_json::json!({"slot":slot,"scheduler_generation":null,"phase":"Empty"}),
    }).collect()))
}
fn selected_request<'a>(run: &'a Run, cell: [usize; 2]) -> Option<&'a Request> {
    run.requests.iter().find(|r| [r.lane,r.turn] == cell)
}
fn owner_value(run: &Run, slots: &[Option<Qwen35Slot>], handle: SlotHandle, ticket: Option<&str>) -> Result<Value> {
    let actual_phase = if let Some((work, _, actual)) = slots.get(handle.slot_id.0 as usize).and_then(Option::as_ref) {
        ensure!(*actual == handle, "stale scheduler handle"); phase(work)
    } else { "Pending" };
    let r = match ticket {
        Some(ticket) => run.requests.iter().find(|r| r.ticket == ticket).context("unknown explicit request routing")?,
        None => { let (ticket,generation) = run.owners.active.get(&handle.slot_id.0).context("unknown native owner routing")?;
            run.requests.iter().find(|r| r.ticket == *ticket && r.generation == *generation).context("native generation not enrolled")? }
    };
    ensure!(r.slot.is_none_or(|slot| slot == handle.slot_id.0), "request physical slot differs");
    Ok(serde_json::json!({"ticket":r.ticket,"lane":r.lane,"turn":r.turn,"slot":handle.slot_id.0,
        "native_generation":if r.generation == 0 {None} else {Some(r.generation)},
        "scheduler_generation":handle.generation,"phase":actual_phase}))
}
fn native_owners(run: &Run) -> Value { Value::Array(run.requests.iter().map(|r| serde_json::json!({
    "ticket":r.ticket,"lane":r.lane,"turn":r.turn,"slot":r.slot,
    "native_generation":if r.generation == 0 {None} else {Some(r.generation)},"terminal":r.terminal,
    "published":r.published,"prepared_prompt":r.prepared.as_ref().map(|p| &p.prompt),
    "decisions":r.decisions,"raw_decisions":r.raw_decisions})).collect()) }
fn routes(run: &Run) -> Value { Value::Array(run.requests.iter().map(|r| serde_json::json!({
    "ticket":r.ticket,"routes":r.routes,"forward_boundaries":r.prepared.as_ref().map(|p| &p.transactions),
    "decisions":r.decisions,"raw_decisions":r.raw_decisions,"gpu_selector":r.gpu_selector,"gpu_argmax":r.gpu_argmax})).collect()) }
fn anchor_value(a: &Qwen35Anchor) -> Value { serde_json::json!({"id":a.id,"request":a.request,"prompt_tokens":a.prompt_tokens}) }
fn publication(stores: &[Qwen35AnchorStore], slot: SlotId) -> Result<Value> {
    let store = stores.get(slot.0 as usize).context("publication store missing")?;
    let (origin,epoch) = store.test_identity();
    ensure!(store.open_transaction().is_none(), "Settlement publication has open transaction");
    Ok(serde_json::json!({"origin":origin,"epoch":epoch,"poisoned":store.is_poisoned(),
        "committed":store.committed().iter().map(anchor_value).collect::<Vec<_>>(),"pending":store.pending().map(anchor_value)}))
}
impl Capture {
    fn count(&self, kind: &str) -> usize { self.events.iter().filter(|e| e.value["kind"] == kind).count() }
    fn reserve(&mut self, readback: u64, live: u64, disk: u64) -> Result<()> {
        let readback = self.readback.checked_add(readback).context("readback overflow")?;
        let live = self.live.checked_add(live).context("live overflow")?;
        let disk = self.disk.checked_add(disk).context("disk overflow")?;
        ensure!(readback <= self.config.limits.readback_bytes && live <= self.config.limits.live_bytes
            && disk <= self.config.limits.disk_bytes, "controller aggregate grant exceeded before readback");
        charge(usize::try_from(disk - self.disk)?)?;
        self.readback=readback; self.live=live; self.disk=disk; self.peak=self.peak.max(live); Ok(())
    }
    fn event(&mut self, run: &Run, guard: &Qwen35KvGuard<'_>, slots: &[Option<Qwen35Slot>],
        retained: &[Qwen35RetainedPrefix], kind: &'static str, handle: SlotHandle,
        ticket: Option<&str>, call: Option<u32>, all: bool, publication: Value) -> Result<()> {
        ensure!(self.events.len() < self.config.limits.events, "controller event cap");
        ensure!(kind == "DecodeService" || self.count(kind) == 0, "duplicate required controller cut");
        let kv = guard.kv.as_ref().context("actual cache absent")?;
        ensure!(kv.n_seqs == 4 && retained.len() == 4, "controller requires full four-slot state");
        let ordinal = self.events.len() as u64;
        let owner = owner_value(run, slots, handle, ticket)?;
        let worker_slots = workers(slots)?;
        let count=if all {4}else{1};
        // In-memory expected extents are registered before readback; files are
        // deliberately persisted only at complete(), outside the service clock.
        let mut plans = Vec::with_capacity(count); let mut bytes = 0u64; let mut owned = 0u64;
        for slot in (0..4).filter(|slot|all || *slot==handle.slot_id.0) {
            let layout = state_layout::StateLayout::from_cache(kv, SlotId(slot), retained[slot as usize].tokens.len())?;
            bytes = bytes.checked_add(layout.logical_bytes()?).context("cut bytes overflow")?;
            owned=owned.checked_add(state_owned_bytes(&layout)?).context("cut ownership overflow")?;
            let expected = layout.expected(&format!("controller/slot{slot}"), 0)?;
            plans.push((slot,layout,expected));
        }
        // Published Native as_logical_slice borrows unified-memory storage;
        // State::read allocates only captured output, not the full GPU cache.
        let overhead = (plans.len() as u64).checked_mul(crate::adr063_invariance::store::METADATA_BYTES * 3).context("metadata extent overflow")?;
        let disk_overhead = (plans.len() as u64).checked_mul(DOCUMENT_BYTES * 3).context("disk metadata extent overflow")?;
        self.reserve(bytes, owned.checked_add(overhead).context("live extent overflow")?,
            bytes.checked_add(disk_overhead).context("disk extent overflow")?)?;
        let mut children = Vec::with_capacity(count);
        for (slot,layout,expected) in plans {
            let state = trace::State::read(kv, SlotId(slot))?;
            let ledger = retained[slot as usize].tokens.clone(); layout.check(&state,&ledger)?;
            children.push(Child { slot, role:"ActualCache", layout, expected, state, actual:None, ledger,
                root:run.packet.output.join(format!("controller-state/event-{ordinal}/slot-{slot}")) });
        }
        self.events.push(Event { value:serde_json::json!({"ordinal":ordinal,"kind":kind,"service_ordinal":call,
            "selected_owner":owner,"worker_slots":worker_slots,"native_owners":native_owners(run),
            "children":[],"anchor_publication":publication,"route_observation":routes(run),"selected_anchor":null}), children });
        Ok(())
    }
}
fn state_owned_bytes(layout:&state_layout::StateLayout)->Result<u64> {
    let regions=layout.cursors.checked_mul(6).and_then(|n|layout.parity.checked_mul(2)
        .and_then(|p|n.checked_add(p))).context("state region-container bound overflow")?;
    let overhead=regions.checked_mul(4096+std::mem::size_of::<Vec<u8>>())
        .and_then(|n|n.checked_add(std::mem::size_of::<trace::State>())).context("state container extent overflow")?;
    layout.logical_bytes()?.checked_add(u64::try_from(overhead)?).context("state ownership extent overflow")
}
fn observe(action: impl FnOnce(&mut Capture, &Run) -> Result<()>) {
    let mut global=lock(); let Some(run)=global.as_mut() else { return };
    let Some(mut capture)=run.controller_state.take() else { return };
    let result=action(&mut capture,run); run.controller_state=Some(capture);
    if let Err(error)=result { if run.error.is_none() { run.error=Some(format!("controller-state: {error:#}")); } }
}
pub(in crate::serve::api) fn anchor_created(guard:&Qwen35KvGuard<'_>, slots:&[Option<Qwen35Slot>], retained:&[Qwen35RetainedPrefix], handle:SlotHandle, anchor:&HybridKvSlotAnchor, prefix:&[u32]) {
    observe(|c,run| {
        let who=owner_value(run,slots,handle,None)?;
        if [who["lane"].as_u64().context("lane")? as usize,who["turn"].as_u64().context("turn")? as usize] != c.config.creation_cell || prefix != c.prefix { return Ok(()) }
        ensure!(c.count("AnchorImage")==0 && c.events.len()<c.config.limits.events,"duplicate/capped saved image");
        let kv=guard.kv.as_ref().context("cache absent")?;
        let mut plan=saved::plan(kv,handle.slot_id,anchor,prefix)?;
        let expected=plan.layout.expected(&format!("controller/slot{}",handle.slot_id.0),0)?;
        let bytes=plan.layout.logical_bytes()?;
        let actual=&retained.get(handle.slot_id.0 as usize).context("actual retained ledger missing")?.tokens;
        let transient=bytes.checked_mul(2).context("saved image/conversion transient overflow")?;
        let persistent=state_owned_bytes(&plan.layout)?.checked_add(actual.len() as u64*4)
            .and_then(|n|n.checked_add(crate::adr063_invariance::store::METADATA_BYTES * 3)).context("saved ownership overflow")?;
        c.reserve(bytes,persistent.checked_add(transient).context("saved peak overflow")?,
            bytes.checked_add(DOCUMENT_BYTES * 3).context("saved disk bytes")?)?;
        let observed=saved::read(kv,handle.slot_id,anchor,&mut plan);
        c.live=c.live.checked_sub(transient).context("saved transient release underflow")?;
        let state=observed?; plan.layout.check(&state,prefix)?;
        let ordinal=c.events.len() as u64; c.saved_metadata=Some(plan.metadata.clone());
        c.events.push(Event { value:serde_json::json!({"ordinal":ordinal,"kind":"AnchorImage","service_ordinal":null,
            "selected_owner":who,"worker_slots":workers(slots)?,"native_owners":native_owners(run),"children":[],
            "anchor_publication":null,"route_observation":routes(run),"selected_anchor":null,"saved_anchor":plan.metadata}),
            children:vec![Child { slot:handle.slot_id.0,role:"SavedAnchorExpected",layout:plan.layout,expected,state,
                ledger:prefix.to_vec(),actual:Some(actual.clone()),root:run.packet.output.join(format!("controller-state/event-{ordinal}/slot-{}",handle.slot_id.0)) }] }); Ok(())
    });
}
fn restore(c:&mut Capture,run:&Run,guard:&Qwen35KvGuard<'_>,slots:&[Option<Qwen35Slot>],retained:&[Qwen35RetainedPrefix],handle:SlotHandle,params:&SamplingParams,anchor:&Qwen35Anchor,after:bool)->Result<()> {
    let ticket=params.c2_ticket.as_deref().context("restore routing ticket absent")?;
    let r=run.requests.iter().find(|r|r.ticket==ticket).context("restore unknown ticket")?;
    if [r.lane,r.turn]!=c.config.restore_cell { return Ok(()) }
    ensure!(anchor.prompt_tokens==c.prefix,"restore selected wrong independent anchor prefix");
    let (length,generation,graft,_,_)=anchor.kv.test_geometry();
    let identity=serde_json::json!({"id":anchor.id,"request":anchor.request,"prompt_tokens":anchor.prompt_tokens,
        "length":length,"state_generation":generation,"graft_len":graft});
    let saved=c.saved_metadata.as_ref().context("restore without required creation")?;
    for field in ["length","state_generation","graft_len"] { ensure!(saved[field]==identity[field],"restore changed saved anchor identity"); }
    if after { ensure!(c.count("RestoreBefore")==1 && c.restore_identity.as_ref()==Some(&identity),"restore pair identity/order"); }
    else { c.restore_identity=Some(identity.clone()); c.selected_ticket=Some(ticket.into()); c.selected_handle=Some(handle); }
    c.event(run,guard,slots,retained,if after {"RestoreAfter"} else {"RestoreBefore"},handle,Some(ticket),None,true,Value::Null)?;
    c.events.last_mut().unwrap().value["selected_anchor"]=identity; Ok(())
}
pub(in crate::serve::api) fn restore_before(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],h:SlotHandle,p:&SamplingParams,a:&Qwen35Anchor) { observe(|c,run|restore(c,run,g,s,r,h,p,a,false)); }
pub(in crate::serve::api) fn restore_after(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],h:SlotHandle,p:&SamplingParams,a:&Qwen35Anchor) { observe(|c,run|restore(c,run,g,s,r,h,p,a,true)); }
pub(in crate::serve::api) fn mixed_begin(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],prefill:SlotHandle,decode:&[SlotHandle],prefill_first:bool) {
    observe(|c,run| {
        c.mixed_sequence=c.mixed_sequence.checked_add(1).context("Mixed sequence overflow")?;
        if c.mixed.is_some() { return Ok(()) }
        let Some(selected)=selected_request(run,c.config.restore_cell) else {return Ok(())};
        let Some(handle)=c.selected_handle else {return Ok(())};
        if prefill_first || !(prefill==handle || decode.contains(&handle)) { return Ok(()) }
        ensure!(c.count("RestoreAfter")==1,"matching Mixed before required restore");
        ensure!(!decode.contains(&prefill)&&!decode.is_empty(),"invalid actual Mixed partition");
        for (expected, expected_phase) in std::iter::once((prefill,"Prefill")).chain(decode.iter().copied().map(|h|(h,"Decode"))) {
            let (work,_,actual)=s.get(expected.slot_id.0 as usize).and_then(Option::as_ref).context("Mixed member slot absent")?;
            ensure!(*actual==expected && phase(work)==expected_phase, "Mixed member scheduler generation/phase differs");
        }
        c.event(run,g,s,r,"MixedBefore",handle,Some(&selected.ticket),None,true,Value::Null)?;
        c.mixed_handle=Some(prefill);
        c.active_mixed=true; c.pending_prefill=true;
        c.mixed=Some(serde_json::json!({"sequence_ordinal":c.mixed_sequence,"prefill":handle_value(prefill),
            "decode":decode.iter().copied().map(handle_value).collect::<Vec<_>>(),"prefill_first":false,
            "actual_calls":null,"succeeded":null,"completed_services":[],"progress_log_required":true,"before_prefill":null})); Ok(())
    });
}
pub(in crate::serve::api) fn mixed_service(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],prefill:SlotHandle,call:u32) {
    observe(|c,run| {
        if !c.active_mixed || c.mixed_handle!=Some(prefill) {return Ok(())}
        ensure!((1..=4).contains(&call)&&c.count("DecodeService")+1==call as usize,"missing/duplicate service callback");
        let handle=c.selected_handle.context("selected scheduler join absent")?;
        let ticket=c.selected_ticket.clone().context("selected ticket absent")?;
        c.event(run,g,s,r,"DecodeService",handle,Some(&ticket),Some(call),true,Value::Null)?;
        c.mixed.as_mut().unwrap()["completed_services"].as_array_mut().unwrap().push(call.into()); Ok(())
    });
}
pub(in crate::serve::api) fn mixed_end(_g:&Qwen35KvGuard<'_>,_s:&[Option<Qwen35Slot>],_r:&[Qwen35RetainedPrefix],prefill:SlotHandle,calls:u32,succeeded:bool) {
    observe(|c,_run| {
        if !c.active_mixed || c.mixed_handle!=Some(prefill) {return Ok(())}
        let mixed=c.mixed.as_mut().context("Mixed selection absent")?;
        ensure!(mixed["actual_calls"].is_null()&&succeeded&&(2..=4).contains(&calls),"Mixed dispatcher failed/duplicate/single-call");
        let completed=mixed["completed_services"].as_array().context("completed services absent")?;
        ensure!(completed.len()==calls as usize,"actual dispatcher count differs from service cuts");
        mixed["actual_calls"]=calls.into(); mixed["succeeded"]=true.into();
        c.active_mixed=false;
        let last=c.events.iter().rev().find(|e|e.value["kind"]=="DecodeService").context("final decode cut absent")?;
        mixed["before_prefill"]=serde_json::json!({"event_ordinal":last.value["ordinal"],"shared_cut":true,"no_intervening_native_or_ledger_work":true}); Ok(())
    });
}
pub(in crate::serve::api) fn prefill_after(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],prefill:SlotHandle,succeeded:bool) {
    observe(|c,run| {
        if !c.pending_prefill || c.mixed_handle!=Some(prefill) {return Ok(())}
        ensure!(succeeded&&c.mixed.as_ref().is_some_and(|m|m["actual_calls"].as_u64().is_some()),"pending prefill failed/before Mixed end");
        let ticket=c.selected_ticket.clone().context("selected ticket absent")?;
        c.event(run,g,s,r,"PrefillAfter",c.selected_handle.context("selected handle absent")?,Some(&ticket),None,true,Value::Null)?;
        c.pending_prefill=false; Ok(())
    });
}
fn settle(c:&mut Capture,run:&Run,g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],a:&[Qwen35AnchorStore],h:SlotHandle,p:&SamplingParams,success:bool,after:bool)->Result<()> {
    let ticket=p.c2_ticket.as_deref().context("Settlement request routing absent")?;
    let req=run.requests.iter().find(|r|r.ticket==ticket).context("Settlement unknown original ticket")?;
    if after {
        ensure!(c.publications.len()<c.config.limits.events, "historical publication cap exceeded");
        ensure!(req.generation>0 && req.slot==Some(h.slot_id.0), "historical publication native ownership absent");
        ensure!(!c.publications.iter().any(|old| old["ticket"]==ticket), "duplicate historical Settlement publication");
        let prepared=req.prepared.as_ref().context("historical actual preparation absent")?;
        let terminal=req.terminal.as_ref().context("historical actual native terminal absent")?;
        let kv=g.kv.as_ref().context("historical actual cache absent")?;
        let ledger=&r.get(h.slot_id.0 as usize).context("historical actual ledger absent")?.tokens;
        let store=a.get(h.slot_id.0 as usize).context("historical actual anchor store absent")?;
        let mut words=prepared.prompt.len().checked_add(terminal.generated.len())
            .and_then(|n|n.checked_add(terminal.decisions.len())).and_then(|n|n.checked_add(ledger.len()))
            .and_then(|n|n.checked_add(kv.full_attn.len()+usize::from(kv.mtp_slot.is_some()))).context("publication metadata extent overflow")?;
        for anchor in store.committed().iter().chain(store.pending()) {
            words=words.checked_add(anchor.prompt_tokens.len()).context("publication prefix extent overflow")?;
        }
        // Value numeric arrays, vector capacity, owned strings and serialization scratch
        // are admitted before json! clones any source vector. No native readback.
        let strings=req.ticket.len().checked_add(terminal.request_sha256.len())
            .and_then(|n|n.checked_add(terminal.finish_reason.len())).context("publication strings overflow")? as u64;
        let live=(words as u64).checked_mul(128).and_then(|n|n.checked_add(strings*4))
            .and_then(|n|n.checked_add(1024*1024)).context("publication live extent overflow")?;
        let disk=(words as u64).checked_mul(16).and_then(|n|n.checked_add(strings*2))
            .and_then(|n|n.checked_add(1024*1024)).context("publication disk extent overflow")?;
        c.reserve(0,live,disk)?;
        c.publications.try_reserve(1).context("publication ownership allocation failed")?;
        let target_cursors=kv.full_attn.iter().map(|layer|layer.current_len.get(h.slot_id.0 as usize)
            .copied().context("historical target cursor absent")).collect::<Result<Vec<_>>>()?;
        let mtp_cursor=kv.mtp_slot.as_ref().map(|layer|layer.current_len.get(h.slot_id.0 as usize)
            .copied().context("historical MTP cursor absent")).transpose()?;
        let record=serde_json::json!({"ordinal":c.publications.len(),"event_ordinal_before":c.events.len(),
            "ticket":req.ticket,"lane":req.lane,"turn":req.turn,"slot":h.slot_id.0,
            "native_generation":req.generation,"scheduler_generation":h.generation,"success":success,
            "prepared_prompt":prepared.prompt,"terminal":terminal,"actual_retained_tokens":ledger,
            "target_cursors":target_cursors,"mtp_cursor":mtp_cursor,"graft_len":kv.graft_region_for_slot(h.slot_id)?,
            "anchor_publication":publication(a,h.slot_id)?});
        ensure!(serde_json::to_vec(&record)?.len() as u64<=disk, "historical publication exceeds admitted metadata extent");
        c.publications.push(record);
    }
    if [req.lane,req.turn]!=c.config.restore_cell {return Ok(())}
    ensure!(success&&c.selected_handle==Some(h),"unsuccessful/stale selected Settlement");
    ensure!(c.count("RestoreAfter")==1 && (!after || c.count("SettlementBefore")==1),"Settlement order");
    let publication=publication(a,h.slot_id)?;
    c.event(run,g,s,r,if after {"SettlementAfter"} else {"SettlementBefore"},h,Some(ticket),None,false,publication)
}
pub(in crate::serve::api) fn settlement_before(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],a:&[Qwen35AnchorStore],h:SlotHandle,p:&SamplingParams,success:bool) {observe(|c,run|settle(c,run,g,s,r,a,h,p,success,false));}
pub(in crate::serve::api) fn settlement_after(g:&Qwen35KvGuard<'_>,s:&[Option<Qwen35Slot>],r:&[Qwen35RetainedPrefix],a:&[Qwen35AnchorStore],h:SlotHandle,p:&SamplingParams,success:bool) {observe(|c,run|settle(c,run,g,s,r,a,h,p,success,true));}
fn measured_controller_files(root: &Path) -> Result<u64> {
    use std::os::unix::fs::MetadataExt;
    fn visit(path: &Path, seen: &mut std::collections::BTreeSet<(u64,u64)>) -> Result<u64> {
        let metadata=fs::symlink_metadata(path)?;
        ensure!(!metadata.file_type().is_symlink(), "controller output symlink prohibited");
        if metadata.is_dir() {
            let mut total=0u64;
            for entry in fs::read_dir(path)? {
                total=total.checked_add(visit(&entry?.path(),seen)?).context("controller measured extent overflow")?;
            }
            Ok(total)
        } else {
            ensure!(metadata.is_file() && seen.insert((metadata.dev(),metadata.ino())), "controller output alias/nonregular file prohibited");
            Ok(metadata.len())
        }
    }
    visit(root,&mut std::collections::BTreeSet::new())
}
fn create_child_store(child:&Child,identity:&Identity,acquisition:&acquisition::Acquisition,disk_limit:u64)
    ->Result<(Store,acquisition::Acquisition)> {
    fs::create_dir_all(child.root.parent().context("child parent")?)?;
    let mut store=Store::new(&child.root,identity.clone(),"C2-production-Mixed-controller-state-component-only".into(),
        child.expected.clone(),disk_limit,child.expected.len()).map_err(anyhow::Error::msg)?;
    store.limit_metadata(DOCUMENT_BYTES).map_err(anyhow::Error::msg)?;
    let bound=acquisition.clone().for_store_root(&child.root)?;
    Ok((store,bound))
}

pub(super) fn complete(run:&mut Run)->Result<()> {
    let Some(mut c)=run.controller_state.take() else {return Ok(())};
    let result=(||->Result<()> {
        ensure!(run.error.is_none(),"sticky controller failure: {:?}",run.error);
        for cell in &c.required_publications {
            ensure!(c.publications.iter().filter(|p| p["lane"].as_u64()==Some(cell[0] as u64)
                && p["turn"].as_u64()==Some(cell[1] as u64)).count()==1, "required original-wave Settlement publication missing/duplicated");
        }
        for kind in KINDS {ensure!(c.count(kind)>0 && (kind=="DecodeService" || c.count(kind)==1),"required whole event missing/duplicated: {kind}");}
        let mixed=c.mixed.as_ref().context("required first matching Mixed absent")?;
        let calls=mixed["actual_calls"].as_u64().context("actual dispatcher count missing")?;
        ensure!((2..=4).contains(&calls)&&c.count("DecodeService")==calls as usize&&mixed["succeeded"]==true,"Mixed dispatch incomplete");
        let acquisition=c.acquisition.as_ref().context("genuine first admission acquisition missing")?;
        let selected_ticket=c.selected_ticket.as_ref().context("selected original ticket absent")?;
        ensure!(c.joins.iter().any(|j|j["ticket"]==*selected_ticket && j["native_generation"].as_u64().is_some_and(|n|n>0)),"pending admission never actually joined");
        // Every physical peer, cursor, selector and actual ledger is retained. No common-row pass.
        for event in &c.events {
            let kind=event.value["kind"].as_str().context("event kind")?;
            let all=matches!(kind,"RestoreBefore"|"RestoreAfter"|"MixedBefore"|"DecodeService"|"PrefillAfter");
            ensure!(event.children.len()==if all {4}else{1},"whole child missing");
        }
        for event in &mut c.events {
            let ordinal=event.value["ordinal"].as_u64().context("ordinal")?;
            let mut children=Vec::new();
            for child in &event.children {
                let (mut store,bound)=create_child_store(child,&run.packet.identity,acquisition,c.config.limits.disk_bytes)?;
                let plan=serde_json::json!({"schema":"hf2q.c2.controller-state-plan.v1","identity":run.packet.identity,
                    "scope_acquisition":bound,"registration":c.config.registration,"event_ordinal":ordinal,
                    "kind":event.value["kind"],"service_ordinal":event.value["service_ordinal"],"slot":child.slot,"role":child.role,
                    "store_root":child.root,"layout":child.layout,"expected":child.expected,"derived_before_state_read":true,
                    "ledger_source":if child.role=="ActualCache" {"engine.retained_tokens"} else {"saved_anchor_prefix"},
                    "actual_ledger_at_capture":child.actual.as_ref().unwrap_or(&child.ledger)});
                ensure!(serde_json::to_vec(&plan)?.len() as u64 <= DOCUMENT_BYTES, "controller plan metadata extent exceeded");
                store.bind_acquisition(bound).map_err(anyhow::Error::msg)?;
                state_layout::capture(&mut store,&child.layout,&child.state,&child.ledger,&format!("controller/slot{}",child.slot),0)?;
                store.finish().map_err(anyhow::Error::msg)?;
                let plan_binding=save(&child.root.join("controller-plan.json"),&plan)?;
                children.push(serde_json::json!({"slot":child.slot,"role":child.role,"plan":plan_binding,
                    "trace":binding(&child.root.join("trace.json"))?,"logical_bytes":child.layout.logical_bytes()?}));
            }
            event.value["children"]=children.into();
        }
        let index=serde_json::json!({"schema":"hf2q.c2.controller-state-index.v1","config":c.binding,
            "identity":run.packet.identity,"scope_acquisition":acquisition,"registration":c.config.registration,
            "checkpoint_prefix":c.config.checkpoint_prefix,"creation_cell":c.config.creation_cell,"restore_cell":c.config.restore_cell,
            "events":c.events.iter().map(|e| &e.value).collect::<Vec<_>>(),"mixed":c.mixed,"admission_joins":c.joins,
            "publications":c.publications,
            "required_obligations":{"creation_cell":c.config.creation_cell,"restore_cell":c.config.restore_cell,
                "kinds":KINDS,"min_calls":2,"max_calls":4,"all_physical_slots":[0,1,2,3]},
            "complete":true,"peak_live_bytes":c.peak,"readback_bytes":c.readback,"disk_bytes":c.disk,"whole_c2_pass":false});
        let child_count = c.events.iter().map(|event| event.children.len() as u64).sum::<u64>();
        ensure!(serde_json::to_vec(&index)?.len() as u64 <= child_count.checked_mul(DOCUMENT_BYTES).context("index extent overflow")?, "controller index metadata extent exceeded");
        let index_path=run.packet.output.join("controller-state-index.json");
        let store_bytes=measured_controller_files(&run.packet.output.join("controller-state"))?;
        let index_bytes=u64::try_from(serde_json::to_vec(&index)?.len())?;
        ensure!(store_bytes.checked_add(index_bytes).is_some_and(|bytes|bytes<=c.disk && bytes<=c.config.limits.disk_bytes), "actual complete controller disk extent exceeds pre-read grant");
        save(&index_path,&index)?;
        let measured=store_bytes.checked_add(fs::metadata(&index_path)?.len()).context("controller measured extent overflow")?;
        ensure!(measured<=c.disk && measured<=c.config.limits.disk_bytes, "persisted complete controller disk extent exceeds pre-read grant");
        Ok(())
    })(); run.controller_state=Some(c); result
}

#[path = "controller_state_controls.rs"]
mod controls;
