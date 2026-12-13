//! The same named-term report is used by static info and pre-mapping refusal.

use std::fmt::Write;

use super::{calibration, CapacitySnapshot, ResourcePlan, ScratchBasis};
use anyhow::Result;

impl ResourcePlan {
    pub fn report(
        &self,
        capacity: &CapacitySnapshot,
        kv_cache_budget_bytes: Option<u64>,
    ) -> Result<String> {
        let assessment = self.assess(capacity)?;
        let mut text = String::new();
        writeln!(text, "Resource admission (capacity only, not graph qualification): {:?} (context={} slots={} max aggregate prefill rows={})", assessment.status, self.envelope.context_tokens, self.envelope.slots, self.envelope.prefill_rows)?;
        writeln!(text, "Accounting complete with both actual capacities sampled: {}", assessment.complete)?;
        for (name, bytes) in [
            ("Resource resident body", self.resident_body_bytes),
            ("Expanded norms/elementwise", self.expanded_norm_bytes),
            (
                "Planned KV for configured context and slots",
                self.planned_kv_bytes,
            ),
            (
                "Engram staging including worker stack reservations",
                self.engram_staging_bytes,
            ),
            ("Runtime/allocator reserve", self.runtime_reserve_bytes),
            ("OS reserve", self.os_reserve_bytes),
        ] {
            writeln!(text, "{name} bytes: {bytes}")?;
        }
        writeln!(text, "Reserve terms are explicit policy, not measured RSS; standard policy uses the generic 80%-pool complement (20% OS, rounded up) and generic 2 GiB minimum runtime headroom, without body/8 double counting or pool-override substitution")?;
        match self.prefill_scratch_bytes {
            Some(bytes) => writeln!(
                text,
                "Prefill scratch retained-history bound bytes: {bytes} ({})",
                self.scratch_basis
            )?,
            None => writeln!(
                text,
                "Prefill scratch high-water bytes: {}",
                self.scratch_basis
            )?,
        }
        if self.scratch_basis == ScratchBasis::ServedV41 {
            let r = calibration::SERVED;
            writeln!(
                text,
                "Observed Flash-1017 layer pool: peak={} decode={} bytes; measured context={} slots={} aggregate rows={}; receipt SHA-256={}",
                r.bytes, r.decode_bytes, r.envelope.context_tokens, r.envelope.slots,
                r.envelope.prefill_rows, r.receipt,
            )?;
            writeln!(text, "Requested capacity is source-derived; the observed pool is not a long-context performance result")?;
        }
        if let Some(reference) = self.measured_reference {
            writeln!(text, "Observed 0731 reference: prefill pool={} decode pool={} bytes; measured context={} slots={} aggregate rows={}; artifact SHA-256={}; receipt SHA-256={}", reference.bytes, reference.decode_bytes, reference.envelope.context_tokens, reference.envelope.slots, reference.envelope.prefill_rows, calibration::ARTIFACT_SHA256, reference.receipt)?;
            writeln!(text, "Source recipe: mlx-native 0.27.2 default ungrafted/non-GLP/non-diagnostic route, one thread-local owner, complete power-of-two pool history; reference artifact is not authentication of the current local file")?;
            if self.envelope != reference.envelope {
                writeln!(text, "This requested envelope is source-derived, not a measurement of this context/slot/row profile")?;
            }
        }
        if let Some(bound) = self.canonical_bound {
            for (name, bytes) in [
                (
                    "Active and retained decode pool bound",
                    bound.decode_pool_bytes,
                ),
                (
                    "Prefill nonpool graph allocations",
                    bound.prefill_graph_bytes,
                ),
                ("Decode nonpool graph allocations", bound.decode_graph_bytes),
                (
                    "Output head and GPU greedy sampling",
                    bound.output_head_bytes,
                ),
                ("Retained logit roots", bound.retained_logits_bytes),
                ("Compact recovery snapshots", bound.compact_snapshots_bytes),
                ("Extra live cache during growth", bound.growth_cache_bytes),
                ("Bootstrap swap cache", bound.swap_cache_bytes),
            ] {
                writeln!(text, "{name} bytes: {bytes}")?;
            }
        }
        if matches!(
            self.scratch_basis,
            ScratchBasis::Missing0731Measurement | ScratchBasis::Unbound0731Profile { .. }
        ) {
            writeln!(text, "0731 unbound profiles retain established admission; this report does not grant a measured resource fit")?;
        }
        writeln!(text, "Excluded Engram storage bytes: {} (zero table residency; staging is application-owned, not measured RSS; allocator/thread bookkeeping covered by reserve)", self.excluded_engram_bytes)?;
        if let Some(kv) = self.shared_kv {
            writeln!(text, "V4.1 shared-source KV bytes per slot: window={} compressed={} shared index keys={} compressor state={}; linear bytes/token={} (not the 0731 constant)", kv.window_bytes, kv.compressed_bytes, kv.index_key_bytes, kv.compressor_state_bytes, kv.bytes_per_token)?;
        }
        if let Some(budget) = kv_cache_budget_bytes {
            let one_slot = self.planned_kv_bytes / u64::from(self.envelope.slots);
            if self.shared_kv.is_some() && budget > 0 && self.planned_kv_bytes > budget {
                writeln!(text, "Insufficient KV-cache budget: V4.1 reserves all {} slots at load ({} bytes)", self.envelope.slots, self.planned_kv_bytes)?;
            } else if budget > 0 && one_slot > budget {
                writeln!(text, "Warning: one full-context slot is estimated to exceed the shared KV-cache budget")?;
            } else if budget > 0 && self.planned_kv_bytes > budget {
                writeln!(text, "Warning: all {} slots at full context are estimated to exceed the shared KV-cache budget; admission remains demand-based", self.envelope.slots)?;
            }
        }
        writeln!(
            text,
            "{} required load bytes: {}",
            if self.prefill_scratch_bytes.is_some() {
                "Total"
            } else {
                "Known lower-bound"
            },
            assessment.known_required_bytes
        )?;
        writeln!(text, "Other ledger promises bytes: {}; preserved own non-plan promises bytes: {} (full disjoint promises, including materialized owners)", capacity.other_promises_bytes, capacity.preserved_own_extra_bytes)?;
        writeln!(text, "Required physical memory{}: {} bytes (named load terms + OS reserve + ledger promises)", if self.prefill_scratch_bytes.is_none() { " at least" } else { "" }, assessment.required_physical_bytes)?;
        match capacity.metal {
            Some(metal) => writeln!(text, "Actual-device Metal recommendedMaxWorkingSetSize={} currentAllocatedSize={} remaining after promises={} bytes", metal.recommended_bytes, metal.current_allocated_bytes, assessment.metal_headroom_bytes.expect("sampled Metal headroom"))?,
            None => writeln!(text, "Actual-device Metal recommendedMaxWorkingSetSize/currentAllocatedSize: unavailable (no device sampled; info does not initialize Metal; no inferred limit)")?,
        }
        match &capacity.physical_bytes {
            Ok(physical) => writeln!(
                text,
                "Physical hw.memsize={} minus OS reserve and promises leaves={} bytes",
                physical,
                assessment
                    .physical_headroom_bytes
                    .expect("sampled physical headroom")
            )?,
            Err(reason) => writeln!(text, "Physical hw.memsize: unavailable ({reason})")?,
        }
        if let Some(binding) = assessment.binding_limit {
            writeln!(text, "Binding limit: {binding}")?;
        } else {
            writeln!(
                text,
                "Binding limit: unavailable until both actual capacities are known"
            )?;
        }
        if let Some(required) = assessment.required_working_set_bytes {
            writeln!(text, "Required configured Metal working-set limit{}: {required} bytes (currentAllocatedSize + named required load terms + ledger promises)", if self.prefill_scratch_bytes.is_none() { " at least" } else { "" })?;
        } else {
            writeln!(text, "Required configured Metal working-set limit: currentAllocatedSize + {}{} bytes (actual current allocation unavailable)", assessment.known_required_bytes, if self.prefill_scratch_bytes.is_none() { " + unmeasured scratch" } else { "" })?;
        }
        if assessment.violates_metal {
            writeln!(
                text,
                "Refusal: configured Metal working-set headroom is insufficient"
            )?;
        }
        if assessment.violates_physical {
            writeln!(
                text,
                "Refusal: physical memory minus OS reserve is insufficient"
            )?;
        }
        if self.architecture == "deepseek41" {
            writeln!(text, "V4.1 capacity estimate only: resource fit does not authorize serving")?;
        }
        writeln!(text, "Static load accounting does not bound arbitrary accumulated logprob results or grammar/container complexity")?;
        writeln!(text, "No iogpu/sysctl writes or implicit changes to context, slots, numerical profile or quality")?;
        Ok(text)
    }
}
