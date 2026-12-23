//! Model-free tests of the DFlash2 default policy: every policy state against
//! every kind of target, with the drafter store and the host stubbed.

use std::cell::Cell;
use std::collections::HashMap;

use super::*;
use crate::inference::spec_decode::dflash2::route_profile::{switch, SwitchSource, SWITCHES};
use crate::inference::spec_decode::dflash2::schema::{
    QWEN36_DFLASH2, QWEN36_TARGET_GEOMETRY, QWEN38_DFLASH2, QWEN38_TARGET_GEOMETRY,
};
use crate::serve::resident_memory::Commitment;

const GIB: u64 = 1 << 30;

pub(crate) fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect();
    move |name| map.get(name).cloned()
}

fn tensor(name: &str, ggml_type: GgmlType, shape: &[usize]) -> TensorFact {
    TensorFact {
        name: name.to_owned(),
        ggml_type,
        shape: shape.to_vec(),
    }
}

fn hf2q(source: &str) -> Provenance {
    Provenance::Hf2q {
        producer_version: "hf2q test".into(),
        source_sha256: source.into(),
        mmproj_sha256: None,
    }
}

pub(crate) fn config_for_geometry(geometry: &QwenTargetGeometry) -> Qwen35Config {
    use crate::inference::models::qwen35::{Qwen35LayerKind, Qwen35MoeConfig, Qwen35Variant};
    Qwen35Config {
        variant: Qwen35Variant::from_arch(&geometry.architecture).expect("Qwen geometry"),
        hidden_size: geometry.hidden_size,
        num_hidden_layers: geometry.layers,
        num_attention_heads: geometry.attention_heads,
        num_key_value_heads: geometry.attention_kv_heads,
        head_dim: geometry.head_dim,
        linear_num_key_heads: geometry.linear_key_heads,
        linear_num_value_heads: geometry.linear_value_heads,
        linear_key_head_dim: geometry.linear_key_head_dim,
        linear_value_head_dim: geometry.linear_value_head_dim,
        linear_conv_kernel_dim: 4,
        full_attention_interval: geometry.full_attention_interval,
        layer_types: (0..geometry.layers)
            .map(|layer| {
                if (layer + 1) % geometry.full_attention_interval == 0 {
                    Qwen35LayerKind::FullAttention
                } else {
                    Qwen35LayerKind::LinearAttention
                }
            })
            .collect(),
        partial_rotary_factor: 0.25,
        rope_theta: 10_000_000.0,
        rotary_dim: geometry.head_dim / 4,
        mrope_section: [11, 11, 10, 0],
        mrope_interleaved: true,
        rms_norm_eps: 1e-6,
        max_position_embeddings: 262_144,
        vocab_size: geometry.vocab_size,
        attn_output_gate: true,
        mtp_num_hidden_layers: 0,
        mtp_use_dedicated_embeddings: true,
        intermediate_size: (geometry.intermediate_size > 0).then_some(geometry.intermediate_size),
        moe: (geometry.moe_experts > 0).then_some(Qwen35MoeConfig {
            moe_intermediate_size: geometry.moe_intermediate_size,
            num_experts: geometry.moe_experts,
            num_experts_per_tok: geometry.moe_top_k,
            shared_expert_intermediate_size: geometry.moe_shared_intermediate_size,
        }),
    }
}

/// The tensor directory of the Qwen3.8 gate artifact as far as the policy
/// reads it: real shapes, one storage type per weight kind.
pub(crate) fn qwen38() -> TargetFacts {
    let geometry = QWEN38_TARGET_GEOMETRY.clone();
    let mut tensors = vec![
        tensor("output.weight", GgmlType::Q6_K, &[248_320, 5_120]),
        tensor("token_embd.weight", GgmlType::Q4_K, &[248_320, 5_120]),
    ];
    for block in 0..geometry.layers {
        let name = |leaf: &str| format!("blk.{block}.{leaf}.weight");
        tensors.extend([
            tensor(&name("ffn_gate"), GgmlType::Q4_K, &[17_408, 5_120]),
            tensor(&name("ffn_up"), GgmlType::Q4_K, &[17_408, 5_120]),
            tensor(&name("ffn_down"), GgmlType::Q6_K, &[5_120, 17_408]),
            tensor(&name("attn_qkv"), GgmlType::Q6_K, &[10_240, 5_120]),
            tensor(&name("attn_gate"), GgmlType::Q4_K, &[6_144, 5_120]),
            tensor(&name("ssm_out"), GgmlType::Q4_K, &[5_120, 6_144]),
            tensor(&name("attn_norm"), GgmlType::F32, &[5_120]),
        ]);
    }
    // The MTP block's projection is not a route plane.
    tensors.push(tensor(
        "blk.64.nextn.eh_proj.weight",
        GgmlType::Q4_K,
        &[5_120, 10_240],
    ));
    TargetFacts {
        architecture: "qwen35".into(),
        provenance: hf2q(QWEN38_DFLASH2.target_source_sha256.expect("identity")),
        slots: Some(4),
        kv_rows: Some(262_144),
        model_file_bytes: 16_810_714_976,
        tensors,
        qwen_config: Some(config_for_geometry(&geometry)),
        geometry: Some(geometry),
        dwq_overlay: false,
        chunk_scan_prefill: false,
    }
}

/// The Qwen3.6 gate artifact, likewise.
fn qwen36() -> TargetFacts {
    let geometry = QWEN36_TARGET_GEOMETRY.clone();
    let mut tensors = vec![
        tensor("output.weight", GgmlType::Q6_K, &[248_320, 2_048]),
        tensor("token_embd.weight", GgmlType::Q4_K, &[248_320, 2_048]),
    ];
    for block in 0..geometry.layers {
        let name = |leaf: &str| format!("blk.{block}.{leaf}.weight");
        tensors.extend([
            tensor(&name("ffn_gate_inp"), GgmlType::F32, &[256, 2_048]),
            tensor(&name("ffn_gate_inp_shexp"), GgmlType::F32, &[2_048]),
            tensor(&name("ffn_gate_shexp"), GgmlType::Q4_K, &[512, 2_048]),
            tensor(&name("ffn_up_shexp"), GgmlType::Q4_K, &[512, 2_048]),
            tensor(&name("ffn_down_shexp"), GgmlType::Q6_K, &[2_048, 512]),
            tensor(&name("ffn_gate_exps"), GgmlType::Q4_K, &[256, 512, 2_048]),
            tensor(&name("ffn_up_exps"), GgmlType::Q4_K, &[256, 512, 2_048]),
            tensor(&name("ffn_down_exps"), GgmlType::Q6_K, &[256, 2_048, 512]),
            tensor(&name("attn_qkv"), GgmlType::Q4_K, &[8_192, 2_048]),
        ]);
    }
    TargetFacts {
        architecture: "qwen35moe".into(),
        provenance: hf2q(QWEN36_DFLASH2.target_source_sha256.expect("identity")),
        slots: Some(4),
        kv_rows: Some(262_144),
        model_file_bytes: 21 * GIB,
        tensors,
        qwen_config: Some(config_for_geometry(&geometry)),
        geometry: Some(geometry),
        dwq_overlay: false,
        chunk_scan_prefill: false,
    }
}

#[test]
fn canonical_header_bound_counts_only_complete_main_expert_triplets() {
    let facts = qwen36();
    let bound = canonical_expert_storage_bound(&facts);
    let blocks_per_role = 256u64 * 512 * 2048 / 256;
    let layers = 40;
    assert_eq!(bound.raw_bytes, layers * blocks_per_role * (144 + 144 + 210));
    assert_eq!(bound.prepared_bytes, layers * blocks_per_role * (144 + 144 + 212));
    assert_eq!(bound.startup_prepared_bytes, bound.prepared_bytes);
    let mut with_mtp = facts.clone();
    with_mtp.tensors.extend([
        tensor("blk.40.ffn_gate_exps.weight", GgmlType::Q4_K, &[256, 512, 2048]),
        tensor("blk.40.ffn_up_exps.weight", GgmlType::Q4_K, &[256, 512, 2048]),
        tensor("blk.40.ffn_down_exps.weight", GgmlType::Q6_K, &[256, 2048, 512]),
    ]);
    assert_eq!(canonical_expert_storage_bound(&with_mtp), bound, "MTP is a separate raw domain");
    let unsupported = restored(facts.clone(), &["blk.3.ffn_up_exps"], GgmlType::Q8_0);
    let partial = canonical_expert_storage_bound(&unsupported);
    assert_eq!(partial.raw_bytes, bound.raw_bytes / layers * (layers - 1));
    assert_eq!(partial.prepared_bytes, bound.prepared_bytes / layers * (layers - 1));
    let mut overlay = facts;
    overlay.dwq_overlay = true;
    assert_eq!(canonical_expert_storage_bound(&overlay), bound,
        "an overlay cannot justify early credit; plain surviving triplets may convert");
}

#[test]
fn unsupported_experts_preserve_raw_memory_commitment() {
    let facts = restored(qwen36(), &["_exps"], GgmlType::Q8_0);
    assert_eq!(canonical_expert_storage_bound(&facts), CanonicalCommitment::default());
    let routes = ResolvedRoutes::resolve(None, &|_| None, &env(&[(DFLASH2_ENV, "0")]));
    let commitment = route_commitment(&facts, ROOMY, &routes, None);
    assert_eq!(
        commitment.total(),
        facts.model_file_bytes + ROOMY.kv_budget_bytes
            + commitment.plane_bytes + commitment.scratch_bytes,
    );
}

#[test]
fn canonical_policy_retained_peak_respects_exact_present_and_aggregate_boundaries() {
    let facts = qwen36();
    let full = decided(&facts, &[], &Store::cached()).unwrap();
    assert_eq!(full.profile_label(), "full");
    let commitment = full.commitment;
    let canonical = commitment.canonical;
    let weights = facts.model_file_bytes + canonical.prepared_bytes - canonical.raw_bytes;
    let others = commitment.plane_bytes - canonical.routed_prepared_bytes;
    let expected = (facts.model_file_bytes + canonical.prepared_bytes).max(
        weights + others + (canonical.boot_kv_bytes + canonical.drafter_load_bytes).max(
            ROOMY.kv_budget_bytes.max(canonical.boot_kv_bytes)
                + commitment.scratch_bytes + canonical.drafter_run_bytes,
        ),
    );
    assert_eq!(commitment.total(), expected);
    let resident = 3 * GIB;
    let mut host = HostFacts {
        physical_bytes: expected + MEMORY_RESERVE_BYTES + resident,
        available_bytes: expected + MEMORY_RESERVE_BYTES + resident,
        resident_bytes: resident,
        ..ROOMY
    };
    let fits = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).unwrap();
    assert_eq!(fits.profile_label(), "full");
    host.available_bytes -= 1;
    let short = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).unwrap();
    assert_ne!(short.profile_label(), "full", "one byte of present shortage is not waived");
    host.available_bytes += 1;
    host.resident_bytes += 1;
    let other_engine = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).unwrap();
    assert_ne!(other_engine.profile_label(), "full", "every other instance remains charged");
}

#[test]
fn canonical_policy_startup_raw_plus_prepared_peak_has_no_kv_or_drafter_credit() {
    let mut facts = qwen36();
    facts.kv_rows = Some(4096);
    let host = HostFacts { kv_budget_bytes: 0, ..ROOMY };
    let full = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).unwrap();
    assert_eq!(full.profile_label(), "full");
    let peak = full.commitment.startup_total();
    assert_eq!(full.commitment.total(), peak, "this fixture is preparation-peak bound");
    let exact = HostFacts {
        physical_bytes: peak + MEMORY_RESERVE_BYTES,
        available_bytes: peak + MEMORY_RESERVE_BYTES,
        ..host
    };
    assert_eq!(decide(&facts, exact, &env(&[]), &Store::cached(), &|_| None)
        .unwrap().profile_label(), "full");
    let short = HostFacts { available_bytes: exact.available_bytes - 1, ..exact };
    assert!(decide(&facts, short, &env(&[]), &Store::cached(), &|_| None)
        .unwrap_err().to_string().contains("mandatory canonical expert phase does not fit"));
}

#[test]
fn mandatory_canonical_prior_admission_checks_both_bounds_without_a_drafter() {
    let mut facts = qwen36();
    facts.kv_rows = Some(4096);
    let host = HostFacts { kv_budget_bytes: 0, ..ROOMY };
    let prior = decide(&facts, host, &env(&[(DFLASH2_ENV, "0")]), &Untouched, &|_| None)
        .unwrap();
    let required = prior.commitment.total();
    let resident = GIB;
    let exact = HostFacts {
        physical_bytes: required + MEMORY_RESERVE_BYTES + resident,
        available_bytes: required + MEMORY_RESERVE_BYTES + resident,
        resident_bytes: resident,
        ..host
    };
    let assert_boundary = |pairs: &[(&str, &str)], store: &dyn DrafterStore| {
        let fits = decide(&facts, exact, &env(pairs), store, &|_| None).unwrap();
        assert!(!fits.selected());
        for short in [
            HostFacts { available_bytes: exact.available_bytes - 1, ..exact },
            HostFacts { physical_bytes: exact.physical_bytes - 1, ..exact },
            HostFacts { resident_bytes: resident + 1, ..exact },
        ] {
            let error = decide(&facts, short, &env(pairs), store, &|_| None).unwrap_err();
            assert!(error.to_string().contains("mandatory canonical expert phase does not fit"));
        }
    };
    assert_boundary(&[(DFLASH2_ENV, "0")], &Untouched);
    assert_boundary(&[], &Store::empty(Err("offline")));
}

#[test]
fn auto_memory_fallback_cannot_bypass_mandatory_canonical_admission() {
    let facts = qwen36();
    // Pin the target routes identically with and without a drafter, so
    // withdrawing DFlash2 removes only the drafter's positive lifetime.
    let environment = |name: &str| {
        if name == "HF2Q_QWEN_MOE_BATCHED" {
            Some("1".to_owned())
        } else if name == "HF2Q_QWEN_PREFILL_WAIT_LAYERS" {
            Some("1".to_owned())
        } else if SWITCHES.iter().any(|row| row.name == name) {
            Some("0".to_owned())
        } else {
            None
        }
    };
    let selected = decide(&facts, ROOMY, &environment, &Store::cached(), &|_| None).unwrap();
    assert!(selected.selected());
    let prior = selected.without_dflash2("no drafter headroom");
    let exact = HostFacts {
        physical_bytes: prior.commitment.total() + MEMORY_RESERVE_BYTES,
        available_bytes: prior.commitment.total() + MEMORY_RESERVE_BYTES,
        ..ROOMY
    };
    let fallback = decide(&facts, exact, &environment, &Store::cached(), &|_| None).unwrap();
    assert!(!fallback.selected());
    assert!(fallback.reason.contains("does not fit in memory"), "{}", fallback.reason);
    for short in [
        HostFacts { available_bytes: exact.available_bytes - 1, ..exact },
        HostFacts { physical_bytes: exact.physical_bytes - 1, ..exact },
    ] {
        assert!(decide(&facts, short, &environment, &Store::cached(), &|_| None)
            .unwrap_err().to_string().contains("mandatory canonical expert phase does not fit"));
    }
}

#[test]
fn canonical_prior_retry_is_refused_beside_a_stranded_attempt() {
    use crate::serve::resident_memory::Ledger;
    let selected = decided(&qwen36(), &[], &Store::cached()).unwrap();
    let prior = selected.without_dflash2("failed drafter load");
    let host = HostFacts {
        physical_bytes: prior.commitment.total() + MEMORY_RESERVE_BYTES,
        available_bytes: prior.commitment.total() + MEMORY_RESERVE_BYTES,
        ..ROOMY
    };
    let ledger = Ledger::new();
    let retry = |resident_bytes| {
        prior.admit_mandatory_canonical(HostFacts { resident_bytes, ..host })?;
        anyhow::Ok(((), prior.commitment))
    };
    let (_, reservation) = ledger.admit(Path::new("/retry.gguf"), retry).unwrap();
    assert_eq!(ledger.total(), prior.commitment.total());
    drop(reservation);
    let stranded = ledger.reserve(Path::new("/failed.gguf"), Commitment {
        model_file_bytes: 1, ..Commitment::default()
    });
    stranded.strand("source retirement could not be established");
    assert!(ledger.admit(Path::new("/retry.gguf"), retry).is_err());
    assert_eq!(ledger.total(), 1, "a rejected retry neither erases nor adds a reservation");
    let probe_prior = unprobed_host(selected, Some("probe unavailable")).unwrap();
    assert!(probe_prior.admit_mandatory_canonical(HostFacts {
        resident_bytes: 1, ..host
    }).is_err());
}

/// `facts` with every tensor whose name contains one of `leaves` stored as
/// `ggml_type`.
fn restored(mut facts: TargetFacts, leaves: &[&str], ggml_type: GgmlType) -> TargetFacts {
    for tensor in &mut facts.tensors {
        if leaves.iter().any(|leaf| tensor.name.contains(leaf)) {
            tensor.ggml_type = ggml_type;
        }
    }
    facts
}

const ROOMY: HostFacts = HostFacts {
    physical_bytes: 128 * GIB,
    available_bytes: 128 * GIB,
    kv_budget_bytes: 48 * GIB,
    resident_bytes: 0,
};

/// A drafter store with a fixed cache state, download outcome and binding
/// outcome that counts its downloads.
pub(crate) struct Store {
    cached: bool,
    download: std::result::Result<(), &'static str>,
    bind: std::result::Result<(), &'static str>,
    explicit: std::result::Result<(), &'static str>,
    downloads: Cell<u32>,
}

impl Store {
    pub(crate) fn cached() -> Self {
        Self {
            cached: true,
            download: Err("the cache already holds the drafter"),
            bind: Ok(()),
            explicit: Ok(()),
            downloads: Cell::new(0),
        }
    }

    fn empty(download: std::result::Result<(), &'static str>) -> Self {
        Self {
            cached: false,
            ..Self::cached()
        }
        .with_download(download)
    }

    fn with_download(mut self, download: std::result::Result<(), &'static str>) -> Self {
        self.download = download;
        self
    }

    fn files(descriptor: &DFlash2CheckpointDescriptor) -> (PathBuf, PathBuf) {
        let root = PathBuf::from("/hub").join(descriptor.revision);
        (root.join("config.json"), root.join("model.safetensors"))
    }
}

impl DrafterStore for Store {
    fn cached(&self, descriptor: &DFlash2CheckpointDescriptor) -> Option<(PathBuf, PathBuf)> {
        self.cached.then(|| Self::files(descriptor))
    }

    fn download(
        &self,
        descriptor: &DFlash2CheckpointDescriptor,
    ) -> std::result::Result<(PathBuf, PathBuf), String> {
        self.downloads.set(self.downloads.get() + 1);
        self.download
            .map(|()| Self::files(descriptor))
            .map_err(str::to_owned)
    }

    fn explicit_usable(&self, _: &Path, _: &Path) -> std::result::Result<(), String> {
        self.explicit.map_err(str::to_owned)
    }

    fn bind(
        &self,
        descriptor: &DFlash2CheckpointDescriptor,
        _config_path: &Path,
        target: DFlash2TargetShape<'_>,
    ) -> std::result::Result<(), String> {
        // The policy hands the adapter's check the target's own shape.
        assert_eq!(target.architecture, descriptor.target_architecture);
        assert_eq!(target.hidden_size, descriptor.target_hidden_size);
        assert_eq!(target.vocab_size, descriptor.target_vocab_size);
        assert_eq!(target.num_hidden_layers, descriptor.target_layers);
        self.bind.map_err(str::to_owned)
    }
}

/// A store the policy must not consult.
struct Untouched;

impl DrafterStore for Untouched {
    fn cached(&self, _: &DFlash2CheckpointDescriptor) -> Option<(PathBuf, PathBuf)> {
        panic!("the policy looked for a drafter")
    }

    fn download(
        &self,
        _: &DFlash2CheckpointDescriptor,
    ) -> std::result::Result<(PathBuf, PathBuf), String> {
        panic!("the policy downloaded a drafter")
    }

    fn explicit_usable(&self, _: &Path, _: &Path) -> std::result::Result<(), String> {
        panic!("the policy looked at explicit drafter paths")
    }

    fn bind(
        &self,
        _: &DFlash2CheckpointDescriptor,
        _: &Path,
        _: DFlash2TargetShape<'_>,
    ) -> std::result::Result<(), String> {
        panic!("the policy bound a drafter")
    }
}

fn decided(
    facts: &TargetFacts,
    pairs: &[(&str, &str)],
    store: &dyn DrafterStore,
) -> Result<Selection> {
    decide(facts, ROOMY, &env(pairs), store, &|_| None)
}

/// The route set main resolves for `pairs` with no policy: the environment
/// alone.
fn main_routes(pairs: &[(&str, &str)]) -> String {
    ResolvedRoutes::resolve(None, &|_| None, &env(pairs)).audit()
}

/// Asserts `selection` is the prior route: no drafter and every table switch
/// exactly as the environment alone resolves it.
fn assert_prior_route(selection: &Selection, pairs: &[(&str, &str)]) {
    assert!(!selection.selected(), "{}", selection.reason);
    assert!(selection.plan.is_none());
    assert_eq!(selection.routes.profile(), None);
    assert_eq!(selection.routes.audit(), main_routes(pairs));
    assert!(!selection.falls_back_on_load_error());
}

fn withheld(selection: &Selection, name: &str) -> bool {
    selection.routes.source(switch(name)) == SwitchSource::Withheld
        && selection.routes.value(switch(name)).is_none()
}

#[test]
fn policy_value_is_three_states_and_rejects_anything_else() {
    assert_eq!(parse_policy(None), Ok(PolicyRequest::Auto));
    assert_eq!(parse_policy(Some("")), Ok(PolicyRequest::Auto));
    assert_eq!(parse_policy(Some("  ")), Ok(PolicyRequest::Auto));
    for off in ["0", "off", "false", "OFF"] {
        assert_eq!(parse_policy(Some(off)), Ok(PolicyRequest::Off), "{off}");
    }
    for on in ["1", "on", "true", " True "] {
        assert_eq!(parse_policy(Some(on)), Ok(PolicyRequest::Required), "{on}");
    }
    assert!(parse_policy(Some("auto")).is_err());
    assert!(parse_policy(Some("2")).is_err());
    let error = decided(&qwen38(), &[(DFLASH2_ENV, "maybe")], &Untouched).unwrap_err();
    assert!(
        error.to_string().contains("HF2Q_DFLASH2 must be"),
        "{error}"
    );
}

#[test]
fn auto_selects_each_pinned_pair_with_its_whole_profile() {
    for (facts, descriptor) in [(qwen38(), &QWEN38_DFLASH2), (qwen36(), &QWEN36_DFLASH2)] {
        let store = Store::cached();
        let selection = decided(&facts, &[], &store).expect("auto");
        assert_eq!(selection.request, PolicyRequest::Auto);
        let plan = selection.plan.as_ref().expect("selected");
        assert_eq!(plan.descriptor.id, descriptor.id);
        assert_eq!(plan.class, QualifiedClass::PinnedPair);
        assert_eq!(plan.source, DrafterSource::Cache);
        assert_eq!(
            (plan.config_path.clone(), plan.weights_path.clone()),
            Store::files(descriptor)
        );
        assert_eq!(store.downloads.get(), 0, "a cache hit never downloads");
        assert_eq!(selection.reason, "pinned pair");
        assert_eq!(
            Some(selection.target_source.as_str()),
            descriptor.target_source_sha256
        );
        assert_eq!(selection.routes.profile(), RouteProfile::of(descriptor));
        assert!(!selection.routes.any_withheld());
        assert_eq!(selection.profile_label(), "full");
        assert!(selection.falls_back_on_load_error());
        assert!(selection.warnings.is_empty());
        assert_eq!(
            selection.routes.audit(),
            ResolvedRoutes::resolve(RouteProfile::of(descriptor), &|_| None, &env(&[])).audit()
        );
        assert_eq!(selection.descriptor.map(|d| d.id), Some(descriptor.id));
    }
}

#[test]
fn required_selects_a_pinned_pair_and_never_retries_on_the_prior_route() {
    let selection = decided(&qwen38(), &[(DFLASH2_ENV, "1")], &Store::cached()).expect("required");
    assert_eq!(selection.request, PolicyRequest::Required);
    assert!(selection.selected());
    assert_eq!(selection.routes.profile(), Some(RouteProfile::Qwen38));
    assert!(!selection.falls_back_on_load_error());
}

#[test]
fn the_kill_switch_resolves_exactly_the_route_set_of_main() {
    // Each environment an operator could already have set on main.
    let environments: [&[(&str, &str)]; 3] = [
        &[],
        &[("HF2Q_QWEN_PREFILL_PREPARED", "1")],
        &[
            ("HF2Q_QWEN_MOE_BATCHED", "1"),
            ("HF2Q_REPACKED_GGUF_M32", "1"),
            ("HF2Q_DFLASH2_GPU_TARGET_TOKENS", "0"),
        ],
    ];
    let fine_tune = TargetFacts {
        provenance: hf2q(&"f".repeat(64)),
        ..qwen38()
    };
    for facts in [qwen38(), qwen36(), fine_tune] {
        for pairs in environments {
            for off in ["0", "off", "false"] {
                let mut with_switch = pairs.to_vec();
                with_switch.push((DFLASH2_ENV, off));
                // The kill switch looks for no drafter and reads no memory.
                let selection = decided(&facts, &with_switch, &Untouched).expect("off");
                assert_eq!(selection.request, PolicyRequest::Off);
                assert_prior_route(&selection, pairs);
                assert!(selection.memory.is_none());
            }
        }
    }
    // With nothing set, nothing in the table is on.
    let selection = decided(&qwen36(), &[(DFLASH2_ENV, "0")], &Untouched).expect("off");
    for row in SWITCHES {
        assert_eq!(
            selection.routes.value(switch(row.name)),
            None,
            "{}",
            row.name
        );
    }
}

#[test]
fn a_target_with_the_pinned_architecture_and_shapes_qualifies_without_the_source_identity() {
    let source = "f".repeat(64);
    let fine_tune = TargetFacts {
        provenance: hf2q(&source),
        ..qwen38()
    };
    let external = TargetFacts {
        provenance: Provenance::External,
        ..qwen36()
    };
    let cases = [
        (&fine_tune, &QWEN38_DFLASH2, source.as_str()),
        (&external, &QWEN36_DFLASH2, "external"),
    ];
    for (facts, descriptor, target_source) in cases {
        // Auto and required accept the class alike.
        for pairs in [&[][..], &[(DFLASH2_ENV, "1")][..]] {
            let selection = decided(facts, pairs, &Store::cached()).expect("qualifies");
            let plan = selection.plan.as_ref().expect("selected");
            assert_eq!(plan.descriptor.id, descriptor.id);
            assert_eq!(plan.class, QualifiedClass::SameShapes);
            assert_eq!(
                selection.reason,
                format!("same architecture and shapes as {}", descriptor.id)
            );
            assert_eq!(selection.target_source, target_source);
            assert_eq!(selection.routes.profile(), RouteProfile::of(descriptor));
            assert!(!selection.routes.any_withheld());
        }
    }
}

#[test]
fn a_target_that_differs_in_one_shape_keeps_the_route_set_of_main() {
    let reshaped = |change: &dyn Fn(&mut QwenTargetGeometry), base: TargetFacts| {
        let mut facts = TargetFacts {
            provenance: hf2q(&"f".repeat(64)),
            ..base
        };
        change(facts.geometry.as_mut().expect("geometry"));
        facts
    };
    let wide = TargetFacts {
        slots: Some(5),
        ..qwen38()
    };
    let headerless = TargetFacts {
        provenance: Provenance::External,
        geometry: None,
        ..qwen38()
    };
    // The Qwen3.6 source in a dense container is not the Qwen3.6 pair.
    let crossed = TargetFacts {
        architecture: "qwen35".into(),
        ..qwen36()
    };
    let cases = [
        (
            reshaped(&|g| g.hidden_size = 4_096, qwen38()),
            "hidden_size 4096 != pinned 5120",
        ),
        (
            reshaped(&|g| g.layers = 48, qwen38()),
            "layers 48 != pinned 64",
        ),
        (
            reshaped(&|g| g.attention_kv_heads = 8, qwen38()),
            "attention_kv_heads 8 != pinned 4",
        ),
        (
            reshaped(&|g| g.tokenizer_sha256 = "0".repeat(64).into(), qwen38()),
            "tokenizer_sha256",
        ),
        (
            reshaped(&|g| g.head_shape = [248_320, 4_096], qwen38()),
            "head_shape",
        ),
        (
            reshaped(&|g| g.moe_top_k = 4, qwen36()),
            "moe_top_k 4 != pinned 8",
        ),
        (
            reshaped(&|g| g.moe_experts = 128, qwen36()),
            "moe_experts 128 != pinned 256",
        ),
        (wide, "1..=4 physical slots, got 5"),
        (headerless, "does not describe a complete Qwen target"),
        (crossed, "architecture"),
    ];
    let pairs: &[(&str, &str)] = &[("HF2Q_QWEN_PREFILL_PREPARED", "1")];
    for (facts, reason) in &cases {
        for environment in [&[][..], pairs] {
            let selection = decided(facts, environment, &Untouched).expect("auto never fails");
            assert_prior_route(&selection, environment);
            assert!(selection.reason.contains(reason), "{}", selection.reason);
            assert!(selection.warnings.is_empty());
        }
        let error = decided(facts, &[(DFLASH2_ENV, "1")], &Untouched).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("HF2Q_DFLASH2=1 cannot be satisfied"),
            "{message}"
        );
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn configurations_dflash2_never_served_stay_unserved_without_an_error() {
    let serial = TargetFacts {
        slots: None,
        ..qwen38()
    };
    let other_family = TargetFacts {
        architecture: "gemma4".into(),
        tensors: Vec::new(),
        geometry: None,
        ..qwen38()
    };
    for (facts, reason) in [
        (&serial, "not SlotAware"),
        (&other_family, "no qualified DFlash2 pair"),
    ] {
        let auto = decided(facts, &[], &Untouched).expect("auto");
        assert_prior_route(&auto, &[]);
        assert!(auto.reason.contains(reason), "{}", auto.reason);
        assert!(auto.warnings.is_empty());
        // `HF2Q_DFLASH2=1` was ignored here before the policy existed.
        let required = decided(facts, &[(DFLASH2_ENV, "1")], &Untouched).expect("ignored");
        assert_prior_route(&required, &[]);
        assert_eq!(required.warnings.len(), 1);
        assert!(required.warnings[0].contains("has no effect"));
    }
}

#[test]
fn a_missing_drafter_is_downloaded_once_before_the_model_is_loaded() {
    let store = Store::empty(Ok(()));
    let selection = decided(&qwen38(), &[], &store).expect("auto");
    assert_eq!(store.downloads.get(), 1);
    assert_eq!(
        selection.plan.as_ref().map(|plan| plan.source),
        Some(DrafterSource::Downloaded)
    );
    assert_eq!(selection.routes.profile(), Some(RouteProfile::Qwen38));
}

#[test]
fn a_failed_download_falls_back_under_auto_and_fails_when_required() {
    let store = Store::empty(Err("HF_HUB_OFFLINE is set"));
    let selection = decided(&qwen36(), &[], &store).expect("auto never fails");
    assert_eq!(store.downloads.get(), 1);
    assert_prior_route(&selection, &[]);
    assert_eq!(selection.descriptor.map(|d| d.id), Some(QWEN36_DFLASH2.id));
    assert!(selection.reason.contains("drafter unavailable"));
    let [warning] = selection.warnings.as_slice() else {
        panic!("one WARN line, got {:?}", selection.warnings);
    };
    for part in [
        QWEN36_DFLASH2.repository,
        QWEN36_DFLASH2.revision,
        "HF_HUB_OFFLINE is set",
        "serving the prior route",
    ] {
        assert!(warning.contains(part), "{warning}");
    }

    let error = decided(&qwen36(), &[(DFLASH2_ENV, "1")], &store).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("HF2Q_DFLASH2=1 cannot be satisfied"),
        "{message}"
    );
    assert!(message.contains(QWEN36_DFLASH2.repository), "{message}");
    assert!(message.contains("HF_HUB_OFFLINE is set"), "{message}");
}

#[test]
fn a_checkpoint_the_adapter_check_does_not_bind_is_not_used() {
    let store = Store {
        bind: Err("hidden_size 5120 != draft 4096"),
        ..Store::cached()
    };
    let auto = decided(&qwen38(), &[], &store).expect("auto never fails");
    assert_prior_route(&auto, &[]);
    assert!(
        auto.reason.contains("does not bind to this target"),
        "{}",
        auto.reason
    );
    let error = decided(&qwen38(), &[(DFLASH2_ENV, "1")], &store).unwrap_err();
    assert!(
        error.to_string().contains("hidden_size 5120 != draft 4096"),
        "{error}"
    );
}

#[test]
fn explicit_drafter_paths_win_when_both_name_a_file() {
    let both = [
        (DFLASH2_CONFIG_ENV, "/drafter/config.json"),
        (DFLASH2_WEIGHTS_ENV, "/drafter/model.safetensors"),
    ];
    for policy in [None, Some("1")] {
        let mut pairs = both.to_vec();
        pairs.extend(policy.map(|value| (DFLASH2_ENV, value)));
        let store = Store::cached();
        let selection = decided(&qwen38(), &pairs, &store).expect("explicit");
        assert_eq!(store.downloads.get(), 0);
        assert!(selection.warnings.is_empty());
        let plan = selection.plan.expect("selected");
        assert_eq!(plan.source, DrafterSource::Explicit);
        assert_eq!(plan.config_path, PathBuf::from("/drafter/config.json"));
        assert_eq!(
            plan.weights_path,
            PathBuf::from("/drafter/model.safetensors")
        );
    }
    // The kill switch does not read them, usable or not.
    let mut pairs = both.to_vec();
    pairs.push((DFLASH2_ENV, "0"));
    assert_prior_route(&decided(&qwen38(), &pairs, &Untouched).expect("off"), &[]);
}

#[test]
fn stale_or_incomplete_drafter_paths_never_stop_auto_and_always_stop_required() {
    let stale = Store {
        explicit: Err("HF2Q_DFLASH2_CONFIG=/gone/config.json is not a file"),
        ..Store::cached()
    };
    let both = [
        (DFLASH2_CONFIG_ENV, "/gone/config.json"),
        (DFLASH2_WEIGHTS_ENV, "/gone/model.safetensors"),
    ];
    let cases: [(&[(&str, &str)], &str); 3] = [
        (&both, "is not a file"),
        (&both[..1], "used only together"),
        (&both[1..], "used only together"),
    ];
    for (pairs, reason) in cases {
        // Auto reports the pair and serves with the pinned drafter.
        let selection = decided(&qwen38(), pairs, &stale).expect("auto never fails");
        assert_eq!(
            selection.plan.as_ref().map(|plan| plan.source),
            Some(DrafterSource::Cache),
            "{pairs:?}"
        );
        let [warning] = selection.warnings.as_slice() else {
            panic!("one WARN line, got {:?}", selection.warnings);
        };
        assert!(warning.contains(reason), "{warning}");
        assert!(
            warning.contains("resolving the pinned drafter"),
            "{warning}"
        );
        assert_eq!(selection.routes.profile(), Some(RouteProfile::Qwen38));

        // With no pinned drafter to resolve either, auto keeps the prior
        // route; it still does not fail.
        let nothing = Store {
            explicit: stale.explicit,
            ..Store::empty(Err("HF_HUB_OFFLINE is set"))
        };
        let fallback = decided(&qwen38(), pairs, &nothing).expect("auto never fails");
        assert_prior_route(&fallback, pairs);
        assert_eq!(fallback.warnings.len(), 2);

        // Required refuses the pair it was given.
        let mut required = pairs.to_vec();
        required.push((DFLASH2_ENV, "1"));
        let error = decided(&qwen38(), &required, &stale).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");

        // The kill switch ignores it.
        let mut kill = pairs.to_vec();
        kill.push((DFLASH2_ENV, "0"));
        assert_prior_route(&decided(&qwen38(), &kill, &Untouched).expect("off"), pairs);
    }
}

#[test]
fn the_profile_is_applied_switch_by_switch_to_storage_it_does_not_admit() {
    // A dense fine-tune quantized to Q5_K with a Q8_0 head: the prepared
    // routes have nothing to take, and the drafter serves on the rest.
    let q5_dense = restored(
        restored(
            TargetFacts {
                provenance: Provenance::External,
                ..qwen38()
            },
            &["ffn_", "attn_qkv", "attn_gate", "ssm_out"],
            GgmlType::Q5_K,
        ),
        &["output.weight"],
        GgmlType::Q8_0,
    );
    for pairs in [&[][..], &[(DFLASH2_ENV, "1")][..]] {
        let selection = decided(&q5_dense, pairs, &Store::cached()).expect("nothing fails startup");
        assert!(selection.selected(), "{}", selection.reason);
        assert_eq!(selection.profile_label(), "partial");
        for name in [
            "HF2Q_REPACKED_GGUF_M32",
            "HF2Q_REPACKED_GGUF_M32_PROJ",
            "HF2Q_REPACKED_GGUF_M32_HEAD",
            "HF2Q_REPACKED_GGUF_ANY_WIDTH",
            "HF2Q_QWEN_PREFILL_PREPARED",
            "HF2Q_QWEN_PREFILL_FOLD_CUE",
        ] {
            assert!(withheld(&selection, name), "{name}");
        }
        // The drafter serves with every route that does admit the artifact.
        for name in [
            "HF2Q_DFLASH2_DRAFT_AF4_G64",
            "HF2Q_DFLASH2_DRAFT_STAGED",
            "HF2Q_DFLASH2_CONTEXT_FIRST",
            "HF2Q_REPACKED_GGUF_SHARED_HEAD",
            "HF2Q_QWEN_VERIFY_ATTN_TILE",
            "HF2Q_QWEN_VERIFY_MIXER_FUSED",
            "HF2Q_QWEN_VERIFY_REPLAY_REUSE",
        ] {
            assert!(selection.routes.is_one(switch(name)), "{name}");
        }
        let audit = selection.routes.withheld_audit();
        for part in [
            "HF2Q_REPACKED_GGUF_M32: the prepared kernels take Q4_K and Q6_K; these weights \
             are Q5_K",
            "HF2Q_REPACKED_GGUF_M32_PROJ: HF2Q_REPACKED_GGUF_M32 is off",
            "HF2Q_QWEN_PREFILL_PREPARED: the prepared kernels take Q4_K and Q6_K; these \
             weights are Q5_K",
            "HF2Q_QWEN_PREFILL_FOLD_CUE: HF2Q_QWEN_PREFILL_PREPARED is off",
        ] {
            assert!(audit.contains(part), "{part}\n{audit}");
        }
        assert_eq!(selection.memory.map(|memory| memory.plane_bytes), Some(0));
    }

    // Mixed storage admits individual prepared matrices, but the legal Q5
    // fallback has no closed pipelined-prefill bound. Keep the drafter and
    // withdraw the plane-backed profile rather than claim full admission.
    let mixed = restored(
        qwen38(),
        &["blk.0.ffn_gate", "blk.0.ffn_up"],
        GgmlType::Q5_K,
    );
    let selection = decided(&mixed, &[], &Store::cached()).expect("auto");
    assert!(selection.selected(), "{}", selection.reason);
    for name in [
        "HF2Q_REPACKED_GGUF_M32",
        "HF2Q_QWEN_PREFILL_PREPARED",
        "HF2Q_DFLASH2_DRAFT_STAGED",
    ] {
        assert!(withheld(&selection, name), "{name}");
    }
    let audit = selection.routes.withheld_audit();
    assert!(audit.contains(MEMORY_REFUSAL), "{audit}");
    assert!(!audit.contains("these weights are Q5_K"), "{audit}");
    assert!(selection.routes.is_one(switch("HF2Q_DFLASH2_DRAFT_AF4_G64")));
    let memory = selection.memory.expect("selected route has an admission bound");
    assert_eq!(memory.plane_bytes, 0);
    let partial_bound = route_upper_bound(&mixed, &env(&[]), &|_| None);
    assert!(partial_bound < u64::MAX, "a refused full profile cannot poison its selectable fallback");
    assert!(partial_bound >= selection.commitment.drafter_bytes);
    let forced_unclosed = env(&[
        (DFLASH2_ENV, "1"),
        ("HF2Q_QWEN_PREFILL_PREPARED", "1"),
        ("HF2Q_QWEN_PREFILL_JOINT", "1"),
        ("HF2Q_QWEN_PREFILL_WAIT_LAYERS", "8"),
    ]);
    assert_eq!(route_upper_bound(&mixed, &forced_unclosed, &|_| None), u64::MAX,
        "required cannot admit an unbounded operator-forced partial route");

    // A MoE target whose routed expert stacks the staged route does not
    // take keeps the batched route and the drafter.
    let q8_experts = restored(qwen36(), &["blk.3.ffn_up_exps"], GgmlType::Q8_0);
    let selection = decided(&q8_experts, &[], &Store::cached()).expect("auto");
    assert!(selection.selected());
    assert!(selection.routes.is_one(switch("HF2Q_QWEN_MOE_BATCHED")));
    assert!(withheld(&selection, "HF2Q_QWEN_MOE_STAGED_M8"));
    assert!(withheld(&selection, "HF2Q_QWEN_MOE_LIVE_TILES"));
    assert!(selection
        .routes
        .withheld_audit()
        .contains("blk.3.ffn_up_exps.weight is Q8_0"));

    let chunk_scan = TargetFacts {
        chunk_scan_prefill: true,
        ..qwen38()
    };
    let selection = decided(&chunk_scan, &[], &Store::cached()).expect("auto");
    assert!(withheld(&selection, "HF2Q_QWEN_PREFILL_PREPARED"));
    assert!(withheld(&selection, "HF2Q_QWEN_PREFILL_FOLD_CUE"));
}

/// A static qualification boundary read from the artifact's storage before
/// the load. The policy has no run-time input: nothing in `decide` sees
/// acceptance, output or timing, and a selection is never revisited.
#[test]
fn auto_qualifies_a_moe_target_only_with_its_batched_verification_route() {
    // The Qwen3.6 launcher default: Q5_K experts, shared expert and
    // projections, a Q8_0 head, no hf2q provenance.
    let apex = restored(
        restored(
            TargetFacts {
                provenance: Provenance::External,
                ..qwen36()
            },
            &[
                "_exps",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
                "attn_qkv",
            ],
            GgmlType::Q5_K,
        ),
        &["output.weight"],
        GgmlType::Q8_0,
    );
    let auto = decided(&apex, &[], &Store::cached()).expect("auto");
    assert!(auto.selected() && auto.routes.is_one(switch("HF2Q_QWEN_MOE_BATCHED")), "{}", auto.reason);
    // The batched route reads shared gate and up with one type, and verifying
    // 32 rows through the per-row expert path was measured slower than the
    // prior route.
    let split_types = restored(apex, &["ffn_gate_shexp"], GgmlType::Q8_0);
    let overlay = TargetFacts {
        dwq_overlay: true,
        ..qwen36()
    };
    let f16_router = restored(qwen36(), &["blk.7.ffn_gate_inp."], GgmlType::F16);
    let cases = [
        (
            &split_types,
            "blk.0 shared gate and up are stored differently",
            true,
        ),
        (&overlay, "DWQ overlay", false),
        (&f16_router, "blk.7.ffn_gate_inp.weight is F16, not F32", false),
    ];
    // Native projections request preparation, but legacy shared experts prevent its closed forward.
    let routed_q5 = restored(
        restored(qwen36(), &["_exps", "_shexp"], GgmlType::Q5_K),
        &["ffn_gate_shexp"],
        GgmlType::Q8_0,
    );
    let pool_host = HostFacts {
        physical_bytes: u64::MAX,
        available_bytes: u64::MAX,
        kv_budget_bytes: 0,
        resident_bytes: 0,
    };
    let refusal = |row: &SwitchRow| switch_refusal(&routed_q5, row);
    let full = ResolvedRoutes::resolve(Some(RouteProfile::Qwen36), &refusal, &env(&[]));
    let partial = ResolvedRoutes::resolve(
        Some(RouteProfile::Qwen36),
        &|row| refusal(row).or_else(|| (!row.planes.is_empty()).then(|| MEMORY_REFUSAL.to_owned())),
        &env(&[]),
    );
    let full_drafter = DrafterMemoryBound::required(&QWEN36_DFLASH2, &routed_q5, &full)
        .expect("full drafter allocation is representable");
    assert_eq!(
        route_commitment(&routed_q5, pool_host, &full, Some(full_drafter)).total(),
        u64::MAX,
        "the optional target scratch, not an earlier drafter error, is unrepresentable"
    );
    let partial_drafter = DrafterMemoryBound::required(&QWEN36_DFLASH2, &routed_q5, &partial)
        .expect("partial drafter allocation is representable");
    let partial_total = route_commitment(&routed_q5, pool_host, &partial, Some(partial_drafter)).total();
    assert!(partial_total < u64::MAX);
    assert!(routed_q5.model_file_bytes > 0);
    assert_eq!(
        route_upper_bound(&routed_q5, &env(&[]), &|_| None),
        partial_total - routed_q5.model_file_bytes,
        "the invalid optional full profile must not poison conservative partial admission"
    );
    let auto = decided(&routed_q5, &[], &Store::cached()).expect("auto");
    assert_prior_route(&auto, &[]);
    assert!(
        decided(&routed_q5, &[(DFLASH2_ENV, "1")], &Store::cached())
            .expect("a finite partial route still supports required DFlash2")
            .selected()
    );
    for (facts, reason, keeps_staged) in cases {
        // Decided before any memory is counted; the drafter is not loaded.
        let auto = decided(facts, &[], &Store::cached()).expect("auto never fails");
        assert_prior_route(&auto, &[]);
        assert!(
            auto.reason.contains("not a qualified fast path"),
            "{}",
            auto.reason
        );
        assert!(auto.reason.contains(reason), "{}", auto.reason);
        assert_eq!(auto.descriptor.map(|d| d.id), Some(QWEN36_DFLASH2.id));

        // Required keeps the drafter on an unqualified expert route. The
        // overlay/legacy fallbacks still cannot claim bounded prefill planes.
        let required = decided(facts, &[(DFLASH2_ENV, "1")], &Store::cached()).expect("required");
        assert!(required.selected());
        for name in [
            "HF2Q_QWEN_MOE_BATCHED",
            "HF2Q_QWEN_MOE_STAGED_M8",
            "HF2Q_QWEN_MOE_LIVE_TILES",
        ] {
            assert!(withheld(&required, name), "{name}");
        }
        for name in [
            "HF2Q_DFLASH2_DRAFT_AF4_G64",
            "HF2Q_DFLASH2_GPU_TARGET_TOKENS",
            "HF2Q_QWEN_VERIFY_ATTN_TILE",
        ] {
            assert!(required.routes.is_one(switch(name)), "{name}");
        }
        assert_eq!(
            required.routes.is_one(switch("HF2Q_DFLASH2_DRAFT_STAGED")),
            keeps_staged,
            "{reason}: {}",
            required.reason,
        );
        if !keeps_staged {
            let audit = required.routes.withheld_audit();
            assert!(withheld(&required, "HF2Q_DFLASH2_DRAFT_STAGED"), "{audit}");
            assert!(withheld(&required, "HF2Q_QWEN_PREFILL_PREPARED"), "{audit}");
            assert!(audit.contains(MEMORY_REFUSAL), "{audit}");
            let memory = required.memory.expect("required drafter remains accounted");
            assert_eq!(memory.plane_bytes, 0);
        }
        assert!(required.routes.withheld_audit().contains(reason));
        let [warning] = required.warnings.as_slice() else {
            panic!("one cost warning, got {:?}", required.warnings);
        };
        assert!(warning.contains("unqualified route"), "{warning}");
        assert!(warning.contains("slower than the prior route"), "{warning}");
    }
    // The batched route switched off by hand is the same condition.
    let off = decided(
        &qwen36(),
        &[("HF2Q_QWEN_MOE_BATCHED", "0")],
        &Store::cached(),
    )
    .expect("auto");
    assert_prior_route(&off, &[("HF2Q_QWEN_MOE_BATCHED", "0")]);
    assert!(off.reason.contains("it is switched off"), "{}", off.reason);

    // Switched on by hand it changes nothing about the storage: the loader
    // keeps such a layer on the per-row route whoever set the switch, so
    // auto still does not select the drafter. Each spelling the reader takes
    // as on is covered.
    for (facts, reason, keeps_staged) in cases {
        for value in ["1", "on", "true"] {
            let forced: &[(&str, &str)] = &[("HF2Q_QWEN_MOE_BATCHED", value)];
            let auto = decided(facts, forced, &Store::cached()).expect("auto never fails");
            assert_prior_route(&auto, forced);
            assert!(
                auto.reason.contains(
                    "HF2Q_QWEN_MOE_BATCHED is set, but the artifact's storage keeps the per-row \
                     route"
                ),
                "{}",
                auto.reason
            );
            assert!(auto.reason.contains(reason), "{}", auto.reason);
        }
        // Required with the switch forced is the warned override. The
        // staged experts, which need the batched layer, stay off: on this
        // storage they would fail the load.
        let required = decided(
            facts,
            &[(DFLASH2_ENV, "1"), ("HF2Q_QWEN_MOE_BATCHED", "1")],
            &Store::cached(),
        )
        .expect("required");
        assert!(required.selected());
        assert_eq!(
            required.routes.source(switch("HF2Q_QWEN_MOE_BATCHED")),
            SwitchSource::Env
        );
        assert!(withheld(&required, "HF2Q_QWEN_MOE_STAGED_M8"));
        assert!(withheld(&required, "HF2Q_QWEN_MOE_LIVE_TILES"));
        let audit = required.routes.withheld_audit();
        assert!(audit.contains("HF2Q_QWEN_MOE_STAGED_M8: "), "{audit}");
        assert!(audit.contains(reason), "{audit}");
        assert!(
            audit.contains("HF2Q_QWEN_MOE_LIVE_TILES: HF2Q_QWEN_MOE_STAGED_M8 is off"),
            "{audit}"
        );
        assert!(!required.routes.plane_sets().contains(&PlaneSet::MoeExperts));
        assert_eq!(
            required.routes.is_one(switch("HF2Q_DFLASH2_DRAFT_STAGED")),
            keeps_staged,
            "forcing a switch cannot certify legacy storage: {reason}: {}",
            required.reason,
        );
        if !keeps_staged {
            assert!(audit.contains(MEMORY_REFUSAL), "{audit}");
            let memory = required.memory.expect("forced drafter remains accounted");
            assert_eq!(memory.plane_bytes, 0);
        }
        let [warning] = required.warnings.as_slice() else {
            panic!("one cost warning, got {:?}", required.warnings);
        };
        assert!(warning.contains("unqualified route"), "{warning}");
        assert!(warning.contains("is set, but"), "{warning}");
    }
    // On storage the batched route admits, the switch set by hand is what
    // the profile sets anyway.
    let forced = decided(
        &qwen36(),
        &[("HF2Q_QWEN_MOE_BATCHED", "1")],
        &Store::cached(),
    )
    .expect("auto");
    assert!(forced.selected());
    assert_eq!(
        forced.routes.source(switch("HF2Q_QWEN_MOE_BATCHED")),
        SwitchSource::Env
    );
    assert!(forced.routes.is_one(switch("HF2Q_QWEN_MOE_STAGED_M8")));
    // A dense target has no such condition.
    assert!(decided(&qwen38(), &[], &Store::cached())
        .expect("auto")
        .selected());
}

/// A host that refuses `names` for `reason`.
fn host_without<'a>(
    names: &'a [&'a str],
    reason: &'a str,
) -> impl Fn(&str) -> Option<HostRefusal> + 'a {
    move |name| {
        names.contains(&name).then(|| HostRefusal {
            reason: reason.to_owned(),
            explicit: format!("{name} is on, but {reason}"),
        })
    }
}

#[test]
fn a_host_that_cannot_run_a_switch_keeps_it_off_or_refuses_it_by_name() {
    let no_tensor_api = host_without(
        &["HF2Q_REPACKED_GGUF_M32", "HF2Q_QWEN_PREFILL_PREPARED"],
        "the prepared GGUF matmul cannot run on this host",
    );
    let on_host = |facts: &TargetFacts, pairs: &[(&str, &str)]| {
        decide(facts, ROOMY, &env(pairs), &Store::cached(), &no_tensor_api)
    };
    // Auto, and a required DFlash2, keep the drafter and leave the switches
    // this host cannot run, and the rows that need them, at their defaults.
    for pairs in [&[][..], &[(DFLASH2_ENV, "1")][..]] {
        let selection = on_host(&qwen38(), pairs).expect("nothing fails startup");
        assert!(selection.selected());
        assert_eq!(selection.profile_label(), "partial");
        for name in [
            "HF2Q_REPACKED_GGUF_M32",
            "HF2Q_REPACKED_GGUF_M32_PROJ",
            "HF2Q_REPACKED_GGUF_M32_HEAD",
            "HF2Q_REPACKED_GGUF_ANY_WIDTH",
            "HF2Q_QWEN_PREFILL_PREPARED",
            "HF2Q_QWEN_PREFILL_FOLD_CUE",
        ] {
            assert!(withheld(&selection, name), "{name}");
        }
        assert!(selection
            .routes
            .is_one(switch("HF2Q_DFLASH2_DRAFT_AF4_G64")));
        let audit = selection.routes.withheld_audit();
        assert!(
            audit.contains(
                "HF2Q_REPACKED_GGUF_M32: the prepared GGUF matmul cannot run on this host"
            ),
            "{audit}"
        );
        assert!(
            audit.contains("HF2Q_REPACKED_GGUF_M32_PROJ: HF2Q_REPACKED_GGUF_M32 is off"),
            "{audit}"
        );
    }
    // A switch set on by hand is refused before the load, by name, whatever
    // the policy; set off, or left to a kill switch, it is not asked about.
    for policy in [None, Some("0"), Some("1")] {
        let mut pairs = vec![("HF2Q_QWEN_PREFILL_PREPARED", "1")];
        pairs.extend(policy.map(|value| (DFLASH2_ENV, value)));
        let error = on_host(&qwen38(), &pairs).unwrap_err();
        assert_eq!(
            error.to_string(),
            "HF2Q_QWEN_PREFILL_PREPARED is on, but the prepared GGUF matmul cannot run on this \
             host"
        );
    }
    let off = on_host(&qwen38(), &[("HF2Q_REPACKED_GGUF_M32", "0")]).expect("explicit off");
    assert!(off.selected());
    let kill = on_host(&qwen38(), &[(DFLASH2_ENV, "0")]).expect("kill switch");
    assert_prior_route(&kill, &[]);

    // "Set on" is what the switch's own reader takes as on. The prepared
    // verify reader takes exactly `1`: `on` selects no kernel there, so the
    // stock load it leaves is not refused, under any policy.
    for value in ["on", "true", "ON", " 1"] {
        for policy in [None, Some("0"), Some("1")] {
            let mut pairs = vec![("HF2Q_REPACKED_GGUF_M32", value)];
            pairs.extend(policy.map(|value| (DFLASH2_ENV, value)));
            let selection = on_host(&qwen38(), &pairs)
                .unwrap_or_else(|error| panic!("{pairs:?} refused: {error:#}"));
            assert!(!selection.routes.is_on(switch("HF2Q_REPACKED_GGUF_M32")));
            assert_eq!(
                selection.routes.source(switch("HF2Q_REPACKED_GGUF_M32")),
                SwitchSource::Env
            );
            assert!(!selection.routes.plane_sets().contains(&PlaneSet::DenseFfn));
        }
    }
    assert!(on_host(&qwen38(), &[("HF2Q_REPACKED_GGUF_M32", "1")]).is_err());
    // The prepared prefill reader also takes `on` and `true`.
    for value in ["on", "true", " On "] {
        let pairs = [(DFLASH2_ENV, "0"), ("HF2Q_QWEN_PREFILL_PREPARED", value)];
        assert!(on_host(&qwen38(), &pairs).is_err(), "{value:?}");
    }
}

#[test]
fn the_host_probe_answers_for_every_table_switch() {
    let _gpu = crate::inference::hf2q_gpu_test_lock();
    // Every row of the route profile has an answer in the host table.
    {
        let _host = route_host::HostForTest::without_tensor_api();
        let host = host_routes();
        let routes = host.as_ref().expect("the test host answers");
        for row in SWITCHES {
            assert!(routes.switch(row.name).is_some(), "{}", row.name);
        }
        // Without the Metal tensor API (macOS before 26, or a GPU outside
        // the Metal 4 family) the tensor-only rows are left off under auto
        // and under a required DFlash2, with the host's reason, and the
        // drafter serves on the portable kernels.
        for (facts, policy) in [(qwen38(), None), (qwen36(), None), (qwen36(), Some("1"))] {
            let pairs: Vec<(&str, &str)> = policy
                .map(|value| (DFLASH2_ENV, value))
                .into_iter()
                .collect();
            let selection = decide(&facts, ROOMY, &env(&pairs), &Store::cached(), &|name| {
                host_switch_refusal(&host, name)
            })
            .expect("nothing fails startup");
            assert!(selection.selected());
            for name in [
                "HF2Q_DFLASH2_DRAFT_AF4_G64",
                "HF2Q_DFLASH2_DRAFT_STAGED",
                "HF2Q_REPACKED_GGUF_M32",
                "HF2Q_REPACKED_GGUF_M32_PROJ",
                "HF2Q_REPACKED_GGUF_M32_HEAD",
                "HF2Q_REPACKED_GGUF_ANY_WIDTH",
                "HF2Q_REPACKED_GGUF_SHARED_HEAD",
                "HF2Q_QWEN_PREFILL_PREPARED",
                "HF2Q_QWEN_PREFILL_FOLD_CUE",
            ] {
                assert!(withheld(&selection, name), "{name}");
            }
            let moe = facts.architecture == "qwen35moe";
            for name in ["HF2Q_QWEN_MOE_STAGED_M8", "HF2Q_QWEN_MOE_LIVE_TILES"] {
                assert_eq!(withheld(&selection, name), moe, "{name}");
            }
            for name in [
                "HF2Q_DFLASH2_CONTEXT_FIRST",
                "HF2Q_QWEN_VERIFY_ATTN_TILE",
                "HF2Q_QWEN_VERIFY_MIXER_FUSED",
                "HF2Q_QWEN_VERIFY_REPLAY_REUSE",
            ] {
                assert!(selection.routes.is_one(switch(name)), "{name}");
            }
            assert_eq!(
                selection.routes.is_one(switch("HF2Q_QWEN_MOE_BATCHED")),
                moe
            );
            assert!(
                selection
                    .routes
                    .withheld_audit()
                    .contains("HF2Q_REPACKED_GGUF_M32: "),
                "{}",
                selection.routes.withheld_audit()
            );
            assert_eq!(selection.commitment.plane_bytes, 0);
        }
        // A tensor-only switch set on by hand is refused with the host's
        // own text; a portable one is not.
        let refused = decide(
            &qwen38(),
            ROOMY,
            &env(&[("HF2Q_REPACKED_GGUF_M32", "1")]),
            &Store::cached(),
            &|name| host_switch_refusal(&host, name),
        )
        .unwrap_err()
        .to_string();
        assert!(
            refused.starts_with("HF2Q_REPACKED_GGUF_M32 is on, but "),
            "{refused}"
        );
        assert!(
            refused.contains("Unset HF2Q_REPACKED_GGUF_M32"),
            "{refused}"
        );
        decide(
            &qwen38(),
            ROOMY,
            &env(&[("HF2Q_QWEN_VERIFY_ATTN_TILE", "1")]),
            &Store::cached(),
            &|name| host_switch_refusal(&host, name),
        )
        .expect("a portable switch");
    }
    // This host (the test machine) answers too, and whatever it answers a
    // default load starts.
    let host = host_routes();
    let selection = decide(&qwen38(), ROOMY, &env(&[]), &Store::cached(), &|name| {
        host_switch_refusal(&host, name)
    })
    .expect("auto never fails");
    assert!(selection.selected());
    if host.as_ref().is_ok_and(|routes| {
        SWITCHES
            .iter()
            .all(|row| routes.switch(row.name) == Some(HostRoute::Runs))
    }) {
        assert_eq!(selection.profile_label(), "full");
    }

    // A host that could not be asked runs no tensor-only row.
    let unknown: std::result::Result<HostRoutes, String> = Err("no Metal device".to_owned());
    assert!(host_switch_refusal(&unknown, "HF2Q_REPACKED_GGUF_M32")
        .is_some_and(|refusal| refusal.reason.contains("could not be established")));
    assert!(host_switch_refusal(&unknown, "HF2Q_DFLASH2_DRAFT_AF4_G64")
        .is_some_and(|refusal| refusal.reason.contains("could not be established")));
    assert_eq!(host_switch_refusal(&unknown, "HF2Q_NOT_A_SWITCH"), None);
}

#[test]
fn a_host_that_could_not_be_asked_keeps_the_prior_route_under_auto() {
    let unknown: std::result::Result<HostRoutes, String> = Err("probe pipeline failed".to_owned());
    let on_host = |pairs: &[(&str, &str)]| {
        decide(&qwen38(), ROOMY, &env(pairs), &Store::cached(), &|name| {
            host_switch_refusal(&unknown, name)
        })
    };
    let error = unknown.as_ref().err().map(String::as_str);
    // Auto: logged, prior route, and the fallback is not a DFlash2 load.
    let auto = unprobed_host(on_host(&[]).expect("auto"), error).expect("auto never fails");
    assert_prior_route(&auto, &[]);
    assert!(
        auto.reason.contains("probe pipeline failed"),
        "{}",
        auto.reason
    );
    assert_eq!(auto.warnings.len(), 1);
    assert!(auto.warnings[0].contains("serving the prior route"));
    assert_eq!(auto.commitment.drafter_bytes, 0);
    // Required surfaces the failure.
    let required = unprobed_host(on_host(&[(DFLASH2_ENV, "1")]).expect("decided"), error);
    assert!(required
        .unwrap_err()
        .to_string()
        .contains("probe pipeline failed"));
    // So does a tensor-only switch set on by hand, before anything else.
    let explicit = on_host(&[("HF2Q_REPACKED_GGUF_M32", "1")]).unwrap_err();
    assert!(
        explicit.to_string().contains("probe pipeline failed"),
        "{explicit}"
    );
    // A selection that asks nothing of the host is left alone.
    let kill = unprobed_host(on_host(&[(DFLASH2_ENV, "0")]).expect("off"), error).expect("off");
    assert_eq!(kill.request, PolicyRequest::Off);
    assert!(kill.warnings.is_empty());
    // And a host that answered changes nothing.
    let asked = unprobed_host(
        decided(&qwen38(), &[], &Store::cached()).expect("auto"),
        None,
    )
    .expect("auto");
    assert!(asked.selected());
}

#[test]
fn an_explicit_switch_overrides_the_selected_profile_in_both_directions() {
    let pairs = [
        ("HF2Q_QWEN_PREFILL_PREPARED", "0"),
        ("HF2Q_QWEN_VERIFY_ATTN_TILE", "0"),
        ("HF2Q_DFLASH2_GPU_TARGET_TOKENS", "0"),
        ("HF2Q_QWEN_MOE_BATCHED", "1"),
    ];
    let selection = decided(&qwen38(), &pairs, &Store::cached()).expect("auto");
    assert!(selection.selected());
    let routes = &selection.routes;
    for (name, value) in pairs {
        assert_eq!(routes.value(switch(name)), Some(value), "{name}");
        assert_eq!(routes.source(switch(name)), SwitchSource::Env, "{name}");
    }
    let m32 = switch("HF2Q_REPACKED_GGUF_M32");
    assert!(routes.is_one(m32));
    assert_eq!(routes.source(m32), SwitchSource::Profile);
    // The cue fold cannot run without the prepared prefill the operator
    // switched off; it is left off instead of refusing to start.
    assert!(withheld(&selection, "HF2Q_QWEN_PREFILL_FOLD_CUE"));
    let audit = routes.audit();
    assert!(
        audit.contains("HF2Q_QWEN_PREFILL_PREPARED=0(env)"),
        "{audit}"
    );
    assert!(audit.contains("HF2Q_QWEN_MOE_BATCHED=1(env)"), "{audit}");
}

#[test]
fn prepared_plane_bytes_follow_the_native_layout() {
    // Q4_K: 16 bytes of codes per 32 weights and 16 of scales per 256, the
    // size of the GGUF blocks themselves (144 bytes per 256 weights).
    assert_eq!(prepared_plane_bytes(GgmlType::Q4_K, 256), 144);
    assert_eq!(
        prepared_plane_bytes(GgmlType::Q4_K, 17_408 * 5_120),
        50_135_040
    );
    // Q6_K: 24 and 20.
    assert_eq!(prepared_plane_bytes(GgmlType::Q6_K, 256), 212);
    assert_eq!(
        prepared_plane_bytes(GgmlType::Q6_K, 17_408 * 5_120),
        73_809_920
    );
    assert_eq!(
        prepared_plane_bytes(GgmlType::Q6_K, 248_320 * 5_120),
        1_052_876_800
    );
    for other in [GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q5_K] {
        assert_eq!(prepared_plane_bytes(other, 1 << 20), 0);
    }

    let dense = qwen38();
    let per_block_ffn = 2 * prepared_matrix_bytes(17_408, 5_120, GgmlType::Q4_K)
        + prepared_matrix_bytes(5_120, 17_408, GgmlType::Q6_K);
    let execution = [
        (17_408, 5_120, GgmlType::Q4_K),
        (5_120, 17_408, GgmlType::Q6_K),
        (10_240, 5_120, GgmlType::Q6_K),
        (6_144, 5_120, GgmlType::Q4_K),
        (5_120, 6_144, GgmlType::Q4_K),
        (248_320, 5_120, GgmlType::Q6_K),
    ].into_iter().map(|(n, k, ty)| prepared_matrix_execution_bytes(n, k, ty)).max().unwrap();
    assert_eq!(
        prepared_storage_bytes(&dense.tensors, &[PlaneSet::DenseFfn], 1),
        64 * per_block_ffn + execution
    );
    let per_block_projections = prepared_matrix_bytes(10_240, 5_120, GgmlType::Q6_K)
        + prepared_matrix_bytes(6_144, 5_120, GgmlType::Q4_K)
        + prepared_matrix_bytes(5_120, 6_144, GgmlType::Q4_K);
    assert_eq!(
        prepared_storage_bytes(&dense.tensors, &[PlaneSet::Projections], 1),
        64 * per_block_projections + execution
    );
    assert_eq!(
        prepared_storage_bytes(&dense.tensors, &[PlaneSet::Head], 1),
        prepared_matrix_bytes(248_320, 5_120, GgmlType::Q6_K)
    );
    // The embedding, the norms and the MTP projection carry no planes.
    assert_eq!(
        prepared_storage_bytes(
            &dense.tensors,
            &[PlaneSet::DenseFfn, PlaneSet::Projections, PlaneSet::Head],
            1
        ),
        64 * per_block_ffn + 64 * per_block_projections
            + prepared_matrix_bytes(248_320, 5_120, GgmlType::Q6_K) + execution
    );
    assert_eq!(prepared_storage_bytes(&dense.tensors, &[PlaneSet::MoeExperts], 1), 0);
    assert_eq!(prepared_storage_bytes(&dense.tensors, &[], 1), 0);

    // One copy of each routed expert stack: 40 blocks of two Q4_K and one
    // Q6_K stack.
    let moe = qwen36();
    assert_eq!(
        prepared_storage_bytes(&moe.tensors, &[PlaneSet::MoeExperts], 1),
        40 * (2 * 150_994_944 + 222_298_112)
    );
    assert_eq!(
        prepared_storage_bytes(&moe.tensors, &[PlaneSet::MoeShared], 1),
        40 * (2 * prepared_plane_bytes(GgmlType::Q4_K, 512 * 2_048)
            + prepared_plane_bytes(GgmlType::Q6_K, 2_048 * 512))
    );
}

#[test]
fn memory_rule_is_headroom_against_drafter_and_planes() {
    // An otherwise idle host: everything physical is available, so the
    // budget is the bound that binds.
    let host = |physical_gib: u64, kv_gib: u64, resident_gib: u64| HostFacts {
        physical_bytes: physical_gib * GIB,
        available_bytes: physical_gib * GIB,
        kv_budget_bytes: kv_gib * GIB,
        resident_bytes: resident_gib * GIB,
    };
    let memory_verdict = |host, model, full, drafter_only| {
        let (verdict, headroom) = super::memory_verdict(host, model, full, drafter_only);
        assert!(headroom.budget_bytes <= headroom.present_bytes);
        (verdict, headroom.bytes())
    };
    // headroom = 64 - 0 - 16 - 0 - 8 = 40 GiB.
    let (verdict, headroom) = memory_verdict(host(64, 0, 0), 16 * GIB, 20 * GIB, 4 * GIB);
    assert_eq!(headroom, 40 * GIB);
    assert_eq!(verdict, MemoryVerdict::Full);
    // Exactly at the bound is admitted; one byte over is not.
    assert_eq!(
        memory_verdict(host(64, 0, 0), 16 * GIB, 40 * GIB, 4 * GIB).0,
        MemoryVerdict::Full
    );
    assert_eq!(
        memory_verdict(host(64, 0, 0), 16 * GIB, 40 * GIB + 1, 4 * GIB).0,
        MemoryVerdict::DropPlanes
    );
    // The KV budget comes out of the headroom: 64 - 16 - 32 - 8 = 8 GiB.
    let (verdict, headroom) = memory_verdict(host(64, 32, 0), 16 * GIB, 20 * GIB, 4 * GIB);
    assert_eq!(headroom, 8 * GIB);
    assert_eq!(verdict, MemoryVerdict::DropPlanes);
    // So does what resident engines have committed: 128 - 60 - 16 - 32 - 8.
    let (verdict, headroom) = memory_verdict(host(128, 32, 60), 16 * GIB, 20 * GIB, 4 * GIB);
    assert_eq!(headroom, 12 * GIB);
    assert_eq!(verdict, MemoryVerdict::DropPlanes);
    assert_eq!(
        memory_verdict(host(128, 32, 52), 16 * GIB, 20 * GIB, 4 * GIB).0,
        MemoryVerdict::Full
    );
    assert_eq!(
        memory_verdict(host(64, 32, 0), 16 * GIB, 8 * GIB, 8 * GIB).0,
        MemoryVerdict::Full
    );
    assert_eq!(
        memory_verdict(host(64, 32, 0), 16 * GIB, 8 * GIB + 1, 8 * GIB + 1).0,
        MemoryVerdict::NoDrafter
    );
    // What the drafter-only route still retains counts against the drafter.
    assert_eq!(
        memory_verdict(host(64, 32, 0), 16 * GIB, 23 * GIB, 8 * GIB).0,
        MemoryVerdict::DropPlanes
    );
    assert_eq!(
        memory_verdict(host(64, 32, 0), 16 * GIB, 23 * GIB, 8 * GIB + 1).0,
        MemoryVerdict::NoDrafter
    );
    // A machine smaller than the model has no headroom, not a wrapped one.
    let (verdict, headroom) = memory_verdict(host(16, 48, 64), 21 * GIB, GIB, GIB);
    assert_eq!(headroom, 0);
    assert_eq!(verdict, MemoryVerdict::NoDrafter);
}

fn profile_memory(
    facts: &TargetFacts,
    pairs: &[(&str, &str)],
    without_planes: bool,
) -> (DrafterMemoryBound, u64, u64) {
    let (descriptor, _) = qualify(facts).unwrap_or_else(|_| panic!("unqualified fixture"));
    let routes = ResolvedRoutes::resolve(
        RouteProfile::of(descriptor),
        &|row| {
            (without_planes && !row.planes.is_empty()).then(|| MEMORY_REFUSAL.to_owned())
        },
        &env(pairs),
    );
    (
        DrafterMemoryBound::required(descriptor, facts, &routes).expect("allocation geometry"),
        routed_plane_bytes(facts, &routes, true),
        route_scratch_bytes(facts, &routes),
    )
}

/// An otherwise idle host with exactly `headroom` bytes of budget left for
/// `facts` once `resident` bytes of other engines are counted.
fn host_with_headroom(facts: &TargetFacts, headroom: u64, resident: u64) -> HostFacts {
    let physical_bytes =
        facts.model_file_bytes + MEMORY_RESERVE_BYTES + 4 * GIB + resident + headroom;
    HostFacts {
        physical_bytes,
        available_bytes: physical_bytes,
        kv_budget_bytes: 4 * GIB,
        resident_bytes: resident,
    }
}

#[test]
fn prefill_admission_charges_one_shared_pool_at_cache_capacity() {
    let mut facts = qwen38();
    facts.kv_rows = Some(1_024);
    let (drafter, planes, scratch) = profile_memory(&facts, &[], false);
    let headroom = drafter.total(planes, scratch);
    let host = host_with_headroom(&facts, headroom, 0);
    let small = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).expect("small cache");
    assert!(small.plan.is_some());
    assert!(
        !small.routes.any_withheld(),
        "one shared pool fits exactly: {}",
        small.routes.withheld_audit()
    );

    facts.kv_rows = Some(262_144);
    let large = decide(&facts, host, &env(&[]), &Store::cached(), &|_| None).expect("large cache");
    assert!(large.plan.is_some(), "the drafter still fits");
    assert!(
        !large.routes.is_on(switch("HF2Q_QWEN_PREFILL_JOINT")),
        "a larger cache must not reuse the smaller cache's scratch admission"
    );
}

#[test]
fn a_load_takes_only_what_is_available_now_and_not_already_promised() {
    let host = |available_gib: u64, kv_gib: u64, charged_gib: u64| HostFacts {
        physical_bytes: 128 * GIB,
        available_bytes: available_gib * GIB,
        kv_budget_bytes: kv_gib * GIB,
        resident_bytes: charged_gib * GIB,
    };
    let headroom =
        |host: HostFacts, model_gib: u64| memory_verdict(host, model_gib * GIB, 0, 0).1;
    // The counterexample the first form of the present bound allowed: 34 GiB
    // are held by others (94 available of 128), nothing is charged, the
    // model is 16 GiB with a 48 GiB KV budget. What is available must still
    // hold the model, its KV budget and the reserve: 94 - 16 - 48 - 8 = 22,
    // not the budget's 128 - 16 - 48 - 8 = 56. With 56 the host would end at
    // 34 + 16 + 48 + 56 = 154 GiB.
    let bounds = headroom(host(94, 48, 0), 16);
    assert_eq!(bounds.budget_bytes, 56 * GIB);
    assert_eq!(bounds.present_bytes, 22 * GIB);
    assert_eq!(bounds.bytes(), 22 * GIB);
    assert_eq!(
        34 * GIB + 16 * GIB + 48 * GIB + bounds.bytes() + MEMORY_RESERVE_BYTES,
        128 * GIB,
        "what the load may take, the promises and the reserve fit the host exactly"
    );
    let verdict =
        |routes_gib: u64| memory_verdict(host(94, 48, 0), 16 * GIB, (4 + routes_gib) * GIB, 4 * GIB).0;
    assert_eq!(verdict(18), MemoryVerdict::Full);
    assert_eq!(verdict(19), MemoryVerdict::DropPlanes);
    assert_eq!(
        verdict(52),
        MemoryVerdict::DropPlanes,
        "the budget alone said yes"
    );

    // 44 GiB available, model 16, KV 32: nothing is left once the model and
    // its KV budget are set aside, so not even a 4 GiB drafter is admitted
    // (the first form admitted a 20 GiB route here and left the KV budget
    // nothing).
    assert_eq!(headroom(host(44, 32, 0), 16).bytes(), 0);
    assert_eq!(
        memory_verdict(host(44, 32, 0), 16 * GIB, 20 * GIB, 4 * GIB).0,
        MemoryVerdict::NoDrafter
    );

    // Engines already charged: all they were promised comes out of what is
    // available, because how much of it they have allocated is not known.
    // An engine charged 40 GiB that has allocated all of it shows as 88
    // available; one that has allocated nothing yet shows as 128. Both
    // leave the new load the same or less than the truth, never more.
    let allocated = headroom(host(88, 32, 40), 16);
    assert_eq!(allocated.present_bytes, 0, "88 - 40 - 16 - 32 - 8, floored");
    let unallocated = headroom(host(128, 32, 40), 16);
    assert_eq!(unallocated.present_bytes, 32 * GIB);
    assert_eq!(unallocated.budget_bytes, 32 * GIB);
    // No headroom is not a wrapped one.
    assert_eq!(headroom(host(1, 48, 64), 21).bytes(), 0);

    // On the real policy: an engine was torn down and is no longer charged,
    // and the kernel has not returned its memory yet (or a command still
    // holds it, or another process took it). The budget says the whole
    // profile fits; the load does not get bytes nobody has.
    let facts = qwen38();
    let (full_drafter, planes, scratch) = profile_memory(&facts, &[], false);
    let (plain_drafter, plain_planes, plain_scratch) =
        profile_memory(&facts, &[("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "0")], true);
    let drafter = plain_drafter.total(plain_planes, plain_scratch);
    let full_route = full_drafter.total(planes, scratch);
    let decide_with = |available: u64| {
        decide(
            &facts,
            HostFacts {
                available_bytes: available,
                ..ROOMY
            },
            &env(&[]),
            &Store::cached(),
            &|_| None,
        )
        .expect("auto never fails")
    };
    let claims = facts.model_file_bytes + ROOMY.kv_budget_bytes + MEMORY_RESERVE_BYTES;
    let back = decide_with(claims + full_route);
    assert_eq!(back.profile_label(), "full");
    let memory = back.memory.expect("memory");
    assert_eq!(memory.available_bytes, claims + full_route);
    assert_eq!(memory.present_headroom_bytes, full_route);
    assert_eq!(memory.headroom_bytes, full_route);
    assert_eq!(
        back.published()["memory"]["available_bytes"],
        claims + full_route
    );
    assert_eq!(
        back.published()["memory"]["present_headroom_bytes"],
        full_route
    );
    // One byte less keeps the same kernels and uses fresh verifier outputs.
    let lagging = decide_with(claims + full_route - 1);
    assert!(lagging.selected());
    assert_eq!(lagging.profile_label(), "partial");
    assert_eq!(lagging.commitment.plane_bytes, planes);
    assert!(!lagging.routes.is_on(switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS")));
    assert_eq!(lagging.commitment.scratch_bytes, prefill_and_mtp_scratch_bytes(&facts, &lagging.routes));
    // Not even the drafter is available: the prior route.
    let none = decide_with(claims + drafter - 1);
    assert_prior_route(&none, &[]);
}

#[test]
fn insufficient_memory_drops_the_planes_then_the_drafter() {
    let facts = qwen38();
    let (full_drafter, planes, scratch) = profile_memory(&facts, &[], false);
    let (plain_drafter, _, plain_scratch) = profile_memory(&facts, &[], true);
    let full_charge = full_drafter.charge(scratch);
    let full_bytes = full_drafter.total(planes, scratch);
    let (fresh_full_drafter, fresh_planes, fresh_scratch) =
        profile_memory(&facts, &[("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "0")], false);
    let full_fresh_bytes = fresh_full_drafter.total(fresh_planes, fresh_scratch);
    let (fresh_plain_drafter, fresh_plain_planes, fresh_plain_scratch) =
        profile_memory(&facts, &[("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "0")], true);
    let minimum_drafter = fresh_plain_drafter.total(fresh_plain_planes, fresh_plain_scratch);
    let decide_on = |headroom: u64, pairs: &[(&str, &str)]| {
        decide(
            &facts,
            host_with_headroom(&facts, headroom, 0),
            &env(pairs),
            &Store::cached(),
            &|_| None,
        )
    };

    let full = decide_on(full_bytes, &[]).expect("fits");
    assert!(full.selected() && !full.routes.any_withheld());
    assert_eq!(
        full.memory,
        Some(MemoryEstimate {
            headroom_bytes: full_bytes,
            // The host is otherwise idle: all of it is available, and the
            // two bounds are equal.
            present_headroom_bytes: full_bytes,
            available_bytes: facts.model_file_bytes + MEMORY_RESERVE_BYTES + 4 * GIB + full_bytes,
            resident_bytes: 0,
            drafter_bytes: full_charge,
            drafter_load_bytes: full_drafter.load_bytes,
            drafter_run_bytes: full_drafter.run_bytes,
            plane_bytes: planes,
            scratch_bytes: scratch,
        })
    );
    assert_eq!(
        full.commitment,
        Commitment {
            model_file_bytes: facts.model_file_bytes,
            kv_budget_bytes: 4 * GIB,
            drafter_bytes: full_charge,
            plane_bytes: planes,
            scratch_bytes: scratch,
            canonical: CanonicalCommitment::default(),
        }
    );

    // Below even the fresh full profile, DFlash2 stays and plane-carrying
    // profile rows go, together with rows that require them.
    let dropped = decide_on(full_fresh_bytes - 1, &[]).expect("drafter fits");
    assert!(dropped.selected());
    assert_eq!(dropped.profile_label(), "partial");
    for row in SWITCHES {
        let index = switch(row.name);
        let depends_on_planes = row.requires.is_some_and(|required| {
            !SWITCHES[SWITCHES
                .iter()
                .position(|other| other.name == required)
                .expect("row")]
            .planes
            .is_empty()
        });
        if row.planes.is_empty() && !depends_on_planes {
            assert_eq!(
                dropped.routes.value(index),
                full.routes.value(index),
                "{}",
                row.name
            );
        } else {
            assert_eq!(dropped.routes.value(index), None, "{}", row.name);
        }
    }
    assert_eq!(dropped.memory.map(|memory| memory.plane_bytes), Some(0));
    assert_eq!(dropped.commitment.plane_bytes, 0);
    assert_eq!(dropped.commitment.drafter_bytes, plain_drafter.charge(plain_scratch));

    // An explicit plane switch is the operator's: it is never dropped, and
    // its planes count against the drafter.
    let forced: &[(&str, &str)] = &[
        ("HF2Q_REPACKED_GGUF_M32", "1"),
        ("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "0"),
    ];
    let (forced_drafter, ffn, forced_scratch) = profile_memory(&facts, forced, true);
    let forced_bytes = forced_drafter.total(ffn, forced_scratch);
    let kept = decide_on(forced_bytes, forced).expect("drafter and forced planes fit");
    assert!(kept.selected());
    assert!(kept.routes.is_one(switch("HF2Q_REPACKED_GGUF_M32")));
    assert_eq!(kept.memory.map(|memory| memory.plane_bytes), Some(ffn));
    assert_prior_route(&decide_on(forced_bytes - 1, forced).expect("auto"), forced);

    // The drafter alone does not fit: auto keeps the prior route.
    let none = decide_on(minimum_drafter - 1, &[]).expect("auto never fails");
    assert_prior_route(&none, &[]);
    assert!(
        none.reason.contains("does not fit in memory"),
        "{}",
        none.reason
    );
    assert_eq!(none.commitment.total(), facts.model_file_bytes + 4 * GIB);
    // Required keeps the drafter, without the planes, and says so.
    let required = decide_on(minimum_drafter - 1, &[(DFLASH2_ENV, "1")]).expect("required");
    assert!(required.selected());
    assert!(required.routes.any_withheld());
    assert!(required.warnings.iter().any(|w| w.contains("does not fit")));
}

#[test]
fn a_second_model_is_admitted_against_what_the_first_holds_resident() {
    use crate::serve::resident_memory::Ledger;
    // One full profile and one drafter-only engine fit on this host.
    // A second full profile does not; a third drafter cannot fit.
    let facts = qwen38();
    let (full_drafter, planes, scratch) = profile_memory(&facts, &[], false);
    let (plain_drafter, plain_planes, plain_scratch) = profile_memory(&facts, &[], true);
    let kv = 4 * GIB;
    let base = facts.model_file_bytes + kv;
    let second_engine = base + plain_drafter.total(plain_planes, plain_scratch);
    let one_engine = base + full_drafter.total(planes, scratch);
    let physical = MEMORY_RESERVE_BYTES + one_engine + second_engine;
    let ledger = Ledger::new();
    let load = |pairs: &[(&str, &str)]| {
        let selection = decide(
            &facts,
            HostFacts {
                physical_bytes: physical,
                available_bytes: physical,
                kv_budget_bytes: kv,
                resident_bytes: ledger.total(),
            },
            &env(pairs),
            &Store::cached(),
            &|_| None,
        )
        .expect("auto never fails");
        let reservation = ledger.reserve(Path::new("/model.gguf"), selection.commitment);
        (selection, reservation)
    };

    let (first, first_reservation) = load(&[]);
    assert_eq!(first.profile_label(), "full");
    assert_eq!(ledger.total(), one_engine);

    // The second engine keeps only its drafter, although alone it gets the
    // full profile. The first engine's scratch remains charged.
    let (second, second_reservation) = load(&[]);
    assert!(second.selected());
    assert_eq!(second.profile_label(), "partial");
    assert_eq!(
        second.memory.map(|memory| memory.resident_bytes),
        Some(one_engine)
    );
    assert_eq!(ledger.total(), one_engine + second_engine);

    // A third finds no room for a drafter and keeps the prior route; its
    // model file and KV budget are committed all the same.
    let (third, third_reservation) = load(&[]);
    assert_prior_route(&third, &[]);
    assert_eq!(third.commitment.total(), facts.model_file_bytes + kv);
    drop(third_reservation);

    // The kill switch commits the model and its KV budget only.
    let (kill, kill_reservation) = load(&[(DFLASH2_ENV, "0")]);
    assert_eq!(kill.commitment.total(), facts.model_file_bytes + kv);
    drop(kill_reservation);

    // A load that fails on the DFlash2 route is retried on the prior route
    // with a reservation of its own. The failed attempt's reservation goes
    // with its model; while a worker still holds that model, both count.
    let retry = ledger.reserve(
        Path::new("/model.gguf"),
        second.without_dflash2("test").commitment,
    );
    assert_eq!(
        ledger.total(),
        one_engine + second_engine + base
    );
    drop(second_reservation);
    assert_eq!(ledger.total(), one_engine + facts.model_file_bytes + kv);
    drop(retry);

    // Once the first engine is unloaded a new one gets the whole profile.
    drop(first_reservation);
    assert_eq!(ledger.total(), 0);
    let (again, _reservation) = load(&[]);
    assert_eq!(again.profile_label(), "full");
}

#[test]
fn planes_of_a_route_the_operator_set_are_committed_whatever_the_policy() {
    let facts = qwen38();
    let ffn = prepared_storage_bytes(&facts.tensors, &[PlaneSet::DenseFfn], 1);
    let prefill_planes = prepared_storage_bytes(&facts.tensors, &[PlaneSet::DenseFfn, PlaneSet::Projections], 1);
    let full_planes = prepared_storage_bytes(&facts.tensors, &[PlaneSet::DenseFfn, PlaneSet::Projections, PlaneSet::Head], 1);
    let base = facts.model_file_bytes + ROOMY.kv_budget_bytes;
    let committed = |selection: &Selection| {
        assert_eq!(selection.commitment.drafter_bytes, 0);
        assert_eq!(
            selection.commitment.total() - base,
            selection.commitment.plane_bytes
        );
        assert_eq!(
            selection.published()["memory"]["prepared_plane_bytes"],
            selection.commitment.plane_bytes
        );
        selection.commitment.plane_bytes
    };

    // The kill switch: the explicit prepared prefill prepares and keeps the
    // FFN and projection planes, and the engine is committed for them.
    let kill = |pairs: &[(&str, &str)]| {
        let mut all = vec![(DFLASH2_ENV, "0")];
        all.extend_from_slice(pairs);
        let selection = decided(&facts, &all, &Untouched).expect("kill switch");
        assert_prior_route(&selection, &all);
        committed(&selection)
    };
    assert_eq!(kill(&[]), 0);
    assert_eq!(
        kill(&[("HF2Q_QWEN_PREFILL_PREPARED", "1")]),
        prefill_planes
    );
    assert_eq!(
        kill(&[("HF2Q_QWEN_PREFILL_PREPARED", "on")]),
        prefill_planes
    );
    assert_eq!(kill(&[("HF2Q_REPACKED_GGUF_M32", "1")]), ffn);
    assert_eq!(
        kill(&[
            ("HF2Q_REPACKED_GGUF_M32", "1"),
            ("HF2Q_REPACKED_GGUF_M32_PROJ", "1"),
            ("HF2Q_REPACKED_GGUF_M32_HEAD", "1"),
        ]),
        full_planes
    );
    // No drafter, no staged draft: its head is not prepared.
    assert_eq!(kill(&[("HF2Q_DFLASH2_DRAFT_STAGED", "1")]), 0);
    // A value the reader leaves off prepares nothing.
    assert_eq!(kill(&[("HF2Q_REPACKED_GGUF_M32", "on")]), 0);

    // A target that does not qualify, and one whose drafter is unavailable.
    let prefill: &[(&str, &str)] = &[("HF2Q_QWEN_PREFILL_PREPARED", "1")];
    let serial = TargetFacts {
        slots: None,
        ..qwen38()
    };
    let unserved = decided(&serial, prefill, &Untouched).expect("auto");
    assert_prior_route(&unserved, prefill);
    assert_eq!(committed(&unserved), prefill_planes);
    let offline =
        decided(&facts, prefill, &Store::empty(Err("HF_HUB_OFFLINE is set"))).expect("auto");
    assert_prior_route(&offline, prefill);
    assert_eq!(committed(&offline), prefill_planes);

    // A drafter that does not fit: the prior route keeps the operator's
    // planes.
    let tight = decide(
        &facts,
        host_with_headroom(&facts, profile_memory(&facts, prefill, true).0.run_bytes - 1, 0),
        &env(prefill),
        &Store::cached(),
        &|_| None,
    )
    .expect("auto");
    assert_prior_route(&tight, prefill);
    assert_eq!(tight.commitment.plane_bytes, prefill_planes);

    // A load retried without the drafter: the profile's planes go, the
    // operator's stay.
    let selected = decided(&facts, prefill, &Store::cached()).expect("auto");
    assert!(selected.selected());
    assert_eq!(selected.commitment.plane_bytes, full_planes);
    let retried = selected.without_dflash2("the DFlash2 route failed to load: test");
    assert_prior_route(&retried, prefill);
    assert_eq!(committed(&retried), prefill_planes);
    let plain = decided(&facts, &[], &Store::cached())
        .expect("auto")
        .without_dflash2("test");
    assert_eq!(committed(&plain), 0);
}

#[test]
fn separate_prepared_heads_are_counted_unless_the_model_shares_one() {
    let facts = qwen38();
    let head = prepared_matrix_bytes(248_320, 5_120, GgmlType::Q6_K);
    let other = prepared_storage_bytes(&facts.tensors, &[PlaneSet::DenseFfn, PlaneSet::Projections], 1);
    let unshared: &[(&str, &str)] = &[("HF2Q_REPACKED_GGUF_SHARED_HEAD", "0")];
    let planes_of = |facts: &TargetFacts, pairs: &[(&str, &str)]| {
        let routes = ResolvedRoutes::resolve(Some(RouteProfile::Qwen38), &|_| None, &env(pairs));
        routed_plane_bytes(facts, &routes, true)
    };
    // Shared: one head for the staged draft and the prepared target head.
    assert_eq!(planes_of(&facts, &[]), other + head);
    // Not shared: each consumer prepares its own.
    assert_eq!(planes_of(&facts, unshared), other + 2 * head);
    // One consumer, one head, shared or not.
    for pairs in [
        &[("HF2Q_REPACKED_GGUF_M32_HEAD", "0")][..],
        &[
            ("HF2Q_REPACKED_GGUF_M32_HEAD", "0"),
            ("HF2Q_REPACKED_GGUF_SHARED_HEAD", "0"),
        ][..],
        &[("HF2Q_DFLASH2_DRAFT_STAGED", "0")][..],
    ] {
        assert_eq!(planes_of(&facts, pairs), other + head, "{pairs:?}");
    }
    // Below four lanes the staged draft does not project on the prepared
    // tile and prepares no head.
    let three_slots = TargetFacts {
        slots: Some(3),
        ..qwen38()
    };
    assert_eq!(planes_of(&three_slots, unshared), other + head);
    assert_eq!(
        planes_of(&three_slots, &[("HF2Q_REPACKED_GGUF_M32_HEAD", "0")]),
        other
    );
    // The staged draft is the drafter's: without a drafter only the model's
    // own head consumer prepares one.
    let without_drafter = |pairs: &[(&str, &str)]| {
        let routes = ResolvedRoutes::resolve(Some(RouteProfile::Qwen38), &|_| None, &env(pairs));
        routed_plane_bytes(&facts, &routes, false)
    };
    assert_eq!(without_drafter(unshared), other + head);
    assert_eq!(
        without_drafter(&[("HF2Q_REPACKED_GGUF_M32_HEAD", "0")]),
        other
    );

    // The second head remains part of the full-profile commitment.
    let decide_on = |headroom: u64, pairs: &[(&str, &str)]| {
        decide(
            &facts,
            host_with_headroom(&facts, headroom, 0),
            &env(pairs),
            &Store::cached(),
            &|_| None,
        )
        .expect("auto")
    };
    let (drafter, _, scratch) = profile_memory(&facts, &[], false);
    let one_head = drafter.total(other + head, scratch);
    assert_eq!(decide_on(one_head, &[]).profile_label(), "full");
    assert_eq!(decide_on(one_head, unshared).profile_label(), "partial");
    let both_heads = decide_on(one_head + head, unshared);
    assert!(!both_heads.routes.any_withheld());
    assert_eq!(both_heads.commitment.plane_bytes, other + 2 * head);
}

#[test]
fn the_pool_bound_is_the_fullest_route_the_policy_could_select() {
    let bound = |facts: &TargetFacts, pairs: &[(&str, &str)]| {
        route_upper_bound(facts, &env(pairs), &|_| None)
    };
    let dense = qwen38();
    let planes = prepared_storage_bytes(
        &dense.tensors,
        &[PlaneSet::DenseFfn, PlaneSet::Projections, PlaneSet::Head],
        1,
    );
    let (drafter, _, scratch) = profile_memory(&dense, &[], false);
    assert_eq!(bound(&dense, &[]), drafter.total(planes, scratch));
    assert_eq!(bound(&dense, &[(DFLASH2_ENV, "1")]), bound(&dense, &[]));
    assert_eq!(bound(&dense, &[(DFLASH2_ENV, "0")]), 0);
    // A prepared route the operator set beside the kill switch keeps its
    // planes resident, and the pool charges them.
    let prefill_planes = prepared_storage_bytes(&dense.tensors, &[PlaneSet::DenseFfn, PlaneSet::Projections], 1);
    assert_eq!(
        bound(
            &dense,
            &[(DFLASH2_ENV, "0"), ("HF2Q_QWEN_PREFILL_PREPARED", "1")]
        ),
        prefill_planes
    );
    assert_eq!(
        bound(
            &dense,
            &[
                (DFLASH2_ENV, "0"),
                ("HF2Q_REPACKED_GGUF_M32", "1"),
                ("HF2Q_REPACKED_GGUF_M32_HEAD", "1"),
                ("HF2Q_DFLASH2_DRAFT_STAGED", "1"),
            ]
        ),
        prepared_storage_bytes(&dense.tensors, &[PlaneSet::DenseFfn, PlaneSet::Head], 1),
        "no drafter, no staged draft head"
    );
    // A value the reader leaves off prepares nothing.
    assert_eq!(
        bound(
            &dense,
            &[(DFLASH2_ENV, "0"), ("HF2Q_REPACKED_GGUF_M32", "on")]
        ),
        0
    );
    // With the prepared verify routes off the prepared prefill still
    // prepares the FFN and projection planes, and the staged draft a head.
    assert_eq!(
        bound(&dense, &[("HF2Q_REPACKED_GGUF_M32", "0")]),
        drafter.total(planes, scratch)
    );
    assert_eq!(
        bound(
            &dense,
            &[
                ("HF2Q_REPACKED_GGUF_M32", "0"),
                ("HF2Q_QWEN_PREFILL_PREPARED", "0"),
                ("HF2Q_DFLASH2_DRAFT_STAGED", "0"),
            ]
        ),
        {
            let pairs = &[
                ("HF2Q_REPACKED_GGUF_M32", "0"),
                ("HF2Q_QWEN_PREFILL_PREPARED", "0"),
                ("HF2Q_DFLASH2_DRAFT_STAGED", "0"),
            ];
            let (drafter, planes, scratch) = profile_memory(&dense, pairs, false);
            drafter.total(planes, scratch)
        }
    );
    // A target that does not qualify holds nothing beside its file, unless
    // the operator set a prepared route.
    let serial = TargetFacts {
        slots: None,
        ..qwen38()
    };
    assert_eq!(bound(&serial, &[]), 0);
    assert_eq!(
        bound(&serial, &[("HF2Q_QWEN_PREFILL_PREPARED", "on")]),
        prefill_planes
    );
    // A host that cannot run the prepared kernels prepares no planes.
    assert_eq!(
        route_upper_bound(
            &dense,
            &env(&[]),
            &host_without(
                &[
                    "HF2Q_DFLASH2_DRAFT_STAGED",
                    "HF2Q_REPACKED_GGUF_M32",
                    "HF2Q_QWEN_PREFILL_PREPARED"
                ],
                "no tensor API"
            )
        ),
        {
            let routes = ResolvedRoutes::resolve(
                Some(RouteProfile::Qwen38),
                &|row| {
                    [
                        "HF2Q_DFLASH2_DRAFT_STAGED",
                        "HF2Q_REPACKED_GGUF_M32",
                        "HF2Q_QWEN_PREFILL_PREPARED",
                    ]
                    .contains(&row.name)
                    .then(|| "no tensor API".to_owned())
                },
                &env(&[]),
            );
            DrafterMemoryBound::required(&QWEN38_DFLASH2, &dense, &routes)
                .expect("allocation geometry")
                .total(routed_plane_bytes(&dense, &routes, true), route_scratch_bytes(&dense, &routes))
        }
    );
}

#[test]
fn unrepresentable_prior_commitments_remain_refused_for_every_policy() {
    let pool_host = HostFacts {
        physical_bytes: u64::MAX,
        available_bytes: u64::MAX,
        kv_budget_bytes: 0,
        resident_bytes: 0,
    };
    let mut missing_kv = qwen36();
    missing_kv.kv_rows = None;
    assert!(canonical_expert_storage_bound(&missing_kv).raw_bytes > 0);
    let unprepared = qwen38();
    let forced = [
        ("HF2Q_QWEN_PREFILL_WAIT_LAYERS", "2"),
        ("HF2Q_QWEN_PREFILL_PREPARED", "0"),
    ];
    for (facts, pairs) in [(&missing_kv, &[][..]), (&unprepared, &forced[..])] {
        let prior = ResolvedRoutes::resolve(None, &|_| None, &env(pairs));
        assert_eq!(route_commitment(facts, pool_host, &prior, None).total(), u64::MAX);
        for policy in ["", "0", "1"] {
            let mut settings = pairs.to_vec();
            settings.push((DFLASH2_ENV, policy));
            assert_eq!(
                route_upper_bound(facts, &env(&settings), &|_| None),
                u64::MAX,
                "mandatory or explicit prior commitments cannot be withdrawn: {settings:?}"
            );
        }
    }
}

#[test]
fn a_compatible_external_q8_target_publishes_its_partial_profile_without_leaking_routes() {
    let mut facts = qwen38();
    facts.provenance = Provenance::External;
    facts.model_file_bytes = 29_047_086_048;
    for tensor in &mut facts.tensors {
        if tensor.shape.len() == 2 {
            tensor.ggml_type = GgmlType::Q8_0;
        }
    }
    let q8 = decided(&facts, &[], &Store::cached()).expect("compatible external Q8");
    let published = q8.published();
    assert_eq!(published["policy"], "auto");
    assert_eq!(published["selected"], true);
    assert_eq!(published["qualification"], "same_shapes");
    assert_eq!(published["target_source"], "external");
    assert_eq!(published["profile"], "partial");
    assert_eq!(published["memory"]["prepared_plane_bytes"], 0);
    assert!(q8.commitment.drafter_bytes > 0);
    assert_eq!(q8.commitment.scratch_bytes,
        crate::inference::models::qwen35::verifier_output_memory::retained_bytes(
            facts.qwen_config.as_ref().unwrap(),
        ), "Q8's partial kernel profile still retains the independent output pool");
    for name in ["HF2Q_REPACKED_GGUF_M32", "HF2Q_QWEN_PREFILL_PREPARED"] {
        let row = &published["switches"][name];
        assert_eq!(row["source"], "withheld", "{name}");
        assert!(row["value"].is_null(), "{name}");
        assert!(
            row["withheld"].as_str().unwrap().contains("Q8_0"),
            "{name}: {row}"
        );
    }
    assert_eq!(
        published["switches"]["HF2Q_REPACKED_GGUF_M32_HEAD"]["withheld"],
        "HF2Q_REPACKED_GGUF_M32 is off"
    );
    for name in [
        "HF2Q_DFLASH2_DRAFT_AF4_G64",
        "HF2Q_DFLASH2_DRAFT_STAGED",
        "HF2Q_DFLASH2_GPU_TARGET_TOKENS",
        "HF2Q_QWEN_VERIFY_ATTN_TILE",
        "HF2Q_QWEN_JOINT_POOLED_OUTPUTS",
    ] {
        assert_eq!(published["switches"][name]["value"], "1", "{name}");
    }

    let q4 = decided(&qwen38(), &[], &Store::cached()).expect("qualified Q4");
    let kill = decided(&facts, &[(DFLASH2_ENV, "0")], &Untouched).expect("kill switch");
    assert_eq!(kill.published()["profile"], "none");
    assert_eq!(kill.commitment.drafter_bytes, 0);
    let m32 = switch("HF2Q_REPACKED_GGUF_M32");
    let draft = switch("HF2Q_DFLASH2_DRAFT_AF4_G64");
    let _q4 = route_profile::bind(Arc::clone(&q4.routes));
    assert!(route_profile::is_on(m32));
    {
        let _q8 = route_profile::bind(Arc::clone(&q8.routes));
        assert!(!route_profile::is_on(m32));
        assert!(route_profile::is_on(draft));
        {
            let _kill = route_profile::bind(Arc::clone(&kill.routes));
            assert!(!route_profile::is_on(m32));
            assert!(!route_profile::is_on(draft));
        }
        assert!(route_profile::is_on(draft));
        assert!(!route_profile::is_on(m32));
    }
    assert!(route_profile::is_on(m32));
}

#[test]
fn the_published_decision_names_what_ran() {
    let selection = decided(
        &TargetFacts {
            provenance: Provenance::External,
            ..qwen38()
        },
        &[("HF2Q_QWEN_VERIFY_ATTN_TILE", "0")],
        &Store::cached(),
    )
    .expect("auto");
    let published = selection.published();
    assert_eq!(published["policy"], "auto");
    assert_eq!(published["selected"], true);
    assert_eq!(published["descriptor"], QWEN38_DFLASH2.id);
    assert_eq!(published["qualification"], "same_shapes");
    assert_eq!(published["target_source"], "external");
    assert_eq!(published["drafter_source"], "cache");
    assert_eq!(published["profile"], "full");
    let switches = published["switches"].as_object().expect("switches");
    assert_eq!(switches.len(), SWITCHES.len());
    assert_eq!(
        switches["HF2Q_REPACKED_GGUF_M32"],
        serde_json::json!({"value": "1", "source": "profile", "withheld": null})
    );
    assert_eq!(
        switches["HF2Q_QWEN_VERIFY_ATTN_TILE"],
        serde_json::json!({"value": "0", "source": "env", "withheld": null})
    );
    assert_eq!(
        published["memory"]["drafter_bytes"],
        selection.commitment.drafter_bytes
    );
    assert_eq!(
        published["memory"]["prepared_plane_bytes"],
        selection.commitment.plane_bytes
    );

    let kill = decided(&qwen38(), &[(DFLASH2_ENV, "0")], &Untouched)
        .expect("off")
        .published();
    assert_eq!(kill["policy"], "off");
    assert_eq!(kill["selected"], false);
    assert_eq!(kill["qualification"], serde_json::Value::Null);
    assert_eq!(kill["profile"], "none");
    assert_eq!(
        kill["switches"]["HF2Q_REPACKED_GGUF_M32"]["source"],
        "default"
    );

    let withheld = decide(
        &qwen38(),
        ROOMY,
        &env(&[]),
        &Store::cached(),
        &host_without(&["HF2Q_REPACKED_GGUF_M32"], "no tensor API"),
    )
    .expect("auto")
    .published();
    assert_eq!(withheld["profile"], "partial");
    assert_eq!(
        withheld["switches"]["HF2Q_REPACKED_GGUF_M32"],
        serde_json::json!({
            "value": null,
            "source": "withheld",
            "withheld": "no tensor API"
        })
    );
}

#[test]
fn a_failed_load_is_retried_on_the_route_of_main() {
    let selection = decided(&qwen36(), &[], &Store::cached()).expect("auto");
    assert!(selection.falls_back_on_load_error());
    let prior = selection.without_dflash2("the DFlash2 route failed to load: test");
    assert!(!prior.selected());
    assert_eq!(prior.routes.profile(), None);
    assert_eq!(prior.descriptor.map(|d| d.id), Some(QWEN36_DFLASH2.id));
    assert_eq!(prior.target_source, selection.target_source);
    assert!(!prior.falls_back_on_load_error(), "one retry only");
}

/// Real-artifact gate, header only (no weights are read, no GPU):
/// `HF2Q_QWEN38_GGUF=… HF2Q_QWEN36_GGUF=… <test binary> pinned_geometry_is_the_gate_artifacts --ignored`.
/// `HF2Q_DFLASH2_SAME_SHAPE_GGUFS` may name further GGUFs, separated by `:`,
/// that must have the shapes of a pinned descriptor's target; whether the
/// drafter is selected for each is printed.
#[test]
#[ignore = "requires HF2Q_QWEN38_GGUF and HF2Q_QWEN36_GGUF"]
fn pinned_geometry_is_the_gate_artifacts() {
    let open = |path: &std::ffi::OsStr| GgufFile::open(Path::new(path)).expect("open GGUF");
    for (variable, pinned) in [
        ("HF2Q_QWEN38_GGUF", &QWEN38_TARGET_GEOMETRY),
        ("HF2Q_QWEN36_GGUF", &QWEN36_TARGET_GEOMETRY),
    ] {
        let path = std::env::var_os(variable).expect(variable);
        let gguf = open(&path);
        let config = Qwen35Config::from_gguf(&gguf).expect("configuration");
        let geometry = read_geometry(&gguf, &config).expect("geometry");
        assert_eq!(geometry.mismatch(pinned), None, "{variable}: {geometry:?}");
        assert_eq!(&geometry, pinned);
    }
    for path in std::env::var("HF2Q_DFLASH2_SAME_SHAPE_GGUFS")
        .unwrap_or_default()
        .split(':')
        .filter(|path| !path.is_empty())
    {
        let gguf = open(path.as_ref());
        let facts = TargetFacts::read(
            &gguf,
            EngineMode::SlotAware { max_slots: 4 },
            false,
            None,
        ).expect("target storage plan");
        let selection = decided(&facts, &[], &Store::cached()).expect("auto");
        eprintln!(
            "[SAME_SHAPE] {path} selected={} reason={} target_source={} withheld={}",
            selection.selected(),
            selection.reason,
            selection.target_source,
            selection.routes.withheld_audit()
        );
        assert!(
            selection.descriptor.is_some(),
            "{path} has the shapes of no pinned target: {}",
            selection.reason
        );
    }
}

#[test]
fn absolute_prefill_memory_closes_canonical_shared_roots() {
    use crate::inference::models::qwen35::{prefill_memory as memory, prefill_prepared};
    let facts = qwen36();
    let cfg = facts.qwen_config.as_ref().unwrap();
    let route = memory::PrefillMemoryRoute {
        joint: true, wait_layers: 8, prepared: true, tq_only: true, resume_fast: true,
        short_wait_layers: 8,
    };
    let allocation = memory::bound(cfg, 2048, 4, 262_144, route).unwrap();
    let single_wait = memory::bound(cfg, 2048, 4, 262_144,
        memory::PrefillMemoryRoute { wait_layers: 1, ..route }).unwrap();
    assert_eq!(single_wait.common, allocation.common);
    assert_eq!(single_wait.deferred_outputs, allocation.deferred_outputs);
    assert!(single_wait.pool >= prefill_prepared::PREFILL_RETAINED_SCRATCH_BYTES as u64
        + 8 * prefill_prepared::prefill_layer_scratch_bound_bytes(cfg, 32, 4, true),
        "short forwards keep their independent eight-layer cadence");
    let wider = memory::bound(cfg, 2048, 8, 262_144, route).unwrap();
    assert_eq!(allocation.attention, wider.attention, "segment views share roots");
    assert_eq!(allocation.history, wider.history, "one sequential history workspace");
    assert!(wider.segments > allocation.segments);
}

#[test]
fn absolute_prefill_memory_does_not_assume_fast_tq_or_subtract_baseline() {
    use crate::inference::models::qwen35::prefill_memory as memory;
    let facts = qwen36();
    let cfg = facts.qwen_config.as_ref().unwrap();
    let route = memory::PrefillMemoryRoute {
        joint: true, wait_layers: 8, prepared: true, tq_only: true, resume_fast: true,
        short_wait_layers: 8,
    };
    let fast = memory::bound(cfg, 2048, 4, 262_144, route).unwrap();
    for legacy in [
        memory::PrefillMemoryRoute { tq_only: false, ..route },
        memory::PrefillMemoryRoute { resume_fast: false, ..route },
    ] {
        let legacy = memory::bound(cfg, 2048, 4, 262_144, legacy).unwrap();
        assert_eq!(legacy.history, 4 * (12 * 512 * 262_144 + 10 * 2048 * 4096));
        assert_eq!(legacy.deferred_outputs, 4 * 4096 * 2048 * 4 * 8);
        assert!(legacy.total() > fast.total());
        assert_eq!(legacy.common, fast.common);
    }
    let solo = memory::bound(cfg, 2048, 4, 262_144,
        memory::PrefillMemoryRoute { joint: false, ..route }).unwrap();
    assert!(solo.common > 0 && solo.history > 0, "wait-only still owns common arenas/history");
    assert!(solo.deferred_outputs > 0, "plain single-lane outputs survive until a checked wait");
    assert!(memory::bound(cfg, 2048, 4, 262_144,
        memory::PrefillMemoryRoute { prepared: false, ..route }).is_err());
    let mut unsupported = cfg.clone();
    unsupported.head_dim = 128;
    assert!(memory::bound(&unsupported, 2048, 4, 262_144, route).is_err());
    assert!(memory::bound(cfg, usize::MAX, 4, 262_144, route).is_err());
    assert!(memory::bound(cfg, 2048, usize::MAX, 262_144, route).is_err());
}

#[test]
fn prepared_storage_uses_native_matrix_layout_but_not_for_mm_id_planes() {
    let experts = tensor("blk.0.ffn_gate_exps.weight", GgmlType::Q4_K, &[256, 512, 2048]);
    let shared = tensor("blk.0.ffn_gate_shexp.weight", GgmlType::Q4_K, &[512, 2048]);
    assert_eq!(prepared_storage_bytes(&[experts, shared], &[PlaneSet::MoeExperts, PlaneSet::MoeShared], 1),
        prepared_plane_bytes(GgmlType::Q4_K, 257 * 512 * 2048));
    let fused = [
        tensor("blk.0.ssm_alpha.weight", GgmlType::Q4_K, &[32, 2048]),
        tensor("blk.0.ssm_beta.weight", GgmlType::Q4_K, &[32, 2048]),
    ];
    assert_eq!(prepared_storage_bytes(&fused, &[PlaneSet::Projections], 1),
        prepared_matrix_bytes(64, 2048, GgmlType::Q4_K) + 73_728
            + prepared_matrix_execution_bytes(64, 2048, GgmlType::Q4_K));
    let padded = [
        tensor("blk.0.ssm_alpha.weight", GgmlType::Q4_K, &[16, 2048]),
        tensor("blk.0.ssm_beta.weight", GgmlType::Q4_K, &[16, 2048]),
    ];
    assert_eq!(prepared_storage_bytes(&padded, &[PlaneSet::Projections], 1),
        prepared_matrix_bytes(64, 2048, GgmlType::Q4_K) + 73_728
            + prepared_matrix_execution_bytes(64, 2048, GgmlType::Q4_K),
        "padding is allocated in both the fused raw source and prepared matrix");
    let tied = tensor("token_embd.weight", GgmlType::Q6_K, &[248_320, 2048]);
    assert_eq!(prepared_storage_bytes(&[tied], &[PlaneSet::Head], 1),
        prepared_matrix_bytes(248_320, 2048, GgmlType::Q6_K)
            + prepared_matrix_execution_bytes(248_320, 2048, GgmlType::Q6_K));
}

#[test]
fn prepared_admission_keeps_model_capacity_for_a_selected_subset() {
    let tensors = [
        tensor("blk.0.attn_k.weight", GgmlType::Q4_K, &[256, 2048]),
        tensor("blk.0.ffn_gate.weight", GgmlType::Q4_K, &[4096, 2048]),
        tensor("output.weight", GgmlType::Q6_K, &[256, 2048]),
    ];
    let maximum = prepared_matrix_execution_bytes(4096, 2048, GgmlType::Q4_K);
    assert!(maximum > prepared_matrix_execution_bytes(256, 2048, GgmlType::Q4_K),
        "fixture must exercise a larger unselected execution product");
    let projection = prepared_matrix_bytes(256, 2048, GgmlType::Q4_K);
    let head = prepared_matrix_bytes(256, 2048, GgmlType::Q6_K);
    assert_eq!(prepared_storage_bytes(&tensors, &[PlaneSet::Projections], 0),
        projection + maximum);
    assert_eq!(prepared_storage_bytes(&tensors, &[PlaneSet::Head], 1),
        head + maximum);
    assert_eq!(prepared_storage_bytes(&tensors, &[PlaneSet::Head], 2),
        2 * head + maximum);
    assert_eq!(prepared_storage_bytes(&tensors, &[PlaneSet::Head], 0), 0);
    assert_eq!(prepared_storage_bytes(&tensors,
        &[PlaneSet::DenseFfn, PlaneSet::Projections, PlaneSet::Head], 2),
        prepared_matrix_bytes(4096, 2048, GgmlType::Q4_K) + projection + 2 * head + maximum);
}

#[test]
fn scratch_admission_fails_closed_for_unprepared_fallback_products() {
    let mut facts = qwen36();
    let routes = ResolvedRoutes::resolve(Some(RouteProfile::Qwen36), &|_| None, &env(&[]));
    facts.tensors.iter_mut().find(|tensor| tensor.name == "blk.0.attn_qkv.weight")
        .unwrap().ggml_type = GgmlType::Q8_0;
    assert_eq!(route_scratch_bytes(&facts, &routes), u64::MAX);
    let mut cfg = facts.qwen_config.take().unwrap();
    cfg.head_dim = 128;
    facts.qwen_config = Some(cfg);
    assert_eq!(route_scratch_bytes(&facts, &routes), u64::MAX);
}

#[test]
fn unclosed_native_layouts_and_legacy_moe_cannot_be_zero_byte_admissions() {
    let bad_matrix = tensor("blk.0.ssm_out.weight", GgmlType::Q4_K,
        &[1usize << 40, 2048]);
    assert_eq!(prepared_storage_bytes(&[bad_matrix], &[PlaneSet::Projections], 1), u64::MAX);
    let bad_experts = tensor("blk.0.ffn_gate_exps.weight", GgmlType::Q4_K,
        &[usize::MAX, usize::MAX, 2048]);
    assert_eq!(prepared_storage_bytes(&[bad_experts], &[PlaneSet::MoeExperts], 1), u64::MAX);
    let facts = qwen36();
    let routes = ResolvedRoutes::resolve(Some(RouteProfile::Qwen36), &|_| None,
        &env(&[("HF2Q_QWEN_MOE_BATCHED", "0")]));
    assert_eq!(route_scratch_bytes(&facts, &routes), u64::MAX,
        "legacy upload's expanded shared weights have no native-route closure");
    let mut mismatched = qwen36();
    mismatched.tensors.extend([
        tensor("blk.0.ssm_alpha.weight", GgmlType::Q4_K, &[32, 2048]),
        tensor("blk.0.ssm_beta.weight", GgmlType::Q6_K, &[32, 2048]),
    ]);
    let routes = ResolvedRoutes::resolve(Some(RouteProfile::Qwen36), &|_| None, &env(&[]));
    assert_eq!(route_scratch_bytes(&mismatched, &routes), u64::MAX,
        "a fused pair must actually admit, not just have its switch enabled");
}

#[test]
fn prefill_envelope_preserves_legal_solo_and_joint_lifetimes_and_tls_high_water() {
    use crate::inference::models::qwen35::{prefill_fold, prefill_memory as memory};
    let facts = qwen36();
    let cfg = facts.qwen_config.as_ref().unwrap();
    let rows = crate::serve::api::engine::qwen35_slot_prefill_chunk_tokens(4) as usize;
    let folded_rows = rows.checked_add(prefill_fold::MAX_CUE_ROWS).unwrap();
    assert_eq!((rows, folded_rows), (2048, 2080));
    let route = memory::PrefillMemoryRoute {
        joint: true, wait_layers: 8, short_wait_layers: 8,
        prepared: true, tq_only: true, resume_fast: true,
    };
    let joint = memory::bound(cfg, rows, 4, 262_144, route).unwrap();
    let ordinary = memory::bound(cfg, rows, 1, 262_144,
        memory::PrefillMemoryRoute { joint: false, ..route }).unwrap();
    // A cue fold calls forward_gpu_last_logits_joint with ONE lane.
    let folded = memory::bound(cfg, folded_rows, 1, 262_144, route).unwrap();
    assert!(ordinary.deferred_outputs > folded.deferred_outputs);
    assert!(folded.common > ordinary.common, "2080-row rings/arenas are fresh direct roots");
    assert_eq!(folded.mm_id_tls, 68_369_376,
        "R*topK tokens, then native x8; live shared expert ids remain short-route bounded");
    assert!(folded.mm_id_tls > joint.mm_id_tls);
    let envelope = memory::envelope(cfg, rows, 4, 262_144, route, true).unwrap();
    let mut expected = 0;
    for mut candidate in [joint, ordinary, folded] {
        // A previous legal solo request can leave this high-water retained
        // while a later joint forward owns its own complete local arenas.
        candidate.mm_id_tls = folded.mm_id_tls;
        expected = expected.max(candidate.total());
    }
    assert_eq!(envelope.total(), expected);
    assert_eq!(envelope.mm_id_tls, folded.mm_id_tls);
    assert_eq!(envelope.total(), joint.total() + 1_051_648,
        "canonical joint remains the peak, but must retain the solo TLS high-water");
    let no_fold = memory::envelope(cfg, rows, 4, 262_144, route, false).unwrap();
    assert_eq!(no_fold.total(), joint.total().max(ordinary.total()));
    let solo_route = memory::PrefillMemoryRoute { joint: false, ..route };
    let solo = memory::envelope(cfg, rows, 4, 262_144, solo_route, true).unwrap();
    let mut ordinary = ordinary;
    ordinary.mm_id_tls = folded.mm_id_tls;
    assert_eq!(solo.total(), ordinary.total().max(folded.total()),
        "disabling aggregate joint does not disable its legal one-lane folded form");
    assert!(memory::envelope(cfg, usize::MAX, 4, 262_144, route, true).is_err());
    assert!(memory::envelope(cfg, u32::MAX as usize, 4, 262_144, route, true).is_err());
    assert!(memory::envelope(cfg, rows, usize::MAX, 262_144,
        memory::PrefillMemoryRoute { joint: false, ..route }, true).is_err());
    assert!(memory::envelope(cfg, rows, 4, 262_144,
        memory::PrefillMemoryRoute { wait_layers: 1, ..route }, true).is_err(),
        "uncapped ordinary solo fallback must not borrow the joint pool's cap");
}

#[test]
fn policy_respects_complete_mtp_carry_admission_boundary() {
    let mut facts = qwen38();
    facts.kv_rows = Some(4_096);
    let config = facts.qwen_config.as_mut().unwrap();
    config.mtp_num_hidden_layers = 1;
    config.mtp_use_dedicated_embeddings = false;
    let environment = env(&[
        ("HF2Q_QWEN_SPECULATION", "off"),
        ("HF2Q_ADR065_SHADOW_DRAFT", "1"),
    ]);
    let routes = ResolvedRoutes::resolve(
        Some(RouteProfile::Qwen38), &|_| None, &environment,
    );
    let corrected = route_scratch_bytes(&facts, &routes);
    let drafter = DrafterMemoryBound::required(&QWEN38_DFLASH2, &facts, &routes)
        .expect("source-bound drafter payload");
    let planes = routed_plane_bytes(&facts, &routes, true);
    // Admission composes load and run peaks, not a historical scratch subtotal.
    let required = drafter.total(planes, corrected);
    let declined = decide(
        &facts, host_with_headroom(&facts, required - 1, 0),
        &environment, &Store::cached(), &|_| None,
    ).expect("below complete MTP threshold");
    assert!(
        declined.plan.is_none() || declined.routes.any_withheld(),
        "the full MTP route must not fit one byte below its complete commitment"
    );
    let fits = decide(
        &facts, host_with_headroom(&facts, required, 0),
        &environment, &Store::cached(), &|_| None,
    ).expect("exact corrected threshold");
    assert!(fits.plan.is_some());
    assert!(!fits.routes.any_withheld());
    assert_eq!(fits.commitment.scratch_bytes, corrected);
    let pool_bound = route_upper_bound(&facts, &environment, &|_| None);
    assert!(pool_bound < u64::MAX, "a finite full MTP route must reach model admission");
    assert!(pool_bound >= drafter.total(planes, corrected));
    let off = env(&[
        (DFLASH2_ENV, "0"),
        ("HF2Q_QWEN_SPECULATION", "off"),
        ("HF2Q_ADR065_SHADOW_DRAFT", "1"),
    ]);
    let ordinary_bound = route_upper_bound(&facts, &off, &|_| None);
    assert!(ordinary_bound > 0 && ordinary_bound < u64::MAX,
        "ordinary spec-off shadow keeps its bounded carry without disabling model loads");
}

#[test]
fn mtp_shared_weights_do_not_displace_the_full_target_profile() {
    let mut facts = qwen36();
    let config = facts.qwen_config.as_mut().unwrap();
    config.mtp_num_hidden_layers = 1;
    config.mtp_use_dedicated_embeddings = false;
    let environment = env(&[]);
    let routes = ResolvedRoutes::resolve(
        Some(RouteProfile::Qwen36), &|_| None, &environment,
    );
    let drafter = DrafterMemoryBound::required(&QWEN36_DFLASH2, &facts, &routes)
        .expect("canonical drafter payload");
    let required = route_required_bytes(
        &facts, host_with_headroom(&facts, 0, 0), &routes, Some(drafter),
    );
    // The MTP loader keeps these native Q4/Q6 blocks; only the forty
    // target layers get grouped prepared shared-expert products.
    facts.tensors.extend([
        tensor("blk.40.ffn_gate_shexp.weight", GgmlType::Q4_K, &[512, 2048]),
        tensor("blk.40.ffn_up_shexp.weight", GgmlType::Q4_K, &[512, 2048]),
        tensor("blk.40.ffn_down_shexp.weight", GgmlType::Q6_K, &[2048, 512]),
    ]);
    let selected = decide(
        &facts, host_with_headroom(&facts, required, 0),
        &environment, &Store::cached(), &|_| None,
    ).expect("native MTP blocks do not consume target-plane headroom");
    assert!(selected.plan.is_some());
    assert!(!selected.routes.any_withheld(),
        "unprepared MTP weights must not force a partial default profile");
    let prior = ResolvedRoutes::resolve(None, &|_| None, &environment);
    let short_host = host_with_headroom(&facts, required - 1, 0);
    let prior_total = route_commitment(&facts, short_host, &prior, None).total();
    if prior_total > short_host.physical_bytes - MEMORY_RESERVE_BYTES {
        let error = decide(
            &facts, short_host, &environment, &Store::cached(), &|_| None,
        ).expect_err("optional fallback cannot waive mandatory canonical startup");
        assert!(
            error.to_string().contains("mandatory canonical expert phase does not fit"),
            "{error}"
        );
    } else {
        let short = decide(
            &facts, short_host, &environment, &Store::cached(), &|_| None,
        ).expect("the ordinary prior fits below the optional full-profile peak");
        assert!(
            short.plan.is_none() || short.routes.any_withheld(),
            "the full canonical/MTP phase peak cannot fit one byte short"
        );
    }
}

#[test]
fn verifier_pool_admission_keeps_kernels_and_publishes_the_exact_retained_charge() {
    let facts = qwen38();
    let pooled = decided(&facts, &[], &Store::cached()).expect("pooled profile");
    let off = [("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "off")];
    let fresh = decided(&facts, &off, &Store::cached()).expect("fresh profile");
    let pool = switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS");
    let retained = crate::inference::models::qwen35::verifier_output_memory::retained_bytes(
        facts.qwen_config.as_ref().unwrap(),
    );
    assert!(retained > 0 && retained < u64::MAX);
    assert_eq!(pooled.commitment.scratch_bytes,
        fresh.commitment.scratch_bytes.checked_add(retained).unwrap());
    assert_eq!(fresh.commitment.scratch_bytes,
        prefill_and_mtp_scratch_bytes(&facts, &fresh.routes));
    let required = route_required_bytes(
        &facts, ROOMY, &pooled.routes,
        Some(DrafterMemoryBound::required(&QWEN38_DFLASH2, &facts, &pooled.routes).unwrap()),
    );
    let fresh_required = route_required_bytes(
        &facts, ROOMY, &fresh.routes,
        Some(DrafterMemoryBound::required(&QWEN38_DFLASH2, &facts, &fresh.routes).unwrap()),
    );
    assert!(
        required > fresh_required,
        "this boundary must exercise retained-run capacity, not a larger drafter-load peak"
    );
    let resident = 3 * GIB;
    let exact_host = host_with_headroom(&facts, required, resident);
    let exact = decide(&facts, exact_host, &env(&[]), &Store::cached(), &|_| None)
        .expect("exact pooled threshold");
    assert!(exact.selected() && exact.routes.is_on(pool));
    assert_eq!(exact.commitment.scratch_bytes, pooled.commitment.scratch_bytes);
    for short_host in [
        HostFacts { available_bytes: exact_host.available_bytes - 1, ..exact_host },
        HostFacts { physical_bytes: exact_host.physical_bytes - 1, ..exact_host },
    ] {
        let short = decide(&facts, short_host, &env(&[]), &Store::cached(), &|_| None)
            .expect("fresh outputs retain DFlash");
        assert!(short.selected());
        assert!(!short.routes.is_on(pool));
        assert_eq!(short.commitment.scratch_bytes, fresh.commitment.scratch_bytes);
        assert_eq!(short.commitment.plane_bytes, pooled.commitment.plane_bytes);
        for row in SWITCHES.iter().filter(|row| row.name != "HF2Q_QWEN_JOINT_POOLED_OUTPUTS") {
            assert_eq!(short.routes.value(switch(row.name)), pooled.routes.value(switch(row.name)),
                "fresh fallback must not reset {}", row.name);
        }
        let published = short.published();
        assert_eq!(published["switches"]["HF2Q_QWEN_JOINT_POOLED_OUTPUTS"]["source"], "withheld");
        assert_eq!(published["switches"]["HF2Q_QWEN_JOINT_POOLED_OUTPUTS"]["withheld"],
            OUTPUT_MEMORY_REFUSAL);
        assert_eq!(published["memory"]["scratch_bytes"], fresh.commitment.scratch_bytes);
        assert_eq!(published["memory"]["startup_peak_bytes"], short.commitment.total());
    }
}

#[test]
fn verifier_pool_unknown_bound_uses_fresh_outputs_without_withdrawing_the_drafter() {
    let mut facts = qwen38();
    facts.qwen_config = None;
    let pairs = [
        ("HF2Q_QWEN_PREFILL_PREPARED", "0"),
        ("HF2Q_QWEN_PREFILL_JOINT", "0"),
        ("HF2Q_QWEN_PREFILL_FOLD_CUE", "0"),
        ("HF2Q_QWEN_PREFILL_WAIT_LAYERS", "1"),
    ];
    let requested = ResolvedRoutes::resolve(Some(RouteProfile::Qwen38), &|_| None, &env(&pairs));
    assert_eq!(route_scratch_bytes(&facts, &requested), u64::MAX);
    for policy in ["", "1"] {
        let mut settings = pairs.to_vec();
        settings.push((DFLASH2_ENV, policy));
        let fresh = decided(&facts, &settings, &Store::cached()).expect("unknown optional owner");
        assert!(fresh.selected());
        assert!(!fresh.routes.is_on(switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS")));
        assert_eq!(fresh.commitment.scratch_bytes, 0);
        assert!(fresh.routes.withheld_audit().contains(OUTPUT_BOUND_REFUSAL));
        assert!(fresh.routes.is_on(switch("HF2Q_REPACKED_GGUF_M32")));
        let bound = route_upper_bound(&facts, &env(&settings), &|_| None);
        let drafter = DrafterMemoryBound::required(&QWEN38_DFLASH2, &facts, &fresh.routes).unwrap();
        let selected = route_required_bytes(&facts, ROOMY, &fresh.routes, Some(drafter));
        assert!(bound >= selected && bound < u64::MAX,
            "hot-swap admission must cover the finite fresh candidate, not merely the prior route");
    }
    let mut forced = pairs.to_vec();
    forced.push(("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "on"));
    assert_eq!(route_upper_bound(&facts, &env(&forced), &|_| None), u64::MAX,
        "unknown explicit retained ownership cannot be waived");
    forced.push((DFLASH2_ENV, "1"));
    let required = decided(&facts, &forced, &Store::cached()).expect("explicit commitment semantics");
    assert!(required.selected());
    assert!(required.routes.is_on(switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS")));
    assert_eq!(required.commitment.scratch_bytes, u64::MAX);
}

#[test]
fn verifier_pool_overrides_are_model_local_and_do_not_promote_plain_or_mtp_defaults() {
    let facts = qwen38();
    let pool = switch("HF2Q_QWEN_JOINT_POOLED_OUTPUTS");
    for value in ["0", "off", " FALSE ", "invalid"] {
        let selection = decided(&facts, &[("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", value)],
            &Store::cached()).expect("explicit fresh outputs");
        assert!(selection.selected());
        assert!(!selection.routes.is_on(pool));
        assert_eq!(selection.routes.source(pool), SwitchSource::Env);
        assert_eq!(selection.commitment.scratch_bytes,
            prefill_and_mtp_scratch_bytes(&facts, &selection.routes));
    }
    let forced = [("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", " TRUE "), (DFLASH2_ENV, "1")];
    let required = decide(&facts, host_with_headroom(&facts, 0, 0), &env(&forced),
        &Store::cached(), &|_| None).expect("explicit ON is not withheld");
    let auto_on = decide(&facts, host_with_headroom(&facts, 0, 0),
        &env(&[("HF2Q_QWEN_JOINT_POOLED_OUTPUTS", "on")]),
        &Store::cached(), &|_| None).expect("auto cannot waive explicit ON");
    assert!(!auto_on.selected());
    assert!(auto_on.routes.is_on(pool));
    assert_eq!(auto_on.routes.source(pool), SwitchSource::Env);
    assert!(auto_on.commitment.scratch_bytes > 0);
    assert!(required.selected() && required.routes.is_on(pool));
    assert_eq!(required.routes.source(pool), SwitchSource::Env);
    assert!(required.commitment.scratch_bytes > 0);

    let pooled = decided(&facts, &[], &Store::cached()).unwrap();
    let kill = decided(&facts, &[(DFLASH2_ENV, "0")], &Untouched).unwrap();
    assert!(!kill.routes.is_on(pool));
    assert_eq!(kill.commitment.scratch_bytes, 0);
    let mut other = qwen38();
    other.architecture = "gemma4".to_owned();
    other.qwen_config = None;
    let other = decided(&other, &[], &Untouched).unwrap();
    assert!(!other.selected() && !other.routes.is_on(pool));
    assert_eq!(other.commitment.scratch_bytes, 0);
    let mut mtp_facts = qwen38();
    mtp_facts.qwen_config.as_mut().unwrap().mtp_num_hidden_layers = 1;
    let mtp = decided(&mtp_facts, &[(DFLASH2_ENV, "0")], &Untouched).unwrap();
    assert!(!mtp.routes.is_on(pool));
    assert_eq!(mtp.commitment.scratch_bytes, prefill_and_mtp_scratch_bytes(&mtp_facts, &mtp.routes));
    let _pooled = route_profile::bind(Arc::clone(&pooled.routes));
    assert!(route_profile::is_on(pool));
    {
        let _kill = route_profile::bind(Arc::clone(&kill.routes));
        assert!(!route_profile::is_on(pool));
        {
            let _other = route_profile::bind(Arc::clone(&other.routes));
            assert!(!route_profile::is_on(pool));
        }
        assert!(!route_profile::is_on(pool));
    }
    assert!(route_profile::is_on(pool), "the model binding is restored");
}
