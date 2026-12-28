//! Route profile of each pinned Qwen DFlash2 descriptor (ADR-067 D6).
//!
//! [`SWITCHES`] is the one table of fast-route switches. Each row names a
//! switch, the switch it cannot run without, the prepared planes it keeps
//! resident, and the value the measured combined configuration of each
//! pinned Qwen descriptor used. A switch is resolved once per model load:
//!
//! 1. a non-blank process environment value wins, in either direction, so
//!    every switch stays an individual escape hatch and A/B arm;
//! 2. otherwise the profile's value, when the DFlash2 policy selected the
//!    profile for the loaded model, unless the policy withheld the row for
//!    this artifact (its kernels do not admit the storage, or its planes do
//!    not fit in memory) or the switch it requires did not resolve on;
//! 3. otherwise the switch is unset and its reader applies the default it
//!    had before profiles existed.
//!
//! The resolved set belongs to one model. Its load thread and its worker
//! thread bind it ([`bind`], [`bind_thread`]); a thread that binds nothing
//! reads the process environment alone, so every path outside `hf2q serve`
//! keeps the behaviour it had before profiles existed. Two models resident
//! in one process therefore never read each other's profile.
//!
//! Adding a switch to the bundle is one row here; its reader takes the value
//! from [`with_value`] or [`is_one`] instead of the process environment.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, LazyLock};

use super::schema::{DFlash2CheckpointDescriptor, QWEN36_DFLASH2, QWEN38_DFLASH2};
use crate::inference::route_host::{self, Grammar};

/// Prepared planes a switch keeps resident beside the GGUF weights. Each set
/// is a second copy, in the prepared layout, of the named weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PlaneSet {
    /// Dense FFN gate, up and down.
    DenseFfn,
    /// DeltaNet and full-attention projections.
    Projections,
    /// Output head.
    Head,
    /// Routed MoE expert stacks.
    MoeExperts,
    /// Shared MoE expert.
    MoeShared,
}

/// One fast-route switch and its value in each descriptor's profile.
pub(crate) struct SwitchRow {
    pub(crate) name: &'static str,
    /// A switch earlier in the table that this one cannot run without. Its
    /// profile value applies only when that switch resolved on.
    pub(crate) requires: Option<&'static str>,
    /// Plane sets the switch prepares when on.
    pub(crate) planes: &'static [PlaneSet],
    /// Value in the Qwen3.8 dense profile; `None` leaves the switch unset.
    pub(crate) qwen38: Option<&'static str>,
    /// Value in the Qwen3.6 MoE profile; `None` leaves the switch unset.
    pub(crate) qwen36: Option<&'static str>,
}

const fn row(
    name: &'static str,
    requires: Option<&'static str>,
    planes: &'static [PlaneSet],
    qwen38: Option<&'static str>,
    qwen36: Option<&'static str>,
) -> SwitchRow {
    SwitchRow {
        name,
        requires,
        planes,
        qwen38,
        qwen36,
    }
}

const ON: Option<&str> = Some("1");
const AF4: Option<&str> = Some("HF2Q_DFLASH2_DRAFT_AF4_G64");
const M32: Option<&str> = Some("HF2Q_REPACKED_GGUF_M32");
const PREFILL: Option<&str> = Some("HF2Q_QWEN_PREFILL_PREPARED");
const BATCHED: Option<&str> = Some("HF2Q_QWEN_MOE_BATCHED");
const STAGED_M8: Option<&str> = Some("HF2Q_QWEN_MOE_STAGED_M8");
use PlaneSet::{DenseFfn, Head, MoeExperts, MoeShared, Projections};

/// The route profile table: one row per switch, one column per descriptor.
#[rustfmt::skip]
pub(crate) const SWITCHES: &[SwitchRow] = &[
    //  switch                              requires   planes                     Qwen3.8  Qwen3.6
    row("HF2Q_DFLASH2_DRAFT_AF4_G64",       None,      &[],                       ON,      ON),
    row("HF2Q_DFLASH2_DRAFT_STAGED",        AF4,       &[Head],                   ON,      ON),
    row("HF2Q_DFLASH2_GPU_TARGET_TOKENS",   None,      &[],                       ON,      ON),
    row("HF2Q_DFLASH2_CONTEXT_FIRST",       None,      &[],                       ON,      ON),
    row("HF2Q_DFLASH2_DRAFT_PREFETCH",      None,      &[],                       ON,      ON),
    row("HF2Q_DFLASH2_GPU_DECISIONS",       None,      &[],                       ON,      ON),
    row("HF2Q_DFLASH2_PROPOSAL_REPETITION", None,      &[],                       ON,      None),
    row("HF2Q_REPACKED_GGUF_M32",           None,      &[DenseFfn],               ON,      ON),
    row("HF2Q_REPACKED_GGUF_M32_PROJ",      M32,       &[Projections],            ON,      ON),
    row("HF2Q_REPACKED_GGUF_M32_HEAD",      M32,       &[Head],                   ON,      ON),
    row("HF2Q_REPACKED_GGUF_ANY_WIDTH",     M32,       &[],                       ON,      ON),
    row("HF2Q_REPACKED_GGUF_SHARED_HEAD",   None,      &[],                       ON,      ON),
    row("HF2Q_QWEN_VERIFY_ATTN_TILE",       None,      &[],                       ON,      ON),
    row("HF2Q_QWEN_VERIFY_MIXER_FUSED",     None,      &[],                       ON,      ON),
    row("HF2Q_QWEN_VERIFY_REPLAY_REUSE",    None,      &[],                       ON,      ON),
    row("HF2Q_QWEN_JOINT_POOLED_OUTPUTS",   None,      &[],                       ON,      ON),
    row("HF2Q_QWEN_PREFILL_PREPARED",       None,      &[DenseFfn, Projections],  ON,      ON),
    row("HF2Q_QWEN_PREFILL_FOLD_CUE",       PREFILL,   &[],                       ON,      ON),
    row("HF2Q_QWEN_PREFILL_JOINT",          PREFILL,   &[],                       ON,      ON),
    row("HF2Q_QWEN_PREFILL_WAIT_LAYERS",    PREFILL,   &[],                       Some("8"), Some("8")),
    row("HF2Q_QWEN_PREFILL_KEEP_FRESH",     None,      &[],                       None,    ON),
    row("HF2Q_QWEN_MOE_BATCHED",            None,      &[],                       None,    ON),
    row("HF2Q_QWEN_MOE_STAGED_M8",          BATCHED,   &[MoeExperts],             None,    ON),
    row("HF2Q_QWEN_MOE_LIVE_TILES",         STAGED_M8, &[MoeShared],              None,    ON),
];

const SWITCH_COUNT: usize = SWITCHES.len();
const _: () = assert!(SWITCH_COUNT <= u32::BITS as usize);

/// Index of a switch in [`SWITCHES`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Switch(usize);

const fn same(left: &str, right: &str) -> bool {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    if left.len() != right.len() {
        return false;
    }
    let mut index = 0;
    while index < left.len() {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// The table row of `name`. Evaluated in a `const`, a name that is not in
/// the table fails the build.
pub(crate) const fn switch(name: &str) -> Switch {
    let mut index = 0;
    while index < SWITCH_COUNT {
        if same(SWITCHES[index].name, name) {
            return Switch(index);
        }
        index += 1;
    }
    panic!("switch is not in the DFlash2 route profile table")
}

/// How the reader of each switch decides that it is on: the grammar
/// `inference::route_host` records for that reader. A switch without a row
/// there fails the build.
const GRAMMARS: [Grammar; SWITCH_COUNT] = {
    let mut grammars = [Grammar::One; SWITCH_COUNT];
    let mut index = 0;
    while index < SWITCH_COUNT {
        let mut host = 0;
        loop {
            assert!(
                host < route_host::SWITCHES.len(),
                "a route profile switch has no row in the host route table"
            );
            if same(route_host::SWITCHES[host].name, SWITCHES[index].name) {
                grammars[index] = route_host::SWITCHES[host].grammar;
                break;
            }
            host += 1;
        }
        index += 1;
    }
    grammars
};

/// Whether `value` turns `switch` on, as the switch's own reader decides it.
/// Everything that is settled before a reader runs (host capability, the
/// planes a route keeps, a row another row requires) asks this, so that it
/// never treats as on a value the reader leaves off.
pub(crate) fn turns_on(switch: Switch, value: Option<&str>) -> bool {
    value.is_some_and(|value| GRAMMARS[switch.0].is_on(value))
}

/// Column of the table: the profile of one pinned Qwen descriptor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RouteProfile {
    Qwen38,
    Qwen36,
}

impl RouteProfile {
    /// The profile of `descriptor`, if it has one.
    pub(crate) fn of(descriptor: &DFlash2CheckpointDescriptor) -> Option<Self> {
        if descriptor.id == QWEN38_DFLASH2.id {
            Some(Self::Qwen38)
        } else if descriptor.id == QWEN36_DFLASH2.id {
            Some(Self::Qwen36)
        } else {
            None
        }
    }

    fn value(self, row: &SwitchRow) -> Option<&'static str> {
        match self {
            Self::Qwen38 => row.qwen38,
            Self::Qwen36 => row.qwen36,
        }
    }
}

/// Where a switch's resolved value came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SwitchSource {
    /// The process environment.
    Env,
    /// The active route profile.
    Profile,
    /// Neither: the reader's own default.
    Default,
    /// The profile has a value, and it was not applied to this artifact;
    /// the reader's own default stands.
    Withheld,
}

impl SwitchSource {
    fn label(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Profile => "profile",
            Self::Default => "default",
            Self::Withheld => "withheld",
        }
    }
}

/// Every table switch resolved for one model load.
#[derive(Debug)]
pub(crate) struct ResolvedRoutes {
    profile: Option<RouteProfile>,
    values: [Option<String>; SWITCH_COUNT],
    sources: [SwitchSource; SWITCH_COUNT],
    /// Why a profile value was withheld, per switch.
    withheld: [Option<String>; SWITCH_COUNT],
    /// Bit `i` is set when switch `i` resolved to exactly `1`.
    ones: u32,
    /// Bit `i` is set when the value of switch `i` turns it on by its own
    /// reader's grammar.
    on: u32,
}

impl ResolvedRoutes {
    /// Resolve every switch. `profile` is the active profile, if the policy
    /// selected one; `withhold` gives the reason a row's profile value must
    /// not apply to this artifact, if any; `env` reads one process
    /// environment variable.
    pub(crate) fn resolve(
        profile: Option<RouteProfile>,
        withhold: &dyn Fn(&SwitchRow) -> Option<String>,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Self {
        let mut values: [Option<String>; SWITCH_COUNT] = std::array::from_fn(|_| None);
        let mut sources = [SwitchSource::Default; SWITCH_COUNT];
        let mut withheld: [Option<String>; SWITCH_COUNT] = std::array::from_fn(|_| None);
        let mut ones = 0;
        let mut on = 0_u32;
        for (index, row) in SWITCHES.iter().enumerate() {
            let explicit = env(row.name).filter(|value| !value.trim().is_empty());
            let (value, source) = match (explicit, profile.and_then(|profile| profile.value(row))) {
                (Some(value), _) => (Some(value), SwitchSource::Env),
                (None, None) => (None, SwitchSource::Default),
                (None, Some(value)) => {
                    let unmet = row
                        .requires
                        .filter(|required| on & (1 << switch(required).0) == 0);
                    let reason = match unmet {
                        Some(required) => Some(format!("{required} is off")),
                        None => withhold(row),
                    };
                    match reason {
                        Some(reason) => {
                            withheld[index] = Some(reason);
                            (None, SwitchSource::Withheld)
                        }
                        None => (Some(value.to_owned()), SwitchSource::Profile),
                    }
                }
            };
            if value.as_deref() == Some("1") {
                ones |= 1 << index;
            }
            if turns_on(Switch(index), value.as_deref()) {
                on |= 1 << index;
            }
            values[index] = value;
            sources[index] = source;
        }
        Self {
            profile,
            values,
            sources,
            withheld,
            ones,
            on,
        }
    }

    /// The process environment alone: no profile.
    pub(crate) fn from_process_env() -> Self {
        Self::resolve(None, &|_| None, &process_value)
    }

    /// The active profile, if any.
    pub(crate) fn profile(&self) -> Option<RouteProfile> {
        self.profile
    }

    /// Whether any profile value was withheld from this artifact.
    pub(crate) fn any_withheld(&self) -> bool {
        self.withheld.iter().any(Option::is_some)
    }

    /// `NAME: reason` for every withheld profile value, in table order.
    pub(crate) fn withheld_audit(&self) -> String {
        let reasons: Vec<String> = SWITCHES
            .iter()
            .zip(&self.withheld)
            .filter_map(|(row, reason)| Some(format!("{}: {}", row.name, reason.as_deref()?)))
            .collect();
        if reasons.is_empty() {
            "none".to_owned()
        } else {
            reasons.join("; ")
        }
    }

    /// The resolved value of `switch`; `None` is unset.
    pub(crate) fn value(&self, switch: Switch) -> Option<&str> {
        self.values[switch.0].as_deref()
    }

    /// Whether the value of `switch` turns its route on, by the grammar of
    /// the switch's own reader ([`turns_on`]).
    pub(crate) fn is_on(&self, switch: Switch) -> bool {
        self.on & (1 << switch.0) != 0
    }

    /// Every switch as `(name, value, source, why withheld)`, in table order.
    pub(crate) fn entries(
        &self,
    ) -> impl Iterator<Item = (&'static str, Option<&str>, &'static str, Option<&str>)> {
        SWITCHES.iter().enumerate().map(|(index, row)| {
            (
                row.name,
                self.values[index].as_deref(),
                self.sources[index].label(),
                self.withheld[index].as_deref(),
            )
        })
    }

    /// Plane sets of every row whose value turns its route on
    /// ([`Self::is_on`]).
    pub(crate) fn plane_sets(&self) -> Vec<PlaneSet> {
        let mut sets = Vec::new();
        for (index, row) in SWITCHES.iter().enumerate() {
            if self.is_on(Switch(index)) {
                for set in row.planes {
                    if !sets.contains(set) {
                        sets.push(*set);
                    }
                }
            }
        }
        sets
    }

    /// `NAME=value(source)` for every table switch, in table order.
    pub(crate) fn audit(&self) -> String {
        SWITCHES
            .iter()
            .enumerate()
            .map(|(index, row)| {
                format!(
                    "{}={}({})",
                    row.name,
                    self.values[index].as_deref().unwrap_or("unset"),
                    self.sources[index].label()
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

thread_local! {
    static BOUND: RefCell<Option<Arc<ResolvedRoutes>>> = const { RefCell::new(None) };
    /// The bound routes' exact-`1` bits, for readers on the dispatch path.
    static BOUND_ONES: Cell<Option<u32>> = const { Cell::new(None) };
    /// Grammar-aware bits for boolean readers on the dispatch path.
    static BOUND_ON: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Preserve a set, invalid-Unicode value as invalid input, never as unset.
/// Otherwise a malformed kill switch could silently select a profile default.
pub(crate) fn process_value(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(value)) => Some(value.to_string_lossy().into_owned()),
    }
}

static PROCESS: LazyLock<Arc<ResolvedRoutes>> =
    LazyLock::new(|| Arc::new(ResolvedRoutes::from_process_env()));

/// The routes bound to this thread, or the process environment alone.
pub(crate) fn current() -> Arc<ResolvedRoutes> {
    BOUND
        .with(|bound| bound.borrow().clone())
        .unwrap_or_else(|| Arc::clone(&PROCESS))
}

/// Apply `read` to the resolved value of `switch` on this thread; `None` is
/// unset.
pub(crate) fn with_value<R>(switch: Switch, read: impl FnOnce(Option<&str>) -> R) -> R {
    BOUND.with(|bound| match bound.borrow().as_deref() {
        Some(routes) => read(routes.value(switch)),
        None => read(PROCESS.value(switch)),
    })
}

/// Whether `switch` resolved to exactly `1` on this thread.
pub(crate) fn is_one(switch: Switch) -> bool {
    let ones = BOUND_ONES.with(Cell::get).unwrap_or_else(|| PROCESS.ones);
    ones & (1 << switch.0) != 0
}

/// Whether the switch's grammar selects its route on this thread.
pub(crate) fn is_on(switch: Switch) -> bool {
    let on = BOUND_ON.with(Cell::get).unwrap_or_else(|| PROCESS.on);
    on & (1 << switch.0) != 0
}

fn replace(routes: Option<Arc<ResolvedRoutes>>) -> Option<Arc<ResolvedRoutes>> {
    BOUND_ONES.with(|ones| ones.set(routes.as_ref().map(|routes| routes.ones)));
    BOUND_ON.with(|on| on.set(routes.as_ref().map(|routes| routes.on)));
    BOUND.with(|bound| bound.replace(routes))
}

/// Restores the thread's previous binding when dropped.
pub(crate) struct Bound {
    previous: Option<Arc<ResolvedRoutes>>,
}

/// Bind `routes` to this thread until the guard drops.
#[must_use]
pub(crate) fn bind(routes: Arc<ResolvedRoutes>) -> Bound {
    Bound {
        previous: replace(Some(routes)),
    }
}

/// Bind `routes` to this thread for the rest of its life (a model's worker).
pub(crate) fn bind_thread(routes: Arc<ResolvedRoutes>) {
    replace(Some(routes));
}

impl Drop for Bound {
    fn drop(&mut self) {
        replace(self.previous.take());
    }
}
