//! One line that says which speed route a model runs on, and why when it is
//! not the fastest. `serve` logs it once the model is loaded; `info` prints
//! what a load would choose now.

use crate::inference::models::route_default::RouteAudit;

use super::dflash2_policy::Selection;

/// For a loaded model of any family.
pub(super) fn text(architecture: &str, selection: &Selection, routes: &[RouteAudit]) -> String {
    match architecture {
        "qwen35" | "qwen35moe" => qwen(selection),
        crate::inference::models::deepseek4::ARCH_DEEPSEEK41 => flash1214(routes),
        _ => kernels(routes),
    }
}

pub(super) fn qwen(selection: &Selection) -> String {
    let reason = selection.reason.split_whitespace().collect::<Vec<_>>().join(" ");
    if !selection.selected() && selection.native_mtp {
        return format!(
            "the model's own MTP drafter at temperature 0, one token at a time otherwise (DFlash2 is off: {reason})"
        );
    }
    if !selection.selected() {
        return format!("no drafter; replies come one token at a time ({reason})");
    }
    let mut withheld: Vec<&str> = selection
        .routes
        .entries()
        .filter_map(|(_, _, _, withheld)| withheld)
        .collect();
    withheld.sort_unstable();
    withheld.dedup();
    if withheld.is_empty() {
        "DFlash2 drafter, the fastest route".to_owned()
    } else {
        format!("DFlash2 drafter; some fast kernels are off ({})", withheld.join("; "))
    }
}

pub(super) fn flash1214(routes: &[RouteAudit]) -> String {
    let value = |name: &str| {
        routes.iter().find(|route| route.name == name).map_or("", |route| route.value.as_str())
    };
    let stored = value("deepseek41_dense") == "stored";
    let served = value("deepseek41_execution") == "served";
    if value("deepseek41_speculation") == "dspark" {
        let small = value("deepseek41_draft_experts") == "busiest";
        return match (stored || small, served) {
            (true, _) => "drafting on (DSpark), sized for this Mac's memory",
            (false, true) => "drafting on (DSpark), the fastest route",
            (false, false) => "drafting on (DSpark)",
        }
        .to_owned();
    }
    let why = match value("deepseek41_speculation_reason") {
        "explicit-off" => "HF2Q_DEEPSEEK41_SPECULATION is off",
        "diagnostic-target" => "HF2Q_DEEPSEEK41_EXECUTION is diagnostic",
        "gpu-lacks-fast-kernels" => "this Mac's GPU lacks the matrix units its fast graph needs",
        "macos-lacks-fast-kernels" => "its fast graph needs macOS 26.2 or newer on this Mac",
        "needs-retained-references" => "MLX_UNRETAINED_REFS or MLX_NO_RESIDENCY_SET is set",
        "no-drafter" => {
            "this machine has no usable DSpark drafter for it; to get one: hf download \
             unsloth/DeepSeek-V4.1-Flash-1214-GGUF dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
        },
        "graft-not-qualified" => "--kv-graft runs without it",
        "kv-budget" => "--kv-cache-budget is too small for it",
        "pool-budget" => "HF2Q_POOL_BUDGET_BYTES is too small for it",
        "memory-capacity" => {
            return "one token at a time; fewer --max-slots, a shorter --ctx or a smaller quantization makes room for drafting, which writes faster".to_owned();
        }
        other => other,
    };
    if !served {
        return format!("slow: prompts take long and replies come one token at a time ({why})");
    }
    format!("no drafter; replies come one token at a time ({why})")
}

/// Families without a drafter differ only in the kernels they can use.
fn kernels(routes: &[RouteAudit]) -> String {
    let names = |source: &str| {
        let names: Vec<_> =
            routes.iter().filter(|route| route.source == source).map(|route| route.name).collect();
        (!names.is_empty()).then(|| names.join(", "))
    };
    let notes: Vec<_> = [
        names("fallback").map(|names| format!("not available for this file or machine: {names}")),
        names("env").map(|names| format!("set by the environment: {names}")),
    ]
    .into_iter()
    .flatten()
    .collect();
    if notes.is_empty() {
        "every fast kernel of this family, the fastest route".to_owned()
    } else {
        format!("some kernels are not the fastest ({})", notes.join("; "))
    }
}

/// For the start of `serve`: which kernels are off and why is in `hf2q info`.
pub(super) fn brief(text: &str) -> String {
    if let Some((head, _)) = text.split_once("some fast kernels are off (") {
        return format!("{head}some fast kernels are off for this file; `hf2q info` says why");
    }
    // A target's identity and shapes help nobody here; a setting to change does.
    if let Some((head, _)) = text.split_once("the target has neither ") {
        let head = head.trim_end_matches("DFlash2 is off: ").trim_end_matches(" (");
        return format!("{head}; `hf2q info` says why");
    }
    text.to_owned()
}

/// What a user gets, for the ready screen.
pub(super) fn offer(drafting: bool, context: Option<usize>, slots: u32) -> String {
    let mut parts = Vec::new();
    if drafting {
        parts.push("drafting on".to_owned());
    }
    if let Some(context) = context {
        parts.push(format!("{} tokens of context", grouped(context)));
    }
    parts.push(conversations(slots));
    parts.join("  ·  ")
}

pub(super) fn conversations(slots: u32) -> String {
    match slots {
        1 => "1 conversation at a time".to_owned(),
        n => format!("{n} conversations at once"),
    }
}

/// 131072 as 131,072.
pub(super) fn grouped(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}
