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
    let dense = if stored {
        "; to save memory, its dense matrices run as stored, which is slower"
    } else {
        ""
    };
    let served = value("deepseek41_execution") == "served";
    if value("deepseek41_speculation") == "dspark" {
        let fastest = if stored || !served { "" } else { ", the fastest route" };
        return format!("DSpark drafter{fastest}{dense}");
    }
    let why = match value("deepseek41_speculation_reason") {
        "explicit-off" => "HF2Q_DEEPSEEK41_SPECULATION is off",
        "diagnostic-target" => "HF2Q_DEEPSEEK41_EXECUTION is diagnostic",
        "gpu-lacks-fast-kernels" => "this Mac's GPU lacks the matrix units its fast graph needs",
        "needs-retained-references" => "MLX_UNRETAINED_REFS or MLX_NO_RESIDENCY_SET is set",
        "no-drafter" => {
            "this machine has no usable DSpark drafter for it; to get one: hf download \
             unsloth/DeepSeek-V4.1-Flash-1214-GGUF dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
        },
        "drafter-unusable" => "its DSpark drafter cannot be used",
        "modifiers-or-persistence-not-qualified" => "--kv-graft and --kv-persist run without it",
        "kv-budget" => "--kv-cache-budget is too small for it",
        "pool-budget" => "HF2Q_POOL_BUDGET_BYTES is too small for it",
        "memory-capacity" => {
            "it does not fit in memory; a smaller quantization makes room, or a smaller --ctx or --max-slots if you set them"
        }
        other => other,
    };
    if !served {
        return format!("slow: prompts take long and replies come one token at a time ({why}){dense}");
    }
    format!("no drafter; replies come one token at a time ({why}){dense}")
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
