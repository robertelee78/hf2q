//! Convert-time chat-template auto-inject (ADR-012 follow-up, 2026-04-30).
//!
//! # Why this module exists
//!
//! `tokenizer.chat_template` is a GGUF metadata key consulted by
//! [`crate::serve::render_chat_template`] (priority 3, between `--chat-template`
//! CLI overrides and the hardcoded Gemma4 fallback). When the source HF model
//! ships no `chat_template` field — e.g. all 4 abliterated Qwen3.6
//! variants on disk as of 2026-04-30 — the convert path at
//! [`crate::backends::gguf::load_tokenizer_metadata`] used to silently skip
//! the emit, leaving the runtime to fall through to the Gemma4 hardcoded
//! string. Qwen3 was never trained on Gemma4 control tokens, so the
//! resulting chat session produced gibberish and contaminated ADR-013's
//! sourdough byte-parity gate.
//!
//! This module owns the *vendor-shipped* per-architecture default
//! templates. Each fixture under `chat_templates/*.jinja` is copied
//! verbatim from a known vendor release of a model in that architecture
//! family (see `[VENDOR PROVENANCE]` annotations on each constant). We
//! never invent a template; if no vendor reference exists for an arch,
//! we return `None` and the caller logs a structured WARN.
//!
//! # Priority chain (mirrored in `gguf.rs::load_tokenizer_metadata`)
//!
//! 1. `chat_template.jinja` file alongside the HF tokenizer
//! 2. `tokenizer_config.json[chat_template]`
//! 3. **arch-default from this module** (NEW)
//! 4. Graceful skip + WARN (operator-visible)
//!
//! [VENDOR PROVENANCE — qwen3-chatml.jinja]
//!   Source file: `/opt/hf2q/models/qwen3.6-27b-dwq46/tokenizer_config.json`
//!   Field: `chat_template`
//!   Length: exactly 7764 bytes (asserted in [`QWEN3_CHATML_LEN`] +
//!   in tests via [`vendor_chat_template_lengths_match_fixtures`]).
//!   Captured: 2026-04-30 by ADR-012 chat-template-auto-inject CFA session.

/// Vendor-shipped Qwen3 ChatML chat template, served verbatim from
/// `qwen3.6-27b-dwq46/tokenizer_config.json`.
///
/// Used by `qwen35` and `qwen35moe` when the source HF dir omits a
/// chat_template (e.g. all Qwen3.6 abliterated variants).
pub const QWEN3_CHATML: &str = include_str!("chat_templates/qwen3-chatml.jinja");

/// DeepSeek-V4-Flash-0731 GGUF interoperability template.
///
/// The hf2q runtime uses [`crate::core::deepseek_v4_encoding`] for its
/// stateful, pure-Rust encoding path. This Jinja fixture is emitted into GGUF
/// metadata so external readers such as the pinned peer reference can
/// apply the same public chat contract. The fixture ports DeepSeek's
/// published `encoding_dsv4.py`.
pub const DEEPSEEK_V4_FLASH_0731: &str =
    include_str!("chat_templates/deepseek-v4-flash-0731.jinja");

/// Google's published Gemma 4 chat template, for files that carry none.
pub const GEMMA4: &str = include_str!("chat_templates/gemma4.jinja");

/// Compile-time-known length of [`QWEN3_CHATML`]. The fixture's length
/// must match the vendor's exactly — drift means someone trimmed or
/// re-encoded the template, and the byte-identical guarantee fails.
pub const QWEN3_CHATML_LEN: usize = 7764;
pub const DEEPSEEK_V4_FLASH_0731_LEN: usize = 7646;

/// Look up the vendor-shipped chat template for `arch`.
///
/// Returns `None` for arches where we have no vendor-shipped reference
/// to embed. The convert path then logs a structured WARN and skips
/// emit (graceful degradation — the runtime falls through to the
/// hardcoded Gemma4 fallback as before, and the operator sees a
/// log line rather than silent gibberish at chat time).
///
/// # Arch coverage (2026-04-30)
///
/// | arch       | source                 | status     |
/// |------------|------------------------|------------|
/// | qwen35     | qwen3.6-27b-dwq46      | EMBEDDED   |
/// | qwen35moe  | qwen3.6-27b-dwq46      | EMBEDDED   |
/// | qwen2      | (no vendor ref yet)    | WARN-only  |
/// | qwen3      | (no vendor ref yet)    | WARN-only  |
/// | gemma3     | (no vendor ref yet)    | WARN-only  |
/// | gemma4     | (no vendor ref yet)    | WARN-only  |
/// | llama      | (no vendor ref yet)    | WARN-only  |
/// | mistral    | (no vendor ref yet)    | WARN-only  |
/// | phi        | (no vendor ref yet)    | WARN-only  |
///
/// New arch entries MUST be sourced from a published vendor model's
/// `tokenizer_config.json` and copied verbatim — never synthesized.
pub fn arch_default_chat_template(arch: &str) -> Option<&'static str> {
    match arch {
        "qwen35" | "qwen35moe" => Some(QWEN3_CHATML),
        "deepseek4" => Some(DEEPSEEK_V4_FLASH_0731),
        // Other arches: research pending — see arch-coverage table above.
        // Until we capture a vendor reference, we return None and let
        // the caller WARN. No synthesized templates per
        // `feedback_prove_in_code.md` + `feedback_dont_guess.md`.
        _ => None,
    }
}

/// `{% generation %}` blocks only mark assistant text for training masks. They
/// print their contents, as `{% if true %}` does.
pub(crate) fn without_generation_marks(template: &str) -> std::borrow::Cow<'_, str> {
    static MARK: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\{%([-+]?)\s*(end)?generation\s*([-+]?)%\}").expect("valid pattern")
    });
    MARK.replace_all(template, |mark: &regex::Captures| {
        let block = if mark.get(2).is_some() { "endif" } else { "if true" };
        format!("{{%{} {block} {}%}}", &mark[1], &mark[3])
    })
}

/// The template to serve a model with: the file's own when it works, otherwise
/// the family's, with one line that says why. A model never stops for its
/// template. `None` for families whose chat encoding is built in.
pub fn serving_chat_template(
    arch: &str,
    embedded: Option<&str>,
) -> Option<(String, Option<String>)> {
    let family = match arch {
        "gemma4" => GEMMA4,
        "qwen35" | "qwen35moe" => QWEN3_CHATML,
        _ => return None,
    };
    let problem = match embedded {
        None => "the file has no chat template".to_owned(),
        Some(template) => {
            let template = without_generation_marks(template);
            match validate_tool_chat_template(arch, &template).and_then(|()| {
                minijinja::Environment::new()
                    .template_from_str(&template)
                    .map(drop)
                    .map_err(|error| format!("it does not parse: {error}"))
            }) {
                Ok(()) => return Some((template.into_owned(), None)),
                Err(error) => format!("the file's chat template cannot be used ({error})"),
            }
        }
    };
    Some((
        family.to_owned(),
        Some(format!("{problem}; using the built-in {arch} template")),
    ))
}

/// Verify that a serving template matches the native tool surface wired for
/// an architecture. This is intentionally structural rather than hash-based:
/// compatible external GGUFs may carry a newer vendor template, but they must
/// not silently route Gemma through Qwen markers (or vice versa) while the
/// registered grammar and parser expect a different wire format.
pub fn validate_tool_chat_template(arch: &str, template: &str) -> Result<(), String> {
    let required: &[&str] = match arch {
        "gemma4" => &[
            "<|turn>model",
            "<|tool_call>",
            "call:",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
        ],
        "qwen35" | "qwen35moe" => &[
            "<|im_start|>",
            "<|im_end|>",
            "<tool_call>",
            "<function=",
            "</function>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ],
        _ => return Ok(()),
    };
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|marker| !template.contains(marker))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "it lacks the {arch} markers {}",
            missing.join(", ")
        ))
    }
}
