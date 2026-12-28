//! Per-model boundary-marker + tool-call registration (ADR-005 Decision #21,
//! Decision #6).
//!
//! Each supported model family registers the literal text markers its chat
//! template emits for:
//!   - **Reasoning boundaries** — open/close marker pair that delimits
//!     pre-answer reasoning traces. Tokens between the open and close markers
//!     go into `message.reasoning_content`; the rest goes into
//!     `message.content`. Streaming splits into `delta.reasoning_content`
//!     vs `delta.content` the same way. Per-family marker shapes vary:
//!     Qwen 3.5/3.6 emits the standard `<think>` / `</think>` HF convention;
//!     Gemma 4 emits its `<|channel>` / `<channel|>` channel-block convention
//!     (matches the chat-template `strip_thinking` macro and the
//!     tokenizer_config `x-regex` that spans `<|channel>thought\n…<channel|>`).
//!   - **Tool-call boundaries** — markers delimiting a grammar-constrained
//!     JSON tool-call fragment. Applied by the engine in a later iter when
//!     the grammar sampler is wired into the decode loop.
//!
//! Per ADR-005 Phase 2 refinement (2026-04-23), this is **registration, not
//! parsing**: the open/close markers drive a lightweight state machine over
//! the accumulated decoded text; they don't mine partial JSON out of
//! malformed output. Grammar-constrained decoding (Decision #6) guarantees
//! the JSON is well-formed between the markers.
//!
//! Day-one registered models: `gemma4`, `qwen35` (Qwen 3.5 / 3.6 family).
//! Additional models are added by calling `register(...)` at process start
//! or by editing this file.
//!
//! # Per-model wrapper grammar (ADR-005 Phase 2a T1.8 Option B, Wave 2 W-4)
//!
//! `ModelRegistration::tool_call_gbnf` emits a GBNF string that physically
//! constrains the model to emit a valid wrapper + valid arguments for the
//! named function. The caller (handlers.rs `compile_tool_grammar`) parses the
//! GBNF string with `grammar::parser::parse` and attaches the result to
//! `SamplingParams.grammar`.
//!
//! WHY per-model wrapper grammars instead of plain JSON:
//!   - **Gemma 4** — the chat template's `tool_call` macro emits
//!     `call:NAME{key:<|"|>val<|"|>,...}`, NOT JSON. The `<|"|>` string-quote
//!     markers are Gemma-specific (see `models/gemma4/chat_template.jinja:113`).
//!     If the grammar constrained plain `{"key":"val"}` the model would fight
//!     the constraint and produce degenerate outputs; the constraint must match
//!     the template's expected emission exactly.
//!   - **Qwen 3.5/3.6** — the chat template's tool-call block emits
//!     `<function=NAME><parameter=key>val</parameter>...</function>` XML.
//!     Same reason: the constraint must match the template's emission shape.
//!   - Plain JSON constraints (via json_schema::schema_to_gbnf) are correct
//!     for `response_format=json_schema` where no per-model wrapper exists.
//!     Tool-call wrappers are necessarily per-model, and their inner value
//!     grammar must mirror the wrapper's own quoting convention (Gemma uses
//!     `<|"|>` string markers; Qwen XML wraps raw values).

#[path = "registry_dsml_string.rs"]
mod dsml_string;

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::serve::deepseek_encoding::DeepseekEncoding;

/// Boundary markers + optional preamble string for a single model family.
///
/// ~15-30 LOC per model per ADR-005 Decision #21's target. Co-located with
/// chat-template entries conceptually; each field is independently optional
/// so models that don't emit reasoning traces (most base models) can leave
/// them as `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRegistration {
    /// Opaque identifier for the model family. Matching is done against a
    /// prefix of the request's `model` id — e.g. an id like
    /// `gemma-4-26B-A4B-it-ara-abliterated-dwq` matches the `gemma4`
    /// registration via the `matches` function below.
    pub family: &'static str,

    /// Comma-separated substrings of the model id. Any match on a
    /// case-insensitive substring scan selects this registration. This is
    /// deliberately fuzzy — the set of exact model ids is unbounded, while
    /// the family identifier in ids (`gemma4`, `qwen3.5`, etc.) is stable.
    pub id_substrings: &'static [&'static str],

    /// Opening marker for a reasoning span. `None` = this model doesn't
    /// emit reasoning traces.
    pub reasoning_open: Option<&'static str>,
    /// Closing marker for a reasoning span. `None` = no reasoning.
    pub reasoning_close: Option<&'static str>,

    /// Opening marker for a tool-call block. `None` = no tool calls.
    ///
    /// # Marker-shape contract (ADR-005 Wave-2.5 D1 — Option B architecture)
    ///
    /// `tool_open` and `tool_close` MUST be byte sequences that the
    /// tokenizer's **special tokens** decode to.  They are NOT arbitrary
    /// strings — the engine feeds raw decoded bytes to `ToolCallSplitter`,
    /// which scans for these exact byte sequences to detect the open/close
    /// boundary.  If a marker string is set to something the tokenizer never
    /// emits as a special-token sequence, the splitter will never fire.
    ///
    /// Authoritative references:
    /// - **Gemma 4**: `tokenizer_config.json` declares `stc_token` (start of
    ///   tool call) = `<|tool_call>` and the paired close token
    ///   `<tool_call|>`.  These are the byte strings the model emits when
    ///   invoking a tool.  Confirmed from chat_template.jinja lines 192/203:
    ///   `{{- '<|tool_call>call:...<tool_call|>' }}`.
    /// - **Qwen 3.5/3.6**: token ids 248058 (`<tool_call>`) and 248059
    ///   (`</tool_call>`).  The chat_template emits
    ///   `<tool_call>\n<function=NAME>…</function>\n</tool_call>` so the
    ///   outer `<tool_call>` / `</tool_call>` pair are the registered markers.
    ///
    /// WHY this matters: using the *prompt-side* thinking-mode hint (`<|think|>`)
    /// instead of the *runtime-emission* boundary (`<|channel>`) caused the
    /// reasoning splitter to be permanently dead for Gemma 4 until iter B-2
    /// corrected the registration.  Any future model addition must audit the
    /// tokenizer_config and chat_template before setting these fields.
    pub tool_open: Option<&'static str>,
    /// Closing marker for a tool-call block. `None` = no tool calls.
    /// See `tool_open` for the marker-shape contract.
    pub tool_close: Option<&'static str>,

    /// Optional free-text preamble injected before the chat history when
    /// tools are present. Gives the model a hint like
    /// `"You have access to the following tools: ..."`. `None` = no preamble.
    pub tool_preamble: Option<&'static str>,
}

impl ModelRegistration {
    /// Does this registration match the supplied model id?
    /// Case-insensitive substring scan over `id_substrings`.
    pub fn matches(&self, model_id: &str) -> bool {
        let lower = model_id.to_ascii_lowercase();
        // The 0731 needles are prefixes of the 1017 ids. Fail closed even
        // if a caller checks the 0731 registration directly or out of order.
        if matches!(self.family, "deepseek4" | "deepseek41") {
            // A context suffix such as "DeepSeek-V4-128K" is not V4.1.
            let is_v41 = DEEPSEEK41.id_substrings.iter().any(|needle| {
                if !needle.ends_with("-1") && !needle.ends_with("_1") && !needle.ends_with(" 1") {
                    return lower.contains(*needle);
                }
                lower.match_indices(*needle).any(|(start, matched)| {
                    !lower
                        .as_bytes()
                        .get(start + matched.len())
                        .is_some_and(u8::is_ascii_digit)
                })
            });
            if self.family == "deepseek41" {
                return is_v41;
            }
            if is_v41 {
                return false;
            }
        }
        self.id_substrings
            .iter()
            .any(|s| lower.contains(&s.to_ascii_lowercase()))
    }

    pub(super) fn deepseek_encoding(&self) -> Option<DeepseekEncoding> {
        DeepseekEncoding::for_architecture(self.family)
    }

    /// Returns `true` if this registration has a usable reasoning span.
    pub fn has_reasoning(&self) -> bool {
        self.reasoning_open.is_some() && self.reasoning_close.is_some()
    }

    /// Returns `true` if this registration has a usable tool-call span.
    pub fn has_tools(&self) -> bool {
        self.tool_open.is_some() && self.tool_close.is_some()
    }

    /// Emit a GBNF string that physically constrains the model output to a
    /// well-formed tool-call wrapper for function `fn_name` with parameters
    /// matching `params_schema` (a JSON Schema object).
    ///
    /// `shape` selects the root rule's overall structure (Wave 2.7 W-η):
    ///
    ///   * `GrammarShape::SingleBody` — root accepts ONLY the body
    ///     (e.g. Gemma `call:NAME{...}`, Qwen `<function=NAME>...</function>`).
    ///     Open/close markers are NOT in the grammar; the caller relies on
    ///     `ToolCallSplitter` to swallow them and on `awaiting_trigger`-gated
    ///     lazy enforcement (`GrammarKind::ToolCallBodyAuto`) so the runtime
    ///     only kicks in after the open marker is observed.  Pre-W-η
    ///     behaviour, preserved for forward-looking AUTO support.
    ///
    ///   * `GrammarShape::OneOrMoreCalls { parallel }` — root accepts the
    ///     FULL CALL: `marker_open + body + marker_close` (Gemma 4),
    ///     `\n<tool_call>\n<function=NAME>\n...\n</function>\n</tool_call>`
    ///     (Qwen 3.5/3.6), with `min_calls = 1` so at least one call is
    ///     produced.  When `parallel = true`, the root accepts repetition
    ///     (Gemma: bare `(call)+`; Qwen: `call ("\n" call)*`).  Used by
    ///     `compile_tool_grammar` for `tool_choice = required / function`
    ///     paired with `GrammarKind::ToolCallBodyRequired` for eager
    ///     enforcement from token 0.  Mirrors the peer's
    ///     `p.repeat(call, min=1, max=parallel?-1:1)`.
    ///
    /// Returns `Err(String)` when the family is unknown or when `params_schema`
    /// contains a feature the per-model emitter doesn't support yet. The error
    /// string is forwarded as a 400 `grammar_error` to the caller.
    ///
    /// WHY the return type is `String` (not `Grammar`):
    /// registry.rs intentionally has no dependency on `grammar::parser` to
    /// keep the module's concern narrow (marker registration + body parsing).
    /// The caller in handlers.rs already imports the grammar module and calls
    /// `grammar::parser::parse` on the returned string — the same pattern used
    /// by `compile_response_format`.
    pub fn tool_call_gbnf(
        &self,
        fn_name: &str,
        params_schema: &serde_json::Value,
        shape: GrammarShape,
    ) -> Result<String, String> {
        let variants =
            crate::serve::api::grammar::json_schema::normalize_schema_variants(params_schema)
                .map_err(|error| error.to_string())?;
        let mut grammars = Vec::with_capacity(variants.len());
        for variant in variants {
            if self.family != "qwen3vl" {
                validate_native_tool_schema_compat(&variant, "")?;
            }
            let grammar = match (self.family, self.deepseek_encoding()) {
                ("gemma4", _) => gemma4_tool_call_gbnf(fn_name, &variant, shape)
                    .map_err(|error| error.to_string())?,
                ("qwen35", _) => qwen35_tool_call_gbnf(fn_name, &variant, shape)
                    .map_err(|error| error.to_string())?,
                ("qwen3vl", _) => qwen3vl_tool_call_gbnf(fn_name, &variant, shape)?,
                (_, Some(encoding)) => deepseek4_tool_call_gbnf(encoding, fn_name, &variant, shape)
                    .map_err(|error| error.to_string())?,
                (other, None) => {
                    return Err(format!(
                        "tool_call_gbnf: no per-model grammar emitter for family '{}'",
                        other
                    ))
                }
            };
            grammars.push(grammar);
        }
        combine_schema_variant_grammars(grammars)
    }

    /// Per-family separator that appears between calls 2+ in a parallel
    /// tool-call sequence.  Returned for the multi-function combiner case
    /// (`combine_function_grammars`) so the alternated-across-functions
    /// repetition uses the family-correct chat-template form.
    ///
    /// * Gemma 4: empty string — chat_template.jinja:189-205 emits calls
    ///   back-to-back with no separator (`<|tool_call>...<tool_call|>`
    ///   immediately followed by the next call's `<|tool_call>`).
    /// * Qwen 3.5/3.6: `"\n"` — tokenizer_config.json:285+ chat_template's
    ///   loop "else" branch prepends `\n` to calls 2+.
    /// * Unknown families: empty string (no separator) is the safe
    ///   default; the per-family emitter rejects unknown families before
    ///   this method is called from `combine_function_grammars`.
    pub fn parallel_call_separator(&self) -> &'static str {
        match self.family {
            "gemma4" => "",
            "qwen35" => "\n",
            "qwen3vl" => "\n",
            "deepseek4" | "deepseek41" => "\n",
            _ => "",
        }
    }

    /// Wave 3.5 HIGH-1 — Auto-lazy multi-function parallel inter-call
    /// sequence.  Used by `combine_function_grammars` when wiring up
    /// `tool_choice = auto` with multiple registered functions and
    /// `parallel_tool_calls = true`.
    ///
    /// Unlike `parallel_call_separator()`, this string includes the
    /// **open marker** because the per-function alts under Auto-lazy
    /// are body-only (`OneOrMoreCallsBodyOnly { parallel: false }` =
    /// `body close`).  Inserting the open marker as part of the
    /// inter-call sequence reconstructs the correct chat-template
    /// emission shape WITHOUT requiring the FIRST open marker (which
    /// the splitter consumes via the awaiting_trigger gate before the
    /// grammar is engaged).
    ///
    /// * Gemma 4: `"<|tool_call>"` — no whitespace, just the open
    ///   marker (chat_template.jinja:189-205 emits calls back-to-back
    ///   with the next call's `<|tool_call>` immediately after the
    ///   previous `<tool_call|>`).
    /// * Qwen 3.5/3.6/3.8 and Qwen3-VL: `"\n<tool_call>"` — `\n`
    ///   separator + open marker.  Each per-fn body-only alt already
    ///   starts with the `\n` the template emits after `<tool_call>` and
    ///   ends with `\n</tool_call>`, so together they reproduce the
    ///   chat_template loop's `\n<tool_call>\n...\n</tool_call>` per-call
    ///   pattern byte-for-byte.
    /// * Unknown families: empty string (combiner rejects unknown
    ///   families before this method is called).
    pub fn auto_lazy_multi_fn_inter_call(&self) -> &'static str {
        match self.family {
            "gemma4" => "<|tool_call>",
            "qwen35" | "qwen3vl" => "\n<tool_call>",
            // DeepSeek puts multiple invokes inside one outer block. The
            // dedicated emitter carries that repetition; multi-function
            // combination uses a newline between body alternatives.
            "deepseek4" | "deepseek41" => "\n",
            _ => "",
        }
    }
}

fn validate_native_tool_schema_compat(
    schema: &serde_json::Value,
    path: &str,
) -> Result<(), String> {
    let Some(object) = schema.as_object() else {
        return Ok(());
    };
    for keyword in ["minProperties", "maxProperties", "prefixItems"] {
        if object.contains_key(keyword) {
            return Err(format!(
                "native tool wire cannot enforce JSON Schema assertion at {}/{}; use a response structured-output constraint or remove the assertion",
                if path.is_empty() { "" } else { path },
                keyword
            ));
        }
    }
    for container in ["properties", "$defs", "definitions"] {
        if let Some(children) = object.get(container).and_then(serde_json::Value::as_object) {
            for (name, child) in children {
                validate_native_tool_schema_compat(child, &format!("{path}/{container}/{name}"))?;
            }
        }
    }
    for keyword in ["items", "additionalProperties"] {
        if let Some(child) = object.get(keyword) {
            validate_native_tool_schema_compat(child, &format!("{path}/{keyword}"))?;
        }
    }
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(children) = object.get(keyword).and_then(serde_json::Value::as_array) {
            for (index, child) in children.iter().enumerate() {
                validate_native_tool_schema_compat(child, &format!("{path}/{keyword}/{index}"))?;
            }
        }
    }
    Ok(())
}

/// Root-rule shape selector for `tool_call_gbnf`.
///
/// Wave 2.7 W-η Q-A + Q-B: unified emitter API for the eager-grammar
/// (REQUIRED/Function) and forward-looking lazy-grammar (AUTO) paths.
///
/// See `ModelRegistration::tool_call_gbnf` for the per-variant semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarShape {
    /// Body-only root.  Open/close markers handled by the splitter; the
    /// runtime is expected to be `awaiting_trigger`-gated by the caller
    /// (`GrammarKind::ToolCallBodyAuto`).  Pre-Wave 2.7 behaviour.
    SingleBody,
    /// Full-call root (`marker_open + body + marker_close`, repeated
    /// `min=1`, `max=parallel?∞:1`).  Open/close markers ARE in the
    /// grammar; the runtime is expected to be EAGER from token 0
    /// (`GrammarKind::ToolCallBodyRequired`).
    ///
    /// `parallel = true` accepts repetition (Wave 2.7 W-η Q-B):
    ///   * Gemma 4: bare back-to-back `(call)+` (no separator —
    ///     chat_template.jinja:189-205 emits calls with no inter-call
    ///     bytes).
    ///   * Qwen 3.5/3.6: `call ("\n" call)*` (template separates calls
    ///     2+ with literal `\n`; tokenizer_config.json:285+).
    OneOrMoreCalls { parallel: bool },
    /// Wave 3.5 HIGH-1 — body-only multi-call root with the **first** open
    /// marker stripped.  Used exclusively by `tool_choice = auto` paired
    /// with `GrammarKind::ToolCallBodyAuto` (lazy / awaiting_trigger).
    ///
    /// Production-order rationale (audit
    /// /tmp/cfa-cfa-20260427-adr005-wave3/codex-review-last.txt divergence
    /// "W-B2 Auto lazy grammar production correctness"):  the engine's
    /// decode loop calls `runtime.accept_bytes(token_bytes)` on every
    /// sampled token BEFORE the splitter's marker boundary fires.  While
    /// `awaiting_trigger=true` (Auto-lazy), `accept_bytes` is a no-op.
    /// The splitter then sees the per-model open marker as a special
    /// single-token emission (see the marker-shape contract on
    /// `tool_open` / `tool_close` above), fires `ToolCallOpen`, and the
    /// engine calls `runtime.trigger()` flipping the gate false.  The
    /// FIRST open marker has already been consumed (as no-op) at this
    /// point — replaying it into the now-eager grammar would distort
    /// the byte stream.
    ///
    /// Required/Function uses `OneOrMoreCalls` because no splitter
    /// precedes the eager grammar; the marker IS part of the body
    /// grammar from byte 0.  Auto uses this variant because the FIRST
    /// open marker is consumed by the awaiting_trigger gate before the
    /// grammar is engaged.  Subsequent markers (close marker after this
    /// call's body, AND any inter-call open markers under
    /// `parallel = true`) ARE in the grammar — those bytes flow through
    /// `accept_bytes` while the runtime is eager.
    ///
    /// Concrete shape:
    ///   * `parallel = false`:
    ///       Gemma 4: `body close_marker`
    ///       Qwen 3.5/3.6/3.8: `\n body \n close_marker` (the template
    ///         emits `<tool_call>\n<function=...` and `</function>\n</tool_call>`;
    ///         only the open marker itself belongs to the trigger)
    ///   * `parallel = true`:
    ///       Gemma 4: `body close_marker ( open_marker body close_marker )*`
    ///       Qwen 3.5/3.6/3.8: `\n body \n close_marker ( \n open_marker \n body \n close_marker )*`
    ///
    /// Audit recommendation reference (research-report.md §Q1+§Q2): the
    /// canonical Wave 2.6 architecture is "grammar = body validator;
    /// splitter = boundary detector".  For Auto-lazy the FIRST marker is
    /// the splitter's responsibility (it's what triggers the grammar);
    /// thereafter the grammar accepts everything including any closing
    /// and re-opening markers.
    OneOrMoreCallsBodyOnly { parallel: bool },
}

// ---------------------------------------------------------------------------
// Built-in registrations (day-one models)
// ---------------------------------------------------------------------------

/// Gemma 4 (26B / A4B / variants). Uses `<|channel>` / `<channel|>` for
/// reasoning spans — the asymmetric channel-block convention emitted by the
/// model whenever it produces a thinking trace
/// (`<|channel>thought\n…<channel|>`; see `models/gemma-4-26B-A4B-it-ara-abliterated-dwq/chat_template.jinja:141-151`'s
/// `strip_thinking` macro and `tokenizer_config.json` `x-regex`
/// `\<\|channel\>thought\n(?P<thinking>.*?)\<channel\|\>`). Tool calling
/// uses the parallel `<|tool_call>` / `<tool_call|>` shape — note the
/// asymmetric pipe placement on both pairs (see chat_template lines 189-203).
///
/// **Marker shape audit (2026-04-26 W66 iter-133 Iter B-2):** the tool-call
/// pair was previously declared as `<tool_call>` / `</tool_call>` (the Qwen
/// convention). The gemma-4 GGUF chat template actually emits
/// `<|tool_call>call:NAME{...}<tool_call|>`, not `<tool_call>...</tool_call>`.
/// Real-model fixture `tests/fixtures/openwebui_multiturn/scenario2_tool_call_chunks.txt`
/// (W65 iter-133 Iter B) confirmed the literal mismatch. Iter B-2 fixed
/// the registration to match the in-template strings so the engine's
/// `ToolCallSplitter` actually detects what the model emits.
///
/// **Reasoning marker audit (2026-04-26 W67 iter-133 Iter D):** same
/// bug-class as the iter-B-2 tool-call fix. The reasoning pair was
/// previously declared as `<|think|>` / `</think|>` — both wrong. The
/// `<|think|>` literal is the system-block thinking-hint emitted only when
/// `enable_thinking=true` is passed to the chat template (chat_template:162);
/// it is not the runtime reasoning-emission boundary. The actual emission
/// pair (consulted authoritatively by `strip_thinking` and the
/// tokenizer_config `x-regex`) is `<|channel>` (open; aliased `soc_token`
/// in tokenizer_config:87) / `<channel|>` (close; aliased `eoc_token` in
/// tokenizer_config:8,28). This iter corrects the registration so the
/// engine's `ReasoningSplitter` detects what the model emits during decode
/// (any `<|channel>thought\n…<channel|>` block the model produces gets
/// routed to `delta.reasoning_content`). The `thought` channel label and
/// the whitespace after it are dropped, matching the tokenizer `x-regex`
/// capture `<|channel>thought\n(?P<thinking>.*?)<channel|>`; an empty
/// block therefore yields no `reasoning_content` at all.
pub const GEMMA4: ModelRegistration = ModelRegistration {
    family: "gemma4",
    id_substrings: &["gemma-4", "gemma4"],
    reasoning_open: Some("<|channel>"),
    reasoning_close: Some("<channel|>"),
    tool_open: Some("<|tool_call>"),
    tool_close: Some("<tool_call|>"),
    tool_preamble: None,
};

/// Qwen 3.5-family models, including Qwen3.6 and Qwen3.8 releases. Uses
/// `<think>` / `</think>` — the Qwen convention
/// (no pipe in the closer; distinct from Gemma's). Tool calling also uses
/// `<tool_call>` / `</tool_call>` (Qwen standard).
pub const QWEN35: ModelRegistration = ModelRegistration {
    family: "qwen35",
    id_substrings: &[
        "qwen3.5", "qwen3.6", "qwen3.8", "qwen35", "qwen36", "qwen38",
    ],
    reasoning_open: Some("<think>"),
    reasoning_close: Some("</think>"),
    tool_open: Some("<tool_call>"),
    tool_close: Some("</tool_call>"),
    tool_preamble: None,
};

/// Qwen3-VL uses the official Hermes-style JSON tool body rather than the
/// `<function=...>` body used by hf2q's Qwen 3.5/3.6 family. The outer marker
/// pair is shared, but keeping a distinct registration prevents silent wire
/// approximation between the model families.
pub const QWEN3VL: ModelRegistration = ModelRegistration {
    family: "qwen3vl",
    id_substrings: &["qwen3-vl", "qwen3_vl", "qwen3vl"],
    reasoning_open: None,
    reasoning_close: None,
    tool_open: Some("<tool_call>"),
    tool_close: Some("</tool_call>"),
    tool_preamble: None,
};

/// DeepSeek-V4.1-Flash-1017 emits spaced DSML, including the outer `calls` tag.
pub const DEEPSEEK41: ModelRegistration = ModelRegistration {
    family: "deepseek41",
    id_substrings: &[
        "deepseek-v4.1", "deepseek v4.1", "deepseek_v4.1", "deepseek4.1", "deepseekv4.1",
        "deepseek-v41", "deepseek v41", "deepseek_v41", "deepseek41", "deepseekv41",
        "deepseek-v4-1", "deepseek_v4_1", "deepseek v4 1", "deepseek4_1",
    ],
    reasoning_open: Some(crate::core::deepseek_v41_encoding::THINK_START),
    reasoning_close: Some(crate::core::deepseek_v41_encoding::THINK_END),
    tool_open: Some(DeepseekEncoding::V41Flash1017.tags().calls_open),
    tool_close: Some(DeepseekEncoding::V41Flash1017.tags().calls_close),
    tool_preamble: None,
};

/// DeepSeek-V4-Flash-0731. Tool calls use one outer DSML block containing
/// one or more invoke elements; the body parser therefore returns a vector
/// rather than assuming one marker pair equals one function call.
pub const DEEPSEEK4: ModelRegistration = ModelRegistration {
    family: "deepseek4",
    id_substrings: &["deepseek-v4", "deepseek v4", "deepseek4", "deepseek_v4"],
    reasoning_open: Some("<think>"),
    reasoning_close: Some("</think>"),
    tool_open: Some(DeepseekEncoding::V4Flash0731.tags().calls_open),
    tool_close: Some(DeepseekEncoding::V4Flash0731.tags().calls_close),
    tool_preamble: None,
};

/// First match wins. Match the specific V4.1 spelling before the V4 prefix.
pub const BUILTIN_REGISTRATIONS: &[ModelRegistration] =
    &[GEMMA4, QWEN3VL, QWEN35, DEEPSEEK41, DEEPSEEK4];

// ---------------------------------------------------------------------------
// Registry (process-global)
// ---------------------------------------------------------------------------

/// Dynamic registry, seeded with `BUILTIN_REGISTRATIONS` plus any runtime
/// additions via `register`.
static REGISTRY: OnceLock<std::sync::RwLock<Vec<ModelRegistration>>> = OnceLock::new();

fn reg() -> &'static std::sync::RwLock<Vec<ModelRegistration>> {
    REGISTRY.get_or_init(|| std::sync::RwLock::new(BUILTIN_REGISTRATIONS.to_vec()))
}

/// Find a registration matching `model_id`, or `None` if no family matches.
/// Matches on case-insensitive substring per `ModelRegistration::matches`.
pub fn find_for(model_id: &str) -> Option<ModelRegistration> {
    let guard = reg().read().unwrap();
    for r in guard.iter() {
        if r.matches(model_id) {
            return Some(r.clone());
        }
    }
    None
}

/// Resolve the registration for a loaded model from its GGUF
/// `general.architecture`, which is authoritative. Display names vary with
/// every fine-tune (for example "Gemma 4 26B A4B It Ara Abliterated" contains
/// neither `gemma-4` nor `gemma4`), so name matching via [`find_for`] is only a
/// fallback for models whose architecture is not a registered family.
pub fn find_for_architecture(architecture: &str) -> Option<ModelRegistration> {
    let family = match architecture {
        "qwen35" | "qwen35moe" => "qwen35",
        "qwen3vl" | "qwen3_vl" | "qwen3vlmoe" => "qwen3vl",
        other => other,
    };
    let guard = reg().read().unwrap();
    guard.iter().find(|r| r.family == family).cloned()
}

/// List all registered model families. Useful for `/v1/models` extension
/// fields + debug diagnostics.
pub fn list_families() -> Vec<String> {
    let guard = reg().read().unwrap();
    guard.iter().map(|r| r.family.to_string()).collect()
}

/// Register an additional model family at runtime (e.g. for downstream
/// applications embedding hf2q as a library). Later registrations take
/// precedence on overlapping substrings.
pub fn register(entry: ModelRegistration) {
    reg().write().unwrap().push(entry);
}

// ---------------------------------------------------------------------------
// Reasoning-boundary state machine (Decision #21)
// ---------------------------------------------------------------------------

/// Tracks position inside a reasoning span while decoded text accumulates.
/// Engine creates one per generation, feeds decoded fragments in, and gets
/// back per-fragment classification (`DeltaKind::Reasoning` or
/// `DeltaKind::Content`).
///
/// The state machine is simple: a single `in_reasoning` flag that flips on
/// `reasoning_open` and off on `reasoning_close`. Retain only an undecided
/// marker prefix or channel framing; ordinary text is visible immediately.
#[derive(Debug, Clone)]
pub struct ReasoningSplitter {
    open_marker: &'static str,
    close_marker: &'static str,
    /// Qwen and Gemma may transition directly from thinking into a native tool call
    /// without first emitting the close marker. Treat the tool opener as an
    /// implicit reasoning boundary, but preserve it for ToolCallSplitter.
    implicit_reasoning_close_marker: Option<&'static str>,
    /// Some native templates place a structural separator immediately after
    /// the reasoning close marker. That separator belongs to the wire
    /// protocol, not to OpenAI `content`.
    post_close_separator: &'static str,
    awaiting_post_close_separator: bool,
    /// Gemma 4 opens its reasoning channel as `<|channel>thought\n`. The
    /// channel name is protocol framing, not reasoning text: the tokenizer
    /// `x-regex` `<|channel>thought\n(?P<thinking>.*?)<channel|>` excludes
    /// it. Empty for families without a channel label.
    open_label: &'static str,
    open_label_state: OpenLabelState,
    in_reasoning: bool,
    /// Unresolved bytes for the current channel.
    tail_buf: String,
}

/// Progress through stripping [`ReasoningSplitter::open_label`] (plus the
/// whitespace after it) right after a reasoning open marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenLabelState {
    /// Not at a channel start.
    Idle,
    /// Just consumed the open marker; the label may still arrive.
    AwaitLabel,
    /// Label consumed; dropping the whitespace that follows it.
    StripWhitespace,
}

impl ReasoningSplitter {
    /// Build from a registration. If the registration has no reasoning
    /// markers, returns `None` — callers route all text to `Content`.
    ///
    /// Starts OUTSIDE reasoning. Engine paths must construct through
    /// [`make_reasoning_splitter`] instead so the ADR-005 iter-230
    /// forced-open seed is never dropped (grep-pinned by
    /// `iter230_b2_factory_only_construction`).
    pub fn from_registration(reg: &ModelRegistration) -> Option<Self> {
        Self::from_registration_forced(reg, false)
    }

    /// Build from a registration with an explicit initial reasoning
    /// state (ADR-005 iter-230 B). `forced_open = true` when the
    /// rendered prompt ends inside an open reasoning block (e.g. the
    /// Qwen 3.6 template seeds `<think>\n` at the end of the generation
    /// prompt with thinking on) — the completion then begins INSIDE
    /// reasoning and the model never re-emits the open marker, so an
    /// unseeded splitter would leak the whole reasoning span plus the
    /// close marker into `content`. A redundant model-emitted open
    /// marker while seeded open is reasoning TEXT (today's nested-open
    /// behavior), not swallowed.
    pub fn from_registration_forced(reg: &ModelRegistration, forced_open: bool) -> Option<Self> {
        let (open, close) = match (reg.reasoning_open, reg.reasoning_close) {
            (Some(o), Some(c)) if !o.is_empty() && !c.is_empty() => (o, c),
            _ => return None,
        };
        let implicit_reasoning_close_marker =
            matches!(reg.family, "qwen35" | "gemma4").then_some(reg.tool_open).flatten();
        Some(Self {
            open_marker: open,
            close_marker: close,
            implicit_reasoning_close_marker,
            post_close_separator: if close == "</think>" { "\n\n" } else { "" },
            awaiting_post_close_separator: false,
            open_label: if reg.family == "gemma4" {
                GEMMA4_CHANNEL_LABEL
            } else {
                ""
            },
            open_label_state: OpenLabelState::Idle,
            in_reasoning: forced_open,
            tail_buf: String::new(),
        })
    }

    /// Accept a fragment of decoded text. Returns a `Vec<(Slot, String)>`
    /// describing how the fragment should be routed. A fragment may produce
    /// multiple slots if a marker boundary falls inside it.
    ///
    /// Markers themselves are **swallowed** — they don't appear in either
    /// output slot. This matches the OpenAI-o1 convention: the user sees
    /// `reasoning_content` as clean text, `content` as clean text, and the
    /// marker delimiters are hidden.
    pub fn feed(&mut self, fragment: &str) -> Vec<(SplitSlot, String)> {
        let mut out: Vec<(SplitSlot, String)> = Vec::new();
        let scan = join_pending(&mut self.tail_buf, fragment);

        let mut scan_cursor = 0usize;
        let mut out_cursor = 0usize;

        loop {
            if self.awaiting_post_close_separator {
                let remainder = &scan[scan_cursor..];
                if remainder.len() < self.post_close_separator.len()
                    && self.post_close_separator.starts_with(remainder)
                {
                    self.tail_buf = scan[out_cursor..].to_string();
                    break;
                }
                if remainder.starts_with(self.post_close_separator) {
                    scan_cursor += self.post_close_separator.len();
                    out_cursor = scan_cursor;
                }
                self.awaiting_post_close_separator = false;
            }
            match self.open_label_state {
                OpenLabelState::Idle => {}
                OpenLabelState::AwaitLabel => {
                    let remainder = &scan[scan_cursor..];
                    let label = self.open_label;
                    // Hold back until the label (and the byte after it) is
                    // decidable; fragments may split `thought\n` anywhere.
                    if remainder.len() <= label.len() && label.starts_with(remainder) {
                        self.tail_buf = scan[out_cursor..].to_string();
                        break;
                    }
                    self.open_label_state = OpenLabelState::Idle;
                    if let Some(after) = remainder.strip_prefix(label) {
                        // Only a whole label word counts: `thought` followed
                        // by whitespace or a marker (`<channel|>`, `<|tool_call>`).
                        match after.chars().next() {
                            Some(c) if c.is_whitespace() => {
                                scan_cursor += label.len();
                                out_cursor = scan_cursor;
                                self.open_label_state = OpenLabelState::StripWhitespace;
                                continue;
                            }
                            Some('<') => {
                                scan_cursor += label.len();
                                out_cursor = scan_cursor;
                            }
                            _ => {}
                        }
                    }
                }
                OpenLabelState::StripWhitespace => {
                    let remainder = &scan[scan_cursor..];
                    let trimmed = remainder.trim_start();
                    scan_cursor += remainder.len() - trimmed.len();
                    out_cursor = scan_cursor;
                    if trimmed.is_empty() {
                        self.tail_buf.clear();
                        break;
                    }
                    self.open_label_state = OpenLabelState::Idle;
                }
            }
            let (active_marker, implicit_close) = if self.in_reasoning {
                let close = scan[scan_cursor..]
                    .find(self.close_marker)
                    .map(|offset| (offset, self.close_marker, false));
                let implicit = self.implicit_reasoning_close_marker.and_then(|marker| {
                    scan[scan_cursor..]
                        .find(marker)
                        .map(|offset| (offset, marker, true))
                });
                match (close, implicit) {
                    (Some(close), Some(implicit)) if implicit.0 < close.0 => {
                        (implicit.1, implicit.2)
                    }
                    (Some(close), _) => (close.1, close.2),
                    (None, Some(implicit)) => (implicit.1, implicit.2),
                    (None, None) => (self.close_marker, false),
                }
            } else {
                (self.open_marker, false)
            };
            match scan[scan_cursor..].find(active_marker) {
                Some(rel) => {
                    let marker_start = scan_cursor + rel;
                    // Emit text [out_cursor..marker_start] to the current slot.
                    let slot = if self.in_reasoning {
                        SplitSlot::Reasoning
                    } else {
                        SplitSlot::Content
                    };
                    if marker_start > out_cursor {
                        out.push((slot, scan[out_cursor..marker_start].to_string()));
                    }
                    // A Qwen or Gemma tool opener closes the reasoning channel
                    // implicitly, but it is input to the downstream tool
                    // splitter and therefore must not be swallowed here.
                    if implicit_close {
                        self.in_reasoning = false;
                        scan_cursor = marker_start;
                        out_cursor = marker_start;
                        continue;
                    }
                    // Flip state + skip past marker.
                    let closed_reasoning = self.in_reasoning;
                    self.in_reasoning = !self.in_reasoning;
                    scan_cursor = marker_start + active_marker.len();
                    out_cursor = scan_cursor;
                    self.awaiting_post_close_separator =
                        closed_reasoning && !self.post_close_separator.is_empty();
                    if !closed_reasoning && !self.open_label.is_empty() {
                        self.open_label_state = OpenLabelState::AwaitLabel;
                    }
                }
                None => {
                    let rest = &scan[scan_cursor..];
                    let mut keep = partial_marker(rest, active_marker);
                    let slot = if self.in_reasoning {
                        if let Some(marker) = self.implicit_reasoning_close_marker {
                            keep = keep.max(partial_marker(rest, marker));
                        }
                        SplitSlot::Reasoning
                    } else {
                        SplitSlot::Content
                    };
                    let end = scan.len() - keep;
                    if end > out_cursor {
                        out.push((slot, scan[out_cursor..end].to_string()));
                    }
                    self.tail_buf = scan[end..].to_string();
                    break;
                }
            }
        }
        out
    }

    /// Drain any buffered tail into an output slot at generation end. Called
    /// by the engine when decode finishes, so tail-stashed text isn't lost.
    pub fn finish(&mut self) -> Option<(SplitSlot, String)> {
        if self.awaiting_post_close_separator
            && self.post_close_separator.starts_with(&self.tail_buf)
        {
            self.tail_buf.clear();
            self.awaiting_post_close_separator = false;
        }
        if self.open_label_state == OpenLabelState::AwaitLabel
            && self.open_label.starts_with(self.tail_buf.as_str())
        {
            // Generation ended on (a prefix of) the bare channel label.
            self.tail_buf.clear();
        }
        self.open_label_state = OpenLabelState::Idle;
        if self.tail_buf.is_empty() {
            return None;
        }
        let slot = if self.in_reasoning {
            SplitSlot::Reasoning
        } else {
            SplitSlot::Content
        };
        let text = std::mem::take(&mut self.tail_buf);
        Some((slot, text))
    }

    pub fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }
}

/// Gemma 4 reasoning channel name (`<|channel>thought\n…<channel|>`).
const GEMMA4_CHANNEL_LABEL: &str = "thought";

/// Strip the Gemma 4 channel label that older hf2q builds left at the start
/// of `reasoning_content` (`"thought\n…"`, or the bare label for an empty
/// thought block). Only that exact shape is stripped: the splitter already
/// removes the label from new responses, so reasoning that merely begins
/// with the word "thought" must reach the template unchanged.
pub(crate) fn strip_gemma4_channel_label(reasoning: &str) -> &str {
    match reasoning.strip_prefix(GEMMA4_CHANNEL_LABEL) {
        Some(rest) if rest.is_empty() => rest,
        Some(rest) if rest.starts_with('\n') => rest.trim_start(),
        _ => reasoning,
    }
}

fn join_pending<'a>(tail: &'a mut String, fragment: &'a str) -> &'a str {
    if tail.is_empty() {
        return fragment;
    }
    tail.push_str(fragment);
    tail
}

/// Longest suffix that can still become a marker on the next token. Match
/// only proper prefixes, at UTF-8 boundaries, after any consumed delimiter.
pub(super) fn partial_marker(text: &str, marker: &str) -> usize {
    text.char_indices()
        .rev()
        .take_while(|&(i, _)| text.len() - i < marker.len())
        .filter(|&(i, _)| marker.starts_with(&text[i..]))
        .last()
        .map_or(0, |(i, _)| text.len() - i)
}

/// Which OpenAI delta slot a fragment belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitSlot {
    /// `delta.content` / `message.content`.
    Content,
    /// `delta.reasoning_content` / `message.reasoning_content`.
    Reasoning,
}

// ---------------------------------------------------------------------------
// Tool-call boundary state machine (Decision #21 sibling, iter-133 Iter B-2)
// ---------------------------------------------------------------------------

/// Output emitted by `ToolCallSplitter::feed`. The splitter classifies each
/// decoded fragment into one of:
///   - **`Content(text)`** — outside any tool-call span; route to
///     `delta.content` (or further classify via `ReasoningSplitter`).
///   - **`ToolCallOpen`** — a tool-call open marker has just been observed;
///     emitted exactly once per call. The producer should:
///       1. Synthesize a `tool_call_id` (`call_<rand>`).
///       2. Buffer subsequent `ToolCallText` fragments until `ToolCallClose`.
///   - **`ToolCallText(text)`** — accumulated raw text inside the open/close
///     markers (including the `call:NAME{...}` Gemma 4 syntax). The marker
///     literals themselves are swallowed; the text run is the model's verbatim
///     argument syntax.
///   - **`ToolCallClose`** — the close marker has been observed; the
///     accumulated tool-call body is complete and the producer can parse +
///     emit the structured `delta.tool_calls.function.{name,arguments}` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallEvent {
    Content(String),
    ToolCallOpen,
    ToolCallText(String),
    ToolCallClose,
}

/// Tracks position inside a tool-call span while decoded text accumulates.
/// Sibling to `ReasoningSplitter` — same tail-buffer pattern, same
/// boundary-marker semantics, different output enum because tool-call
/// downstream wiring (`GenerationEvent::ToolCallDelta`) carries more
/// structure than `Reasoning` vs `Content`.
///
/// **Marker shape (per-model registration, not parsing):** the splitter
/// detects the literal open/close markers from `ModelRegistration.tool_open`
/// / `tool_close` (e.g. Gemma 4: `<|tool_call>` / `<tool_call|>`; Qwen 3.5/3.6:
/// `<tool_call>` / `</tool_call>`). The text run between them — the `call:NAME{kv-list}`
/// Gemma syntax or the `<function=NAME><parameter=...>...</function>` Qwen
/// syntax — is parsed by a per-model parser at `ToolCallClose` emission, not
/// by this splitter.
///
/// **Composition with `ReasoningSplitter`:** the engine runs
/// `ReasoningSplitter` first (reasoning is always outside tool calls); the
/// `Content`-classified fragments then flow into `ToolCallSplitter`. The
/// same tail-buffer discipline guarantees markers spanning fragment
/// boundaries are still detected.
/// Per-family in-call resync markers. When `ToolCallSplitter::feed` sees
/// any of these literals while `in_tool_call=true`, the current call body
/// is aborted (synthetic `ToolCallClose` emitted with the partial body)
/// rather than absorbing the marker bytes into `ToolCallText`. iter-219c
/// 2026-05-01 — closes the iter-218 LIVE-bug class structurally at the
/// splitter level instead of relying on downstream defensive scrubbing.
///
/// Marker selection mirrors the registered family special-tokens that
/// MUST NOT appear inside a tool-call body per the chat-template
/// `tokenizer_config.json`'s regex: for Gemma 4, the call body is
/// `<\|tool_call>(.*?)<tool_call\|>` — anything else (channel / turn /
/// tool_response) is OUT-of-call. Seeing one of those mid-call indicates
/// the model went off-template and the call MUST be aborted defensively.
fn family_resync_markers(open_marker: &str) -> &'static [&'static str] {
    match open_marker {
        "<|tool_call>" => &[
            // Gemma 4 family.
            "<|tool_response>",
            "<tool_response|>",
            "<|channel>",
            "<channel|>",
            "<|turn>",
            "<turn|>",
        ],
        "<tool_call>" => &[
            // Qwen 3.5/3.6 family.
            "<think>", "</think>",
        ],
        _ => &[],
    }
}

/// Only the parameter terminator ends a DSML value. In particular, source
/// text (including JSON strings) may contain an entire calls closing tag.
/// Keep just the framing state here; the native parser validates the body.
#[derive(Debug, Clone, Copy)]
enum DsmlPhase {
    BetweenParameters,
    ParameterName,
    ParameterValue,
}

impl DsmlPhase {
    /// Return the outer close position or the end of unambiguous body text.
    fn scan(&mut self, encoding: DeepseekEncoding, text: &str) -> (usize, bool) {
        let tags = encoding.tags();
        let mut cursor = 0;
        loop {
            let rest = &text[cursor..];
            let (marker, next) = match self {
                Self::BetweenParameters => {
                    let Some((offset, _)) = rest.match_indices('<').find(|(offset, _)| {
                        let tail = &rest[*offset..];
                        tail.starts_with(tags.calls_close) || tail.starts_with(tags.parameter_prefix)
                    }) else {
                        let keep = partial_marker(rest, tags.calls_close)
                            .max(partial_marker(rest, tags.parameter_prefix));
                        return (text.len() - keep, false);
                    };
                    cursor += offset;
                    if rest[offset..].starts_with(tags.calls_close) {
                        return (cursor, true);
                    }
                    cursor += tags.parameter_prefix.len();
                    *self = Self::ParameterName;
                    continue;
                }
                Self::ParameterName => ("\" string=\"", Self::ParameterValue),
                Self::ParameterValue => (tags.parameter_close, Self::BetweenParameters),
            };
            let Some(offset) = rest.find(marker) else {
                return (text.len() - partial_marker(rest, marker), false);
            };
            cursor += offset + marker.len();
            *self = next;
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolCallSplitter {
    open_marker: &'static str,
    close_marker: &'static str,
    /// iter-219c (2026-05-01): markers that, when observed inside a
    /// tool-call body (`in_tool_call=true`), trigger a synthetic
    /// `ToolCallClose` (abort). Derived from `family_resync_markers` at
    /// construction.
    in_call_resync: &'static [&'static str],
    in_tool_call: bool,
    dsml: Option<(DeepseekEncoding, DsmlPhase)>,
    /// Only the unresolved prefix of a delimiter active in this phase.
    tail_buf: String,
}

impl ToolCallSplitter {
    /// Build from a registration. If the registration has no tool markers,
    /// returns `None` — callers route all text to `Content`.
    pub fn from_registration(reg: &ModelRegistration) -> Option<Self> {
        let (open, close) = match (reg.tool_open, reg.tool_close) {
            (Some(o), Some(c)) if !o.is_empty() && !c.is_empty() => (o, c),
            _ => return None,
        };
        let in_call_resync = family_resync_markers(open);
        let dsml = reg.deepseek_encoding().map(|e| (e, DsmlPhase::BetweenParameters));
        Some(Self {
            open_marker: open,
            close_marker: close,
            in_call_resync,
            in_tool_call: false,
            dsml,
            tail_buf: String::new(),
        })
    }

    /// Accept a fragment of decoded text. Returns a sequence of
    /// `ToolCallEvent`s describing how the fragment should be routed. A
    /// fragment may produce multiple events if a marker boundary falls
    /// inside it (e.g. `pre <|tool_call>call:f{}<tool_call|> post` →
    /// `[Content("pre "), ToolCallOpen, ToolCallText("call:f{}"),
    /// ToolCallClose, Content(" post")]`).
    ///
    /// Markers themselves are **swallowed** — they don't appear in any
    /// emitted text event. This matches the OpenAI spec: `delta.content`
    /// gets natural-language text only; `delta.tool_calls.function.{name,
    /// arguments}` gets the parsed call syntax (parsed by the engine after
    /// observing `ToolCallClose`).
    pub fn feed(&mut self, fragment: &str) -> Vec<ToolCallEvent> {
        let mut out: Vec<ToolCallEvent> = Vec::new();
        let scan = join_pending(&mut self.tail_buf, fragment);
        // Flash-1017's encoder supplies the two newlines before `calls` on
        // every render. They belong to the opener, not the echoed prose.
        let spaced_calls = matches!(self.dsml, Some((DeepseekEncoding::V41Flash1017, _)));

        let mut scan_cursor = 0usize;
        let mut out_cursor = 0usize;

        loop {
            // iter-219c (2026-05-01): in BOTH states, scan for the
            // active state-flip marker AND any stray family markers
            // that should be swallowed.
            //
            //   in_tool_call=true:
            //     - close_marker → state-flip (ToolCallClose)
            //     - resync markers (`<|tool_response>`, `<|channel>`, `<|turn>`)
            //       → state-flip (synthetic ToolCallClose, call aborted) +
            //       swallow the marker bytes
            //   in_tool_call=false:
            //     - open_marker → state-flip (ToolCallOpen)
            //     - close_marker (stray) → swallow (no event; just advance)
            //     - resync markers (stray) → swallow (no event; just advance)
            //
            // The "swallow stray" path keeps registered family markers
            // out of `delta.content` even when they appear in unexpected
            // positions (e.g. post-abort tail bytes after iter-219c
            // synthesizes a ToolCallClose). Without this, a `<tool_call|>`
            // following an aborted call would bleed into Content.
            #[derive(Clone, Copy)]
            enum Hit {
                StateFlip(&'static str),
                Swallow(&'static str),
            }
            let hit: Option<(usize, Hit)> = if let (true, Some((encoding, phase))) =
                (self.in_tool_call, &mut self.dsml)
            {
                let (consumed, closed) = phase.scan(*encoding, &scan[scan_cursor..]);
                scan_cursor += consumed;
                closed.then_some((0, Hit::StateFlip(self.close_marker)))
            } else if self.in_tool_call {
                let mut best: Option<(usize, Hit)> = scan[scan_cursor..]
                    .find(self.close_marker)
                    .map(|r| (r, Hit::StateFlip(self.close_marker)));
                for &resync in self.in_call_resync {
                    if let Some(r) = scan[scan_cursor..].find(resync) {
                        match best {
                            None => best = Some((r, Hit::StateFlip(resync))),
                            Some((b, _)) if r < b => best = Some((r, Hit::StateFlip(resync))),
                            _ => {}
                        }
                    }
                }
                best
            } else {
                let mut best: Option<(usize, Hit)> = scan[scan_cursor..]
                    .find(self.open_marker)
                    .map(|r| (r, Hit::StateFlip(self.open_marker)));
                // Stray close_marker outside a call → swallow.
                if let Some(r) = scan[scan_cursor..].find(self.close_marker) {
                    match best {
                        None => best = Some((r, Hit::Swallow(self.close_marker))),
                        Some((b, _)) if r < b => best = Some((r, Hit::Swallow(self.close_marker))),
                        _ => {}
                    }
                }
                // Stray in-call markers outside a call → swallow.
                for &resync in self.in_call_resync {
                    if let Some(r) = scan[scan_cursor..].find(resync) {
                        match best {
                            None => best = Some((r, Hit::Swallow(resync))),
                            Some((b, _)) if r < b => best = Some((r, Hit::Swallow(resync))),
                            _ => {}
                        }
                    }
                }
                best
            };
            match hit {
                Some((rel, kind)) => {
                    let marker_start = scan_cursor + rel;
                    let marker = match kind {
                        Hit::StateFlip(m) | Hit::Swallow(m) => m,
                    };
                    let mut text = &scan[out_cursor..marker_start];
                    if spaced_calls && !self.in_tool_call && matches!(kind, Hit::StateFlip(_)) {
                        text = text.strip_suffix("\n\n").unwrap_or(text);
                    }
                    if !text.is_empty() {
                        if self.in_tool_call {
                            out.push(ToolCallEvent::ToolCallText(text.to_owned()));
                        } else {
                            out.push(ToolCallEvent::Content(text.to_owned()));
                        }
                    }
                    match kind {
                        Hit::StateFlip(_) => {
                            // Emit the open/close synthetic event + flip state.
                            if self.in_tool_call {
                                out.push(ToolCallEvent::ToolCallClose);
                            } else {
                                out.push(ToolCallEvent::ToolCallOpen);
                            }
                            self.in_tool_call = !self.in_tool_call;
                        }
                        Hit::Swallow(_) => {
                            // Marker swallowed — no event, no state change.
                        }
                    }
                    scan_cursor = marker_start + marker.len();
                    out_cursor = scan_cursor;
                }
                None => {
                    let end = if self.in_tool_call && self.dsml.is_some() {
                        // DSML knows which delimiter can terminate this field.
                        scan_cursor
                    } else {
                        let rest = &scan[scan_cursor..];
                        let mut keep = partial_marker(rest, self.close_marker);
                        if !self.in_tool_call {
                            keep = keep.max(partial_marker(rest, self.open_marker));
                        }
                        for marker in self.in_call_resync {
                            keep = keep.max(partial_marker(rest, marker));
                        }
                        if spaced_calls && !self.in_tool_call {
                            // A separator can straddle pieces or be fused to
                            // prose. Retain at most two bytes before the tag.
                            let before = &rest[..rest.len() - keep];
                            if before.ends_with("\n\n") {
                                keep += 2;
                            } else if keep == 0 && before.ends_with('\n') {
                                keep += 1;
                            }
                        }
                        scan.len() - keep
                    };
                    if end > out_cursor {
                        let text = scan[out_cursor..end].to_string();
                        out.push(if self.in_tool_call {
                            ToolCallEvent::ToolCallText(text)
                        } else {
                            ToolCallEvent::Content(text)
                        });
                    }
                    self.tail_buf = scan[end..].to_string();
                    break;
                }
            }
        }
        out
    }

    /// An open call is truncated even when every body byte was already
    /// delivered by `feed`. Signal it once, with any undecided suffix.
    pub fn finish(&mut self) -> Option<ToolCallEvent> {
        if self.tail_buf.is_empty() && !self.in_tool_call {
            return None;
        }
        let text = std::mem::take(&mut self.tail_buf);
        if std::mem::take(&mut self.in_tool_call) {
            Some(ToolCallEvent::ToolCallText(text))
        } else {
            Some(ToolCallEvent::Content(text))
        }
    }

    pub fn in_tool_call(&self) -> bool {
        self.in_tool_call
    }
}

// ---------------------------------------------------------------------------
// Tool-call body parser (Gemma 4 + Qwen 3.5/3.6 syntaxes)
// ---------------------------------------------------------------------------

/// Parsed shape of a single tool-call body, ready to populate the
/// OpenAI `delta.tool_calls.function.{name, arguments}` chunk fields.
///
/// `arguments` is a JSON-encoded string per the OpenAI streaming spec —
/// clients accumulate it across deltas and `JSON.parse` at the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    /// JSON-encoded arguments (e.g. `{"location":"Paris"}`).
    pub arguments_json: String,
}

/// How Qwen's native top-level parameter wire should be interpreted.
///
/// Qwen emits declared strings as raw text but serializes non-strings as
/// compact JSON.  Bytes such as `true`, `42`, `{}`, or `[]` are therefore
/// ambiguous without the request schema; this request-owned map preserves the
/// declared OpenAI tool type through both unary and incremental SSE parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToolArgumentWireKind {
    RawString,
    Json,
    /// Untyped or mixed string/non-string schema.  Preserve the historical
    /// JSON-first/string-fallback interpretation because the native wire is
    /// not injective for this shape.
    Infer,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolArgumentWireKinds {
    functions: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<String, ToolArgumentWireKind>,
    >,
}

impl ToolArgumentWireKinds {
    pub fn kind_for(&self, function: &str, parameter: &str) -> Option<ToolArgumentWireKind> {
        self.functions
            .get(function)
            .and_then(|parameters| parameters.get(parameter))
            .copied()
    }

    pub fn function_count(&self) -> usize {
        self.functions.len()
    }
}

fn combine_wire_kinds<I>(kinds: I) -> ToolArgumentWireKind
where
    I: IntoIterator<Item = ToolArgumentWireKind>,
{
    let mut kinds = kinds.into_iter();
    let Some(first) = kinds.next() else {
        return ToolArgumentWireKind::Infer;
    };
    if kinds.all(|kind| kind == first) {
        first
    } else {
        ToolArgumentWireKind::Infer
    }
}

/// Classify the top-level value surface produced by Qwen's chat template.
/// Names never participate: only the JSON Schema controls interpretation.
pub fn qwen35_top_level_wire_kind(schema: &serde_json::Value) -> ToolArgumentWireKind {
    let Some(object) = schema.as_object() else {
        return ToolArgumentWireKind::Infer;
    };

    let mut constraints = Vec::new();
    if let Some(schema_type) = object.get("type") {
        let type_kind = |name: &str| match name {
            "string" => ToolArgumentWireKind::RawString,
            "integer" | "number" | "boolean" | "null" | "object" | "array" => {
                ToolArgumentWireKind::Json
            }
            _ => ToolArgumentWireKind::Infer,
        };
        match schema_type {
            serde_json::Value::String(name) => constraints.push(type_kind(name)),
            serde_json::Value::Array(names) => constraints.push(combine_wire_kinds(
                names
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(type_kind),
            )),
            _ => constraints.push(ToolArgumentWireKind::Infer),
        }
    }
    if let Some(values) = object.get("enum").and_then(serde_json::Value::as_array) {
        constraints.push(combine_wire_kinds(values.iter().map(|value| {
            if value.is_string() {
                ToolArgumentWireKind::RawString
            } else {
                ToolArgumentWireKind::Json
            }
        })));
    }
    if let Some(value) = object.get("const") {
        constraints.push(if value.is_string() {
            ToolArgumentWireKind::RawString
        } else {
            ToolArgumentWireKind::Json
        });
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(union).and_then(serde_json::Value::as_array) {
            constraints.push(combine_wire_kinds(
                branches.iter().map(qwen35_top_level_wire_kind),
            ));
        }
    }
    combine_wire_kinds(constraints)
}

/// Build the authoritative Qwen parameter map for one OpenAI tools request.
/// Duplicate function declarations are request errors. Even schemas that
/// collapse to the same wire kind can carry different enum/object/array
/// constraints, so accepting a duplicate would make executor identity
/// ambiguous.
pub fn qwen35_tool_argument_wire_kinds(
    tools: &[super::schema::Tool],
) -> Result<ToolArgumentWireKinds, String> {
    let mut functions = std::collections::BTreeMap::new();
    for tool in tools {
        let mut parameters = std::collections::BTreeMap::new();
        if let Some(properties) = tool
            .function
            .parameters
            .as_ref()
            .and_then(serde_json::Value::as_object)
            .and_then(|object| object.get("properties"))
            .and_then(serde_json::Value::as_object)
        {
            for (name, schema) in properties {
                parameters.insert(name.clone(), qwen35_top_level_wire_kind(schema));
            }
        }
        match functions.entry(tool.function.name.clone()) {
            std::collections::btree_map::Entry::Occupied(_) => {
                return Err(format!(
                    "duplicate tool '{}' is ambiguous",
                    tool.function.name
                ));
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(parameters);
            }
        }
    }
    Ok(ToolArgumentWireKinds { functions })
}

/// Text of one Qwen `<parameter=KEY>` value as the model wrote it.
///
/// The native template renders `<parameter=KEY>\nVALUE\n</parameter>`, so
/// exactly one leading and one trailing newline are wrapper bytes and are
/// removed when present. Every other byte — indentation, inner blank lines,
/// and a file's own trailing newline (`...}\n\n</parameter>`) — is argument
/// content. Unary and streaming parsers both decode through this helper.
pub fn qwen35_parameter_value_text(between_tags: &str) -> &str {
    let value = between_tags.strip_prefix('\n').unwrap_or(between_tags);
    value.strip_suffix('\n').unwrap_or(value)
}

/// Decode one Qwen top-level parameter using the request's authoritative
/// schema contract.  `None` keeps legacy direct callers compatible; `Some`
/// fails closed for an unknown function/key instead of guessing a type.
pub fn decode_qwen35_parameter_value(
    function: &str,
    parameter: &str,
    raw: &str,
    wire_kinds: Option<&ToolArgumentWireKinds>,
) -> Option<serde_json::Value> {
    let kind = match wire_kinds {
        Some(kinds) => kinds.kind_for(function, parameter)?,
        None => ToolArgumentWireKind::Infer,
    };
    match kind {
        ToolArgumentWireKind::RawString => Some(serde_json::Value::String(raw.to_string())),
        ToolArgumentWireKind::Json => serde_json::from_str(raw).ok(),
        ToolArgumentWireKind::Infer => Some(
            serde_json::from_str(raw)
                .unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
        ),
    }
}

/// Every registered in-call special-token marker across all supported
/// families. Mirrors `BUILTIN_REGISTRATIONS` and the `LEAK_MARKERS` array
/// in `tests/openwebui_multiturn.rs:115-138`. Used by the Auto-policy
/// content-fallback scrubber so a malformed-body emit cannot leak any of
/// these tokens into `delta.content`.
const ALL_FAMILY_LEAK_MARKERS: &[&str] = &[
    // Gemma 4 reasoning + tool + turn
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|turn>",
    "<turn|>",
    // Qwen 3.5 / 3.6 reasoning + tool
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    // DeepSeek-V4 DSML tool block + inner records
    DeepseekEncoding::V4Flash0731.tags().calls_open,
    DeepseekEncoding::V4Flash0731.tags().calls_close,
    DeepseekEncoding::V4Flash0731.tags().invoke_prefix,
    DeepseekEncoding::V4Flash0731.tags().invoke_close,
    DeepseekEncoding::V4Flash0731.tags().parameter_prefix,
    DeepseekEncoding::V4Flash0731.tags().parameter_close,
    DeepseekEncoding::V41Flash1017.tags().calls_open,
    DeepseekEncoding::V41Flash1017.tags().calls_close,
    DeepseekEncoding::V41Flash1017.tags().invoke_prefix,
    DeepseekEncoding::V41Flash1017.tags().invoke_close,
    DeepseekEncoding::V41Flash1017.tags().parameter_prefix,
    DeepseekEncoding::V41Flash1017.tags().parameter_close,
    crate::core::deepseek_v41_encoding::SYSTEM,
];

/// Scrub all registered family special-token markers from `body` so they
/// cannot leak into `delta.content` via the Auto-policy content-fallback
/// path (`emit_streaming_tool_call_close` on parse failure). Returns the
/// body with markers replaced by the empty string.
///
/// **iter-219b (2026-05-01)**: when the validity gate (`is_valid_tool_name`)
/// rejects a polluted tool-call name, `emit_streaming_tool_call_close`
/// under `ToolCallPolicy::Auto` falls back to emitting the raw body as
/// `Content`. Without scrubbing, the body's special-token literals
/// (e.g. `<|tool_response>` decoded from token id 50) reach the OpenAI
/// client verbatim — re-introducing the iter-217-class leak that the
/// `tests/openwebui_multiturn.rs::assert_no_leaked_special_tokens` gate is
/// supposed to make loud at LIVE-test time. Strip every registered
/// in-call marker so the fallback path stays content-correct regardless
/// of which family registered the request.
pub fn scrub_special_tokens(body: &str) -> String {
    let mut out = body.to_string();
    for m in ALL_FAMILY_LEAK_MARKERS {
        if out.contains(m) {
            out = out.replace(m, "");
        }
    }
    out
}

/// Validate an OpenAI-spec function name. Tool names are required to match
/// `^[a-zA-Z0-9_-]+$` per the OpenAI tool-spec — no special-token bytes,
/// no whitespace, no nested call/colon syntax.
///
/// **iter-219b (2026-05-01)**: this gate exists because the model can emit
/// known special-token literals (`<|tool_response>`, `<|channel>`, etc.)
/// MID-tool-call-body; the splitter — which only knows the tool-call
/// open/close marker pair — concatenates those literals into the body
/// buffer verbatim. Without name validation, `extract_gemma4_name_prefix`
/// (engine.rs) and `parse_gemma4_tool_call` / `parse_qwen35_tool_call`
/// below cheerfully return polluted names like
/// `get_current<|tool_response>call:get_current_weather` to the SSE
/// encoder, which proxies them straight to OpenAI clients as
/// `delta.tool_calls.function.name` — surfaced in iter-218 LIVE testing
/// as the malformed `get_currentcall:get_current_weather`. Returning
/// `None`/false from the validity check triggers the existing Auto-policy
/// content-fallback path, which is the OpenAI-spec-correct behavior for
/// an unparseable tool-call body.
pub fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Parse a tool-call body emitted between the open/close markers.
///
/// Day-one supports two per-family syntaxes:
///
/// * **Gemma 4** — `call:NAME{key1:<|"|>val1<|"|>,key2:<|"|>val2<|"|>}` (string
///   args wrapped in `<|"|>` quote-markers; numeric/boolean args bare). See
///   `models/gemma4/chat_template.jinja:113-200`.
/// * **Qwen 3.5/3.6** — `\n<function=NAME>\n<parameter=key>\nval\n</parameter>\n...\n</function>\n`.
///   See the Qwen 3.6 GGUF tokenizer_config.json `chat_template` field.
///
/// Returns `None` when the body is unparseable (logged at the call site so
/// the engine can degrade gracefully — emit a `Content(raw_body)` fragment
/// rather than a malformed tool-call delta).
pub fn parse_tool_call_body(reg: &ModelRegistration, body: &str) -> Option<ParsedToolCall> {
    parse_tool_call_body_with_wire_kinds(reg, body, None)
}

pub fn parse_tool_call_body_with_wire_kinds(
    reg: &ModelRegistration,
    body: &str,
    wire_kinds: Option<&ToolArgumentWireKinds>,
) -> Option<ParsedToolCall> {
    parse_tool_call_bodies_with_wire_kinds(reg, body, wire_kinds)?
        .into_iter()
        .next()
}

/// Parse all function calls represented by one registered outer tool block.
/// Gemma/Qwen marker pairs each contain one call; DeepSeek DSML deliberately
/// permits multiple invokes inside a single pair.
pub fn parse_tool_call_bodies(reg: &ModelRegistration, body: &str) -> Option<Vec<ParsedToolCall>> {
    parse_tool_call_bodies_with_wire_kinds(reg, body, None)
}

pub fn parse_tool_call_bodies_with_wire_kinds(
    reg: &ModelRegistration,
    body: &str,
    wire_kinds: Option<&ToolArgumentWireKinds>,
) -> Option<Vec<ParsedToolCall>> {
    match reg.family {
        "gemma4" => parse_gemma4_tool_call(body).map(|call| vec![call]),
        "qwen35" => parse_qwen35_tool_call_with_wire_kinds(body, wire_kinds).map(|call| vec![call]),
        "qwen3vl" => parse_qwen3vl_tool_call(body).map(|call| vec![call]),
        "deepseek4" => crate::core::deepseek_v4_encoding::parse_tool_calls_body(body)
            .ok()
            .map(|calls| {
                calls
                    .into_iter()
                    .map(|call| ParsedToolCall {
                        name: call.function.name,
                        arguments_json: call.function.arguments,
                    })
                    .collect()
            }),
        "deepseek41" => {
            let calls = crate::core::deepseek_v41_encoding::parse_tool_calls_body(body).ok()?;
            if calls.is_empty() {
                return None;
            }
            calls.into_iter().map(|call| {
                // The OpenAI surface does not support namespaces. Never
                // silently dispatch a qualified call as its bare name.
                (call.namespace.is_none() && is_valid_tool_name(&call.function.name))
                    .then_some(ParsedToolCall {
                        name: call.function.name,
                        arguments_json: call.function.arguments,
                    })
            }).collect()
        }
        _ => None,
    }
}

fn parse_qwen3vl_tool_call(body: &str) -> Option<ParsedToolCall> {
    let value: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
    let object = value.as_object()?;
    if object.len() != 2 {
        return None;
    }
    let name = object.get("name")?.as_str()?;
    if !is_valid_tool_name(name) {
        return None;
    }
    let arguments = object.get("arguments")?;
    let arguments = match arguments {
        serde_json::Value::Object(_) => arguments.clone(),
        serde_json::Value::String(source) => {
            let parsed: serde_json::Value = serde_json::from_str(source).ok()?;
            if !parsed.is_object() {
                return None;
            }
            parsed
        }
        _ => return None,
    };
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments_json: serde_json::to_string(&arguments).ok()?,
    })
}

/// Parse Gemma 4's `call:NAME{kv-list}` body. Whitespace-tolerant.
///
/// String values are wrapped in `<|"|>...<|"|>` markers (the Gemma quote
/// convention; see `models/gemma4/chat_template.jinja:113`). Bare values
/// (no surrounding quote-markers) are treated as JSON-literals (numbers,
/// booleans). Keys are bare identifiers.
fn parse_gemma4_tool_call(body: &str) -> Option<ParsedToolCall> {
    let body = body.trim();
    // Expect `call:NAME{...}`. The open marker has been swallowed by the
    // splitter; the close marker has too. So we start with `call:`.
    let rest = body.strip_prefix("call:")?;
    let brace_start = rest.find('{')?;
    let name = rest[..brace_start].trim().to_string();
    // iter-219b (2026-05-01): reject names that contain special-token
    // bytes the splitter couldn't trim (e.g. `<|tool_response>` emitted
    // mid-call). OpenAI spec requires `[a-zA-Z0-9_-]+`. Returning None
    // triggers the existing content-fallback path.
    if !is_valid_tool_name(&name) {
        return None;
    }
    // Match braces — body of args ends at the LAST `}` (Gemma can have
    // nested args via the `<|"|>` quote-markers, but the outer brace is
    // the call boundary).
    let after_open = &rest[brace_start + 1..];
    let close_idx = after_open.rfind('}')?;
    let kv_str = &after_open[..close_idx];

    // iter-231b: split on top-level commas (depth-aware — commas inside
    // nested `{...}`/`[...]` values do NOT split), then decode each value
    // recursively so structured arguments survive as JSON objects/arrays
    // in `arguments_json` instead of being mangled into string fields.
    let kvs = split_gemma4_top_level(kv_str);
    let mut args = serde_json::Map::new();
    for kv in kvs {
        let (k, v) = split_gemma4_kv_once(kv)?;
        let key = k.trim().to_string();
        if key.is_empty() {
            return None;
        }
        args.insert(key, gemma4_value_to_json(v.trim()));
    }
    let arguments_json = serde_json::to_string(&serde_json::Value::Object(args)).ok()?;
    Some(ParsedToolCall {
        name,
        arguments_json,
    })
}

/// Split a Gemma 4 kv-list / value-list on TOP-LEVEL commas — commas NOT
/// inside a `<|"|>...<|"|>` string-quote span AND not nested inside
/// `{...}`/`[...]` containers (iter-231b: the template's `format_argument`
/// macro renders structured arguments, so the parser must be
/// depth-aware; the pre-iter-231b string-only tracker mangled any nested
/// value containing a comma).
fn split_gemma4_top_level(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_str = false;
    let mut depth: usize = 0;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Detect `<|"|>` (5 bytes) at byte i (toggles string state).
        if bytes[i..].starts_with(b"<|\"|>") {
            in_str = !in_str;
            i += 5;
            continue;
        }
        if !in_str {
            match bytes[i] {
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Split a Gemma 4 kv pair on its TOP-LEVEL `:` — the first colon that is
/// neither inside a `<|"|>...<|"|>` string span nor inside nested
/// `{...}`/`[...]` containers.  (Keys are bare identifiers, but a naive
/// `split_once(':')` is still correct for them; this scanner exists so a
/// STRING value containing `:` — e.g. a URL — can never confuse the
/// boundary when the caller is reused on nested pairs whose values lead
/// with a container.)
fn split_gemma4_kv_once(s: &str) -> Option<(&str, &str)> {
    let mut in_str = false;
    let mut depth: usize = 0;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<|\"|>") {
            in_str = !in_str;
            i += 5;
            continue;
        }
        if !in_str {
            match bytes[i] {
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth = depth.saturating_sub(1),
                b':' if depth == 0 => return Some((&s[..i], &s[i + 1..])),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Recursively decode a Gemma 4 `format_argument`-rendered value into a
/// `serde_json::Value` (iter-231b).
///
///   * `<|"|>...<|"|>`            → `Value::String`
///   * `{k:v,...}`                → `Value::Object` (bare keys, recursive values)
///   * `[v,...]`                  → `Value::Array` (recursive items)
///   * integer / float / bool / null literals → corresponding `Value`
///   * anything else              → `Value::String` fallback (forward the
///     model's intent rather than dropping the field — pre-iter-231b
///     contract for bare unknown values).
fn gemma4_value_to_json(v: &str) -> serde_json::Value {
    let v = v.trim();
    if let Some(stripped) = v
        .strip_prefix("<|\"|>")
        .and_then(|s| s.strip_suffix("<|\"|>"))
    {
        return serde_json::Value::String(stripped.to_string());
    }
    if v.len() >= 2 && v.starts_with('{') && v.ends_with('}') {
        let inner = &v[1..v.len() - 1];
        let mut map = serde_json::Map::new();
        if !inner.trim().is_empty() {
            for kv in split_gemma4_top_level(inner) {
                match split_gemma4_kv_once(kv) {
                    Some((k, val)) => {
                        let key = k.trim();
                        if key.is_empty() {
                            return serde_json::Value::String(v.to_string());
                        }
                        map.insert(key.to_string(), gemma4_value_to_json(val));
                    }
                    // Malformed pair (no colon): preserve the raw text
                    // rather than dropping the field (fallback contract).
                    None => return serde_json::Value::String(v.to_string()),
                }
            }
        }
        return serde_json::Value::Object(map);
    }
    if v.len() >= 2 && v.starts_with('[') && v.ends_with(']') {
        let inner = &v[1..v.len() - 1];
        if inner.trim().is_empty() {
            return serde_json::Value::Array(Vec::new());
        }
        return serde_json::Value::Array(
            split_gemma4_top_level(inner)
                .into_iter()
                .map(gemma4_value_to_json)
                .collect(),
        );
    }
    if let Ok(num) = v.parse::<i64>() {
        return serde_json::Value::from(num);
    }
    if let Ok(num) = v.parse::<f64>() {
        return serde_json::Value::from(num);
    }
    match v {
        "true" => serde_json::Value::Bool(true),
        "false" => serde_json::Value::Bool(false),
        "null" => serde_json::Value::Null,
        // Fallback: treat unquoted bare-value as a string. Better to
        // forward the model's intent than to drop the field.
        _ => serde_json::Value::String(v.to_string()),
    }
}

/// Parse Qwen 3.5/3.6's `<function=NAME>\n<parameter=key>\nval\n</parameter>\n...\n</function>` body.
///
/// Whitespace-tolerant between blocks; `<parameter=key>...</parameter>`
/// blocks become args, with values decoded through
/// [`qwen35_parameter_value_text`] so argument whitespace survives.
fn parse_qwen35_tool_call(body: &str) -> Option<ParsedToolCall> {
    parse_qwen35_tool_call_with_wire_kinds(body, None)
}

fn parse_qwen35_tool_call_with_wire_kinds(
    body: &str,
    wire_kinds: Option<&ToolArgumentWireKinds>,
) -> Option<ParsedToolCall> {
    let body = body.trim();
    // Expect `<function=NAME>...</function>`.
    let after_func = body.strip_prefix("<function=")?;
    let name_end = after_func.find('>')?;
    let name = after_func[..name_end].trim().to_string();
    // iter-219b (2026-05-01): reject special-token-polluted names. See the
    // gemma4 sibling for the failure-mode rationale; same OpenAI-spec
    // identifier contract applies to qwen35's `<function=NAME>` extraction.
    if !is_valid_tool_name(&name) {
        return None;
    }
    let after_name_close = &after_func[name_end + 1..];
    let func_close = after_name_close.rfind("</function>")?;
    let inner = after_name_close[..func_close].trim();

    // Walk `<parameter=KEY>VAL</parameter>` blocks.
    let mut args = serde_json::Map::new();
    let mut cursor = 0usize;
    while cursor < inner.len() {
        let Some(rel_open) = inner[cursor..].find("<parameter=") else {
            break;
        };
        let p_open = cursor + rel_open;
        let key_start = p_open + "<parameter=".len();
        let Some(rel_gt) = inner[key_start..].find('>') else {
            break;
        };
        let key_end = key_start + rel_gt;
        let key = inner[key_start..key_end].trim().to_string();
        let val_start = key_end + 1;
        let Some(rel_close) = inner[val_start..].find("</parameter>") else {
            break;
        };
        let val_end = val_start + rel_close;
        let val_raw = qwen35_parameter_value_text(&inner[val_start..val_end]);
        let json_val = decode_qwen35_parameter_value(&name, &key, val_raw, wire_kinds)?;
        args.insert(key, json_val);
        cursor = val_end + "</parameter>".len();
    }
    let arguments_json = serde_json::to_string(&serde_json::Value::Object(args)).ok()?;
    Some(ParsedToolCall {
        name,
        arguments_json,
    })
}

// ---------------------------------------------------------------------------
// Reasoning-pair assembly (for non-streaming responses)
// ---------------------------------------------------------------------------

/// Helper: run a `ReasoningSplitter` over the full generated text and
/// return the two split strings. Used by the non-streaming path to populate
/// `message.content` + `message.reasoning_content` on the final response.
/// THE factory for engine-path `ReasoningSplitter` construction
/// (ADR-005 iter-230 B, gate-1 #10). Every generate/stream/embed path
/// builds its splitter here, passing the request's
/// `SamplingParams.reasoning_forced_open`, so a construction site can't
/// silently drop the forced-open seed. Direct
/// `ReasoningSplitter::from_registration*` calls outside registry.rs
/// are grep-pinned away by `iter230_b2_factory_only_construction`.
pub fn make_reasoning_splitter(
    reg: &ModelRegistration,
    forced_open: bool,
) -> Option<ReasoningSplitter> {
    ReasoningSplitter::from_registration_forced(reg, forced_open)
}

/// Does the rendered chat prompt end inside an OPEN reasoning block
/// (ADR-005 iter-230 B decision 1)?
///
/// Rule: the trimmed prompt ends with the registration's reasoning-open
/// marker. The chat template always appends the generation prompt AFTER
/// user content, so the tail is template-controlled — not client-
/// spoofable. Truth table (pinned in tests):
///   * qwen thinking-on  → ends `<think>`      → TRUE
///   * qwen thinking-off → ends `</think>` + ws → FALSE (suppressor)
///   * Gemma thinking-on → ends `<|turn>model`  → FALSE (model emits its
///     own open marker in the completion)
///   * Gemma thinking-on after a tool result → ends `<|channel>thought`
///     → TRUE
///   * Gemma thinking-off → ends `<channel|>`   → FALSE (closed seed)
pub fn prompt_seeds_reasoning_open(rendered: &str, reg: &ModelRegistration) -> bool {
    let mut rendered = rendered.trim_end();
    if reg.family == "gemma4" {
        rendered = rendered.strip_suffix(GEMMA4_CHANNEL_LABEL).unwrap_or(rendered);
    }
    match reg.reasoning_open {
        // Both sides trimmed: a marker may carry a trailing newline.
        Some(open) if !open.trim_end().is_empty() => rendered.ends_with(open.trim_end()),
        _ => false,
    }
}

pub fn split_full_output(reg: &ModelRegistration, full_text: &str) -> (String, Option<String>) {
    split_full_output_forced(reg, full_text, false)
}

/// `split_full_output` with the iter-230 forced-open seed. The
/// non-streaming assembly path passes the request's
/// `reasoning_forced_open` so a prompt-seeded reasoning span lands in
/// `reasoning_content` instead of leaking (with its close marker) into
/// `content`.
pub fn split_full_output_forced(
    reg: &ModelRegistration,
    full_text: &str,
    forced_open: bool,
) -> (String, Option<String>) {
    let mut splitter = match make_reasoning_splitter(reg, forced_open) {
        Some(s) => s,
        None => return (full_text.to_string(), None),
    };
    let mut content = String::new();
    let mut reasoning = String::new();
    for (slot, frag) in splitter.feed(full_text) {
        match slot {
            SplitSlot::Content => content.push_str(&frag),
            SplitSlot::Reasoning => reasoning.push_str(&frag),
        }
    }
    if let Some((slot, frag)) = splitter.finish() {
        match slot {
            SplitSlot::Content => content.push_str(&frag),
            SplitSlot::Reasoning => reasoning.push_str(&frag),
        }
    }
    (
        content,
        if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
    )
}

// ---------------------------------------------------------------------------
// Per-model GBNF emitters (T1.8 Option B, ADR-005 Wave 2 W-4)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Emitter error type (Wave 2.5 B1 / B3)
// ---------------------------------------------------------------------------

/// Structured error type returned by the per-model GBNF emitters.
///
/// The `Display` impl produces the human-readable 400-response message that
/// `handlers.rs::compile_tool_grammar` forwards to the API caller.  The
/// `tool_call_gbnf` public entry-point converts this to `String` so the
/// public API surface (`Result<String, String>`) is unchanged.
///
/// Variants:
/// - `TooManyRequiredKeys` — schema's `required` array exceeds the 12-key
///   cap; the O(2^N) permutation grammar would be unreasonably large.
/// - `UnsupportedSchemaFeature` — a nested schema uses a feature the
///   recursive compiler cannot enforce exactly (for example `not`,
///   tuple-form `items`, or depth > 32). The 400 names the feature and path.
///
/// # ADR-005 Wave-2.7 design note
/// The 12-key cap is shared with json_schema.rs. It bounds the exponential
/// subset grammar at 4096 states while admitting the nine-key r2c ReviewLens
/// contract.
///
/// # iter-231a/3.7 note
/// The wave-2.5 `UnsupportedSchema` variant (B3 — hard rejection of
/// `array`/`object` parameter types) is REMOVED: structured parameters
/// compile to recursive value rules (iter-231a permissive free-form,
/// iter-231b full-fidelity declared structure) instead of failing the
/// entire request with HTTP 400.  Deleted as a unit per the no-fallback
/// mantra — no call site may re-introduce a scalar-only gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitterError {
    /// `required` array length exceeds `MAX_REQUIRED_KEYS` (12).
    TooManyRequiredKeys { fn_name: String, count: usize },
    /// Nested schema feature the iter-231b recursive compiler cannot
    /// enforce — see variant docs above.
    UnsupportedSchemaFeature {
        fn_name: String,
        param_path: String,
        feature: String,
    },
}

/// Hard cap on the number of required keys for the permutation grammar.
/// Aligned with json_schema.rs ANY_ORDER_MAX_REQUIRED = 12 (ADR-052).
/// Larger schemas return `EmitterError::TooManyRequiredKeys`.
const MAX_REQUIRED_KEYS: usize = 12;

/// iter-231b — recursion depth cap for nested parameter schemas.  JSON
/// Schema cannot self-reference without `$ref` (rejected as an
/// unsupported feature), so nesting is finite; this cap bounds the
/// emitted grammar size against pathological deep schemas.
const MAX_NESTED_DEPTH: usize = 32;

/// iter-231b — property-count cap per nested object, mirroring
/// json_schema.rs's 32-property bound (its `build_unified_inner` has the
/// same shape).  Larger objects return
/// `EmitterError::UnsupportedSchemaFeature`.
const MAX_NESTED_PROPERTIES: usize = 32;

fn combine_schema_variant_grammars(grammars: Vec<String>) -> Result<String, String> {
    if grammars.len() == 1 {
        return Ok(grammars.into_iter().next().expect("one grammar"));
    }
    use crate::serve::api::grammar::{parser::parse_generated, rename_rules, serialize};

    let mut roots = Vec::with_capacity(grammars.len());
    let mut bodies = String::new();
    for (index, source) in grammars.iter().enumerate() {
        let parsed = parse_generated(source)
            .map_err(|error| format!("schema variant {index} grammar failed to parse: {error}"))?;
        let renamed = rename_rules(&parsed, |name| format!("variant-{index}-{name}"));
        roots.push(format!("variant-{index}-root"));
        bodies.push_str(&serialize(&renamed));
    }
    let combined = format!("root ::= {}\n{}", roots.join(" | "), bodies);
    parse_generated(&combined)
        .map_err(|error| format!("combined schema variants failed to parse: {error}"))?;
    Ok(combined)
}

/// JSON object keys are strings by construction.  OpenCode plugin tools built
/// from a Zod `record(string, unknown)` nevertheless emit the redundant JSON
/// Schema keyword `propertyNames: {"type":"string"}`.  Treat only the
/// semantically-unconstrained forms as no-ops; a pattern/enum/length-constrained
/// key schema still fails closed because the wildcard object-key grammar cannot
/// enforce it.
fn validate_unconstrained_property_names(
    fn_name: &str,
    path: &str,
    schema: Option<&serde_json::Value>,
) -> Result<(), EmitterError> {
    let Some(schema) = schema else {
        return Ok(());
    };
    let unconstrained = match schema {
        serde_json::Value::Bool(true) => true,
        serde_json::Value::Object(obj) if obj.is_empty() => true,
        serde_json::Value::Object(obj) => {
            obj.len() == 1
                && matches!(obj.get("type"), Some(serde_json::Value::String(kind)) if kind == "string")
        }
        _ => false,
    };
    if unconstrained {
        return Ok(());
    }
    Err(EmitterError::UnsupportedSchemaFeature {
        fn_name: fn_name.to_string(),
        param_path: path.to_string(),
        feature: "constrained propertyNames".to_string(),
    })
}

impl std::fmt::Display for EmitterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmitterError::TooManyRequiredKeys { fn_name, count } => write!(
                f,
                "function '{}' has {} required parameters; ADR-005 wave-2.7 \
                 limits required keys to {} (SOTA bound: O(2^N) permutation \
                 grammar, 256 rules worst-case); reduce the required set or \
                 split the tool",
                fn_name, count, MAX_REQUIRED_KEYS
            ),
            EmitterError::UnsupportedSchemaFeature {
                fn_name,
                param_path,
                feature,
            } => write!(
                f,
                "function '{}' parameter '{}' uses unsupported schema feature \
                 '{}'; the iter-231b nested compiler supports scalars, enums, \
                 type-unions, anyOf/oneOf, object (properties/required<=8/\
                 additionalProperties) and array (single-schema items); \
                 rewrite the parameter schema or drop the feature",
                fn_name, param_path, feature
            ),
        }
    }
}

/// Escape a literal string for embedding in a GBNF rule — wraps in double
/// quotes and escapes special characters.  Mirrors
/// `grammar::json_schema::format_literal` without importing the grammar crate.
///
/// WHY inlined here: registry.rs has no grammar module dependency by design
/// (it's a registration + parsing module, not a grammar emission module).
/// Duplicating the trivial 10-line escape is preferable to introducing a
/// circular import path.
fn gbnf_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn gemma4_enum_wire(value: &serde_json::Value) -> Result<String, String> {
    match value {
        serde_json::Value::String(value) => Ok(format!("<|\"|>{value}<|\"|>")),
        serde_json::Value::Number(_) | serde_json::Value::Bool(_) | serde_json::Value::Null => {
            serde_json::to_string(value).map_err(|error| error.to_string())
        }
        serde_json::Value::Array(values) => Ok(format!(
            "[{}]",
            values
                .iter()
                .map(gemma4_enum_wire)
                .collect::<Result<Vec<_>, _>>()?
                .join(",")
        )),
        serde_json::Value::Object(values) => {
            let mut fields = Vec::with_capacity(values.len());
            for (name, value) in values {
                if name.is_empty()
                    || name.chars().any(|character| {
                        matches!(character, ',' | ':' | '{' | '}' | '[' | ']' | '<')
                    })
                {
                    return Err(format!(
                        "container enum has an unrepresentable Gemma key {name:?}"
                    ));
                }
                fields.push(format!("{name}:{}", gemma4_enum_wire(value)?));
            }
            Ok(format!("{{{}}}", fields.join(",")))
        }
    }
}

#[derive(Default)]
struct GemmaBareKeyTrie {
    terminal: bool,
    children: std::collections::BTreeMap<char, GemmaBareKeyTrie>,
}

fn gemma4_bare_key_excluding_gbnf(excluded: &[String]) -> Result<String, String> {
    let mut trie = GemmaBareKeyTrie::default();
    let mut total_characters = 0usize;
    for name in excluded {
        if name.is_empty()
            || name.chars().any(|character| {
                character.is_control()
                    || matches!(character, ',' | ':' | '{' | '}' | '[' | ']' | '<')
            })
        {
            return Err(format!(
                "declared property {name:?} cannot be represented as an exact Gemma bare key"
            ));
        }
        let characters = name.chars().count();
        total_characters = total_characters.saturating_add(characters);
        if characters > 256 || total_characters > 4096 {
            return Err(
                "declared property names exceed the exact Gemma wildcard exclusion budget (256 characters per key, 4096 total)"
                    .to_string(),
            );
        }
        let mut node = &mut trie;
        for character in name.chars() {
            node = node.children.entry(character).or_default();
        }
        node.terminal = true;
    }
    Ok(gemma4_bare_key_trie_body(&trie, true))
}

fn gemma4_bare_key_trie_body(node: &GemmaBareKeyTrie, root: bool) -> String {
    let mut alternatives = Vec::new();
    if !root && !node.terminal {
        alternatives.push(gbnf_literal(""));
    }
    for (character, child) in &node.children {
        alternatives.push(format!(
            "{} {}",
            gbnf_literal(&character.to_string()),
            gemma4_bare_key_trie_body(child, false)
        ));
    }
    let mut mismatch = String::from(r#"[^,:{}\[\]<"#);
    for character in node.children.keys() {
        match character {
            '[' | ']' | '-' | '\\' => {
                mismatch.push('\\');
                mismatch.push(*character);
            }
            _ => mismatch.push(*character),
        }
    }
    mismatch.push(']');
    alternatives.push(format!("{mismatch} gemma4-json-key*"));
    format!("( {} )", alternatives.join(" | "))
}

/// Map a JSON Schema type string to the GBNF value rule appropriate for
/// **Gemma 4's kv-list syntax**.
///
/// Gemma 4 string values use the `<|"|>...<|"|>` quote-marker convention
/// (see `models/gemma4/chat_template.jinja:113`): the model never emits a
/// plain JSON `"..."` string inside a tool call — it wraps every string arg
/// in `<|"|>` open + close tokens.  Non-string scalars (numbers, booleans,
/// null) are emitted bare (no JSON quotes) exactly as in standard JSON values.
///
/// WHY NOT reuse json_schema primitives here:
/// json_schema::schema_to_gbnf emits a grammar that matches `"quoted JSON
/// strings"` (double quotes with JSON escape sequences).  Gemma 4's template
/// never emits those — it always uses `<|"|>` markers — so reusing the JSON
/// string grammar would make valid Gemma 4 outputs fail the mask check.
///
/// iter-231a (B3 supersession): `array` and `object` types compile via the
/// iter-231b recursive nested-schema converter (`gemma4_nested_value_rule`).
/// The wave-2.5 B3 hard rejection (`EmitterError::UnsupportedSchema` →
/// HTTP 400) made every tools-bearing request fail against tool schemas
/// with free-form object parameters (MCP servers, nested schemas).
fn gemma4_value_gbnf(
    fn_name: &str,
    param_name: &str,
    schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
) -> Result<String, EmitterError> {
    if schema == &serde_json::Value::Bool(false) {
        return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
    }
    let obj = match schema.as_object() {
        Some(o) => o,
        None => {
            // Untyped / unknown → accept any Gemma value (string, bare
            // scalar, or structured kv-list value).
            return Ok(GEMMA4_TOP_ANY_VAL.to_string());
        }
    };

    for keyword in ["anyOf", "oneOf"] {
        if let Some(serde_json::Value::Array(branches)) = obj.get(keyword) {
            let mut alternatives = Vec::with_capacity(branches.len());
            for (index, branch) in branches.iter().enumerate() {
                alternatives.push(gemma4_value_gbnf(
                    fn_name,
                    &format!("{param_name}-{keyword}-{index}"),
                    branch,
                    rules,
                    rule_counter,
                )?);
            }
            return Ok(format!("( {} )", alternatives.join(" | ")));
        }
    }

    // Every finite value is rendered through Gemma's native recursive wire
    // syntax; filtering only strings would silently widen scalar/container
    // enums through the type fallback below.
    if let Some(serde_json::Value::Array(values)) = obj.get("enum") {
        if values.is_empty() {
            return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
        }
        let alts = values
            .iter()
            .map(|value| {
                gemma4_enum_wire(value)
                    .map(|wire| gbnf_literal(&wire))
                    .map_err(|feature| EmitterError::UnsupportedSchemaFeature {
                        fn_name: fn_name.to_string(),
                        param_path: param_name.to_string(),
                        feature,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(format!("( {} )", alts.join(" | ")));
    }

    let schema_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match schema_type {
        "string" => {
            // Gemma 4 string: `<|"|>` + zero-or-more non-marker chars + `<|"|>`.
            // We approximate "non-marker chars" as any char that is not the
            // start of the 5-byte `<|"|>` marker — in practice the grammar
            // sampler enforces this token-by-token; the grammar just needs to
            // be wide enough to accept valid outputs.
            //
            // Rule body: `"<|\"|>" gemma4-str-char* "<|\"|>"`
            // where gemma4-str-char matches any Unicode scalar that is not `<`
            // (the marker opening byte).  This is conservative but correct:
            // string values in Gemma 4 tool calls never contain `<` per the
            // chat template's jinja escape of `<` in string args.
            //
            // iter-231c: `pattern` replaces the generic char* body with the
            // compiled regex between the markers.
            match compile_string_assertion(
                fn_name,
                &format!("/{}", param_name),
                obj,
                crate::serve::api::grammar::regex_gbnf::Surface::GemmaMarkerString,
            )? {
                Some(body) => Ok(format!(
                    "{} {} {}",
                    gbnf_literal("<|\"|>"),
                    body,
                    gbnf_literal("<|\"|>")
                )),
                None => match bounded_string_body(obj, "gemma4-str-char", rules) {
                    Some(body) => Ok(format!(
                        "{} {} {}",
                        gbnf_literal("<|\"|>"),
                        body,
                        gbnf_literal("<|\"|>")
                    )),
                    None => Ok("gemma4-str-val".to_string()),
                },
            }
        }
        "integer" => Ok(
            compile_integer_assertion(fn_name, &format!("/{}", param_name), obj)?
                .unwrap_or_else(|| "gemma4-int-val".to_string()),
        ),
        "number" => Ok("gemma4-num-val".to_string()),
        "boolean" => Ok("gemma4-bool-val".to_string()),
        "null" => Ok("gemma4-null-val".to_string()),
        // iter-231b: structured types → full-fidelity recursive compiler.
        "array" | "object" => gemma4_nested_value_rule(
            fn_name,
            &format!("/{}", param_name),
            schema,
            rules,
            rule_counter,
            1,
        ),
        _ => {
            // Unrecognised type string — accept any value (conservative).
            Ok(GEMMA4_TOP_ANY_VAL.to_string())
        }
    }
}

/// Top-level value body for untyped / unknown-typed Gemma parameters:
/// the template's `format_argument` renders strings (`<|"|>…<|"|>`),
/// bare scalars, AND structured kv-list values, so all are accepted.
const GEMMA4_TOP_ANY_VAL: &str = "( gemma4-any-val | gemma4-json-obj | gemma4-json-arr )";

/// iter-231b — recursive nested-schema compiler for Gemma 4 tool
/// parameters (`format_argument` kv surface: strings `<|"|>…<|"|>`, bare
/// keys at every nesting level via `escape_keys=False`, comma-separated,
/// no whitespace).
///
/// Same contract as `qwen35_nested_value_rule` — constrain everything the
/// schema DECLARES, stay open where the schema is open:
///
///   * scalars / enums / type-unions / anyOf / oneOf — exact bodies.
///   * `object` with `properties` — declared keys with per-key value
///     grammars; `required` (≤12) enforced any-order via permutation;
///     optional keys follow in a Kleene suffix (top-level contract).
///     `additionalProperties:false` closes the key set; unset/true adds
///     a wildcard kv tail.
///   * `object`/`array` with NO declared shape → the permissive
///     recursive `gemma4-json-obj` / `gemma4-json-arr` rules.
///   * `array` with `items` → typed item grammar; absent → permissive.
///
/// Same `EmitterError::UnsupportedSchemaFeature` rejection set and the
/// same rejection-strength contract as the Qwen compiler (required keys
/// + closed objects are strictly enforced; open objects carry the
/// wildcard extra-kv caveat — see `qwen35_nested_value_rule`).
fn gemma4_nested_value_rule(
    fn_name: &str,
    path: &str,
    schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
) -> Result<String, EmitterError> {
    if depth > MAX_NESTED_DEPTH {
        return Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: format!("nesting depth > {}", MAX_NESTED_DEPTH),
        });
    }
    if schema == &serde_json::Value::Bool(false) {
        return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
    }
    let obj = match schema.as_object() {
        Some(o) => o,
        None => return Ok("gemma4-json-val".to_string()),
    };

    validate_unconstrained_property_names(fn_name, path, obj.get("propertyNames"))?;

    for feat in [
        "allOf",
        "$ref",
        "$defs",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "patternProperties",
        "contains",
    ] {
        if obj.contains_key(feat) {
            return Err(EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature: feat.to_string(),
            });
        }
    }

    for comb in ["anyOf", "oneOf"] {
        if let Some(serde_json::Value::Array(subs)) = obj.get(comb) {
            if subs.is_empty() {
                return Err(EmitterError::UnsupportedSchemaFeature {
                    fn_name: fn_name.to_string(),
                    param_path: path.to_string(),
                    feature: format!("empty {}", comb),
                });
            }
            let mut alts: Vec<String> = Vec::with_capacity(subs.len());
            for (i, s) in subs.iter().enumerate() {
                alts.push(gemma4_nested_value_rule(
                    fn_name,
                    &format!("{}/{}/{}", path, comb, i),
                    s,
                    rules,
                    rule_counter,
                    depth + 1,
                )?);
            }
            return Ok(format!("( {} )", alts.join(" | ")));
        }
    }

    // enum → exact native Gemma wire literals, including containers.
    if let Some(serde_json::Value::Array(values)) = obj.get("enum") {
        if values.is_empty() {
            return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
        }
        let alts = values
            .iter()
            .map(|value| {
                gemma4_enum_wire(value)
                    .map(|wire| gbnf_literal(&wire))
                    .map_err(|feature| EmitterError::UnsupportedSchemaFeature {
                        fn_name: fn_name.to_string(),
                        param_path: path.to_string(),
                        feature,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(format!("( {} )", alts.join(" | ")));
    }

    match obj.get("type") {
        None => Ok("gemma4-json-val".to_string()),
        Some(serde_json::Value::Array(types)) => {
            let mut alts: Vec<String> = Vec::with_capacity(types.len());
            for (i, t) in types.iter().enumerate() {
                let Some(tstr) = t.as_str() else {
                    return Err(EmitterError::UnsupportedSchemaFeature {
                        fn_name: fn_name.to_string(),
                        param_path: path.to_string(),
                        feature: "non-string type union entry".to_string(),
                    });
                };
                let mut stub = serde_json::Map::new();
                stub.insert("type".into(), serde_json::Value::String(tstr.into()));
                alts.push(gemma4_nested_value_rule(
                    fn_name,
                    &format!("{}/type/{}", path, i),
                    &serde_json::Value::Object(stub),
                    rules,
                    rule_counter,
                    depth + 1,
                )?);
            }
            Ok(format!("( {} )", alts.join(" | ")))
        }
        Some(serde_json::Value::String(t)) => match t.as_str() {
            "string" => {
                // iter-231c: `pattern` constrains the marker-string content.
                match compile_string_assertion(
                    fn_name,
                    path,
                    obj,
                    crate::serve::api::grammar::regex_gbnf::Surface::GemmaMarkerString,
                )? {
                    Some(body) => Ok(format!(
                        "{} {} {}",
                        gbnf_literal("<|\"|>"),
                        body,
                        gbnf_literal("<|\"|>")
                    )),
                    None => match bounded_string_body(obj, "gemma4-str-char", rules) {
                        Some(body) => Ok(format!(
                            "{} {} {}",
                            gbnf_literal("<|\"|>"),
                            body,
                            gbnf_literal("<|\"|>")
                        )),
                        None => Ok("gemma4-str-val".to_string()),
                    },
                }
            }
            "integer" => Ok(compile_integer_assertion(fn_name, path, obj)?
                .unwrap_or_else(|| "gemma4-int-val".to_string())),
            "number" => Ok("gemma4-num-val".to_string()),
            "boolean" => Ok("gemma4-bool-val".to_string()),
            "null" => Ok("gemma4-null-val".to_string()),
            "object" => gemma4_nested_object(fn_name, path, obj, rules, rule_counter, depth),
            "array" => gemma4_nested_array(fn_name, path, obj, rules, rule_counter, depth),
            other => Err(EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature: format!("type '{}'", other),
            }),
        },
        Some(_) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "non-string type".to_string(),
        }),
    }
}

/// iter-231b — nested `object` compiler (Gemma kv surface).  Keys are
/// BARE literals (the template invokes `format_argument` with
/// `escape_keys=False` recursively at every nesting level).
fn gemma4_nested_object(
    fn_name: &str,
    path: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
) -> Result<String, EmitterError> {
    let properties = obj.get("properties").and_then(|p| p.as_object());
    let additional_closed = matches!(
        obj.get("additionalProperties"),
        Some(serde_json::Value::Bool(false))
    );
    let additional_schema = obj.get("additionalProperties");

    let props = match properties {
        Some(p) if !p.is_empty() => p,
        _ => {
            if additional_closed {
                return Ok(r#""{" "}""#.to_string());
            }
            if additional_schema.is_some_and(serde_json::Value::is_object) {
                let value = gemma4_nested_value_rule(
                    fn_name,
                    &format!("{path}/additionalProperties"),
                    additional_schema.expect("present"),
                    rules,
                    rule_counter,
                    depth + 1,
                )?;
                return Ok(format!(
                    r#""{{" ( "}}" | gemma4-json-key ":" {value} ( "," gemma4-json-key ":" {value} )* "}}" )"#
                ));
            }
            return Ok("gemma4-json-obj".to_string());
        }
    };

    let required_set: std::collections::HashSet<&str> = obj
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    if required_set.len() > MAX_REQUIRED_KEYS {
        return Err(EmitterError::TooManyRequiredKeys {
            fn_name: format!("{} (nested {})", fn_name, path),
            count: required_set.len(),
        });
    }
    if props.len() > MAX_NESTED_PROPERTIES {
        return Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: format!("> {} properties", MAX_NESTED_PROPERTIES),
        });
    }

    let mut req_kv: Vec<String> = Vec::new();
    let mut opt_kv: Vec<String> = Vec::new();
    let mut sorted_keys: Vec<&String> = props.keys().collect();
    sorted_keys.sort();
    for key in sorted_keys {
        let val_body = gemma4_nested_value_rule(
            fn_name,
            &format!("{}/properties/{}", path, key),
            &props[key],
            rules,
            rule_counter,
            depth + 1,
        )?;
        *rule_counter += 1;
        let kv_name = format!("g4n-{}-kv", *rule_counter);
        rules.push((
            kv_name.clone(),
            format!("{} \":\" {}", gbnf_literal(key), val_body),
        ));
        if required_set.contains(key.as_str()) {
            req_kv.push(kv_name);
        } else {
            opt_kv.push(kv_name);
        }
    }

    // Wildcard kv for open objects: an exact key complement prevents a
    // declared optional key from bypassing its own value schema.
    let extra_kv: Option<String> = if additional_closed {
        None
    } else {
        let names = props.keys().cloned().collect::<Vec<_>>();
        let key_body = gemma4_bare_key_excluding_gbnf(&names).map_err(|feature| {
            EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature,
            }
        })?;
        let value_body = match additional_schema {
            Some(schema) => gemma4_nested_value_rule(
                fn_name,
                &format!("{path}/additionalProperties"),
                schema,
                rules,
                rule_counter,
                depth + 1,
            )?,
            None => "gemma4-json-val".to_string(),
        };
        *rule_counter += 1;
        let name = format!("g4n-{}-extra-kv", *rule_counter);
        rules.push((name.clone(), format!("{key_body} \":\" {value_body}")));
        Some(name)
    };

    build_nested_obj_body(
        "g4n",
        req_kv,
        opt_kv,
        extra_kv,
        r#"",""#,
        rules,
        rule_counter,
    )
    .map(|inner| format!(r#""{{" {} "}}""#, inner))
}

/// iter-231b — nested `array` compiler (Gemma kv surface).
fn gemma4_nested_array(
    fn_name: &str,
    path: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
) -> Result<String, EmitterError> {
    let min = obj
        .get("minItems")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let max = obj.get("maxItems").and_then(serde_json::Value::as_u64);
    match obj.get("items") {
        None if min == 0 && max.is_none() => Ok("gemma4-json-arr".to_string()),
        None => Ok(bounded_array_body(
            "gemma4-json-val",
            r#"",""#,
            min,
            max,
            rules,
        )),
        Some(serde_json::Value::Object(_)) | Some(serde_json::Value::Bool(_)) => {
            let item_rule = gemma4_nested_value_rule(
                fn_name,
                &format!("{}/items", path),
                obj.get("items").expect("items checked above"),
                rules,
                rule_counter,
                depth + 1,
            )?;
            Ok(bounded_array_body(&item_rule, r#"",""#, min, max, rules))
        }
        Some(serde_json::Value::Array(_)) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "tuple-form items".to_string(),
        }),
        Some(_) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "non-object items".to_string(),
        }),
    }
}

/// Emit a GBNF grammar string constraining output to Gemma 4's
/// `call:NAME{key:val,...}` tool-call wrapper for the given function and
/// parameters schema.
///
/// The Gemma 4 chat template's `tool_call` macro (jinja:113-200) emits:
///   `call:FUNCTION_NAME{param_name:<|"|>string_val<|"|>,count:42,...}`
///
/// So the grammar has three structural layers:
///   1. A fixed prefix: the literal `call:NAME{`
///   2. A kv-list body: comma-separated `KEY:VALUE` pairs (required in any
///      order; optional may appear after; duplicates structurally rejected by
///      the required-permutation grammar).
///   3. A fixed suffix: `}`
///
/// # Required parameter enforcement (Wave 2.5 B1)
///
/// If `params_schema` has a `required` array those keys are enforced via a
/// permutation grammar: required keys MUST all appear in any order; omitting
/// one causes the grammar stack to die.  Optional keys follow in a
/// Kleene-star suffix. Hard cap `MAX_REQUIRED_KEYS` (12) bounds O(2^N)
/// grammar blowup.
///
/// # Structured parameters (iter-231a, supersedes Wave 2.5 B3)
///
/// Parameters typed `array` or `object` compile to the permissive
/// recursive `gemma4-json-arr` / `gemma4-json-obj` rules — contents
/// unconstrained, structure constrained.  (Wave 2.5 B3 rejected these
/// with `EmitterError::UnsupportedSchema` → HTTP 400; that gate broke
/// every tool schema carrying free-form object params, e.g. MCP tools.)
fn gemma4_tool_call_gbnf(
    fn_name: &str,
    params_schema: &serde_json::Value,
    shape: GrammarShape,
) -> Result<String, EmitterError> {
    if let Some(obj) = params_schema.as_object() {
        validate_unconstrained_property_names(fn_name, "/", obj.get("propertyNames"))?;
    }
    let mut rules: Vec<(String, String)> = Vec::new();
    let mut rule_counter: u32 = 0;

    // Gemma 4 primitive rules (shared across all function grammars).
    //
    // String: `<|"|>` any-safe-char* `<|"|>`. Source-shaped tool arguments
    // routinely contain a bare `<` (`Vec<T>`, `Formatter<'_>`, comparisons),
    // so rejecting every `<` truncates otherwise valid calls at the sampler.
    // The staged alternatives below accept `<` and every partial delimiter
    // prefix while reserving only the exact five-byte `<|"|>` terminator.
    // A complete delimiter cannot be represented literally inside this
    // marker-string surface; that is a limitation of the model format itself.
    rules.push((
        "gemma4-str-char".to_string(),
        r##"[^<\\] | [\\] [^\x00-\x1F] | "<" [^|] | "<|" [^"] | "<|\"" [^|] | "<|\"|" [^>]"##
            .to_string(),
    ));
    rules.push((
        "gemma4-str-val".to_string(),
        format!(
            "{} gemma4-str-char* {}",
            gbnf_literal("<|\"|>"),
            gbnf_literal("<|\"|>")
        ),
    ));
    rules.push((
        "gemma4-int-val".to_string(),
        r#""-"? ([0] | [1-9] [0-9]{0,15})"#.to_string(),
    ));
    rules.push((
        "gemma4-num-val".to_string(),
        r#""-"? ([0] | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,16})?"#
            .to_string(),
    ));
    rules.push((
        "gemma4-bool-val".to_string(),
        r#""true" | "false""#.to_string(),
    ));
    rules.push(("gemma4-null-val".to_string(), r#""null""#.to_string()));
    rules.push((
        "gemma4-any-val".to_string(),
        r#"gemma4-str-val | gemma4-num-val | gemma4-bool-val | gemma4-null-val"#.to_string(),
    ));

    // iter-231a (B3 supersession): permissive recursive kv-list rules for
    // `object` / `array` parameters.  The chat template's
    // `format_argument(value, escape_keys=False)` macro
    // (test_fixtures/gemma4-apex-embedded-chat-template.jinja:111-140,
    // invoked from :198 with `escape_keys=False` propagated recursively)
    // renders structured args as:
    //   * object  → `{key:val,...}`   — keys BARE at every nesting level
    //   * array   → `[val,...]`
    //   * string  → `<|"|>s<|"|>`     (= gemma4-str-val)
    //   * bool/num/null → bare        (= existing scalar rules)
    //
    // `gemma4-json-key` matches bare keys: any run of chars that cannot
    // collide with the kv-list structure (`,` `:` `{` `}` `[` `]`) or the
    // `<tool_call|>` close marker (`<`) — same conservative-charset
    // contract as `gemma4-str-char`.
    //
    // Same supersession rationale as the Qwen emitter: the grammar still
    // constrains call structure (function name, declared param keys,
    // kv-list layout, scalar types) but treats the CONTENTS of
    // object/array parameters as "any well-formed kv-list value", ending
    // the wave-2.5 `EmitterError::UnsupportedSchema` → HTTP 400 hard
    // failure on real-world tool schemas (MCP free-form objects).
    rules.push((
        "gemma4-json-key".to_string(),
        r#"[^,:{}\[\]<]+"#.to_string(),
    ));
    rules.push((
        "gemma4-json-obj".to_string(),
        r#""{" ("}" | gemma4-json-key ":" gemma4-json-val ("," gemma4-json-key ":" gemma4-json-val)* "}")"#.to_string(),
    ));
    rules.push((
        "gemma4-json-arr".to_string(),
        r#""[" ("]" | gemma4-json-val ("," gemma4-json-val)* "]")"#.to_string(),
    ));
    rules.push((
        "gemma4-json-val".to_string(),
        "gemma4-str-val | gemma4-num-val | gemma4-bool-val | gemma4-null-val | gemma4-json-obj | gemma4-json-arr".to_string(),
    ));

    // Extract `required` set (Wave 2.5 B1).
    let required_set: std::collections::HashSet<String> = params_schema
        .as_object()
        .and_then(|o| o.get("required"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    if required_set.len() > MAX_REQUIRED_KEYS {
        return Err(EmitterError::TooManyRequiredKeys {
            fn_name: fn_name.to_string(),
            count: required_set.len(),
        });
    }

    let properties = params_schema
        .as_object()
        .and_then(|o| o.get("properties"))
        .and_then(|p| p.as_object());

    let prefix_lit = gbnf_literal(&format!("call:{}", fn_name));
    let open_lit = gbnf_literal("{");
    let close_lit = gbnf_literal("}");
    let comma_lit = gbnf_literal(",");

    // Build the per-call body (shape-independent).  The `single_body`
    // string is the GBNF expression that matches exactly one Gemma 4
    // tool-call body (`call:NAME{kv-list}`), with no enclosing markers.
    // The shape selector below wraps it in either the body-only
    // (SingleBody) or marker-wrapped + repeat (OneOrMoreCalls) shape.
    let single_body: String = if let Some(props) = properties {
        if props.is_empty() {
            format!("{} {} {}", prefix_lit, open_lit, close_lit)
        } else {
            let mut required_kv_names: Vec<String> = Vec::new();
            let mut optional_kv_names: Vec<String> = Vec::new();
            let mut sorted_keys: Vec<&String> = props.keys().collect();
            sorted_keys.sort();
            for key in &sorted_keys {
                let val_schema = &props[*key];
                // iter-231a: array/object map to permissive json rules.
                let val_rule = gemma4_value_gbnf(
                    fn_name,
                    key.as_str(),
                    val_schema,
                    &mut rules,
                    &mut rule_counter,
                )?;
                let key_lit = gbnf_literal(key.as_str());
                let kv_body = format!("{} {} {}", key_lit, gbnf_literal(":"), val_rule);
                let kv_name = format!("gemma4-kv-{}", sanitize_rule_name_local(key));
                rules.push((kv_name.clone(), kv_body));
                if required_set.contains(*key) {
                    required_kv_names.push(kv_name);
                } else {
                    optional_kv_names.push(kv_name);
                }
            }

            // Build kv-list body.
            //
            // Case A (no required): pure Kleene-star over all kv items.
            // Case B (required):  permutation grammar for required keys,
            //   followed by optional Kleene-star for optional keys.
            //
            // WHY permutation for required: parse_gemma4_tool_call is
            // order-agnostic, so enforcing a fixed required order would reject
            // valid model outputs that sequence required keys differently.
            let kv_body_rule = if required_kv_names.is_empty() {
                // Case A.
                let all_names: Vec<String> = optional_kv_names.clone();
                let alts = all_names.join(" | ");
                let kv_item_rule = "gemma4-kv-item".to_string();
                rules.push((kv_item_rule.clone(), format!("( {} )", alts)));
                let kv_list_rule = "gemma4-kv-list".to_string();
                rules.push((
                    kv_list_rule.clone(),
                    format!("{} ( {} {} )*", kv_item_rule, comma_lit, kv_item_rule),
                ));
                kv_list_rule
            } else {
                // Case B.
                let req_top = build_gemma4_required_permutation(
                    fn_name,
                    &required_kv_names,
                    &comma_lit,
                    &mut rules,
                );
                if optional_kv_names.is_empty() {
                    req_top
                } else {
                    let alts = optional_kv_names.join(" | ");
                    let opt_item_rule = "gemma4-opt-item".to_string();
                    rules.push((opt_item_rule.clone(), format!("( {} )", alts)));
                    let kv_list_rule = "gemma4-kv-list".to_string();
                    rules.push((
                        kv_list_rule.clone(),
                        format!("{} ( {} {} )*", req_top, comma_lit, opt_item_rule),
                    ));
                    kv_list_rule
                }
            };

            format!("{} {} {} {}", prefix_lit, open_lit, kv_body_rule, close_lit)
        }
    } else {
        rules.push(("gemma4-any-kv-char".to_string(), r#"[^}]"#.to_string()));
        format!(
            "{} {} gemma4-any-kv-char* {}",
            prefix_lit, open_lit, close_lit
        )
    };

    // Wave 2.7 W-η + Wave 3.5 HIGH-1: select root rule per `shape`.
    //
    //   * `SingleBody`                       → body-only root (single
    //     call, no markers; legacy lazy path).
    //   * `OneOrMoreCalls{p}`                → wrap body with Gemma 4
    //     marker pair `<|tool_call>` / `<tool_call|>` (verbatim from
    //     models/gemma4/chat_template.jinja:189-205) and repeat per
    //     `parallel`.  No separator: chat_template emits calls 2+
    //     immediately after the previous call's close marker.
    //   * `OneOrMoreCallsBodyOnly{p}`        → Wave 3.5 HIGH-1 Auto-lazy
    //     variant.  Strips the FIRST open marker (consumed by the
    //     awaiting_trigger no-op gate before the grammar is engaged).
    //     Single: `body close_marker`; parallel:
    //     `body close_marker ( open_marker body close_marker )* space`.
    //     See `GrammarShape::OneOrMoreCallsBodyOnly` doc-comment for the
    //     production-order rationale.
    // iter-219b grammar-exhaust fix (2026-05-01): drop trailing ` space`
    // from all root_body shapes. The `space` rule
    // (`| " " | "\n"{1,2} [ \t]{0,20}`) was inherited from the peer's
    // SPACE_RULE convention for JSON Schema grammars where it terminates
    // value rules. For tool-call grammars it served as a trailing-
    // whitespace allowance after the close marker — but its empty-alt +
    // `[ \t]{0,20}` (min 0) tail kept `is_dead` from ever flipping
    // post-close (Agent C audit 2026-05-01,
    // `docs/research/iter219b-grammar-exhaust-audit-2026-05-01.md`),
    // breaking iter-218's claimed "natural grammar-exhaust" termination.
    // Without the trailing `space`, the grammar exhausts cleanly on the
    // close marker; the engine's `is_dead`-break path at engine.rs:5045-5059
    // then fires on the next sampled byte. Per chat-template inspection
    // (regex at tokenizer_config.json: `<|tool_call>...<tool_call|><turn|>?`),
    // the model is trained to emit `<turn|>` (which is in eos_token_ids)
    // immediately after `<tool_call|>` with no separating whitespace, so
    // the trailing-whitespace allowance was never load-bearing for the
    // happy path.
    let root_body = match shape {
        GrammarShape::SingleBody => single_body.clone(),
        GrammarShape::OneOrMoreCalls { parallel } => {
            let open_marker = gbnf_literal("<|tool_call>");
            let close_marker = gbnf_literal("<tool_call|>");
            let g4_call_rule = "gemma4-call".to_string();
            rules.push((
                g4_call_rule.clone(),
                format!("{} {} {}", open_marker, single_body, close_marker),
            ));
            // `(call)+` GBNF idiom: `call call*` — at least one, optional
            // repeat.  Mirrors the peer's `p.repeat(call, 1, parallel?-1:1)`.
            if parallel {
                format!("{} {}*", g4_call_rule, g4_call_rule)
            } else {
                g4_call_rule
            }
        }
        GrammarShape::OneOrMoreCallsBodyOnly { parallel } => {
            // Wave 3.5 HIGH-1: leading open marker is stripped (consumed
            // by the awaiting_trigger gate before the grammar fires).
            // The trailing close marker IS in the grammar — those bytes
            // flow through `accept_bytes` once the runtime is eager.
            let open_marker = gbnf_literal("<|tool_call>");
            let close_marker = gbnf_literal("<tool_call|>");
            if parallel {
                // First call: body close — no leading open.  Subsequent
                // calls: full open+body+close, no inter-call separator
                // (chat_template.jinja:189-205 emits calls back-to-back).
                let g4_call_rule = "gemma4-call".to_string();
                rules.push((
                    g4_call_rule.clone(),
                    format!("{} {} {}", open_marker, single_body, close_marker),
                ));
                format!("{} {} {}*", single_body, close_marker, g4_call_rule)
            } else {
                format!("{} {}", single_body, close_marker)
            }
        }
    };
    rules.push(("root".to_string(), root_body));

    let mut out = String::new();
    for (name, body) in &rules {
        if name == "root" {
            out.push_str(&format!("root ::= {}\n", body));
            break;
        }
    }
    for (name, body) in &rules {
        if name != "root" {
            out.push_str(&format!("{} ::= {}\n", name, body));
        }
    }
    Ok(out)
}

/// Build the any-order permutation grammar for a non-empty set of required
/// Gemma kv-rule names. Returns the name of the top-level permutation rule.
///
/// Mirrors `json_schema::build_required_permutation` but uses Gemma's bare
/// comma separator.  Rule names encode the sorted kv names so each distinct
/// subset is emitted exactly once (memoized via the rules vec).
fn build_gemma4_required_permutation(
    slug: &str,
    required_kv_names: &[String],
    comma_lit: &str,
    rules: &mut Vec<(String, String)>,
) -> String {
    let mut sorted = required_kv_names.to_vec();
    sorted.sort();

    let name_parts: Vec<String> = sorted
        .iter()
        .map(|n| n.trim_start_matches("gemma4-kv-").to_string())
        .collect();
    // Truncate the rule name to avoid hitting GBNF parser limits for large
    // key sets; the sorted join is unique enough within a single function.
    let rule_name = format!(
        "g4req-{}-{}",
        sanitize_rule_name_local(slug),
        name_parts.join("-")
    );

    if rules.iter().any(|(n, _)| n == &rule_name) {
        return rule_name;
    }

    if sorted.len() == 1 {
        rules.push((rule_name.clone(), sorted[0].clone()));
        return rule_name;
    }

    // Insert placeholder to allow memoization check in recursive calls.
    rules.push((rule_name.clone(), String::new()));

    let mut alts: Vec<String> = Vec::new();
    for (i, kv_name) in sorted.iter().enumerate() {
        let remaining: Vec<String> = sorted
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, s)| s.clone())
            .collect();
        let rest = build_gemma4_required_permutation(slug, &remaining, comma_lit, rules);
        alts.push(format!("{} {} {}", kv_name, comma_lit, rest));
    }
    let body = alts.join(" | ");
    for (n, b) in rules.iter_mut() {
        if n == &rule_name {
            *b = body;
            break;
        }
    }
    rule_name
}

/// Emit the Qwen3-VL chat-template wire: JSON `{name, arguments}` inside
/// `<tool_call>` markers. The JSON body uses the shared schema compiler so
/// response and native-tool assertions cannot drift.
fn qwen3vl_tool_call_gbnf(
    fn_name: &str,
    params_schema: &serde_json::Value,
    shape: GrammarShape,
) -> Result<String, String> {
    use crate::serve::api::grammar::{json_schema, parser, rename_rules, serialize};

    let wrapper = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"const": fn_name},
            "arguments": params_schema
        },
        "required": ["name", "arguments"],
        "additionalProperties": false
    });
    let source = json_schema::schema_to_gbnf(&wrapper).map_err(|error| error.to_string())?;
    let parsed = parser::parse_generated(&source)
        .map_err(|error| format!("Qwen3-VL tool body failed to parse: {error}"))?;
    let body = rename_rules(&parsed, |name| format!("qwen3vl-{name}"));
    let open = gbnf_literal("<tool_call>");
    let close = gbnf_literal("</tool_call>");
    let newline = gbnf_literal("\n");
    let body_rule = "qwen3vl-root";
    let call_rule = "qwen3vl-call";
    let mut extra = String::new();
    let root = match shape {
        GrammarShape::SingleBody => body_rule.to_string(),
        GrammarShape::OneOrMoreCalls { parallel } => {
            extra.push_str(&format!(
                "{call_rule} ::= {open} {newline} {body_rule} {newline} {close}\n"
            ));
            if parallel {
                format!("[ \\t\\r\\n]* {call_rule} ( {newline} {call_rule} )*")
            } else {
                format!("[ \\t\\r\\n]* {call_rule}")
            }
        }
        GrammarShape::OneOrMoreCallsBodyOnly { parallel } => {
            if parallel {
                extra.push_str(&format!(
                    "{call_rule} ::= {open} {newline} {body_rule} {newline} {close}\n"
                ));
                format!("{newline} {body_rule} {newline} {close} ( {newline} {call_rule} )*")
            } else {
                format!("{newline} {body_rule} {newline} {close}")
            }
        }
    };
    Ok(format!("root ::= {root}\n{extra}{}", serialize(&body)))
}

/// Emit a GBNF grammar string constraining output to Qwen 3.5/3.6's
/// `<function=NAME><parameter=key>val</parameter>...</function>` wrapper.
///
/// The Qwen 3.5/3.6 chat template emits tool calls as (verified against
/// `tokenizer_config.json` `chat_template` field 2026-04-26):
///   `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n...</function>`
///
/// Every `</parameter>` is followed by a newline — including the last one
/// before `</function>`.  The grammar enforces this exactly.
///
/// # Required parameter enforcement (Wave 2.5 B1)
///
/// Same as Gemma 4: required keys enforced via permutation grammar; optional
/// keys in Kleene-star suffix. Hard cap `MAX_REQUIRED_KEYS` (12).
///
/// # Structured parameters (iter-231a, supersedes Wave 2.5 B3)
///
/// Parameters typed `array` or `object` compile to the permissive
/// recursive `qwen35-json-arr` / `qwen35-json-obj` rules — contents
/// unconstrained, structure constrained.  (Wave 2.5 B3 rejected these
/// with `EmitterError::UnsupportedSchema` → HTTP 400; that gate broke
/// every tool schema carrying free-form object params, e.g. MCP tools.)
fn qwen35_tool_call_gbnf(
    fn_name: &str,
    params_schema: &serde_json::Value,
    shape: GrammarShape,
) -> Result<String, EmitterError> {
    if let Some(obj) = params_schema.as_object() {
        validate_unconstrained_property_names(fn_name, "/", obj.get("propertyNames"))?;
    }
    let mut rules: Vec<(String, String)> = Vec::new();

    // Qwen 3.5/3.6 value primitives — values sit between XML tags, raw text
    // (no JSON quoting for strings).  Numbers/booleans are JSON-serialized
    // (the `tojson` Jinja filter is used in the template).
    rules.push((
        "qwen35-str-char".to_string(),
        // Raw parameters need bare `<` for source code, but an unrestricted
        // `<` branch can swallow the exact `</parameter>` terminator and then
        // accept adjacent tool calls as parameter text. These staged mismatch
        // alternatives reserve only the complete close tag. Partial prefixes
        // and close-like source text remain valid parameter bytes.
        r#"[^<\\] | [\\] [^\x00-\x1F] | "<" [^/] | "</" [^p] | "</p" [^a] | "</pa" [^r] | "</par" [^a] | "</para" [^m] | "</param" [^e] | "</parame" [^t] | "</paramet" [^e] | "</paramete" [^r] | "</parameter" [^>]"#
            .to_string(),
    ));
    rules.push(("qwen35-str-val".to_string(), "qwen35-str-char*".to_string()));
    rules.push((
        "qwen35-int-val".to_string(),
        r#""-"? ([0] | [1-9] [0-9]{0,15})"#.to_string(),
    ));
    rules.push((
        "qwen35-num-val".to_string(),
        r#""-"? ([0] | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,16})?"#
            .to_string(),
    ));
    rules.push((
        "qwen35-bool-val".to_string(),
        r#""true" | "false""#.to_string(),
    ));
    rules.push(("qwen35-null-val".to_string(), r#""null""#.to_string()));
    rules.push((
        "qwen35-any-val".to_string(),
        r#"qwen35-str-val | qwen35-num-val | qwen35-bool-val | qwen35-null-val"#.to_string(),
    ));

    // iter-231a (B3 supersession): permissive recursive JSON rules for
    // `object` / `array` parameters.  The chat template renders every
    // non-string argument via the `tojson` filter
    // (`tojson` — native compact JSON uses one space after commas and
    // colons). Accept both that canonical surface and its whitespace-free
    // equivalent so constrained decoding does not force the model away from
    // the syntax shown in its own prompt:
    //
    //   * `qwen35-json-char` follows JSON's normal string-character rule.
    //     A literal `<` is valid JSON and `\<` is not a valid JSON escape;
    //     the enclosing JSON structure and parameter close tag delimit it.
    //   * `qwen35-json-obj` / `qwen35-json-arr` are mutually recursive
    //     with `qwen35-json-val` (GBNF supports recursion — same idiom as
    //     json_schema.rs's `value`/`object`/`array` primitives).
    //   * Object keys are JSON strings (serde emits them quoted).
    //   * Numbers reuse `qwen35-num-val` (covers ints + floats).
    //
    // These rules are a deliberate SUPERSET of any nested schema: the
    // grammar constrains the call structure (function name, parameter
    // keys, tag layout, scalar types) but treats the CONTENTS of
    // object/array parameters as "any well-formed JSON".  Real-world
    // tool schemas (e.g. MCP servers exposing free-form `config` /
    // `arguments` objects) previously hard-failed the entire request
    // with `EmitterError::UnsupportedSchema` → HTTP 400.
    rules.push((
        "qwen35-json-char".to_string(),
        r#"[^"\\\x00-\x1F] | [\\] (["\\/bfnrt] | [u] [0-9a-fA-F]{4})"#.to_string(),
    ));
    rules.push((
        "qwen35-json-str".to_string(),
        r#""\"" qwen35-json-char* "\"""#.to_string(),
    ));
    rules.push(("qwen35-json-colon".to_string(), r#"":" " "?"#.to_string()));
    rules.push(("qwen35-json-comma".to_string(), r#""," " "?"#.to_string()));
    rules.push((
        "qwen35-json-obj".to_string(),
        r#""{" ("}" | qwen35-json-str qwen35-json-colon qwen35-json-val (qwen35-json-comma qwen35-json-str qwen35-json-colon qwen35-json-val)* "}")"#.to_string(),
    ));
    rules.push((
        "qwen35-json-arr".to_string(),
        r#""[" ("]" | qwen35-json-val (qwen35-json-comma qwen35-json-val)* "]")"#.to_string(),
    ));
    rules.push((
        "qwen35-json-val".to_string(),
        "qwen35-json-str | qwen35-num-val | qwen35-bool-val | qwen35-null-val | qwen35-json-obj | qwen35-json-arr".to_string(),
    ));

    // Extract `required` set (Wave 2.5 B1).
    let required_set: std::collections::HashSet<String> = params_schema
        .as_object()
        .and_then(|o| o.get("required"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    if required_set.len() > MAX_REQUIRED_KEYS {
        return Err(EmitterError::TooManyRequiredKeys {
            fn_name: fn_name.to_string(),
            count: required_set.len(),
        });
    }

    let properties = params_schema
        .as_object()
        .and_then(|o| o.get("properties"))
        .and_then(|p| p.as_object());

    let func_open_lit = gbnf_literal(&format!("<function={}>", fn_name));
    let func_close_lit = gbnf_literal("</function>");
    let newline_lit = gbnf_literal("\n");

    // Build the per-call body (shape-independent).  `single_body` is the
    // GBNF expression for exactly one Qwen 3.5/3.6 tool-call body
    // (`<function=NAME>...\n</function>`).  The shape selector below
    // wraps it in either the body-only (SingleBody) or marker-wrapped +
    // repeat (OneOrMoreCalls) shape.
    let single_body: String = if let Some(props) = properties {
        if props.is_empty() {
            // The template emits `'<function=' + name + '>\n'` before any
            // parameters, so a zero-parameter call is
            // `<function=NAME>\n</function>`.
            format!("{} {} {}", func_open_lit, newline_lit, func_close_lit)
        } else {
            let mut required_block_names: Vec<String> = Vec::new();
            let mut optional_block_names: Vec<String> = Vec::new();
            let mut rule_counter: u32 = 0;
            let mut sorted_keys: Vec<&String> = props.keys().collect();
            sorted_keys.sort();
            for key in &sorted_keys {
                let val_schema = &props[*key];
                // iter-231b: array/object compile via the recursive
                // nested-schema converter (full declared-structure
                // fidelity; free-form shapes stay permissive).
                let val_rule = qwen35_value_rule(
                    fn_name,
                    key.as_str(),
                    val_schema,
                    &mut rules,
                    &mut rule_counter,
                )?;
                let param_open_lit = gbnf_literal(&format!("<parameter={}>", key));
                let param_close_lit = gbnf_literal("</parameter>");
                // Block form confirmed against tokenizer_config.json chat_template:
                //   `<parameter=KEY>\nVAL\n</parameter>\n`
                // Every </parameter> — including the last before </function> —
                // is followed by \n.  The template loop emits
                //   `{{- '\n</parameter>\n' }}` unconditionally.
                let block_body = format!(
                    "{} {} {} {} {} {}",
                    param_open_lit,
                    newline_lit,
                    val_rule,
                    newline_lit,
                    param_close_lit,
                    newline_lit
                );
                let block_name = format!("qwen35-param-{}", sanitize_rule_name_local(key));
                rules.push((block_name.clone(), block_body));
                if required_set.contains(*key) {
                    required_block_names.push(block_name);
                } else {
                    optional_block_names.push(block_name);
                }
            }

            // Build parameter sequence with B1 required enforcement.
            // Same two-case logic as Gemma 4: permutation for required, then
            // Kleene-star for optional.
            let param_body_rule = if required_block_names.is_empty() {
                // Case A: pure optional Kleene-star.
                let alts = optional_block_names.join(" | ");
                let param_item_rule = "qwen35-param-item".to_string();
                rules.push((param_item_rule.clone(), format!("( {} )", alts)));
                let param_list_rule = "qwen35-param-list".to_string();
                rules.push((param_list_rule.clone(), format!("{}*", param_item_rule)));
                param_list_rule
            } else {
                // Case B: required permutation + optional suffix.
                let req_top =
                    build_qwen35_required_permutation(fn_name, &required_block_names, &mut rules);
                if optional_block_names.is_empty() {
                    req_top
                } else {
                    let alts = optional_block_names.join(" | ");
                    let opt_item_rule = "qwen35-opt-item".to_string();
                    rules.push((opt_item_rule.clone(), format!("( {} )", alts)));
                    let param_list_rule = "qwen35-param-list".to_string();
                    rules.push((
                        param_list_rule.clone(),
                        format!("{} {}*", req_top, opt_item_rule),
                    ));
                    param_list_rule
                }
            };

            // Body: `<function=NAME>\n` + param sequence + `</function>`.
            // The newline after `<function=NAME>` is part of the template
            // emission pattern (verified from tokenizer_config.json).
            format!(
                "{} {} {} {}",
                func_open_lit, newline_lit, param_body_rule, func_close_lit
            )
        }
    } else {
        rules.push((
            "qwen35-inner-char".to_string(),
            // No-schema function bodies have the same delimiter ambiguity as
            // scalar parameters, but reserve `</function>` instead.
            r#"[^<\\] | [\\] [^\x00-\x1F] | "<" [^/] | "</" [^f] | "</f" [^u] | "</fu" [^n] | "</fun" [^c] | "</func" [^t] | "</funct" [^i] | "</functi" [^o] | "</functio" [^n] | "</function" [^>]"#
                .to_string(),
        ));
        format!("{} qwen35-inner-char* {}", func_open_lit, func_close_lit)
    };

    // Wave 2.7 W-η + Wave 3.5 HIGH-1: select root rule per `shape`.
    //
    //   * `SingleBody`                       → body-only root (single
    //     call, no markers; legacy lazy path).
    //   * `OneOrMoreCalls{p}`                → wrap body with Qwen
    //     3.5/3.6 marker pair `<tool_call>\n` / `\n</tool_call>`
    //     (verbatim from
    //     models/qwen3.6-27b-dwq46/tokenizer_config.json:285+) and
    //     repeat per `parallel`.  Calls 2+ are separated by a literal
    //     `\n` per the chat_template's `{%- else %}{{- '\n<tool_call>\n...
    //     ' }}` branch.
    //   * `OneOrMoreCallsBodyOnly{p}`        → Wave 3.5 HIGH-1 Auto-lazy
    //     variant.  Strips the FIRST open marker (consumed by the
    //     awaiting_trigger no-op gate before the grammar is engaged) but
    //     keeps the `\n` the template emits after it.
    //     Single: `\n body \n close_marker`; parallel:
    //     `\n body \n close_marker ( \n open_marker \n body \n close_marker )*`.
    //     See `GrammarShape::OneOrMoreCallsBodyOnly` doc-comment for the
    //     production-order rationale.
    // iter-219b grammar-exhaust fix (2026-05-01): drop trailing ` space`
    // from all root_body shapes (sibling to the gemma4 emitter above; see
    // its block-comment for full rationale + Agent C audit citation).
    let root_body = match shape {
        GrammarShape::SingleBody => single_body.clone(),
        GrammarShape::OneOrMoreCalls { parallel } => {
            let open_marker = gbnf_literal("<tool_call>");
            let close_marker = gbnf_literal("</tool_call>");
            let separator_ws = "[ \\t\\r\\n]*";
            let qwen_call_rule = "qwen35-call".to_string();
            // Full call shape per chat_template:
            //   `<tool_call>\n<function=NAME>\n...\n</function>\n</tool_call>`
            // (single_body already starts with `<function=NAME>\n` and ends
            // with `</function>` — we add the surrounding `<tool_call>\n` and
            // `\n</tool_call>`).
            rules.push((
                qwen_call_rule.clone(),
                format!(
                    "{} {} {} {} {}",
                    open_marker, newline_lit, single_body, newline_lit, close_marker
                ),
            ));
            if parallel {
                // `call ("\n" call)*` — Qwen separates calls 2+ with literal `\n`
                // (template's loop "else" branch — see citation above).
                format!(
                    "{} {} ( {} {} )*",
                    separator_ws, qwen_call_rule, newline_lit, qwen_call_rule
                )
            } else {
                format!("{} {}", separator_ws, qwen_call_rule)
            }
        }
        GrammarShape::OneOrMoreCallsBodyOnly { parallel } => {
            // Wave 3.5 HIGH-1: leading open marker is stripped (consumed
            // by the awaiting_trigger gate before the grammar fires).
            // The trailing close marker IS in the grammar — those bytes
            // flow through `accept_bytes` once the runtime is eager.
            let open_marker = gbnf_literal("<tool_call>");
            let close_marker = gbnf_literal("</tool_call>");
            if parallel {
                // First call: `\n body \n close_marker` (the trigger
                // consumed `<tool_call>`; the template's `\n` after it is
                // still grammar-owned).  Subsequent calls: full
                // `\n <tool_call> \n body \n </tool_call>` (matches the
                // chat_template loop's `\n<tool_call>\n...\n</tool_call>`
                // separator pattern).
                let qwen_call_rule = "qwen35-call".to_string();
                rules.push((
                    qwen_call_rule.clone(),
                    format!(
                        "{} {} {} {} {}",
                        open_marker, newline_lit, single_body, newline_lit, close_marker
                    ),
                ));
                format!(
                    "{} {} {} {} ( {} {} )*",
                    newline_lit, single_body, newline_lit, close_marker, newline_lit, qwen_call_rule
                )
            } else {
                // Single call: `\n` + body + `\n</tool_call>` exactly as the
                // template emits after `<tool_call>`.
                format!("{} {} {} {}", newline_lit, single_body, newline_lit, close_marker)
            }
        }
    };
    rules.push(("root".to_string(), root_body));

    let mut out = String::new();
    for (name, body) in &rules {
        if name == "root" {
            out.push_str(&format!("root ::= {}\n", body));
            break;
        }
    }
    for (name, body) in &rules {
        if name != "root" {
            out.push_str(&format!("{} ::= {}\n", name, body));
        }
    }
    Ok(out)
}

fn deepseek4_value_variants(
    encoding: DeepseekEncoding,
    fn_name: &str,
    path: &str,
    schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
) -> Result<Vec<(bool, String)>, EmitterError> {
    if schema == &serde_json::Value::Bool(false) {
        return Ok(vec![(false, r#"[^\U00000000-\U0010FFFF]"#.to_string())]);
    }
    let unsupported = |feature: String| EmitterError::UnsupportedSchemaFeature {
        fn_name: fn_name.to_string(), param_path: path.to_string(), feature,
    };
    let Some(object) = schema.as_object() else {
        return Ok(vec![(true, "dsml-string-val".into()), (false,
            nested_value_rule(fn_name, path, schema, rules, rule_counter, 1, NestedSurface::DeepSeek(encoding))?)]);
    };
    for keyword in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(keyword).and_then(serde_json::Value::as_array) {
            let mut variants = Vec::new();
            for (index, branch) in branches.iter().enumerate() {
                variants.extend(deepseek4_value_variants(
                    encoding,
                    fn_name,
                    &format!("{path}/{keyword}/{index}"),
                    branch,
                    rules,
                    rule_counter,
                )?);
            }
            return Ok(variants);
        }
    }
    let constant;
    let values = if let Some(value) = object.get("const") {
        constant = vec![value.clone()];
        Some(&constant)
    } else { object.get("enum").and_then(serde_json::Value::as_array) };
    if let Some(values) = values {
        let mut string_values = Vec::new();
        let mut json_values = Vec::new();
        for value in values {
            match value {
                serde_json::Value::String(value) => {
                    if value.contains(encoding.tags().parameter_close) {
                        return Err(unsupported("DeepSeek literal contains reserved parameter close delimiter".into()));
                    }
                    string_values.push(gbnf_literal(value));
                }
                serde_json::Value::Number(_)
                | serde_json::Value::Bool(_)
                | serde_json::Value::Null
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => {
                    let serialized = serde_json::to_string(value).map_err(|error| {
                        EmitterError::UnsupportedSchemaFeature {
                            fn_name: fn_name.to_string(),
                            param_path: path.to_string(),
                            feature: format!("enum serialize: {error}"),
                        }
                    })?;
                    if serialized.contains(encoding.tags().parameter_close) {
                        return Err(unsupported("DeepSeek JSON literal contains reserved parameter close delimiter".into()));
                    }
                    json_values.push(gbnf_literal(&serialized));
                }
            }
        }
        let mut variants = Vec::new();
        if !string_values.is_empty() {
            variants.push((true, format!("( {} )", string_values.join(" | "))));
        }
        if !json_values.is_empty() {
            variants.push((false, format!("( {} )", json_values.join(" | "))));
        }
        return Ok(variants);
    }
    if object.get("type").and_then(serde_json::Value::as_str) == Some("string") {
        if object.contains_key("pattern") || object.contains_key("format") {
            let body = compile_string_assertion(fn_name, path, object,
                crate::serve::api::grammar::regex_gbnf::Surface::DeepSeekRawString)?
                .ok_or_else(|| unsupported("DeepSeek pattern/format has no compiled body".into()))?;
            if !dsml_string::alphabet_excludes_close(&body, encoding) {
                return Err(unsupported("DeepSeek pattern/format alphabet cannot exclude parameter delimiter; unsupported".into()));
            }
            return Ok(vec![(true, body)]);
        }
        let bound = |key: &str| -> Result<Option<u64>, EmitterError> {
            object.get(key).map(|n| n.as_u64().ok_or_else(|| unsupported(format!("invalid {key}")))).transpose()
        };
        let min = bound("minLength")?.unwrap_or(0);
        let max = bound("maxLength")?;
        let value = if min == 0 && max.is_none() {
            "dsml-string-val".to_string()
        } else {
            dsml_string::emit(rules, encoding, min, max)
                .map_err(unsupported)?
        };
        return Ok(vec![(true, value)]);
    }
    Ok(vec![(false, nested_value_rule(fn_name, path, schema, rules, rule_counter, 1, NestedSurface::DeepSeek(encoding))?)])
}

/// Emit DeepSeek-V4's native DSML tool-call syntax. The outer marker pair
/// contains one or more invoke elements; parameter names are restricted to
/// the declared schema and non-string values are constrained to valid JSON.
fn deepseek4_tool_call_gbnf(
    encoding: DeepseekEncoding,
    fn_name: &str,
    params_schema: &serde_json::Value,
    shape: GrammarShape,
) -> Result<String, EmitterError> {
    let mut rules: Vec<(String, String)> = vec![
        (
            "qwen35-json-char".into(),
            r#"[^"\\\x00-\x1F] | [\\] (["\\/bfnrt] | "u" [0-9a-fA-F]{4})"#.into(),
        ),
        (
            "qwen35-json-str".into(),
            r#""\"" qwen35-json-char* "\"""#.into(),
        ),
        // The recursive structured-value compiler is shared with Qwen. DSML
        // examples commonly render one ASCII space after JSON separators,
        // while compact JSON is equally valid. Accept both surfaces so the
        // grammar does not mask the model's preferred `: "value"` token and
        // force a low-probability compact-JSON continuation.
        ("qwen35-json-colon".into(), r#"":" " "?"#.into()),
        ("qwen35-json-comma".into(), r#""," " "?"#.into()),
        (
            "qwen35-int-val".into(),
            r#""-"? ([0] | [1-9] [0-9]{0,15})"#.into(),
        ),
        (
            "qwen35-num-val".into(),
            r#""-"? ([0] | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,16})?"#.into(),
        ),
        ("qwen35-bool-val".into(), r#""true" | "false""#.into()),
        ("qwen35-null-val".into(), r#""null""#.into()),
        (
            "qwen35-json-obj".into(),
            r#""{" ("}" | qwen35-json-str qwen35-json-colon qwen35-json-val (qwen35-json-comma qwen35-json-str qwen35-json-colon qwen35-json-val)* "}")"#.into(),
        ),
        (
            "qwen35-json-arr".into(),
            r#""[" ("]" | qwen35-json-val (qwen35-json-comma qwen35-json-val)* "]")"#.into(),
        ),
        (
            "qwen35-json-val".into(),
            r#"qwen35-json-str | qwen35-num-val | qwen35-bool-val | qwen35-null-val | qwen35-json-obj | qwen35-json-arr"#.into(),
        ),
    ];
    let safe_string = dsml_string::emit(&mut rules, encoding, 0, None)
        .map_err(|feature| EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(), param_path: "/".to_string(), feature,
        })?;
    rules.push(("dsml-string-val".into(), safe_string));
    let safe_json = dsml_string::emit_json(&mut rules, encoding, 0, None)
        .map_err(|feature| EmitterError::UnsupportedSchemaFeature { fn_name:fn_name.into(), param_path:"/".into(), feature })?;
    let json_string = format!("{} {} {}", gbnf_literal("\""), safe_json, gbnf_literal("\""));
    rules.iter_mut().find(|(name, _)| name == "qwen35-json-str").unwrap().1 = json_string;
    rules.push(("dsml-json-key-char".into(), r#"[^"\\<\x00-\x1F] | [\\] (["\\/bfnrt] | "u" [0-9a-fA-F]{4})"#.into()));


    let newline = gbnf_literal("\n");
    let tags = encoding.tags();
    let parameter_close = gbnf_literal(tags.parameter_close);
    let required_set: std::collections::HashSet<String> = params_schema
        .as_object()
        .and_then(|object| object.get("required"))
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    if required_set.len() > MAX_REQUIRED_KEYS {
        return Err(EmitterError::TooManyRequiredKeys {
            fn_name: fn_name.to_string(),
            count: required_set.len(),
        });
    }

    let mut required_parameter_rules = Vec::new();
    let mut optional_parameter_rules = Vec::new();
    let mut rule_counter = 0_u32;
    if let Some(properties) = params_schema
        .as_object()
        .and_then(|object| object.get("properties"))
        .and_then(serde_json::Value::as_object)
    {
        let mut keys = properties.keys().collect::<Vec<_>>();
        keys.sort();
        for key in keys {
            // V4.1 reads the name verbatim up to `" string="` and rejects
            // embedded quotes. JSON escaping cannot encode them in this field.
            if encoding == DeepseekEncoding::V41Flash1017 && key.contains('"') {
                return Err(EmitterError::UnsupportedSchemaFeature {
                    fn_name: fn_name.to_string(),
                    param_path: format!("/{key}"),
                    feature: "DeepSeek V4.1 parameter names cannot contain double quotes".into(),
                });
            }
            let schema = &properties[key];
            let variants = deepseek4_value_variants(
                encoding,
                fn_name,
                &format!("/{key}"),
                schema,
                &mut rules,
                &mut rule_counter,
            )?;
            let rule_name = format!("dsml-param-{}", sanitize_rule_name_local(key));
            let alternatives = variants
                .into_iter()
                .map(|(is_string, value_rule)| {
                    let open = gbnf_literal(&format!(
                        "{} name=\"{}\" string=\"{}\">",
                        tags.parameter_prefix, key, is_string
                    ));
                    format!("{} {} {} {}", open, value_rule, parameter_close, newline)
                })
                .collect::<Vec<_>>();
            rules.push((
                rule_name.clone(),
                format!("( {} )", alternatives.join(" | ")),
            ));
            if required_set.contains(key.as_str()) {
                required_parameter_rules.push(rule_name);
            } else {
                optional_parameter_rules.push(rule_name);
            }
        }
    }
    let parameter_sequence =
        if required_parameter_rules.is_empty() && optional_parameter_rules.is_empty() {
            None
        } else if required_parameter_rules.is_empty() {
            let item = "dsml-optional-param".to_string();
            rules.push((
                item.clone(),
                format!("( {} )", optional_parameter_rules.join(" | ")),
            ));
            let list = "dsml-param-list".to_string();
            let body = match encoding {
                DeepseekEncoding::V4Flash0731 => format!("{item}*"),
                // The invoke opener already supplies the first newline.
                // V4.1 requires a second one iff the argument map is empty.
                DeepseekEncoding::V41Flash1017 => format!("{newline} | {item}+"),
            };
            rules.push((list.clone(), body));
            Some(list)
        } else {
            let required =
                build_dsml_required_permutation(fn_name, &required_parameter_rules, &mut rules);
            if optional_parameter_rules.is_empty() {
                Some(required)
            } else {
                let item = "dsml-optional-param".to_string();
                rules.push((
                    item.clone(),
                    format!("( {} )", optional_parameter_rules.join(" | ")),
                ));
                let list = "dsml-param-list".to_string();
                rules.push((list.clone(), format!("{} {}*", required, item)));
                Some(list)
            }
        };

    let invoke_open = gbnf_literal(&format!("{} name=\"{}\">", tags.invoke_prefix, fn_name));
    let invoke_close = gbnf_literal(tags.invoke_close);
    let invoke = if let Some(parameters) = parameter_sequence {
        format!(
            "{} {} {} {}",
            invoke_open, newline, parameters, invoke_close
        )
    } else {
        // The official formatter emits one blank line for an empty argument
        // map: `<invoke>\n\n</invoke>`.
        format!("{} {} {} {}", invoke_open, newline, newline, invoke_close)
    };
    rules.push(("dsml-invoke".into(), invoke));

    let open = gbnf_literal(tags.calls_open);
    let close = gbnf_literal(tags.calls_close);
    let full_body = match shape {
        GrammarShape::SingleBody => "dsml-invoke".to_string(),
        GrammarShape::OneOrMoreCalls { parallel } => {
            let invokes = if parallel {
                format!("dsml-invoke ( {} dsml-invoke )*", newline)
            } else {
                "dsml-invoke".to_string()
            };
            format!("{} {} {} {} {}", open, newline, invokes, newline, close)
        }
        GrammarShape::OneOrMoreCallsBodyOnly { parallel } => {
            let invokes = if parallel {
                format!("dsml-invoke ( {} dsml-invoke )*", newline)
            } else {
                "dsml-invoke".to_string()
            };
            // The lazy splitter consumed only the outer open marker. The
            // leading newline, invoke body, and outer close remain constrained.
            format!("{} {} {} {}", newline, invokes, newline, close)
        }
    };
    rules.push(("root".into(), full_body));

    let mut output = String::new();
    output.push_str(&format!("root ::= {}\n", rules.last().unwrap().1));
    for (name, body) in rules.into_iter().filter(|(name, _)| name != "root") {
        output.push_str(&format!("{} ::= {}\n", name, body));
    }
    Ok(output)
}

/// Required DSML parameter blocks may appear in any order, but each must be
/// present exactly once. The recursive subset grammar matches the existing
/// Gemma/Qwen required-key contract and is bounded by `MAX_REQUIRED_KEYS`.
fn build_dsml_required_permutation(
    fn_name: &str,
    required: &[String],
    rules: &mut Vec<(String, String)>,
) -> String {
    let mut sorted = required.to_vec();
    sorted.sort();
    if sorted.len() == 1 {
        return sorted[0].clone();
    }
    let suffix = sorted
        .iter()
        .map(|name| name.trim_start_matches("dsml-param-"))
        .collect::<Vec<_>>()
        .join("-");
    let rule_name = format!(
        "dsml-required-{}-{}",
        sanitize_rule_name_local(fn_name),
        suffix
    );
    if rules.iter().any(|(name, _)| name == &rule_name) {
        return rule_name;
    }
    rules.push((rule_name.clone(), String::new()));
    let alternatives = sorted
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let remainder = sorted
                .iter()
                .enumerate()
                .filter(|(candidate, _)| *candidate != index)
                .map(|(_, value)| value.clone())
                .collect::<Vec<_>>();
            let tail = build_dsml_required_permutation(fn_name, &remainder, rules);
            format!("{} {}", item, tail)
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let (_, body) = rules
        .iter_mut()
        .find(|(name, _)| name == &rule_name)
        .expect("inserted DSML permutation rule");
    *body = alternatives;
    rule_name
}

/// Build the any-order permutation grammar for a non-empty set of required
/// Qwen parameter-block rule names.  Mirror of `build_gemma4_required_permutation`
/// but without comma separators (Qwen blocks are self-delimiting XML tags).
fn build_qwen35_required_permutation(
    slug: &str,
    required_block_names: &[String],
    rules: &mut Vec<(String, String)>,
) -> String {
    let mut sorted = required_block_names.to_vec();
    sorted.sort();

    let name_parts: Vec<String> = sorted
        .iter()
        .map(|n| n.trim_start_matches("qwen35-param-").to_string())
        .collect();
    let rule_name = format!(
        "q35req-{}-{}",
        sanitize_rule_name_local(slug),
        name_parts.join("-")
    );

    if rules.iter().any(|(n, _)| n == &rule_name) {
        return rule_name;
    }

    if sorted.len() == 1 {
        rules.push((rule_name.clone(), sorted[0].clone()));
        return rule_name;
    }

    rules.push((rule_name.clone(), String::new()));

    let mut alts: Vec<String> = Vec::new();
    for (i, block_name) in sorted.iter().enumerate() {
        let remaining: Vec<String> = sorted
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, s)| s.clone())
            .collect();
        let rest = build_qwen35_required_permutation(slug, &remaining, rules);
        // Qwen blocks are self-delimiting (each ends with `\n`), so no
        // explicit separator between them.
        alts.push(format!("{} {}", block_name, rest));
    }
    let body = alts.join(" | ");
    for (n, b) in rules.iter_mut() {
        if n == &rule_name {
            *b = body;
            break;
        }
    }
    rule_name
}

/// Map a JSON Schema value to the Qwen 3.5 value rule name.
///
/// iter-231a (B3 supersession): `array` and `object` types compile via the
/// iter-231b recursive nested-schema converter (`qwen35_nested_value_rule`).
fn qwen35_value_rule(
    fn_name: &str,
    param_name: &str,
    schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
) -> Result<String, EmitterError> {
    if schema == &serde_json::Value::Bool(false) {
        return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
    }
    let obj = match schema.as_object() {
        Some(o) => o,
        None => return Ok(QWEN35_TOP_ANY_VAL.to_string()),
    };
    for keyword in ["anyOf", "oneOf"] {
        if let Some(serde_json::Value::Array(branches)) = obj.get(keyword) {
            let mut alternatives = Vec::with_capacity(branches.len());
            for (index, branch) in branches.iter().enumerate() {
                alternatives.push(qwen35_value_rule(
                    fn_name,
                    &format!("{param_name}-{keyword}-{index}"),
                    branch,
                    rules,
                    rule_counter,
                )?);
            }
            return Ok(format!("( {} )", alternatives.join(" | ")));
        }
    }
    // TOP-LEVEL strings are raw between parameter tags; every non-string is
    // rendered by the template's JSON path, including container values.
    if let Some(serde_json::Value::Array(values)) = obj.get("enum") {
        if values.is_empty() {
            return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
        }
        let alts = values
            .iter()
            .map(|value| match value {
                serde_json::Value::String(value) => Ok(gbnf_literal(value)),
                _ => serde_json::to_string(value)
                    .map(|value| gbnf_literal(&value))
                    .map_err(|error| EmitterError::UnsupportedSchemaFeature {
                        fn_name: fn_name.to_string(),
                        param_path: param_name.to_string(),
                        feature: format!("enum serialize: {error}"),
                    }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(format!("( {} )", alts.join(" | ")));
    }
    let schema_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match schema_type {
        "string" => {
            // iter-231c: `pattern` constrains the RAW string text.
            match compile_string_assertion(
                fn_name,
                &format!("/{}", param_name),
                obj,
                crate::serve::api::grammar::regex_gbnf::Surface::QwenRawString,
            )? {
                Some(body) => Ok(body),
                None => Ok(bounded_string_body(obj, "qwen35-str-char", rules)
                    .unwrap_or_else(|| "qwen35-str-val".to_string())),
            }
        }
        "integer" => Ok(
            compile_integer_assertion(fn_name, &format!("/{}", param_name), obj)?
                .unwrap_or_else(|| "qwen35-int-val".to_string()),
        ),
        "number" => Ok("qwen35-num-val".to_string()),
        "boolean" => Ok("qwen35-bool-val".to_string()),
        "null" => Ok("qwen35-null-val".to_string()),
        // iter-231b: structured types → full-fidelity recursive compiler.
        "array" | "object" => qwen35_nested_value_rule(
            fn_name,
            &format!("/{}", param_name),
            schema,
            rules,
            rule_counter,
            1,
        ),
        _ => Ok(QWEN35_TOP_ANY_VAL.to_string()),
    }
}

/// Top-level value body for untyped / unknown-typed parameters: the
/// template renders string args RAW and non-string args via `tojson`, so
/// any scalar (raw) or any structured JSON value is accepted.
const QWEN35_TOP_ANY_VAL: &str = "( qwen35-any-val | qwen35-json-obj | qwen35-json-arr )";

/// iter-231c — compile a JSON Schema `pattern` keyword for the given
/// string surface via `grammar::regex_gbnf`.  Returns `Ok(None)` when
/// the schema carries no (string) `pattern`; `Err` for non-regular or
/// out-of-subset regex features (honest `UnsupportedSchemaFeature` —
/// never a silent permissive downgrade).
///
/// WHY the grammar-module dependency here: registry.rs previously had a
/// "no grammar module dependency" note (to avoid a circular import for a
/// trivial 10-line escape fn).  `regex_gbnf` has NO registry dependency,
/// so the dependency is one-directional and the original concern does
/// not apply.
fn compile_pattern(
    fn_name: &str,
    path: &str,
    pattern: Option<&serde_json::Value>,
    surface: crate::serve::api::grammar::regex_gbnf::Surface,
) -> Result<Option<String>, EmitterError> {
    let Some(pat) = pattern.and_then(|p| p.as_str()) else {
        return Ok(None);
    };
    match crate::serve::api::grammar::regex_gbnf::regex_to_gbnf_body(pat, surface) {
        Ok(body) => Ok(Some(body)),
        Err(e) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: format!("pattern {:?}: {}", pat, e.0),
        }),
    }
}

fn compile_string_assertion(
    fn_name: &str,
    path: &str,
    object: &serde_json::Map<String, serde_json::Value>,
    surface: crate::serve::api::grammar::regex_gbnf::Surface,
) -> Result<Option<String>, EmitterError> {
    if let Some(format) = object.get("format").and_then(serde_json::Value::as_str) {
        return crate::serve::api::grammar::json_schema::string_format_gbnf(format, surface)
            .map(Some)
            .map_err(|error| EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature: error.to_string(),
            });
    }
    compile_pattern(fn_name, path, object.get("pattern"), surface)
}

fn compile_integer_assertion(
    fn_name: &str,
    path: &str,
    object: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<String>, EmitterError> {
    let has_bound = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]
        .iter()
        .any(|keyword| object.contains_key(*keyword));
    if !has_bound {
        return Ok(None);
    }
    crate::serve::api::grammar::json_schema::integer_range_gbnf(object)
        .map(Some)
        .map_err(|error| EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: error.to_string(),
        })
}

/// Exact `atom{min,max}` as one named symbol, registering the composed
/// rules in `rules` (issue #251: bounds above the parser's per-operator
/// limit are split into exact segments; see `grammar::repetition`).
fn bounded_repeat(
    atom: &str,
    min: u64,
    max: Option<u64>,
    rules: &mut Vec<(String, String)>,
) -> String {
    let repetition = crate::serve::api::grammar::repetition::exact_repetition(atom, min, max);
    for (name, body) in repetition.rules {
        // Names are content-addressed, so an existing name has this body.
        if !rules.iter().any(|(existing, _)| *existing == name) {
            rules.push((name, body));
        }
    }
    repetition.expr
}

fn bounded_string_body(
    object: &serde_json::Map<String, serde_json::Value>,
    atom: &str,
    rules: &mut Vec<(String, String)>,
) -> Option<String> {
    let min = object
        .get("minLength")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let max = object.get("maxLength").and_then(serde_json::Value::as_u64);
    (min > 0 || max.is_some()).then(|| bounded_repeat(atom, min, max, rules))
}

fn bounded_array_body(
    item: &str,
    comma: &str,
    min: u64,
    max: Option<u64>,
    rules: &mut Vec<(String, String)>,
) -> String {
    if max == Some(0) {
        return r#""[" "]""#.to_string();
    }
    let item = bounded_repeat(item, 1, Some(1), rules);
    let comma_item = format!("{comma} {item}");
    let sequence = if min == 0 {
        let tail = bounded_repeat(&comma_item, 0, max.map(|upper| upper - 1), rules);
        format!("( {item} {tail} )?")
    } else {
        let tail = bounded_repeat(&comma_item, min - 1, max.map(|upper| upper - 1), rules);
        format!("{item} {tail}")
    };
    format!(r#""[" {sequence} "]""#)
}

/// iter-231b — recursive nested-schema compiler for Qwen 3.5/3.6 tool
/// parameters (`tojson` JSON surface).
///
/// Constrains everything the schema DECLARES and stays open only where
/// the schema itself is open:
///
///   * scalars / enums / type-unions / anyOf / oneOf — exact bodies.
///   * `object` with `properties` — declared keys with per-key value
///     grammars; `required` (≤12) enforced any-order via permutation;
///     optional keys follow in a Kleene suffix (SAME contract as the
///     top-level parameter grammar: required keys in any order, then
///     optional keys in any order; optional duplicates are accepted the
///     same way top-level duplicates are).  `additionalProperties:false`
///     closes the key set; unset/true adds a wildcard kv tail whose exact
///     decoded-key complement cannot re-match declared keys; a schema-valued
///     `additionalProperties` constrains extra values.
///   * `object`/`array` with NO declared shape → the permissive
///     recursive `qwen35-json-obj` / `qwen35-json-arr` rules (any
///     well-formed compact JSON — the free-form MCP case).
///   * `array` with `items` → typed item grammar; absent → permissive.
///
/// `pattern` (regex) is COMPILED into the value grammar via
/// `grammar::regex_gbnf` (iter-231c); non-regular regex features
/// (backreferences, look-around, \p{...}, bounds > 2000) are rejected.
///
/// Rejected with `EmitterError::UnsupportedSchemaFeature` (→ HTTP 400
/// naming the feature + dot-path): `allOf`, `$ref`/`$defs`,
/// `not`/`if`/`then`/`else`, `dependentSchemas`, tuple-form `items`,
/// >32 properties per object, depth > 32.
/// Constraint keywords the grammar cannot enforce (`minLength`,
/// `minimum`, `minItems`, `format`, …) are IGNORED, mirroring
/// json_schema.rs's deferred-feature list.
///
#[derive(Clone, Copy, PartialEq, Eq)]
enum NestedSurface { Qwen, DeepSeek(DeepseekEncoding) }

fn qwen35_nested_value_rule(
    fn_name: &str, path: &str, schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>, rule_counter: &mut u32, depth: usize,
) -> Result<String, EmitterError> {
    nested_value_rule(fn_name, path, schema, rules, rule_counter, depth, NestedSurface::Qwen)
}

fn nested_value_rule(
    fn_name: &str,
    path: &str,
    schema: &serde_json::Value,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
    surface: NestedSurface,
) -> Result<String, EmitterError> {
    if depth > MAX_NESTED_DEPTH {
        return Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: format!("nesting depth > {}", MAX_NESTED_DEPTH),
        });
    }
    if schema == &serde_json::Value::Bool(false) {
        return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
    }
    let obj = match schema.as_object() {
        Some(o) => o,
        // Non-object schema node (true/false/nonsense) → permissive leaf.
        None => return Ok("qwen35-json-val".to_string()),
    };

    validate_unconstrained_property_names(fn_name, path, obj.get("propertyNames"))?;

    // Hard-reject features the grammar cannot enforce (honest 400, no
    // silent downgrade).
    for feat in [
        "allOf",
        "$ref",
        "$defs",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "patternProperties",
        "contains",
    ] {
        if obj.contains_key(feat) {
            return Err(EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature: feat.to_string(),
            });
        }
    }

    // anyOf / oneOf → alternation of sub-schema bodies (same acceptance
    // for grammar purposes — a value matching ANY branch is accepted).
    for comb in ["anyOf", "oneOf"] {
        if let Some(serde_json::Value::Array(subs)) = obj.get(comb) {
            if subs.is_empty() {
                return Err(EmitterError::UnsupportedSchemaFeature {
                    fn_name: fn_name.to_string(),
                    param_path: path.to_string(),
                    feature: format!("empty {}", comb),
                });
            }
            let mut alts: Vec<String> = Vec::with_capacity(subs.len());
            for (i, s) in subs.iter().enumerate() {
                alts.push(nested_value_rule(
                    fn_name,
                    &format!("{}/{}/{}", path, comb, i),
                    s,
                    rules,
                    rule_counter,
                    depth + 1,
                    surface,
                )?);
            }
            return Ok(format!("( {} )", alts.join(" | ")));
        }
    }

    // enum → literal alternation of every JSON-serialized value (compact
    // tojson form; strings keep their JSON quotes).
    let constant;
    let choices = if matches!(surface, NestedSurface::DeepSeek(_)) && obj.contains_key("const") {
        constant = vec![obj["const"].clone()];
        Some(&constant)
    } else { obj.get("enum").and_then(serde_json::Value::as_array) };
    if let Some(values) = choices {
        if values.is_empty() {
            return Ok(r#"[^\U00000000-\U0010FFFF]"#.to_string());
        }
        let mut alts: Vec<String> = Vec::with_capacity(values.len());
        for v in values {
            let text =
                serde_json::to_string(v).map_err(|e| EmitterError::UnsupportedSchemaFeature {
                    fn_name: fn_name.to_string(),
                    param_path: path.to_string(),
                    feature: format!("enum serialize: {}", e),
                })?;
            if matches!(surface, NestedSurface::DeepSeek(kind) if text.contains(kind.tags().parameter_close)) {
                return Err(EmitterError::UnsupportedSchemaFeature {
                    fn_name: fn_name.into(), param_path: path.into(),
                    feature: "DeepSeek nested literal contains reserved parameter close delimiter".into(),
                });
            }
            alts.push(gbnf_literal(&text));
        }
        return Ok(format!("( {} )", alts.join(" | ")));
    }

    match obj.get("type") {
        // Untyped nested node → any JSON value (structured included).
        None => Ok("qwen35-json-val".to_string()),
        Some(serde_json::Value::Array(types)) => {
            let mut alts: Vec<String> = Vec::with_capacity(types.len());
            for (i, t) in types.iter().enumerate() {
                let Some(tstr) = t.as_str() else {
                    return Err(EmitterError::UnsupportedSchemaFeature {
                        fn_name: fn_name.to_string(),
                        param_path: path.to_string(),
                        feature: "non-string type union entry".to_string(),
                    });
                };
                let mut stub = serde_json::Map::new();
                stub.insert("type".into(), serde_json::Value::String(tstr.into()));
                alts.push(nested_value_rule(
                    fn_name,
                    &format!("{}/type/{}", path, i),
                    &serde_json::Value::Object(stub),
                    rules,
                    rule_counter,
                    depth + 1,
                    surface,
                )?);
            }
            Ok(format!("( {} )", alts.join(" | ")))
        }
        Some(serde_json::Value::String(t)) => match t.as_str() {
            "string" => {
                if let NestedSurface::DeepSeek(encoding) = surface {
                    if obj.contains_key("pattern") || obj.contains_key("format") {
                        let body = compile_string_assertion(fn_name, path, obj,
                            crate::serve::api::grammar::regex_gbnf::Surface::QwenJsonString)?
                            .ok_or_else(|| EmitterError::UnsupportedSchemaFeature {
                                fn_name:fn_name.into(), param_path:path.into(), feature:"DeepSeek pattern/format has no compiled body".into() })?;
                        if !dsml_string::alphabet_excludes_close(&body, encoding) {
                            return Err(EmitterError::UnsupportedSchemaFeature {
                                fn_name:fn_name.into(), param_path:path.into(), feature:"DeepSeek nested pattern/format alphabet cannot exclude parameter delimiter".into(),
                            });
                        }
                        return Ok(format!("{} {} {}", gbnf_literal("\""), body, gbnf_literal("\"")));
                    }
                    let bound = |key: &str| obj.get(key).map(|n| n.as_u64().ok_or_else(||
                        EmitterError::UnsupportedSchemaFeature { fn_name:fn_name.into(), param_path:path.into(), feature:format!("invalid {key}") })).transpose();
                    let body = dsml_string::emit_json(rules, encoding,
                        bound("minLength")?.unwrap_or(0), bound("maxLength")?)
                        .map_err(|feature| EmitterError::UnsupportedSchemaFeature { fn_name:fn_name.into(), param_path:path.into(), feature })?;
                    return Ok(format!("{} {} {}", gbnf_literal("\""), body, gbnf_literal("\"")));
                }
                // iter-231c: `pattern` constrains the JSON string content.
                match compile_string_assertion(
                    fn_name,
                    path,
                    obj,
                    crate::serve::api::grammar::regex_gbnf::Surface::QwenJsonString,
                )? {
                    Some(body) => Ok(format!(
                        "{} {} {}",
                        gbnf_literal("\""),
                        body,
                        gbnf_literal("\"")
                    )),
                    None => match bounded_string_body(obj, "qwen35-json-char", rules) {
                        Some(body) => Ok(format!(
                            "{} {} {}",
                            gbnf_literal("\""),
                            body,
                            gbnf_literal("\"")
                        )),
                        None => Ok("qwen35-json-str".to_string()),
                    },
                }
            }
            "integer" => Ok(compile_integer_assertion(fn_name, path, obj)?
                .unwrap_or_else(|| "qwen35-int-val".to_string())),
            "number" => Ok("qwen35-num-val".to_string()),
            "boolean" => Ok("qwen35-bool-val".to_string()),
            "null" => Ok("qwen35-null-val".to_string()),
            "object" => qwen35_nested_object(fn_name, path, obj, rules, rule_counter, depth, surface),
            "array" => qwen35_nested_array(fn_name, path, obj, rules, rule_counter, depth, surface),
            other => Err(EmitterError::UnsupportedSchemaFeature {
                fn_name: fn_name.to_string(),
                param_path: path.to_string(),
                feature: format!("type '{}'", other),
            }),
        },
        Some(_) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "non-string type".to_string(),
        }),
    }
}

/// iter-231b — nested `object` compiler (Qwen compact-JSON surface).
/// See `qwen35_nested_value_rule` for the contract.
fn qwen35_nested_object(
    fn_name: &str,
    path: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
    surface: NestedSurface,
) -> Result<String, EmitterError> {
    let properties = obj.get("properties").and_then(|p| p.as_object());
    let additional_closed = matches!(
        obj.get("additionalProperties"),
        Some(serde_json::Value::Bool(false))
    );
    let additional_schema = obj.get("additionalProperties");

    let props = match properties {
        Some(p) if !p.is_empty() => p,
        _ => {
            if additional_closed {
                return Ok(r#""{" "}""#.to_string());
            }
            if additional_schema.is_some_and(serde_json::Value::is_object) {
                let value = nested_value_rule(
                    fn_name,
                    &format!("{path}/additionalProperties"),
                    additional_schema.expect("present"),
                    rules,
                    rule_counter,
                    depth + 1,
                    surface,
                )?;
                return Ok(format!(
                    r#""{{" ( "}}" | qwen35-json-str qwen35-json-colon {value} ( qwen35-json-comma qwen35-json-str qwen35-json-colon {value} )* "}}" )"#
                ));
            }
            return Ok("qwen35-json-obj".to_string());
        }
    };

    let required_set: std::collections::HashSet<&str> = obj
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    if required_set.len() > MAX_REQUIRED_KEYS {
        return Err(EmitterError::TooManyRequiredKeys {
            fn_name: format!("{} (nested {})", fn_name, path),
            count: required_set.len(),
        });
    }
    if props.len() > MAX_NESTED_PROPERTIES {
        return Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: format!("> {} properties", MAX_NESTED_PROPERTIES),
        });
    }

    let mut req_kv: Vec<String> = Vec::new();
    let mut opt_kv: Vec<String> = Vec::new();
    let mut sorted_keys: Vec<&String> = props.keys().collect();
    sorted_keys.sort();
    for key in sorted_keys {
        if matches!(surface, NestedSurface::DeepSeek(kind) if key.contains(kind.tags().parameter_close)) {
            return Err(EmitterError::UnsupportedSchemaFeature {
                fn_name:fn_name.into(), param_path:path.into(), feature:"DeepSeek property name contains reserved close delimiter".into(),
            });
        }
        let val_body = nested_value_rule(
            fn_name,
            &format!("{}/properties/{}", path, key),
            &props[key],
            rules,
            rule_counter,
            depth + 1,
            surface,
        )?;
        *rule_counter += 1;
        let kv_name = format!("q35n-{}-kv", *rule_counter);
        // Key literal: JSON-quoted exactly as serde emits it.
        let key_json = serde_json::to_string(key)
            .unwrap_or_else(|_| format!("\"{}\"", key.replace('"', "\\\"")));
        rules.push((
            kv_name.clone(),
            format!("{} qwen35-json-colon {}", gbnf_literal(&key_json), val_body),
        ));
        if required_set.contains(key.as_str()) {
            req_kv.push(kv_name);
        } else {
            opt_kv.push(kv_name);
        }
    }

    // Wildcard kv for open objects. The decoded-character trie excludes
    // declared names even when the model spells them with `\u00XX` escapes.
    let extra_kv: Option<String> = if additional_closed {
        None
    } else {
        let names = props.keys().cloned().collect::<Vec<_>>();
        let key_body = crate::serve::api::grammar::json_schema::json_string_excluding_gbnf_with_raw_lt_policy(
            &names,
            if matches!(surface, NestedSurface::DeepSeek(_)) { "dsml-json-key-char" } else { "qwen35-json-char" },
            true,
            true,
            matches!(surface, NestedSurface::DeepSeek(_)),
        )
        .map_err(|feature| EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature,
        })?;
        let value_body = match additional_schema {
            Some(schema) => nested_value_rule(
                fn_name,
                &format!("{path}/additionalProperties"),
                schema,
                rules,
                rule_counter,
                depth + 1,
                surface,
            )?,
            None => "qwen35-json-val".to_string(),
        };
        *rule_counter += 1;
        let name = format!("q35n-{}-extra-kv", *rule_counter);
        rules.push((
            name.clone(),
            format!("{key_body} qwen35-json-colon {value_body}"),
        ));
        Some(name)
    };

    build_nested_obj_body(
        "q35n",
        req_kv,
        opt_kv,
        extra_kv,
        "qwen35-json-comma",
        rules,
        rule_counter,
    )
    .map(|inner| format!(r#""{{" {} "}}""#, inner))
}

/// iter-231b — nested `array` compiler (Qwen compact-JSON surface).
fn qwen35_nested_array(
    fn_name: &str,
    path: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
    depth: usize,
    surface: NestedSurface,
) -> Result<String, EmitterError> {
    let min = obj
        .get("minItems")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let max = obj.get("maxItems").and_then(serde_json::Value::as_u64);
    match obj.get("items") {
        None if min == 0 && max.is_none() => Ok("qwen35-json-arr".to_string()),
        None => Ok(bounded_array_body(
            "qwen35-json-val",
            "qwen35-json-comma",
            min,
            max,
            rules,
        )),
        Some(serde_json::Value::Object(_)) | Some(serde_json::Value::Bool(_)) => {
            let item_rule = nested_value_rule(
                fn_name,
                &format!("{}/items", path),
                obj.get("items").expect("items checked above"),
                rules,
                rule_counter,
                depth + 1,
                surface,
            )?;
            Ok(bounded_array_body(
                &item_rule,
                "qwen35-json-comma",
                min,
                max,
                rules,
            ))
        }
        Some(serde_json::Value::Array(_)) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "tuple-form items".to_string(),
        }),
        Some(_) => Err(EmitterError::UnsupportedSchemaFeature {
            fn_name: fn_name.to_string(),
            param_path: path.to_string(),
            feature: "non-object items".to_string(),
        }),
    }
}

/// iter-231b — shared nested-object inner builder.  Emits the
/// required-permutation + optional-Kleene-suffix body used by BOTH
/// families' nested object compilers (same contract as the top-level
/// parameter grammars): required keys in any order first, then optional
/// keys (plus the wildcard tail for open objects) in any order.
///
/// Returns the GBNF expression for the object's inner kv sequence (no
/// surrounding braces).
fn build_nested_obj_body(
    prefix: &str,
    req_kv: Vec<String>,
    opt_kv: Vec<String>,
    extra_kv: Option<String>,
    comma: &str,
    rules: &mut Vec<(String, String)>,
    rule_counter: &mut u32,
) -> Result<String, EmitterError> {
    let mut opt_items: Vec<String> = opt_kv;
    if let Some(eb) = &extra_kv {
        opt_items.push(format!("( {} )", eb));
    }

    if req_kv.is_empty() {
        // All-optional object: `( item ("," item)* )?` — {} accepted.
        if opt_items.is_empty() {
            // Closed object, no declared keys → empty body; caller wraps
            // braces: `{" "}` shape handled by the caller passing an empty
            // optional set for a closed object with properties that all
            // got filtered (defensive; today unreachable).
            return Ok(String::new());
        }
        *rule_counter += 1;
        let item_name = format!("{}-{}-item", prefix, *rule_counter);
        rules.push((item_name.clone(), format!("( {} )", opt_items.join(" | "))));
        Ok(format!("( {} ( {} {} )* )?", item_name, comma, item_name))
    } else {
        let req_top = build_nested_kv_permutation(
            &format!("{}-{}", prefix, *rule_counter),
            &req_kv,
            comma,
            rules,
        );
        if opt_items.is_empty() {
            Ok(req_top)
        } else {
            *rule_counter += 1;
            let opt_name = format!("{}-{}-opt", prefix, *rule_counter);
            rules.push((opt_name.clone(), format!("( {} )", opt_items.join(" | "))));
            Ok(format!("{} ( {} {} )*", req_top, comma, opt_name))
        }
    }
}

/// iter-231b — shared any-order permutation builder for nested kv rules.
/// Mirrors `build_qwen35_required_permutation` but parameterized on the
/// rule-name prefix + separator so both families' nested compilers share
/// one implementation.  Sub-rule names are content-addressed (sorted
/// join), so shared subsets across branches are emitted once.
fn build_nested_kv_permutation(
    set_name: &str,
    item_names: &[String],
    separator_lit: &str,
    rules: &mut Vec<(String, String)>,
) -> String {
    let mut sorted = item_names.to_vec();
    sorted.sort();

    if sorted.len() == 1 {
        return sorted[0].clone();
    }

    let rule_name = format!("{}-{}", set_name, sorted.join("-"));
    if rules.iter().any(|(n, _)| n == &rule_name) {
        return rule_name;
    }

    let mut alts: Vec<String> = Vec::new();
    for (i, item) in sorted.iter().enumerate() {
        let remaining: Vec<String> = sorted
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, s)| s.clone())
            .collect();
        let rest = build_nested_kv_permutation(set_name, &remaining, separator_lit, rules);
        alts.push(format!("{} {} {}", item, separator_lit, rest));
    }
    rules.push((rule_name.clone(), alts.join(" | ")));
    rule_name
}

/// Sanitize a property name for use as part of a GBNF rule name.
/// Replaces non-alphanumeric/dash chars with `-`.
fn sanitize_rule_name_local(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            out.push(c);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        out.push('x');
    }
    out
}

/// Silence the unused-import warning when the registry itself is only
/// touched by the engine (which isn't compiled in this test binary).
#[allow(dead_code)]
const _COMPILE_REFERENCES: fn() -> HashMap<String, ModelRegistration> = || HashMap::new();
