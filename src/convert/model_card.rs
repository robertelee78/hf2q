//! HuggingFace model-card metadata reader.
//!
//! Parses the YAML frontmatter from a HF model directory's `README.md`
//! to populate the `general.*` GGUF metadata fields that canonical
//! `convert_hf_to_gguf.py` writes via `gguf-py/gguf/metadata.py`
//! `Metadata.load()` (which delegates to `huggingface_hub`'s
//! `ModelCard.load` for the actual YAML extraction).
//!
//! Scope: minimal hand-rolled YAML reader covering only the subset of
//! keys the GGUF metadata emitter consumes (`license`, `base_model`,
//! `tags`, `language`). The frontmatter format on HF model cards is
//! consistent enough that a hand-rolled line parser handles it
//! correctly without pulling in a YAML crate (no FFI / no full YAML
//! processor — per the pure-Rust standing rule).
//!
//! Supported YAML subset:
//!   - `key: scalar`                         (plain scalar value)
//!   - `key: 'quoted scalar'`                (single-quoted scalar)
//!   - `key:\n  - item1\n  - item2\n`        (block-style list of
//!                                            strings)
//!
//! Anything outside this subset is silently ignored — a model card
//! with richer YAML (anchors, multi-line scalars, nested maps) still
//! parses without panicking; unknown fields just don't get emitted.
//! Per `[[feedback-no-loop-suppression-2026-05-17]]`: malformed
//! frontmatter returns `None` to the caller, which then skips the
//! `general.*` metadata block entirely rather than emitting half a
//! card.

use crate::backends::gguf::types::MetaValue;
use std::path::Path;

/// Parsed `generation_config.json` sampling defaults. Only the
/// canonical-emitted fields are tracked (`top_k`, `top_p`,
/// `temperature`). Other fields are silently ignored.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingConfig {
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub temperature: Option<f32>,
}

impl SamplingConfig {
    pub fn is_empty(&self) -> bool {
        self.top_k.is_none() && self.top_p.is_none() && self.temperature.is_none()
    }
}

/// Read `<dir>/generation_config.json` and extract the sampling
/// defaults that canonical's `Metadata.load_generation_config` +
/// `set_gguf_meta_model` emit as `general.sampling.{top_k, top_p,
/// temp}`. Returns `None` if the file doesn't exist or can't be
/// parsed.
pub fn parse_generation_config(dir: &Path) -> Option<SamplingConfig> {
    let path = dir.join("generation_config.json");
    let s = std::fs::read_to_string(&path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&s).ok()?;
    let mut cfg = SamplingConfig::default();
    if let Some(n) = v.get("top_k").and_then(|x| x.as_i64()) {
        cfg.top_k = Some(n as i32);
    }
    if let Some(n) = v.get("top_p").and_then(|x| x.as_f64()) {
        cfg.top_p = Some(n as f32);
    }
    if let Some(n) = v.get("temperature").and_then(|x| x.as_f64()) {
        cfg.temperature = Some(n as f32);
    }
    if cfg.is_empty() {
        None
    } else {
        Some(cfg)
    }
}

/// Emit the `general.*` KV pairs in canonical order (preserving
/// conditional gating on Option fields):
///
///   1. architecture       (from `arch_name` arg)
///   2. type = "model"
///   3. sampling.top_k     (when `generation_config.json` present)
///   4. sampling.top_p     (when present)
///   5. sampling.temp      (when present)
///   6. name               (mandatory; title-cased canonical display form)
///   7. author             (NOT emitted by hf2q — canonical only emits
///                          when `model_card['author']` is set)
///   8. version            (from `id_components.version`)
///   9. organization       (from `id_components.organization`)
///   10. finetune          (from `id_components.finetune`)
///   11. basename          (from `id_components.basename`)
///   12. description       (NOT emitted)
///   13. quantized_by      (NOT emitted)
///   14. size_label        (preferred `size_label_override`, else
///                          `id_components.size_label`)
///   15. license           (from `model_card.license`)
///   16. base_model.count + .{N}.{name,organization,repo_url}
///   17. tags
///   18. languages
///
/// The function returns the prelude as an ordered `Vec` so callers
/// can splice it into the larger metadata layout (architecture is
/// included as the first entry per canonical order).
pub fn emit_general_prelude(
    arch_name: &str,
    name: String,
    id_components: &ModelIdComponents,
    size_label_override: Option<&str>,
    model_card: Option<&ModelCard>,
    sampling: Option<&SamplingConfig>,
) -> Vec<(String, MetaValue)> {
    let mut kv: Vec<(String, MetaValue)> = Vec::with_capacity(32);
    kv.push((
        "general.architecture".into(),
        MetaValue::String(arch_name.into()),
    ));
    kv.push(("general.type".into(), MetaValue::String("model".into())));
    if let Some(s) = sampling {
        if let Some(v) = s.top_k {
            kv.push(("general.sampling.top_k".into(), MetaValue::I32(v)));
        }
        if let Some(v) = s.top_p {
            kv.push(("general.sampling.top_p".into(), MetaValue::F32(v)));
        }
        if let Some(v) = s.temperature {
            kv.push(("general.sampling.temp".into(), MetaValue::F32(v)));
        }
    }
    kv.push(("general.name".into(), MetaValue::String(name)));
    if let Some(v) = &id_components.version {
        kv.push(("general.version".into(), MetaValue::String(v.clone())));
    }
    if let Some(o) = &id_components.organization {
        kv.push(("general.organization".into(), MetaValue::String(o.clone())));
    }
    if let Some(f) = &id_components.finetune {
        kv.push(("general.finetune".into(), MetaValue::String(f.clone())));
    }
    if let Some(b) = &id_components.basename {
        kv.push(("general.basename".into(), MetaValue::String(b.clone())));
    }
    let size_label_final: Option<String> = size_label_override
        .map(String::from)
        .or_else(|| id_components.size_label.clone());
    if let Some(sl) = size_label_final {
        kv.push(("general.size_label".into(), MetaValue::String(sl)));
    }
    if let Some(card) = model_card {
        if let Some(license) = &card.license {
            kv.push(("general.license".into(), MetaValue::String(license.clone())));
        }
        if let Some(license_name) = &card.license_name {
            kv.push((
                "general.license.name".into(),
                MetaValue::String(license_name.clone()),
            ));
        }
        if let Some(license_link) = &card.license_link {
            kv.push((
                "general.license.link".into(),
                MetaValue::String(license_link.clone()),
            ));
        }
        if !card.base_models.is_empty() {
            kv.push((
                "general.base_model.count".into(),
                MetaValue::U32(card.base_models.len() as u32),
            ));
            for (i, entry) in card.base_models.iter().enumerate() {
                let (name, org, url) = split_base_model(&entry.raw);
                if let Some(name) = name {
                    kv.push((
                        format!("general.base_model.{i}.name"),
                        MetaValue::String(name),
                    ));
                }
                if let Some(org) = org {
                    kv.push((
                        format!("general.base_model.{i}.organization"),
                        MetaValue::String(org),
                    ));
                }
                if let Some(url) = url {
                    kv.push((
                        format!("general.base_model.{i}.repo_url"),
                        MetaValue::String(url),
                    ));
                }
            }
        }
        if !card.tags.is_empty() {
            kv.push((
                "general.tags".into(),
                MetaValue::ArrayString(card.tags.clone()),
            ));
        }
        if !card.languages.is_empty() {
            kv.push((
                "general.languages".into(),
                MetaValue::ArrayString(card.languages.clone()),
            ));
        }
    }
    kv
}

/// Emit the `general.{quantization_version, file_type}` postlude
/// in canonical order (verified position 50-51 of the Q8_0 GGUF
/// dumps for both Gemma 4 and Nomic v2-moe). These come AFTER the
/// tokenizer block in canonical's combined convert+quantize output.
pub fn emit_general_postlude(file_type: u32) -> Vec<(String, MetaValue)> {
    vec![
        ("general.quantization_version".into(), MetaValue::U32(2)),
        ("general.file_type".into(), MetaValue::U32(file_type)),
    ]
}

/// One entry in the `base_model:` list of the YAML frontmatter.
/// HuggingFace convention is `"<org>/<repo>"` (e.g.
/// `"nomic-ai/nomic-embed-text-v2-moe-unsupervised"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseModelEntry {
    /// Raw `<org>/<repo>` string as it appears in the YAML.
    pub raw: String,
}

/// Parsed YAML frontmatter from `README.md`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelCard {
    /// `license: apache-2.0` → `Some("apache-2.0")`. Canonical
    /// `Metadata.load` reads this as `general.license`.
    pub license: Option<String>,
    /// `license_name:` → `general.license.name`. Used when the
    /// `license:` value is non-SPDX (e.g. `"other"`) and the model
    /// card carries a custom name. Canonical `metadata.py:553-554`.
    pub license_name: Option<String>,
    /// `license_link:` → `general.license.link`. Path / URL pointing
    /// to a license file or webpage. Canonical `metadata.py:555-556`.
    pub license_link: Option<String>,
    /// `tags:` list → tags vector. Emitted as `general.tags` (array
    /// of strings). HF convention: kebab-case tags.
    pub tags: Vec<String>,
    /// `language:` list → language codes (ISO 639-1 typically).
    /// Emitted as `general.languages` (NOTE plural; canonical's
    /// `add_languages` writes the GGUF key `general.languages` from
    /// the singular YAML `language` key).
    pub languages: Vec<String>,
    /// `base_model:` list → base model entries. Emitted as
    /// `general.base_model.count` + `general.base_model.<i>.{name,
    /// organization, repo_url}` per `metadata.py:685-704`.
    pub base_models: Vec<BaseModelEntry>,
}

impl ModelCard {
    /// Whether any of the parsed fields are non-empty.
    pub fn is_empty(&self) -> bool {
        self.license.is_none()
            && self.license_name.is_none()
            && self.license_link.is_none()
            && self.tags.is_empty()
            && self.languages.is_empty()
            && self.base_models.is_empty()
    }
}

/// Read `<dir>/README.md` and parse its YAML frontmatter (the block
/// between two `---` lines at the very top of the file). Returns
/// `None` if there's no README.md, no frontmatter block, or the file
/// can't be read. Returns `Some(ModelCard::default())` if the
/// frontmatter exists but contains no keys we recognize.
pub fn parse_readme_frontmatter(dir: &Path) -> Option<ModelCard> {
    let readme_path = dir.join("README.md");
    let contents = std::fs::read_to_string(&readme_path).ok()?;

    // Extract the frontmatter block: must START with `---\n` and end
    // with a line containing exactly `---`. Anything outside is the
    // markdown body, which we don't parse.
    let frontmatter = extract_frontmatter_block(&contents)?;
    Some(parse_yaml_frontmatter(frontmatter))
}

/// Extract the text between the two `---` delimiters at the start of
/// a README.md. Returns `None` if the file doesn't start with the
/// frontmatter sentinel.
fn extract_frontmatter_block(contents: &str) -> Option<&str> {
    let trimmed_start = contents.trim_start_matches('\u{FEFF}'); // strip BOM if present
    let after_first = trimmed_start.strip_prefix("---\n").or_else(|| {
        // Tolerate CRLF line endings on the sentinel line.
        trimmed_start.strip_prefix("---\r\n")
    })?;
    let close_idx = after_first
        .find("\n---\n")
        .or_else(|| after_first.find("\n---\r\n"))?;
    Some(&after_first[..close_idx])
}

/// Parse the YAML frontmatter text (between the `---` sentinels) into
/// a [`ModelCard`]. Hand-rolled line scanner — see module-level docs
/// for the supported subset.
fn parse_yaml_frontmatter(text: &str) -> ModelCard {
    let mut card = ModelCard::default();
    let mut lines = text.lines().peekable();
    // `pipeline_tag` is collected separately and APPENDED to `tags`
    // at the end, matching canonical `metadata.py:556-557`:
    //   use_array_model_card_metadata("tags", "tags")
    //   use_array_model_card_metadata("tags", "pipeline_tag")
    // Canonical's call order means `pipeline_tag` always lands AFTER
    // the YAML `tags:` entries regardless of which appears first in
    // the YAML file.
    let mut pipeline_tag: Option<String> = None;

    while let Some(line) = lines.next() {
        if line.is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        // Top-level key always starts at column 0 with non-whitespace.
        if line.starts_with(char::is_whitespace) {
            // Stray indented line — shouldn't reach here in
            // well-formed frontmatter (block list items are consumed
            // by the list reader below).
            continue;
        }
        let Some(colon) = line.find(':') else {
            continue;
        };
        let key = line[..colon].trim();
        let after_colon = line[colon + 1..].trim();

        match key {
            "license" => {
                if !after_colon.is_empty() {
                    card.license = Some(unquote_scalar(after_colon).to_string());
                }
            }
            "license_name" => {
                if !after_colon.is_empty() {
                    card.license_name = Some(unquote_scalar(after_colon).to_string());
                }
            }
            "license_link" => {
                if !after_colon.is_empty() {
                    card.license_link = Some(unquote_scalar(after_colon).to_string());
                }
            }
            "tags" => {
                card.tags = read_block_list(&mut lines);
            }
            // Canonical `metadata.py:557` appends `pipeline_tag` to the
            // `tags` array AFTER tags itself is set. We accumulate
            // here and append below.
            "pipeline_tag" => {
                if !after_colon.is_empty() {
                    pipeline_tag = Some(unquote_scalar(after_colon).to_string());
                }
            }
            "language" => {
                card.languages = read_block_list(&mut lines);
            }
            "base_model" => {
                card.base_models = read_block_list(&mut lines)
                    .into_iter()
                    .map(|raw| BaseModelEntry { raw })
                    .collect();
            }
            _ => {
                // Unknown key — if it has a value-less colon (next
                // lines are list items), skip past them so the next
                // top-level key parses cleanly.
                if after_colon.is_empty() {
                    let _ = read_block_list(&mut lines);
                }
            }
        }
    }

    if let Some(pt) = pipeline_tag {
        card.tags.push(pt);
    }

    card
}

/// Read a block-style list (`  - item1\n  - item2\n`) following a
/// `key:`-only line. Stops at the first non-list-item line (blank or
/// new top-level key) and leaves the cursor positioned to re-read
/// that line in the outer loop.
fn read_block_list<'a, I>(lines: &mut std::iter::Peekable<I>) -> Vec<String>
where
    I: Iterator<Item = &'a str>,
{
    let mut out = Vec::new();
    while let Some(&peek) = lines.peek() {
        let trimmed = peek.trim_start();
        if let Some(item) = trimmed.strip_prefix("- ") {
            let _ = lines.next();
            out.push(unquote_scalar(item.trim()).to_string());
            continue;
        }
        // Some YAML emitters write `-item` without the space — accept
        // it for robustness, but require the dash to be the first
        // non-whitespace char.
        if let Some(item) = trimmed.strip_prefix('-') {
            // Reject empty `-` and `-` followed by non-list content
            // (e.g. a key continuation). The HF model-card convention
            // is `- value` with a space, so this branch should be rare.
            if item.starts_with(' ') {
                let _ = lines.next();
                out.push(unquote_scalar(item.trim()).to_string());
                continue;
            }
        }
        // Anything else stops the list.
        break;
    }
    out
}

/// Strip surrounding single or double quotes from a YAML scalar.
/// HF model cards quote scalars when the value would otherwise be
/// interpreted as a YAML 1.1 magic value (e.g. `'no'` for the
/// Norwegian language code, which YAML 1.1 parses as `false`).
fn unquote_scalar(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'\'' && last == b'\'') || (first == b'"' && last == b'"') {
            return &s[1..s.len() - 1];
        }
    }
    s
}

/// Derive `general.base_model.<i>.{name, organization, repo_url}` for
/// a single base-model entry. Mirrors canonical's title-case + URL
/// builder used implicitly by `Metadata` when emitting the
/// per-base-model KV block.
///
/// Inputs:
///   - `raw = "nomic-ai/nomic-embed-text-v2-moe-unsupervised"`
/// Returns:
///   - name = `"Nomic Embed Text v2 Moe Unsupervised"`
///   - organization = `"Nomic Ai"`
///   - repo_url = `"https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-unsupervised"`
///
/// Returns `(None, None, None)` if `raw` doesn't contain a `/`
/// (canonical would skip the entry).
pub fn split_base_model(raw: &str) -> (Option<String>, Option<String>, Option<String>) {
    let Some((org, name)) = raw.split_once('/') else {
        return (None, None, None);
    };
    let pretty_org = title_case_hyphenated(org);
    let pretty_name = title_case_hyphenated(name);
    let repo_url = format!("https://huggingface.co/{org}/{name}");
    (Some(pretty_name), Some(pretty_org), Some(repo_url))
}

/// Format a parameter count using the canonical rounded-notation
/// rule. The integer
/// `min_digits` constraint controls how many decimal places are used:
/// canonical's `size_label` callers pass `min_digits=2`.
///
/// Format rules:
///   - `n > 1e12` → scale by 1e-12, suffix `T`
///   - `n > 1e9`  → scale by 1e-9,  suffix `B`
///   - `n > 1e6`  → scale by 1e-6,  suffix `M`
///   - else        → scale by 1e-3,  suffix `K`
///
/// Decimal places = `max(min_digits - digits_of_integer_part_of_round(scaled), 0)`.
/// Examples (min_digits=2):
///   - 277_036_864 → "277M"   (round(277) has 3 digits, decimals = 0)
///   - 1_500_000_000 → "1.5B" (round(1.5) = 2, 1 digit, decimals = 1)
///   - 27_000_000 → "27M"     (2 digits, decimals = 0)
pub fn format_param_count_rounded(n: u64, min_digits: usize) -> String {
    let n_abs = n as f64;
    let (scaled, suffix) = if n_abs > 1e12 {
        (n_abs * 1e-12, 'T')
    } else if n_abs > 1e9 {
        (n_abs * 1e-9, 'B')
    } else if n_abs > 1e6 {
        (n_abs * 1e-6, 'M')
    } else {
        (n_abs * 1e-3, 'K')
    };
    // Python's `round(x)` is half-to-even. f64's `round()` is
    // half-away-from-zero, which differs only at exact .5 boundaries.
    // For real model params this is negligible; we use the harness's
    // native rounding here.
    let rounded_int = scaled.round() as i64;
    let int_str_len = rounded_int.abs().to_string().trim_start_matches('0').len();
    let fix = min_digits.saturating_sub(int_str_len);
    format!("{scaled:.*}{suffix}", fix)
}

/// Compute the canonical `general.size_label` string for an MoE
/// model from per-tensor (size, is_expert_tensor) pairs and the
/// expert count. Mirrors `gguf-py/gguf/utility.py:44-52`:
///
/// ```text
/// if expert_count > 0:
///     pretty_size = round(abs(shared) + abs(expert_per_one_expert))
///     size_label = f"{expert_count}x{pretty_size}"
/// else:
///     size_label = round(abs(total))
/// ```
///
/// Inputs:
///   - `tensors`: yields `(size_in_elements, is_expert)` for each
///     tensor in the model. `is_expert` semantics: the tensor lives
///     INSIDE an MoE expert pool — its element count is divided by
///     `expert_count` to compute per-expert params.
///   - `expert_count`: total expert pool size (0 for non-MoE models).
pub fn compute_size_label(
    tensors: impl IntoIterator<Item = (u64, bool)>,
    expert_count: u32,
) -> String {
    let mut shared_params: u64 = 0;
    let mut expert_params: u64 = 0;
    let mut total: u64 = 0;
    for (size, is_expert) in tensors {
        total += size;
        if is_expert && expert_count > 0 {
            expert_params += size / (expert_count as u64);
        } else {
            shared_params += size;
        }
    }
    if expert_count > 0 {
        let pretty = format_param_count_rounded(shared_params + expert_params, 2);
        format!("{expert_count}x{pretty}")
    } else {
        format_param_count_rounded(total, 2)
    }
}

/// Result of parsing a HuggingFace model id (e.g.
/// `"nomic-ai/nomic-xlm-2048"`) into its canonical name components.
///
/// All fields are `None` when the input doesn't decompose into the
/// expected `<org>/<basename>(-<size_label>)?(-<finetune>)?(-<version>)?`
/// pattern. Canonical returns `(None,) * 6` for these cases; we
/// mirror by returning a default-constructed struct.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelIdComponents {
    /// `model_full_name_component` — the part after the `/` (or the
    /// whole input if no `/`). Title-cased with spaces for the GGUF
    /// `general.name` field per canonical's observed output.
    pub name: Option<String>,
    /// `org_component` — title-cased to match canonical's
    /// `general.organization` output (e.g. `"nomic-ai"` → `"Nomic Ai"`).
    pub organization: Option<String>,
    /// `basename` — the leading alphabetic-starting parts before the
    /// first version/size/finetune marker. Lowercase, hyphen-joined.
    pub basename: Option<String>,
    /// `finetune` — joined finetune-marker parts (e.g. `"chat"`,
    /// `"instruct"`). Lowercase, hyphen-joined.
    pub finetune: Option<String>,
    /// `version` — joined version-marker parts (e.g. `"v2"`, `"2048"`).
    /// Lowercase, hyphen-joined.
    pub version: Option<String>,
    /// `size_label` — joined size-marker parts (e.g. `"7B"`, `"8x7B"`).
    /// NOT computed by this function — populated only when the size
    /// label is part of the model id itself; the param-count-derived
    /// size_label needs a tensor walk and is handled separately by
    /// the caller.
    pub size_label: Option<String>,
}

/// Splits a
/// HuggingFace model id like `"nomic-ai/nomic-xlm-2048"` into the
/// canonical-equivalent components emitted as `general.*` GGUF
/// metadata keys.
///
/// Heuristic rules (in scan order, per part of the dash-split name):
///   - Version markers: `(v|iter)?\d+(\.\d+)*` regex (case-insensitive).
///     Pure-numeric parts (`"2048"`) and `v`-prefixed (`"v2"`,
///     `"v1.5"`) both match.
///   - Quant types: `i?q\d(_\w)*` or `b?fp?(16|32)`. Uppercased.
///   - Size labels (only when not at index 0): regex
///     `(([A]|\d+[x])?\d+([._]\d+)?[KMBT][\d]?|small|mini|medium|large|x?xl)`.
///     Per-format normalization (lower-case kmbt, underscore→dot, etc).
///   - Finetune markers (only when not at index 0):
///     `chat|instruct|vision|lora`.
///   - Everything else: if at the start of the name and starts with
///     an alphabetic character (or is a version part), tagged as
///     `basename`. Once a non-basename part appears, all subsequent
///     untagged parts are tagged `finetune`.
///   - Trailing version parts that were also tagged `basename` lose
///     their basename annotation (so `v2` in `nomic-xlm-v2` becomes
///     just `version`).
///
/// If `size_label`, `finetune`, AND `version` would all be `None`
/// after parsing, the basename is also cleared — canonical's "too
/// ambiguous" exit at `metadata.py:358-361`.
pub fn get_model_id_components(model_id: &str) -> ModelIdComponents {
    let mut out = ModelIdComponents::default();
    if model_id.contains(' ') {
        // "human sentence" form; canonical preserves it as the name.
        out.name = Some(model_id.to_string());
        return out;
    }
    let (org_component, full_name) = match model_id.split_once('/') {
        Some((org, name)) if !org.starts_with('.') => (Some(org), name),
        _ => (None, model_id),
    };

    if full_name.is_empty() {
        return out;
    }

    let mut name_parts: Vec<String> = full_name
        .split('-')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let n = name_parts.len();
    let mut tags: Vec<NameTagSet> = (0..n).map(|_| NameTagSet::default()).collect();

    for (i, part) in name_parts.iter_mut().enumerate() {
        if is_version_marker(part) {
            tags[i].version = true;
        } else if let Some(upper) = quant_type_uppercased(part) {
            tags[i].kind = true;
            *part = upper;
        } else if i > 0 {
            if let Some(normalized) = normalize_size_label(part) {
                tags[i].size_label = true;
                *part = normalized;
            } else if matches!(
                part.to_ascii_lowercase().as_str(),
                "chat" | "instruct" | "vision" | "lora"
            ) {
                tags[i].finetune = true;
            }
        }
    }

    // Ignore word-based size labels when there's at least one
    // number-based one present.
    let has_numeric_size_label = name_parts
        .iter()
        .zip(tags.iter())
        .filter(|(_, t)| t.size_label)
        .any(|(n, _)| n.chars().any(|c| c.is_ascii_digit()));
    if has_numeric_size_label {
        for (part, t) in name_parts.iter().zip(tags.iter_mut()) {
            if t.size_label && part.chars().all(|c| c.is_alphabetic()) {
                t.size_label = false;
            }
        }
    }

    // Find basename: walk left-to-right. At-start untagged
    // alphabetic-starting parts (or version parts) become basename;
    // once a non-basename part appears, subsequent untagged parts
    // become finetune.
    let mut at_start = true;
    for (part, t) in name_parts.iter().zip(tags.iter_mut()) {
        let untagged = !t.has_any();
        if at_start
            && ((untagged && part.chars().next().is_some_and(|c| c.is_alphabetic())) || t.version)
        {
            t.basename = true;
        } else {
            at_start = false;
            if !t.has_any() {
                t.finetune = true;
            }
        }
    }

    // Remove basename annotation from trailing version parts.
    for t in tags.iter_mut().rev() {
        if t.basename && t.count() > 1 {
            t.basename = false;
        } else {
            break;
        }
    }

    let basename = collect_joined(&name_parts, &tags, |t| t.basename);
    let size_label = collect_joined_dedup(&name_parts, &tags, |t| t.size_label);
    let finetune = collect_joined(&name_parts, &tags, |t| t.finetune);
    let version = collect_joined(&name_parts, &tags, |t| t.version && !t.basename);

    let too_ambiguous = size_label.is_none() && finetune.is_none() && version.is_none();
    let final_basename = if too_ambiguous { None } else { basename };

    out.name = Some(title_case_hyphenated(full_name));
    out.organization = org_component.map(title_case_hyphenated);
    out.basename = final_basename;
    out.finetune = finetune;
    out.version = version;
    out.size_label = size_label;
    out
}

/// Tag-set helper for `get_model_id_components`. Each name part may
/// carry multiple tags simultaneously (e.g. `v2` is both basename
/// and version until the trailing-version cleanup removes basename).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct NameTagSet {
    basename: bool,
    size_label: bool,
    finetune: bool,
    version: bool,
    kind: bool,
}

impl NameTagSet {
    fn has_any(&self) -> bool {
        self.basename || self.size_label || self.finetune || self.version || self.kind
    }
    fn count(&self) -> usize {
        (self.basename as usize)
            + (self.size_label as usize)
            + (self.finetune as usize)
            + (self.version as usize)
            + (self.kind as usize)
    }
}

fn collect_joined<F>(parts: &[String], tags: &[NameTagSet], pred: F) -> Option<String>
where
    F: Fn(&NameTagSet) -> bool,
{
    let joined: String = parts
        .iter()
        .zip(tags.iter())
        .filter(|(_, t)| pred(t))
        .map(|(p, _)| p.as_str())
        .collect::<Vec<_>>()
        .join("-");
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

fn collect_joined_dedup<F>(parts: &[String], tags: &[NameTagSet], pred: F) -> Option<String>
where
    F: Fn(&NameTagSet) -> bool,
{
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (part, t) in parts.iter().zip(tags.iter()) {
        if pred(t) && seen.insert(part.clone()) {
            out.push(part.as_str());
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out.join("-"))
    }
}

/// Match canonical's version regex `(v|iter)?\d+([.]\d+)*`
/// (case-insensitive). Differs slightly from
/// [`is_version_part`] used by `title_case_hyphenated`: the
/// former also matches pure-numeric parts like `"2048"`, the
/// latter only `v`/`iter` prefixed.
fn is_version_marker(part: &str) -> bool {
    let lower = part.to_ascii_lowercase();
    let rest = lower
        .strip_prefix('v')
        .or_else(|| lower.strip_prefix("iter"))
        .unwrap_or(&lower);
    if rest.is_empty() {
        return false;
    }
    let mut chars = rest.chars().peekable();
    if !chars.peek().is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            chars.next();
        } else {
            break;
        }
    }
    while let Some(&c) = chars.peek() {
        if c != '.' {
            return false;
        }
        chars.next();
        if !chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            return false;
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_digit() {
                chars.next();
            } else {
                break;
            }
        }
    }
    true
}

/// Match `i?q\d(_\w)*|b?fp?(16|32)` (case-insensitive). Returns the
/// uppercased form when matched, `None` otherwise.
fn quant_type_uppercased(part: &str) -> Option<String> {
    let lower = part.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    // Check b?fp?(16|32) variants first.
    if matches!(
        lower.as_str(),
        "fp16" | "fp32" | "bfp16" | "bfp32" | "f16" | "f32" | "bf16" | "bf32"
    ) {
        return Some(part.to_ascii_uppercase());
    }
    // Check `i?q\d(_\w)*` (e.g. `q4`, `q4_k`, `q4_k_m`, `iq2_xxs`).
    let mut idx = 0;
    if bytes.get(idx) == Some(&b'i') {
        idx += 1;
    }
    if bytes.get(idx) != Some(&b'q') {
        return None;
    }
    idx += 1;
    if !bytes.get(idx).is_some_and(|b| b.is_ascii_digit()) {
        return None;
    }
    idx += 1;
    while idx < bytes.len() {
        if bytes[idx] != b'_' {
            return None;
        }
        idx += 1;
        if idx >= bytes.len() || !(bytes[idx].is_ascii_alphanumeric()) {
            return None;
        }
        while idx < bytes.len() && bytes[idx].is_ascii_alphanumeric() {
            idx += 1;
        }
    }
    Some(part.to_ascii_uppercase())
}

/// Match the size-label regex (e.g. `"7B"`, `"13B"`, `"8x7B"`,
/// `"1.5B"`, `"500M"`). Returns the normalized form (kmbt
/// upper-cased, underscores converted to dots) when matched, `None`
/// otherwise.
///
/// Mirrors `metadata.py:286-315`. We omit the LoRA-vs-context-length
/// disambiguation branch (`total_params != 0` check) since hf2q
/// doesn't pass `total_params` into the heuristic — it computes
/// `size_label` from the tensor walk independently.
fn normalize_size_label(part: &str) -> Option<String> {
    let lower = part.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "small" | "mini" | "medium" | "large" | "xl" | "xxl"
    ) {
        return Some(part.to_string());
    }
    // `(([A]|\d+[x])?\d+([._]\d+)?[KMBT][\d]?)`. Strict regex
    // implemented as a small state machine.
    let bytes = lower.as_bytes();
    let mut idx = 0;
    // Optional prefix: `A` or `\d+x`.
    if bytes.get(idx) == Some(&b'a') {
        idx += 1;
    } else {
        let start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx > start && bytes.get(idx) == Some(&b'x') {
            idx += 1;
        } else {
            idx = 0;
        }
    }
    // Core: `\d+([._]\d+)?`.
    let core_start = idx;
    while idx < bytes.len() && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx == core_start {
        return None;
    }
    if let Some(&b) = bytes.get(idx) {
        if b == b'.' || b == b'_' {
            idx += 1;
            let frac_start = idx;
            while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
            if idx == frac_start {
                return None;
            }
        }
    }
    // Suffix: `[KMBT][\d]?`.
    let suffix_idx = idx;
    let suffix_char = bytes.get(idx)?;
    if !matches!(*suffix_char, b'k' | b'm' | b'b' | b't') {
        return None;
    }
    idx += 1;
    if let Some(b) = bytes.get(idx) {
        if b.is_ascii_digit() {
            idx += 1;
        }
    }
    if idx != bytes.len() {
        return None;
    }

    // Normalize: underscore → dot, kmbt → upper.
    let mut out: Vec<u8> = part.bytes().collect();
    for b in out.iter_mut() {
        if *b == b'_' {
            *b = b'.';
        }
    }
    if let Some(b) = out.get_mut(suffix_idx) {
        b.make_ascii_uppercase();
    }
    Some(String::from_utf8(out).expect("ASCII-only"))
}

/// Title-case a hyphenated identifier the way canonical
/// `Metadata.load` does for the `base_model.name` / `organization`
/// fields. Splits on `-`, capitalizes the first letter of each part,
/// joins with single spaces. Numeric parts (like `v2`) stay
/// lower-case if they start with a letter+digit pattern? Actually,
/// canonical title-cases regardless ("v2-moe" → "v2 Moe"). Verified
/// against `general.base_model.0.name = 'Nomic Embed Text v2 Moe
/// Unsupervised'` in the canonical Q8_0 dump for nomic v2-moe.
fn title_case_hyphenated(s: &str) -> String {
    // Canonical rule:
    //   return ' '.join([w.title() if w.islower() and not re.match(
    //       r'^(v\d+(?:\.\d+)*|\d.*)$', w) else w
    //       for w in string.strip().replace('-', ' ').split()])
    //
    // Algorithm: split on `-`, then per-word — if the word is all
    // lowercase (Python `str.islower()` true: has cased chars and
    // none are uppercase) AND does NOT match `v\d+(.\d+)*` or
    // `\d.*`, apply Python's `str.title()` (uppercase each
    // alphabetic block separated by non-alpha). Otherwise keep
    // as-is.
    //
    // Examples (verified against canonical's output):
    //   "google-gemma-4-26b-a4b-it" → "Google Gemma 4 26b A4B It"
    //     - "google"/"gemma"/"it" → title → "Google"/"Gemma"/"It"
    //     - "4" → not lowercase (no cased chars) → keep "4"
    //     - "26b" → matches `\d.*` → keep "26b"
    //     - "a4b" → lowercase, no regex match → title → "A4B"
    //   "nomic-xlm-2048" → "Nomic Xlm 2048"
    //   "Meta-Llama-3-8B-Instruct" → "Meta Llama 3 8B Instruct"
    //     - all words already mixed-case → islower=False → keep
    //   "nomic-embed-text-v2-moe-unsupervised"
    //     → "Nomic Embed Text v2 Moe Unsupervised"
    //     - "v2" → matches `v\d+` → keep
    s.split('-')
        .filter(|p| !p.is_empty())
        .map(|part| {
            if should_title_case(part) {
                python_str_title(part)
            } else {
                part.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Mirrors Python's `str.islower()` for a single word:
///   - Returns True if there is at least one cased character AND all
///     cased characters are lowercase.
///   - Returns False if there are no cased characters (e.g. "4",
///     "123") or if any cased character is uppercase.
fn is_python_islower(s: &str) -> bool {
    let mut has_cased = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            has_cased = true;
            if !c.is_lowercase() {
                return false;
            }
        }
    }
    has_cased
}

/// Mirrors canonical's regex `^(v\d+(?:\.\d+)*|\d.*)$` — match if the
/// word is a version marker like `v2`, `v1.5` OR starts with a digit
/// like `26b`, `7B`, `8x7B`.
fn is_version_or_digit_start(s: &str) -> bool {
    // `v\d+(\.\d+)*` variant
    if let Some(rest) = s.strip_prefix('v') {
        if !rest.is_empty() && rest.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            let mut chars = rest.chars().peekable();
            while let Some(&c) = chars.peek() {
                if c.is_ascii_digit() {
                    chars.next();
                } else {
                    break;
                }
            }
            let mut all_match = true;
            while let Some(&c) = chars.peek() {
                if c != '.' {
                    all_match = false;
                    break;
                }
                chars.next();
                if !chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                    all_match = false;
                    break;
                }
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_digit() {
                        chars.next();
                    } else {
                        break;
                    }
                }
            }
            if all_match && chars.peek().is_none() {
                return true;
            }
        }
    }
    // `\d.*` variant — word starts with a digit.
    s.chars().next().is_some_and(|c| c.is_ascii_digit())
}

fn should_title_case(s: &str) -> bool {
    is_python_islower(s) && !is_version_or_digit_start(s)
}

/// Port of Python's `str.title()`: capitalize the first letter of
/// each alphabetic block (separated by any non-alphabetic char),
/// lowercase the rest.
fn python_str_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_is_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if !prev_is_alpha {
                out.extend(c.to_uppercase());
            } else {
                out.extend(c.to_lowercase());
            }
            prev_is_alpha = true;
        } else {
            out.push(c);
            prev_is_alpha = false;
        }
    }
    out
}

/// Detect a version-marker name part like `v2`, `v1.5`, `iter3`.
/// Used historically by `title_case_hyphenated` before the
/// `id_to_title` rewrite; retained for legacy callers + tests.
/// Mirrors canonical's version regex at `metadata.py:279`:
/// `(v|iter)?\d+([.]\d+)*` — but here we use the stricter form
/// `(v|iter)\d+(\.\d+)*` because pure-numeric parts like `2048` are
/// title-case fine (no leading letter to upper).
#[allow(dead_code)]
fn is_version_part(part: &str) -> bool {
    let lower = part.to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix('v') {
        r
    } else if let Some(r) = lower.strip_prefix("iter") {
        r
    } else {
        return false;
    };
    // Must have at least one digit, optionally followed by `.<digits>`
    // sequences. `v` alone or `iter` alone is not a version part.
    if rest.is_empty() {
        return false;
    }
    let mut chars = rest.chars().peekable();
    // First chunk: one or more digits.
    if !chars.peek().is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            chars.next();
        } else {
            break;
        }
    }
    // Optional `.<digits>` repetitions.
    while let Some(&c) = chars.peek() {
        if c != '.' {
            return false;
        }
        chars.next();
        if !chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            return false;
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_digit() {
                chars.next();
            } else {
                break;
            }
        }
    }
    true
}
