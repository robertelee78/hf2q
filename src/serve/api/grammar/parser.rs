//! GBNF parser.
//!
//! Input: a `.gbnf` grammar text (e.g. `json.gbnf`).
//! Output: an encoded rule set of `Vec<Vec<GretElement>>` where each rule is
//! a list of elements terminated by `End`, with `Alt` separating
//! alternatives. This binary encoding matches the peer's exactly so the
//! two runtimes can share fixtures.
//!
//! Implementation notes:
//!   - Operates on `&[u8]` via index arithmetic rather than `&str`.
//!   - UTF-8 code points are decoded to `u32` scalars (not Rust `char`); the
//!     parser stores grammar chars as `u32` throughout.
//!   - Repetition expansion (`S{m,n}`, `S*`, `S+`, `S?`) rewrites to
//!     synthesized sub-rules identically to the peer, so a `json.gbnf`
//!     parsed here produces a byte-identical rule set.
//!
//! Errors are recoverable via `Result<Grammar, ParseError>`. `parser::parse`
//! returns the grammar on success and a `ParseError` pointing at the
//! offending byte offset on failure.

use std::collections::HashMap;

/// Grammar-element type. Wire-compatible with the peer's `llama_gretype`:
/// the u8 discriminants match so fixtures cross-compare cleanly.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GretType {
    End = 0,
    Alt = 1,
    RuleRef = 2,
    Char = 3,
    CharNot = 4,
    CharRngUpper = 5,
    CharAlt = 6,
    CharAny = 7,
    Token = 8,
    TokenNot = 9,
    /// hf2q-local extension: match any non-EOG vocabulary token.
    TokenAny = 10,
    /// hf2q-local extension: value is the count of following set members.
    TokenNotSet = 11,
    /// Continuation member for the preceding `TokenNotSet` element.
    TokenSetMember = 12,
}

impl GretType {
    pub fn is_char_element(self) -> bool {
        matches!(
            self,
            GretType::Char
                | GretType::CharNot
                | GretType::CharAlt
                | GretType::CharRngUpper
                | GretType::CharAny
        )
    }
}

/// A single grammar element: a type + a 32-bit value interpreted per type.
/// For `Char*` types `value` is a Unicode code point, for `RuleRef` it is a
/// rule id, and for token elements it is a tokenizer token id. `TokenAny`'s
/// value is unused, while `TokenNotSet` stores the count of immediately
/// following sorted `TokenSetMember` IDs. For `End` / `Alt` / `CharAny` it is
/// unused (stored as 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GretElement {
    pub ty: GretType,
    pub value: u32,
}

impl GretElement {
    pub fn new(ty: GretType, value: u32) -> Self {
        Self { ty, value }
    }
}

/// The full parsed grammar: a list of rules (each rule is a Vec of elements
/// ending in `End`, with `Alt` separating alternatives) plus a name → rule-id
/// map for lookup + printing.
#[derive(Debug, Clone, PartialEq)]
pub struct Grammar {
    pub rules: Vec<Vec<GretElement>>,
    pub symbol_ids: HashMap<String, u32>,
}

impl Grammar {
    pub fn rule(&self, id: u32) -> Option<&[GretElement]> {
        self.rules.get(id as usize).map(|v| v.as_slice())
    }

    /// Return the rule id for `name`, or `None` if not defined.
    pub fn rule_id(&self, name: &str) -> Option<u32> {
        self.symbol_ids.get(name).copied()
    }

    pub fn rule_name(&self, id: u32) -> Option<&str> {
        self.symbol_ids
            .iter()
            .find(|(_, v)| **v == id)
            .map(|(k, _)| k.as_str())
    }
}

/// Parse error with byte offset into the original grammar string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub offset: usize,
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "grammar parse error at byte {}: {}",
            self.offset, self.message
        )
    }
}
impl std::error::Error for ParseError {}

impl ParseError {
    /// Whether parsing stopped only because a textual token terminal must be
    /// resolved against the selected model's tokenizer. Callers may defer
    /// this one condition until model resolution; every other parse error is
    /// request-local and must fail immediately.
    pub(crate) fn requires_tokenizer(&self) -> bool {
        self.message == "textual token terminal requires a tokenizer resolver"
    }
}

// ---------------------------------------------------------------------------
// Max repetition threshold. Prevents grammars like `a{999999}` from
// exploding.
// ---------------------------------------------------------------------------
const MAX_REPETITION_THRESHOLD: u64 = 2000;
// 4MB: the campaign's floored automata (W5/W6 arms) run ~2.3MB; the request
// layer cap (MAX_RAW_CONSTRAINT_BYTES) matches this value.
const MAX_RAW_GRAMMAR_BYTES: usize = 4 * 1024 * 1024;
const MAX_GRAMMAR_RULES: usize = 262_144;
const MAX_GRAMMAR_ELEMENTS: usize = 4_194_304;
/// Maximum explicitly excluded IDs in one local token-set terminal. The set
/// is stored compactly; the vocabulary is never enumerated.
const MAX_TOKEN_SET_MEMBERS: usize = 1024;

// ---------------------------------------------------------------------------
// Top-level parser
// ---------------------------------------------------------------------------

/// Parse a GBNF grammar string. Returns `Err(ParseError)` on malformed input.
pub fn parse(src: &str) -> Result<Grammar, ParseError> {
    parse_impl(src, None, true)
}

/// Parse compiler-generated GBNF after its original untrusted input has
/// already passed the 1 MiB request limit. Generated grammar expansion is
/// governed by the rule/element limits, not by the wire-size limit.
pub(crate) fn parse_generated(src: &str) -> Result<Grammar, ParseError> {
    parse_impl(src, None, false)
}

/// Parse GBNF with a model-bound textual token resolver.
///
/// Numeric `<[id]>` forms bypass the resolver. For textual forms, `resolver`
/// receives the complete bracketed lexeme (for example `<think>`) and must
/// return exactly one tokenizer token id or a diagnostic explaining why the
/// lexeme is not one token. This mirrors the peer's `add_special=false,
/// parse_special=true` single-token requirement without coupling the grammar
/// module to one tokenizer implementation.
pub fn parse_with_token_resolver<F>(src: &str, mut resolver: F) -> Result<Grammar, ParseError>
where
    F: FnMut(&str) -> Result<u32, String>,
{
    parse_impl(src, Some(&mut resolver), true)
}

/// Resolve token terminals against a concrete Hugging Face tokenizer.
/// Added/special textual tokens remain parseable while BOS/EOS processors are
/// disabled, a textual lexeme that produces zero or multiple ids is rejected,
/// and every resulting numeric token id must exist in this vocabulary.
pub fn parse_with_tokenizer(
    src: &str,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Grammar, ParseError> {
    let grammar = parse_with_token_resolver(src, |lexeme| {
        let encoding = tokenizer
            .encode(lexeme, false)
            .map_err(|error| error.to_string())?;
        match encoding.get_ids() {
            [token_id] => Ok(*token_id),
            ids => Err(format!(
                "must resolve to exactly one token id, resolved {}",
                ids.len()
            )),
        }
    })?;

    validate_token_ids(&grammar, tokenizer)?;
    Ok(grammar)
}

/// Prove that every explicit numeric token terminal belongs to the selected
/// model vocabulary. TokenAny is vocabulary-relative by construction.
pub fn validate_token_ids(
    grammar: &Grammar,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<(), ParseError> {
    if let Some(invalid) = grammar.rules.iter().flatten().find(|element| {
        matches!(
            element.ty,
            GretType::Token | GretType::TokenNot | GretType::TokenSetMember
        ) && tokenizer.id_to_token(element.value).is_none()
    }) {
        return Err(ParseError {
            offset: 0,
            message: format!(
                "token id {} is not present in the bound tokenizer vocabulary",
                invalid.value
            ),
        });
    }
    Ok(())
}

fn parse_impl(
    src: &str,
    token_resolver: Option<&mut dyn FnMut(&str) -> Result<u32, String>>,
    enforce_raw_limit: bool,
) -> Result<Grammar, ParseError> {
    if enforce_raw_limit && src.len() > MAX_RAW_GRAMMAR_BYTES {
        return Err(ParseError {
            offset: MAX_RAW_GRAMMAR_BYTES,
            message: format!(
                "grammar input exceeds the {MAX_RAW_GRAMMAR_BYTES}-byte resource limit"
            ),
        });
    }
    let bytes = src.as_bytes();
    let mut state = ParserState {
        bytes,
        token_resolver,
        symbol_ids: HashMap::new(),
        rules: Vec::new(),
    };
    let mut pos = parse_space(bytes, 0, true);
    while pos < bytes.len() && bytes[pos] != 0 {
        pos = state.parse_rule(pos)?;
    }
    if state.rules.len() > MAX_GRAMMAR_RULES {
        return Err(ParseError {
            offset: 0,
            message: format!(
                "grammar has {} rules, exceeding the {MAX_GRAMMAR_RULES}-rule resource limit",
                state.rules.len()
            ),
        });
    }
    let element_count = state.rules.iter().try_fold(0usize, |total, rule| {
        total.checked_add(rule.len()).ok_or(ParseError {
            offset: 0,
            message: "grammar element count overflowed the resource counter".into(),
        })
    })?;
    if element_count > MAX_GRAMMAR_ELEMENTS {
        return Err(ParseError {
            offset: 0,
            message: format!(
                "grammar has {element_count} expanded elements, exceeding the {MAX_GRAMMAR_ELEMENTS}-element resource limit"
            ),
        });
    }
    // Validate: every referenced rule must be defined (non-empty).
    for (rule_idx, rule) in state.rules.iter().enumerate() {
        if rule.is_empty() {
            // Find name for this rule id:
            let name = state
                .symbol_ids
                .iter()
                .find(|(_, v)| **v as usize == rule_idx)
                .map(|(k, _)| k.as_str())
                .unwrap_or("<anonymous>");
            return Err(ParseError {
                offset: 0,
                message: format!("undefined rule identifier '{}'", name),
            });
        }
        for elem in rule {
            if elem.ty == GretType::RuleRef {
                let rid = elem.value as usize;
                if rid >= state.rules.len() || state.rules[rid].is_empty() {
                    let name = state
                        .symbol_ids
                        .iter()
                        .find(|(_, v)| **v == elem.value)
                        .map(|(k, _)| k.as_str())
                        .unwrap_or("<unknown>");
                    return Err(ParseError {
                        offset: 0,
                        message: format!("undefined rule identifier '{}'", name),
                    });
                }
            }
        }
    }
    validate_no_left_recursion(&state.rules)?;
    Ok(Grammar {
        rules: state.rules,
        symbol_ids: state.symbol_ids,
    })
}

/// Reject grammars whose left-corner graph contains a cycle.
///
/// A reference is a left corner when it can be reached before consuming a
/// terminal. Nullable references therefore expose the next reference in the
/// same alternative. The runtime expands left corners before it consumes a
/// character; a cycle here would otherwise grow its work stack without a
/// progress bound.
fn validate_no_left_recursion(rules: &[Vec<GretElement>]) -> Result<(), ParseError> {
    let mut nullable = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (rule_id, rule) in rules.iter().enumerate() {
            if !nullable[rule_id] && has_nullable_alternative(rule, &nullable) {
                nullable[rule_id] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut left_corners = vec![Vec::new(); rules.len()];
    for (rule_id, rule) in rules.iter().enumerate() {
        let mut before_terminal = true;
        for element in rule {
            match element.ty {
                GretType::Alt => before_terminal = true,
                GretType::End => break,
                GretType::RuleRef if before_terminal => {
                    let target = element.value as usize;
                    if !left_corners[rule_id].contains(&target) {
                        left_corners[rule_id].push(target);
                    }
                    before_terminal = nullable[target];
                }
                _ => before_terminal = false,
            }
        }
    }

    // Iterative DFS avoids moving the unbounded recursion risk from the
    // grammar runtime into validation itself.
    let mut state = vec![0u8; rules.len()]; // 0 = unseen, 1 = active, 2 = done
    for start in 0..rules.len() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        let mut work = vec![(start, 0usize)];
        while let Some((rule_id, next_edge)) = work.last_mut() {
            if *next_edge == left_corners[*rule_id].len() {
                state[*rule_id] = 2;
                work.pop();
                continue;
            }
            let target = left_corners[*rule_id][*next_edge];
            *next_edge += 1;
            match state[target] {
                0 => {
                    state[target] = 1;
                    work.push((target, 0));
                }
                1 => {
                    return Err(ParseError {
                        offset: 0,
                        message: "unsupported grammar: left recursion detected".into(),
                    });
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn has_nullable_alternative(rule: &[GretElement], nullable: &[bool]) -> bool {
    let mut alternative_is_nullable = true;
    for element in rule {
        match element.ty {
            GretType::Alt | GretType::End => {
                if alternative_is_nullable {
                    return true;
                }
                if element.ty == GretType::End {
                    return false;
                }
                alternative_is_nullable = true;
            }
            GretType::RuleRef if alternative_is_nullable => {
                alternative_is_nullable = nullable[element.value as usize];
            }
            _ => alternative_is_nullable = false,
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Parser state & internal methods
// ---------------------------------------------------------------------------

struct ParserState<'a, 'r> {
    bytes: &'a [u8],
    token_resolver: Option<&'r mut dyn FnMut(&str) -> Result<u32, String>>,
    symbol_ids: HashMap<String, u32>,
    rules: Vec<Vec<GretElement>>,
}

impl<'a, 'r> ParserState<'a, 'r> {
    fn get_or_create_symbol(&mut self, name: String) -> u32 {
        let next_id = self.symbol_ids.len() as u32;
        let entry = self.symbol_ids.entry(name).or_insert(next_id);
        let id = *entry;
        // Ensure rules vec is long enough to index this id.
        while self.rules.len() <= id as usize {
            self.rules.push(Vec::new());
        }
        id
    }

    fn generate_symbol(&mut self, base: &str) -> u32 {
        // Allocate a synthesized symbol named `{base}_{next}`.
        let next = self.symbol_ids.len() as u32;
        let name = format!("{}_{}", base, next);
        self.get_or_create_symbol(name)
    }

    fn add_rule(&mut self, rule_id: u32, rule: Vec<GretElement>) {
        while self.rules.len() <= rule_id as usize {
            self.rules.push(Vec::new());
        }
        self.rules[rule_id as usize] = rule;
    }

    // --- parse_rule ---

    fn parse_rule(&mut self, src: usize) -> Result<usize, ParseError> {
        let name_start = src;
        let name_end = parse_name(self.bytes, src)?;
        let after_name = parse_space(self.bytes, name_end, false);

        let name: String = std::str::from_utf8(&self.bytes[name_start..name_end])
            .map_err(|_| ParseError {
                offset: name_start,
                message: "rule name not valid UTF-8".into(),
            })?
            .to_string();
        let rule_id = self.get_or_create_symbol(name.clone());

        if after_name + 3 > self.bytes.len() || &self.bytes[after_name..after_name + 3] != b"::=" {
            return Err(ParseError {
                offset: after_name,
                message: "expecting '::='".into(),
            });
        }
        let mut pos = parse_space(self.bytes, after_name + 3, true);

        pos = self.parse_alternates(pos, &name, rule_id, false)?;

        // Optional trailing newline.
        if pos < self.bytes.len() {
            if self.bytes[pos] == b'\r' {
                pos += if pos + 1 < self.bytes.len() && self.bytes[pos + 1] == b'\n' {
                    2
                } else {
                    1
                };
            } else if self.bytes[pos] == b'\n' {
                pos += 1;
            } else if self.bytes[pos] != 0 {
                return Err(ParseError {
                    offset: pos,
                    message: "expecting newline or end".into(),
                });
            }
        }

        Ok(parse_space(self.bytes, pos, true))
    }

    // --- parse_alternates ---

    fn parse_alternates(
        &mut self,
        src: usize,
        rule_name: &str,
        rule_id: u32,
        is_nested: bool,
    ) -> Result<usize, ParseError> {
        let mut rule: Vec<GretElement> = Vec::new();
        let mut pos = self.parse_sequence(src, rule_name, &mut rule, is_nested)?;
        while pos < self.bytes.len() && self.bytes[pos] == b'|' {
            rule.push(GretElement::new(GretType::Alt, 0));
            pos = parse_space(self.bytes, pos + 1, true);
            pos = self.parse_sequence(pos, rule_name, &mut rule, is_nested)?;
        }
        rule.push(GretElement::new(GretType::End, 0));
        self.add_rule(rule_id, rule);
        Ok(pos)
    }

    // --- parse_sequence ---

    fn parse_sequence(
        &mut self,
        mut pos: usize,
        rule_name: &str,
        rule: &mut Vec<GretElement>,
        is_nested: bool,
    ) -> Result<usize, ParseError> {
        let mut last_sym_start: usize = rule.len();
        let mut n_prev_rules: u64 = 1;

        loop {
            if pos >= self.bytes.len() || self.bytes[pos] == 0 {
                break;
            }
            let c = self.bytes[pos];
            if c == b'"' {
                // Literal string: emit one `Char` element per code point.
                pos += 1;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while pos < self.bytes.len() && self.bytes[pos] != b'"' {
                    if self.bytes[pos] == 0 {
                        return Err(ParseError {
                            offset: pos,
                            message: "unexpected end of input in literal".into(),
                        });
                    }
                    let (cp, next) = parse_char(self.bytes, pos)?;
                    rule.push(GretElement::new(GretType::Char, cp));
                    pos = next;
                }
                if pos >= self.bytes.len() {
                    return Err(ParseError {
                        offset: pos,
                        message: "unterminated literal".into(),
                    });
                }
                pos = parse_space(self.bytes, pos + 1, is_nested);
            } else if c == b'[' {
                // Character class.
                pos += 1;
                let start_type = if pos < self.bytes.len() && self.bytes[pos] == b'^' {
                    pos += 1;
                    GretType::CharNot
                } else {
                    GretType::Char
                };
                last_sym_start = rule.len();
                n_prev_rules = 1;
                while pos < self.bytes.len() && self.bytes[pos] != b']' {
                    if self.bytes[pos] == 0 {
                        return Err(ParseError {
                            offset: pos,
                            message: "unexpected end of input in char class".into(),
                        });
                    }
                    let (cp, next) = parse_char(self.bytes, pos)?;
                    let ty = if last_sym_start < rule.len() {
                        GretType::CharAlt
                    } else {
                        start_type
                    };
                    rule.push(GretElement::new(ty, cp));
                    pos = next;
                    // `-` introducing a range (but not the closing bracket).
                    if pos + 1 < self.bytes.len()
                        && self.bytes[pos] == b'-'
                        && self.bytes[pos + 1] != b']'
                    {
                        if self.bytes[pos + 1] == 0 {
                            return Err(ParseError {
                                offset: pos + 1,
                                message: "unexpected end of input in range".into(),
                            });
                        }
                        let (endcp, nend) = parse_char(self.bytes, pos + 1)?;
                        rule.push(GretElement::new(GretType::CharRngUpper, endcp));
                        pos = nend;
                    }
                }
                if pos >= self.bytes.len() {
                    return Err(ParseError {
                        offset: pos,
                        message: "unterminated char class".into(),
                    });
                }
                pos = parse_space(self.bytes, pos + 1, is_nested);
            } else if c == b'<' || c == b'!' {
                // Token terminal. Numeric token ids do not require a
                // tokenizer/vocabulary binding and are therefore accepted by
                // the standalone parser exactly as the peer accepts them.
                let negated = if c == b'!' {
                    pos += 1;
                    true
                } else {
                    false
                };
                let (token_elements, token_end) = self.parse_token(pos, negated)?;
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.extend(token_elements);
                pos = parse_space(self.bytes, token_end, is_nested);
            } else if is_word_char(c) {
                // Rule reference.
                let name_end = parse_name(self.bytes, pos)?;
                let name: String = std::str::from_utf8(&self.bytes[pos..name_end])
                    .map_err(|_| ParseError {
                        offset: pos,
                        message: "rule reference not valid UTF-8".into(),
                    })?
                    .to_string();
                let ref_id = self.get_or_create_symbol(name);
                pos = parse_space(self.bytes, name_end, is_nested);
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(GretElement::new(GretType::RuleRef, ref_id));
            } else if c == b'(' {
                // Grouping: synthesize a sub-rule.
                pos = parse_space(self.bytes, pos + 1, true);
                let n_rules_before = self.symbol_ids.len() as u32;
                let sub_rule_id = self.generate_symbol(rule_name);
                pos = self.parse_alternates(pos, rule_name, sub_rule_id, true)?;
                n_prev_rules =
                    std::cmp::max(1, self.symbol_ids.len() as u32 - n_rules_before) as u64;
                last_sym_start = rule.len();
                rule.push(GretElement::new(GretType::RuleRef, sub_rule_id));
                if pos >= self.bytes.len() || self.bytes[pos] != b')' {
                    return Err(ParseError {
                        offset: pos,
                        message: "expecting ')'".into(),
                    });
                }
                pos = parse_space(self.bytes, pos + 1, is_nested);
            } else if c == b'.' {
                // Any-char.
                last_sym_start = rule.len();
                n_prev_rules = 1;
                rule.push(GretElement::new(GretType::CharAny, 0));
                pos = parse_space(self.bytes, pos + 1, is_nested);
            } else if c == b'*' {
                pos = parse_space(self.bytes, pos + 1, is_nested);
                self.handle_repetitions(
                    rule,
                    rule_name,
                    &mut last_sym_start,
                    &mut n_prev_rules,
                    0,
                    u64::MAX,
                    pos,
                )?;
            } else if c == b'+' {
                pos = parse_space(self.bytes, pos + 1, is_nested);
                self.handle_repetitions(
                    rule,
                    rule_name,
                    &mut last_sym_start,
                    &mut n_prev_rules,
                    1,
                    u64::MAX,
                    pos,
                )?;
            } else if c == b'?' {
                pos = parse_space(self.bytes, pos + 1, is_nested);
                self.handle_repetitions(
                    rule,
                    rule_name,
                    &mut last_sym_start,
                    &mut n_prev_rules,
                    0,
                    1,
                    pos,
                )?;
            } else if c == b'{' {
                pos = parse_space(self.bytes, pos + 1, is_nested);
                if pos >= self.bytes.len() || !is_digit(self.bytes[pos]) {
                    return Err(ParseError {
                        offset: pos,
                        message: "expecting an int in {...}".into(),
                    });
                }
                let int_end = parse_int(self.bytes, pos)?;
                let min_times: u64 = std::str::from_utf8(&self.bytes[pos..int_end])
                    .unwrap_or("0")
                    .parse()
                    .map_err(|_| ParseError {
                        offset: pos,
                        message: "invalid int".into(),
                    })?;
                pos = parse_space(self.bytes, int_end, is_nested);

                let max_times: u64;
                if pos < self.bytes.len() && self.bytes[pos] == b'}' {
                    max_times = min_times;
                    pos = parse_space(self.bytes, pos + 1, is_nested);
                } else if pos < self.bytes.len() && self.bytes[pos] == b',' {
                    pos = parse_space(self.bytes, pos + 1, is_nested);
                    if pos < self.bytes.len() && is_digit(self.bytes[pos]) {
                        let int_end = parse_int(self.bytes, pos)?;
                        max_times = std::str::from_utf8(&self.bytes[pos..int_end])
                            .unwrap_or("0")
                            .parse()
                            .map_err(|_| ParseError {
                                offset: pos,
                                message: "invalid int".into(),
                            })?;
                        pos = parse_space(self.bytes, int_end, is_nested);
                    } else {
                        max_times = u64::MAX;
                    }
                    if pos >= self.bytes.len() || self.bytes[pos] != b'}' {
                        return Err(ParseError {
                            offset: pos,
                            message: "expecting '}' in {n,m}".into(),
                        });
                    }
                    pos = parse_space(self.bytes, pos + 1, is_nested);
                } else {
                    return Err(ParseError {
                        offset: pos,
                        message: "expecting ',' or '}' in repetition".into(),
                    });
                }

                let has_max = max_times != u64::MAX;
                if min_times > MAX_REPETITION_THRESHOLD
                    || (has_max && max_times > MAX_REPETITION_THRESHOLD)
                {
                    return Err(ParseError {
                        offset: pos,
                        message: "number of repetitions exceeds sane defaults".into(),
                    });
                }
                self.handle_repetitions(
                    rule,
                    rule_name,
                    &mut last_sym_start,
                    &mut n_prev_rules,
                    min_times,
                    max_times,
                    pos,
                )?;
            } else {
                break;
            }
        }
        Ok(pos)
    }

    fn parse_token(
        &mut self,
        start: usize,
        negated: bool,
    ) -> Result<(Vec<GretElement>, usize), ParseError> {
        if self.bytes.get(start) != Some(&b'<') {
            return Err(ParseError {
                offset: start,
                message: "expecting '<' for token terminal".into(),
            });
        }
        if self.bytes.get(start + 1) == Some(&b'[') {
            return parse_bracket_token(self.bytes, start, negated);
        }

        let close = self.bytes[start + 1..]
            .iter()
            .position(|byte| *byte == b'>')
            .map(|relative| start + 1 + relative)
            .ok_or_else(|| ParseError {
                offset: self.bytes.len(),
                message: "expecting '>' after textual token".into(),
            })?;
        let lexeme = std::str::from_utf8(&self.bytes[start..=close])
            .map_err(|_| ParseError {
                offset: start,
                message: "textual token terminal is not valid UTF-8".into(),
            })?
            .to_string();
        let Some(resolver) = self.token_resolver.as_mut() else {
            return Err(ParseError {
                offset: start,
                message: "textual token terminal requires a tokenizer resolver".into(),
            });
        };
        let token_id = resolver(&lexeme).map_err(|message| ParseError {
            offset: start,
            message: format!("invalid textual token {lexeme:?}: {message}"),
        })?;
        let ty = if negated {
            GretType::TokenNot
        } else {
            GretType::Token
        };
        Ok((vec![GretElement::new(ty, token_id)], close + 1))
    }

    // --- repetition expansion ---

    /// Rewrite the tail of `rule` (from `*last_sym_start`) as `min_times`
    /// copies followed by a chain of synthesized sub-rules for the `max -
    /// min` optional copies.
    #[allow(clippy::too_many_arguments)]
    fn handle_repetitions(
        &mut self,
        rule: &mut Vec<GretElement>,
        rule_name: &str,
        last_sym_start: &mut usize,
        n_prev_rules: &mut u64,
        min_times: u64,
        max_times: u64,
        pos: usize,
    ) -> Result<(), ParseError> {
        let no_max = max_times == u64::MAX;
        if *last_sym_start == rule.len() {
            return Err(ParseError {
                offset: pos,
                message: "expecting preceding item to */+/?/{".into(),
            });
        }
        let prev_rule: Vec<GretElement> = rule[*last_sym_start..].to_vec();
        let total_rules: u64 = if !no_max && max_times > 0 {
            max_times
        } else if min_times > 0 {
            min_times
        } else {
            1
        };
        if *n_prev_rules * total_rules >= MAX_REPETITION_THRESHOLD {
            return Err(ParseError {
                offset: pos,
                message: "n_prev_rules * total_rules exceeds MAX_REPETITION_THRESHOLD".into(),
            });
        }

        if min_times == 0 {
            rule.truncate(*last_sym_start);
        } else {
            for _ in 1..min_times {
                rule.extend_from_slice(&prev_rule);
            }
        }

        let mut last_rec_rule_id: u32 = 0;
        let n_opt: u64 = if no_max { 1 } else { max_times - min_times };

        let mut rec_rule: Vec<GretElement> = prev_rule.clone();
        for i in 0..n_opt {
            rec_rule.truncate(prev_rule.len());
            let rec_rule_id = self.generate_symbol(rule_name);
            if i > 0 || no_max {
                rec_rule.push(GretElement::new(
                    GretType::RuleRef,
                    if no_max {
                        rec_rule_id
                    } else {
                        last_rec_rule_id
                    },
                ));
            }
            rec_rule.push(GretElement::new(GretType::Alt, 0));
            rec_rule.push(GretElement::new(GretType::End, 0));
            self.add_rule(rec_rule_id, rec_rule.clone());
            last_rec_rule_id = rec_rule_id;
        }
        if n_opt > 0 {
            rule.push(GretElement::new(GretType::RuleRef, last_rec_rule_id));
        }
        *n_prev_rules *= total_rules;
        if *n_prev_rules < 1 {
            *n_prev_rules = 1;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Low-level parse helpers
// ---------------------------------------------------------------------------

fn is_digit(c: u8) -> bool {
    (b'0'..=b'9').contains(&c)
}

fn is_word_char(c: u8) -> bool {
    // The peer's `is_word_char` does NOT include `_`, but its symbol-id
    // generator synthesizes rule names like `root_1` for
    // `?`/`*`/`+`/`{n,m}`/`(...)` expansions.  The peer gets away with the
    // inconsistency because it never round-trips parsed grammars through
    // its own parser — `print` is a debug-only sink there.
    //
    // hf2q's `combine_function_grammars` (handlers.rs) NEEDS the round-trip:
    // parse user grammars → rename via `serialize::rename_rules` → serialize
    // → re-parse the combined output.  Without `_` in the word set, every
    // synthesized subrule name fails to re-parse.  We diverge from the peer
    // by one byte to keep the parser self-consistent with its own emitter.
    // Wave 2.6 W-γ5a (Q4-A) — see /opt/hf2q/src/serve/api/grammar/serialize.rs.
    (b'a'..=b'z').contains(&c)
        || (b'A'..=b'Z').contains(&c)
        || c == b'-'
        || c == b'_'
        || is_digit(c)
}

/// Skip whitespace / comments starting at `pos`. `#` to end-of-line is a
/// comment. `\r\n` only when `newline_ok`.
fn parse_space(bytes: &[u8], mut pos: usize, newline_ok: bool) -> usize {
    while pos < bytes.len() {
        let c = bytes[pos];
        if c == b' ' || c == b'\t' || c == b'#' || (newline_ok && (c == b'\r' || c == b'\n')) {
            if c == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\r' && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                pos += 1;
            }
        } else {
            break;
        }
    }
    pos
}

fn parse_name(bytes: &[u8], start: usize) -> Result<usize, ParseError> {
    let mut pos = start;
    while pos < bytes.len() && is_word_char(bytes[pos]) {
        pos += 1;
    }
    if pos == start {
        return Err(ParseError {
            offset: start,
            message: "expecting name".into(),
        });
    }
    Ok(pos)
}

fn parse_int(bytes: &[u8], start: usize) -> Result<usize, ParseError> {
    let mut pos = start;
    while pos < bytes.len() && is_digit(bytes[pos]) {
        pos += 1;
    }
    if pos == start {
        return Err(ParseError {
            offset: start,
            message: "expecting integer".into(),
        });
    }
    Ok(pos)
}

/// Parse vocabulary-independent token syntax.
///
/// Peer-compatible `<[id]>` / `!<[id]>` retain `Token = 8` and
/// `TokenNot = 9`. hf2q adds compact structural primitives `<[*]>` (any
/// non-EOG token) and `!<[id,...]>` (any token except the bounded listed
/// IDs). Exclusion sets are sorted and deduplicated in the AST, so the
/// serializer emits one canonical representation without enumerating the
/// model vocabulary.
fn parse_bracket_token(
    bytes: &[u8],
    start: usize,
    negated: bool,
) -> Result<(Vec<GretElement>, usize), ParseError> {
    if bytes.get(start) != Some(&b'<') {
        return Err(ParseError {
            offset: start,
            message: "expecting '<' for token terminal".into(),
        });
    }
    if bytes.get(start + 1) != Some(&b'[') {
        return Err(ParseError {
            offset: start + 1,
            message: "textual token terminal requires a tokenizer resolver; expecting '[id]'"
                .into(),
        });
    }
    let mut pos = start + 2;
    if bytes.get(pos) == Some(&b'*') {
        if negated {
            return Err(ParseError {
                offset: pos,
                message: "negated token wildcard is not supported".into(),
            });
        }
        if bytes.get(pos + 1) != Some(&b']') || bytes.get(pos + 2) != Some(&b'>') {
            return Err(ParseError {
                offset: pos + 1,
                message: "expecting ']>' after token wildcard".into(),
            });
        }
        return Ok((vec![GretElement::new(GretType::TokenAny, 0)], pos + 3));
    }

    let mut ids = Vec::new();
    loop {
        if ids.len() >= MAX_TOKEN_SET_MEMBERS {
            return Err(ParseError {
                offset: pos,
                message: format!("token exclusion set exceeds {MAX_TOKEN_SET_MEMBERS} members"),
            });
        }
        let id_start = pos;
        let id_end = parse_int(bytes, id_start)?;
        let id = std::str::from_utf8(&bytes[id_start..id_end])
            .ok()
            .and_then(|text| text.parse::<u32>().ok())
            .ok_or_else(|| ParseError {
                offset: id_start,
                message: "token id is outside the u32 range".into(),
            })?;
        ids.push(id);
        pos = id_end;
        if bytes.get(pos) == Some(&b',') {
            pos += 1;
            continue;
        }
        break;
    }

    if bytes.get(pos) != Some(&b']') {
        return Err(ParseError {
            offset: pos,
            message: "expecting ']' after token id".into(),
        });
    }
    if bytes.get(pos + 1) != Some(&b'>') {
        return Err(ParseError {
            offset: pos + 1,
            message: "expecting '>' after token id".into(),
        });
    }

    ids.sort_unstable();
    ids.dedup();
    if !negated && ids.len() != 1 {
        return Err(ParseError {
            offset: start,
            message: "positive token sets are not supported; use one id or <[*]>".into(),
        });
    }
    let elements = if negated && ids.len() > 1 {
        let mut elements = Vec::with_capacity(ids.len() + 1);
        elements.push(GretElement::new(GretType::TokenNotSet, ids.len() as u32));
        elements.extend(
            ids.into_iter()
                .map(|id| GretElement::new(GretType::TokenSetMember, id)),
        );
        elements
    } else {
        vec![GretElement::new(
            if negated {
                GretType::TokenNot
            } else {
                GretType::Token
            },
            ids[0],
        )]
    };
    Ok((elements, pos + 2))
}

/// Parse `N` hex digits starting at `pos`. Returns the decoded value.
fn parse_hex(bytes: &[u8], pos: usize, n: usize) -> Result<(u32, usize), ParseError> {
    let mut value: u32 = 0;
    let mut i = 0;
    while i < n && pos + i < bytes.len() {
        let c = bytes[pos + i];
        value <<= 4;
        if (b'a'..=b'f').contains(&c) {
            value += (c - b'a' + 10) as u32;
        } else if (b'A'..=b'F').contains(&c) {
            value += (c - b'A' + 10) as u32;
        } else if is_digit(c) {
            value += (c - b'0') as u32;
        } else {
            break;
        }
        i += 1;
    }
    if i != n {
        return Err(ParseError {
            offset: pos,
            message: format!("expecting {} hex chars", n),
        });
    }
    Ok((value, pos + n))
}

/// Parse a single character — literal, backslash-escape, or UTF-8 code point.
fn parse_char(bytes: &[u8], pos: usize) -> Result<(u32, usize), ParseError> {
    if pos >= bytes.len() {
        return Err(ParseError {
            offset: pos,
            message: "unexpected end of input".into(),
        });
    }
    if bytes[pos] == b'\\' {
        if pos + 1 >= bytes.len() {
            return Err(ParseError {
                offset: pos,
                message: "unexpected end of input after '\\\\'".into(),
            });
        }
        let c = bytes[pos + 1];
        return match c {
            b'x' => parse_hex(bytes, pos + 2, 2),
            b'u' => parse_hex(bytes, pos + 2, 4),
            b'U' => parse_hex(bytes, pos + 2, 8),
            b't' => Ok(('\t' as u32, pos + 2)),
            b'r' => Ok(('\r' as u32, pos + 2)),
            b'n' => Ok(('\n' as u32, pos + 2)),
            b'\\' | b'"' | b'[' | b']' | b'-' => Ok((c as u32, pos + 2)),
            _ => Err(ParseError {
                offset: pos,
                message: format!("unknown escape '\\{}'", c as char),
            }),
        };
    }
    decode_utf8_one(bytes, pos)
}

/// Decode one UTF-8 code point starting at `pos`. Returns `(code_point,
/// next_pos)`. On invalid/truncated sequences returns an error.
fn decode_utf8_one(bytes: &[u8], pos: usize) -> Result<(u32, usize), ParseError> {
    if pos >= bytes.len() {
        return Err(ParseError {
            offset: pos,
            message: "unexpected end of input".into(),
        });
    }
    let first = bytes[pos];
    let (mut value, n) = if first & 0x80 == 0 {
        (first as u32, 1)
    } else if first & 0xE0 == 0xC0 {
        ((first & 0x1F) as u32, 2)
    } else if first & 0xF0 == 0xE0 {
        ((first & 0x0F) as u32, 3)
    } else if first & 0xF8 == 0xF0 {
        ((first & 0x07) as u32, 4)
    } else {
        return Err(ParseError {
            offset: pos,
            message: "invalid UTF-8 leading byte".into(),
        });
    };
    if pos + n > bytes.len() {
        return Err(ParseError {
            offset: pos,
            message: "truncated UTF-8 sequence".into(),
        });
    }
    for i in 1..n {
        let b = bytes[pos + i];
        if b & 0xC0 != 0x80 {
            return Err(ParseError {
                offset: pos + i,
                message: "invalid UTF-8 continuation byte".into(),
            });
        }
        value = (value << 6) | ((b & 0x3F) as u32);
    }
    Ok((value, pos + n))
}
