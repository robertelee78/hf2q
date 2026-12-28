//! Private HF-generated DSML terminal semantics, not a general GBNF extension.
//! The compact scalar-length grammar remains authoritative. Only data-terminal
//! branches may not consume the final scalar of the raw parameter close marker.
use super::parser::{parse, Grammar, GretType};
use super::sampler::GrammarCandidate;
use super::sampler::Pos;
use crate::serve::deepseek_encoding::DeepseekEncoding;

/// Follows `</` in the closing tag of an argument.
pub(super) const MARK: &str = "｜DSML｜";
const RAW_41_NAME: &str = "hf2q_dsml_41_data_raw";
const JSON_41_NAME: &str = "hf2q_dsml_41_json_raw";
pub(crate) const RAW_NAME: &str = "hf2q_dsml_data_raw";
pub(crate) const JSON_NAME: &str = "hf2q_dsml_json_raw";
pub(crate) const END_NAME: &str = "hf2q_dsml_raw_end";
pub(crate) const END_BODY: &str = "\"\"";
pub(crate) const RAW_BODY: &str = ".";
pub(crate) const JSON_BODY: &str = r#"[^"\\\x00-\x1F]"#;

pub(crate) fn data_rules(encoding: DeepseekEncoding) -> (&'static str, &'static str) {
    match encoding {
        DeepseekEncoding::V4Flash0731 => (RAW_NAME, JSON_NAME),
        DeepseekEncoding::V41Flash1017 => (RAW_41_NAME, JSON_41_NAME),
    }
}

#[derive(Debug)]
pub(super) struct Guard {
    rules: Vec<u8>,
    encoding: Option<DeepseekEncoding>,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Scan {
    encoding: Option<DeepseekEncoding>,
    prefix: u8,
    escaped: bool,
    /// The vocabulary has [`MARK`] as one token.
    pub(super) mark_is_token: bool,
}
impl Scan {
    pub(super) fn advance(self, ch: u32) -> Self {
        Self {
            encoding: self.encoding,
            prefix: self.next_prefix(ch).0,
            escaped: ch == u32::from('\\') && !self.escaped,
            mark_is_token: self.mark_is_token,
        }
    }
    /// The next character of the closing tag, if a token has ended inside its
    /// mark. A mark spelled by several tokens is text in the argument.
    pub(super) fn written(self) -> Option<u32> {
        let inside = 2 < self.prefix && usize::from(self.prefix) < 2 + MARK.len();
        let close = self.encoding.filter(|_| self.mark_is_token && inside)?.tags().parameter_close;
        close[self.prefix as usize..].chars().next().map(u32::from)
    }
    pub(super) fn as_text(self) -> Self {
        Self { prefix: 0, ..self }
    }
    pub(super) fn through(self, chars: &[u32]) -> Self {
        chars.iter().fold(self, |s, &ch| s.advance(ch))
    }

    // Prefix is a byte boundary in the selected marker. Its only '<' is
    // initial, so a mismatch can restart only at that scalar.
    fn next_prefix(self, ch: u32) -> (u8, bool) {
        let Some(encoding) = self.encoding else { return (0, false) };
        if self.prefix == 0 {
            return (u8::from(ch == u32::from('<')), false);
        }
        let close = encoding.tags().parameter_close;
        let expected = close[self.prefix as usize..].chars().next().unwrap();
        if ch != u32::from(expected) {
            return (u8::from(ch == u32::from('<')), false);
        }
        let next = self.prefix as usize + expected.len_utf8();
        if next == close.len() { (0, true) } else { (next as u8, false) }
    }
}
fn kind(name: &str, encoding: &mut Option<DeepseekEncoding>) -> Result<Option<&'static str>, ()> {
    let mut local = name;
    loop {
        if local == END_NAME {
            return Ok(Some(END_BODY));
        }
        for variant in [DeepseekEncoding::V4Flash0731, DeepseekEncoding::V41Flash1017] {
            let (raw, json) = data_rules(variant);
            if local == raw || local == json {
                if encoding.replace(variant).is_some_and(|prior| prior != variant) {
                    return Err(());
                }
                return Ok(Some(if local == raw { RAW_BODY } else { JSON_BODY }));
            }
        }
        let rest = local
            .strip_prefix("fn-")
            .or_else(|| local.strip_prefix("variant-"));
        let Some(rest) = rest else {
            break;
        };
        let Some((index, tail)) = rest.split_once('-') else {
            break;
        };
        if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
            break;
        }
        local = tail;
    }
    // Private semantics must never silently vanish through an unknown rename.
    if name.ends_with("-hf2q_dsml_raw_end")
        || name.ends_with("-hf2q_dsml_data_raw")
        || name.ends_with("-hf2q_dsml_json_raw")
        || name.ends_with("-hf2q_dsml_41_data_raw")
        || name.ends_with("-hf2q_dsml_41_json_raw")
    {
        Err(())
    } else {
        Ok(None)
    }
}

impl Guard {
    /// Reserved names require their exact terminal-only body. A generated-name
    /// collision is a refused runtime, never a differently guarded language.
    pub(super) fn from_grammar(grammar: &Grammar) -> Result<Option<Self>, ()> {
        let mut rules = Vec::new();
        let mut encoding = None;
        for (name, &id) in &grammar.symbol_ids {
            if let Some(body) = kind(name, &mut encoding)? {
                let expected = parse(&format!("root ::= {body}\n")).map_err(|_| ())?;
                let root = expected.rule_id("root").ok_or(())?;
                if grammar.rules.get(id as usize) != expected.rules.get(root as usize) {
                    return Err(());
                }
                if rules.is_empty() {
                    rules.resize(grammar.rules.len(), 0);
                }
                rules[id as usize] = if body == RAW_BODY {
                    1
                } else if body == JSON_BODY {
                    2
                } else {
                    3
                };
            }
        }
        // The private generated DSML capability is character-only. Refuse
        // mixed token terminals, whose atomic transition is not this lexical
        // surface; ordinary token grammars without the guard are unchanged.
        if !rules.is_empty()
            && grammar.rules.iter().flatten().any(|e| {
                matches!(
                    e.ty,
                    GretType::Token
                        | GretType::TokenNot
                        | GretType::TokenAny
                        | GretType::TokenNotSet
                        | GretType::TokenSetMember
                )
            })
        {
            return Err(());
        }
        Ok((!rules.is_empty()).then_some(Self { rules, encoding }))
    }
    pub(super) fn initial_scan(&self) -> Scan {
        Scan { encoding: self.encoding, ..Scan::default() }
    }
    pub(super) fn allows(&self, _grammar: &Grammar, pos: Pos, ch: u32, scan: Scan) -> bool {
        let kind = self.rules.get(pos.rule_id as usize).copied().unwrap_or(0);
        if kind != 0 && scan.next_prefix(ch).1 {
            return false;
        }
        if kind == 1 && scan.escaped && ch < 0x20 {
            return false;
        }
        true
    }
    pub(super) fn is_data(&self, pos: Pos) -> bool {
        self.rules.get(pos.rule_id as usize).is_some_and(|&kind| kind != 0)
    }
    /// The epsilon predicate belongs only to its generic RAW value branch.
    /// Literal enum/const branches never traverse it, even in mixed grammars.
    pub(super) fn allows_rule(&self, rule: u32, scan: Scan) -> bool {
        self.rules.get(rule as usize).copied() != Some(3) || !scan.escaped
    }
    /// One O(total candidate scalars) pass, no per-branch escape counters.
    pub(super) fn scans(
        initial: Scan,
        candidates: &[GrammarCandidate],
        chars: &[u32],
    ) -> Vec<Scan> {
        let mut result = vec![Scan::default(); chars.len()];
        for c in candidates {
            let mut state = initial;
            for i in c.cursor..c.end {
                result[i] = state;
                state = state.advance(chars[i]);
            }
        }
        result
    }
}
