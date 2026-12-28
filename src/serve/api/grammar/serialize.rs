//! GBNF AST → text serializer.
//!
//! Counterpart to `parser.rs` (`parse(text) -> Grammar`):
//! `serialize(grammar) -> text` produces a GBNF source string that the
//! parser re-parses to a semantically equivalent `Grammar` (same rule
//! count, same `GretElement` sequences modulo synthesized rule renames
//! that the parser is free to choose at re-parse time).
//!
//! Note the peer's equivalent printer is **lossy** by design (it emits
//! `<U+04XX>` literal placeholders that are NOT valid GBNF input).  The
//! serializer below emits proper escapes so the output round-trips
//! through `parse`.
//!
//! # Why this exists
//!
//! Wave 2.5 audit (cfa-20260427-adr005-wave2.5) caught the
//! `combine_function_grammars` token-scanning rewriter at handlers.rs
//! corrupting GBNF negated character classes such as `[^<\\]` (the
//! Gemma `gemma4-str-char` rule).  The wave-2.6 fix per goalie
//! research §Q4 is "parse-to-AST + serialize-with-renames"; this
//! module is the "serialize" half.  See research-report.md §Q4 for
//! the full design.
//!
//! # Round-trip guarantee
//!
//! `parse(serialize(parse(s))) == parse(s)` (semantic equivalence at
//! the AST level).  Strict byte-identity is NOT guaranteed because:
//!   - Comments are not preserved (the AST does not carry them).
//!   - Whitespace is normalized.
//!   - Rule emission order follows ascending rule-id.
//!   - hf2q token-set extensions normalize to `<[*]>` and sorted,
//!     deduplicated `!<[id,...]>` syntax.

use std::collections::HashMap;
use std::fmt::Write;

use super::parser::{Grammar, GretElement, GretType};

/// Serialize a parsed grammar back to GBNF source text.
///
/// Round-trip property: the returned string re-parses to a `Grammar`
/// whose `rules` are byte-identical to the input grammar's `rules`
/// (same `Vec<Vec<GretElement>>` contents).  Rule names are preserved.
/// Symbol-id assignments may differ if the input had been built by
/// hand (the parser assigns ids in encounter order); for any grammar
/// produced by `parse(...)`, names → ids round-trip exactly.
pub fn serialize(grammar: &Grammar) -> String {
    // Build id → name map (inverse of grammar.symbol_ids).
    let id_to_name: HashMap<u32, String> = grammar
        .symbol_ids
        .iter()
        .map(|(name, id)| (*id, name.clone()))
        .collect();

    let mut out = String::with_capacity(256);
    for (i, rule) in grammar.rules.iter().enumerate() {
        let rule_id = i as u32;
        // Skip empty rule slots (shouldn't happen for a parsed grammar
        // since `parse` validates non-emptiness, but defend against
        // hand-built grammars).
        if rule.is_empty() {
            continue;
        }
        write_rule(&mut out, rule_id, rule, &id_to_name);
    }
    out
}

/// Serialize a single rule.
///
/// The bracket-close logic (peek at next element to decide whether to
/// emit `]`) is what makes the serializer character-class-aware
/// without scanning text — the AST already encodes the boundary via
/// `GretType::CharAlt` / `CharRngUpper` lookahead.  This is the
/// missing piece in Wave 2.5's token-scanning rewriter.
fn write_rule(
    out: &mut String,
    rule_id: u32,
    rule: &[GretElement],
    id_to_name: &HashMap<u32, String>,
) {
    // Sanity: every rule must terminate with End.  Skip the rule entirely
    // otherwise (the parser enforces this invariant on `parse`, so we
    // should never see it).
    if rule.last().map(|e| e.ty) != Some(GretType::End) {
        return;
    }

    // Emit `name ::= `.
    let name = id_to_name
        .get(&rule_id)
        .map(|s| s.as_str())
        .unwrap_or("<anonymous>");
    let _ = write!(out, "{} ::= ", name);

    // Walk elements; for each char-element close the bracket only when
    // the next element is NOT another char-class continuation (CharAlt
    // or CharRngUpper).  CharAny (`.`) is a top-level atom, not a
    // class continuation — it must NOT suppress bracket-close (W-ζ fix).
    //
    // Empty-alternative disambiguation:
    // An alternative whose source form is empty (zero atoms) is
    // semantically valid — it matches the empty string — but emitting
    // it as bare whitespace breaks round-trip parsing because the
    // parser's `parse_alternates` (parser.rs:267-269)
    // calls `parse_space(.., newline_ok=true)` after `|`,
    // greedily eating the newline and the next rule's name as if it
    // were an alternative continuation.  We emit `""` (which the
    // parser consumes as a zero-element literal — see parser.rs:294
    // where `pos += 1` skips the opening `"`, and the inner loop
    // exits immediately on the closing `"`) to ensure every
    // alternative occupies at least one source token.
    //
    // `alt_is_empty` tracks whether we've emitted any atom since the
    // last Alt (or rule start).  Reset on Alt; flipped false on any
    // atom emission; checked when about to emit `| ` or close out
    // the rule.
    let n = rule.len() - 1; // exclude the trailing End
    let mut i = 0;
    let mut alt_is_empty = true;
    while i < n {
        let elem = rule[i];
        match elem.ty {
            GretType::End => {
                // Cannot happen pre-(n-1) for a valid rule; defend by
                // skipping.
                return;
            }
            GretType::Alt => {
                if alt_is_empty {
                    // Pad the just-closed (empty) alternative with
                    // `""` so the parser sees it as a non-empty
                    // literal and doesn't merge it with siblings.
                    let _ = write!(out, "\"\" ");
                }
                let _ = write!(out, "| ");
                alt_is_empty = true;
            }
            GretType::RuleRef => {
                let ref_name = id_to_name
                    .get(&elem.value)
                    .map(|s| s.as_str())
                    .unwrap_or("<unknown>");
                let _ = write!(out, "{} ", ref_name);
                alt_is_empty = false;
            }
            GretType::Token => {
                let _ = write!(out, "<[{}]> ", elem.value);
                alt_is_empty = false;
            }
            GretType::TokenNot => {
                let _ = write!(out, "!<[{}]> ", elem.value);
                alt_is_empty = false;
            }
            GretType::TokenAny => {
                let _ = write!(out, "<[*]> ");
                alt_is_empty = false;
            }
            GretType::TokenNotSet => {
                let member_count = elem.value as usize;
                if member_count < 2 || i + member_count >= n {
                    return;
                }
                let _ = write!(out, "!<[");
                for member_index in 0..member_count {
                    i += 1;
                    if rule[i].ty != GretType::TokenSetMember {
                        return;
                    }
                    if member_index > 0 {
                        let _ = write!(out, ",");
                    }
                    let _ = write!(out, "{}", rule[i].value);
                }
                let _ = write!(out, "]> ");
                alt_is_empty = false;
            }
            GretType::TokenSetMember => {
                // A continuation without a preceding TokenNotSet is a corrupt
                // hand-built AST. Fail closed by refusing to serialize it.
                return;
            }
            GretType::Char => {
                let _ = write!(out, "[");
                write_char(out, elem.value, /* in_class = */ true);
                alt_is_empty = false;
            }
            GretType::CharNot => {
                let _ = write!(out, "[^");
                write_char(out, elem.value, /* in_class = */ true);
                alt_is_empty = false;
            }
            GretType::CharRngUpper => {
                // The parser enforces that this only follows a char
                // element.
                // CharRngUpper is a continuation of an existing class,
                // so the alt was already non-empty when we got here.
                let _ = write!(out, "-");
                write_char(out, elem.value, /* in_class = */ true);
            }
            GretType::CharAlt => {
                // Same continuation reasoning as CharRngUpper.
                write_char(out, elem.value, /* in_class = */ true);
            }
            GretType::CharAny => {
                let _ = write!(out, ".");
                alt_is_empty = false;
            }
        }

        // Bracket-close lookahead.
        //
        // A char-class run (opened by Char or CharNot) continues only
        // while the NEXT element is CharAlt or CharRngUpper — both of
        // which are syntactically INSIDE the `[...]` bracket.
        //
        // CharAny (`.`) is a top-level alternative, NOT a char-class
        // continuation.  Including it in `inside_class_continues` was a
        // bug: `root ::= "a" .` would parse to [Char('a'), CharAny],
        // and when serializing Char('a') the lookahead saw CharAny as
        // "class continues", suppressing `]`, producing `[a.` instead of
        // `[a] .`.  The bracket never closed, breaking round-trip.
        //
        // Fix (W-ζ MED): remove CharAny from inside_class_continues.
        // CharAny is handled separately below (no bracket needed).
        if elem.ty.is_char_element() {
            // rule[i+1] always exists — End is always last.
            let next_ty = rule[i + 1].ty;
            let inside_class_continues =
                matches!(next_ty, GretType::CharAlt | GretType::CharRngUpper);
            if !inside_class_continues {
                // CharAny was emitted as `.` (a standalone atom, no
                // bracket).  Suppress `] ` for that case only.
                if elem.ty != GretType::CharAny {
                    let _ = write!(out, "] ");
                }
            }
        }

        i += 1;
    }
    // If the trailing alternative is empty (e.g. a recursive
    // subrule whose body is `RuleRef Alt End`), pad with `""` so
    // the parser doesn't bleed the next rule's name into this
    // one's tail.  See the "Empty-alternative disambiguation"
    // comment above for the failure mode this prevents.
    if alt_is_empty {
        let _ = write!(out, "\"\" ");
    }
    out.push('\n');
}

/// Emit a single Unicode scalar `cp` as GBNF source.
///
/// `in_class = true` adds escapes for the four characters that are
/// structural inside a character class (`[`, `]`, `\\`, `-`).  The
/// `-` escape isn't strictly necessary at every position (the
/// parser only treats `-` as range-introducer between two chars), but
/// always escaping it is the conservative choice that keeps the
/// serializer position-agnostic — every char-class element can be
/// emitted independently.
///
/// Outside a class (literal-string context — currently unused since
/// the parser stores literal strings as Char-element sequences inside
/// brackets, never as `"..."`), the same escape table applies minus
/// `-` and `]`.  We default `in_class = true` because the AST
/// representation puts every Char element through a `[...]` bracket
/// (literal strings degenerate to single-char `[c]` brackets).
///
/// All non-ASCII (`> 0x7F`) is emitted as `\uHHHH` (BMP) or
/// `\UHHHHHHHH` (supplementary plane).  This is round-trip safe
/// because the parser at `parse_char` decodes both forms into the
/// same `u32` code point.
fn write_char(out: &mut String, cp: u32, in_class: bool) {
    match cp {
        // Standard escape sequences with single-char shorthands.
        0x09 => out.push_str(r"\t"),
        0x0A => out.push_str(r"\n"),
        0x0D => out.push_str(r"\r"),
        // Backslash itself is always escaped.
        0x5C => out.push_str(r"\\"),
        // Inside a class: `]` ends the class, must be escaped.
        // Always escape `[` too for symmetry — the parser accepts
        // `\[` everywhere.
        0x5B if in_class => out.push_str(r"\["),
        0x5D if in_class => out.push_str(r"\]"),
        // `-` could be parsed as a range introducer; always escape
        // inside a class to make every char-element position-safe.
        0x2D if in_class => out.push_str(r"\x2D"),
        // Quote: `"` ends a quoted literal.  Inside a class it's
        // structurally fine but escape for consistency in case the
        // grammar is later moved to a literal context.
        0x22 => {
            // Escape only when not in class (literal context).  Inside
            // a class, `"` is just a regular char.
            if in_class {
                out.push('"');
            } else {
                out.push_str(r#"\""#);
            }
        }
        // Caret has special meaning ONLY immediately after `[` (the
        // negation marker). The serializer never emits Char as the
        // first element of a class — that role belongs to CharNot.
        // Still, escape `^` as a defensive measure if it appears
        // mid-class (parser accepts unescaped `^` mid-class but emit
        // hex for clarity).
        0x5E if in_class => out.push_str(r"\x5E"),
        // ASCII printable: emit verbatim.
        0x20..=0x7E => out.push(cp as u8 as char),
        // Control chars and other non-printable ASCII.
        0x00..=0x1F | 0x7F => {
            let _ = write!(out, r"\x{:02X}", cp);
        }
        // BMP: `\uHHHH`.
        0x80..=0xFFFF => {
            let _ = write!(out, r"\u{:04X}", cp);
        }
        // Supplementary planes: `\UHHHHHHHH`.
        _ => {
            let _ = write!(out, r"\U{:08X}", cp);
        }
    }
}

// ---------------------------------------------------------------------------
// AST manipulation primitives used by the AST-based combiner.
// ---------------------------------------------------------------------------

/// Apply `f` to every rule name in `grammar`, producing a NEW grammar
/// with renamed `symbol_ids` and references rewritten to match.  The
/// `rules` Vec layout (i.e. rule id → element sequence) is preserved
/// untouched — only the name → id map is rewritten, which makes
/// reference rewriting a no-op (RuleRef stores the rule-id, not the
/// name).
///
/// Pure AST operation: NO string scanning, NO body rewriting.  This
/// is the architectural inversion that fixes the wave-2.5 audit.
pub fn rename_rules<F>(grammar: &Grammar, mut f: F) -> Grammar
where
    F: FnMut(&str) -> String,
{
    let mut new_symbol_ids: HashMap<String, u32> = HashMap::with_capacity(grammar.symbol_ids.len());
    for (name, id) in &grammar.symbol_ids {
        let new_name = f(name);
        new_symbol_ids.insert(new_name, *id);
    }
    Grammar {
        rules: grammar.rules.clone(),
        symbol_ids: new_symbol_ids,
    }
}
