//! Native invocation framing is not a user grammar. Each assistant author is
//! chosen from the declared names, then only that author's JSON is legal.
//! The ordinary response compiler applies to TEXT, never THINK or a tool.
use super::request::invalid;
use crate::core::inkling_encoding::{InklingTokenizer, ORDINARY};
use crate::serve::api::{
    grammar::{self, json_schema, request, Grammar, GrammarRuntime, GretType},
    schema::{ApiError, ChatCompletionRequest, ToolChoiceValue},
};
use serde_json::{json, Value};

pub(super) struct Function {
    pub author: Vec<u32>,
    pub initial: GrammarRuntime,
}

pub(super) struct Constraints {
    pub tools: Vec<Function>,
    pub required: bool,
    pub parallel: bool,
    pub output: Option<GrammarRuntime>,
}

fn grammar_error(e: request::RequestGrammarError) -> ApiError {
    ApiError::grammar_error_for(e.param, e.message)
}

fn bind(grammar: Grammar, start: &str, param: &str) -> Result<GrammarRuntime, ApiError> {
    for element in grammar.rules.iter().flatten() {
        if matches!(
            element.ty,
            GretType::Token | GretType::TokenNot | GretType::TokenSetMember
        ) && element.value >= ORDINARY
        {
            return Err(ApiError::grammar_error_for(
                param,
                "not an ordinary Inkling token",
            ));
        }
    }
    let root = grammar
        .rule_id(start)
        .ok_or_else(|| ApiError::grammar_error_for(param, "missing grammar start"))?;
    GrammarRuntime::new(grammar, root)
        .ok_or_else(|| ApiError::grammar_error_for(param, "no legal initial state"))
}

fn invocation(name: &str, parameters: Option<&Value>) -> Result<GrammarRuntime, ApiError> {
    let empty = json!({"type":"object", "properties":{}, "additionalProperties":false});
    let schema = parameters
        .filter(|v| !v.as_object().is_some_and(|m| m.is_empty()))
        .unwrap_or(&empty);
    if !schema.is_object() || schema.get("type").is_some_and(|ty| ty != "object") {
        return Err(invalid("tools", "Inkling requires object argument schemas"));
    }
    let mut source = json_schema::schema_to_gbnf(schema)
        .map_err(|e| ApiError::grammar_error_for("tools", e.to_string()))?;
    // Names are already restricted to ASCII alnum/_/- by validate_tool_request.
    // Wrap the existing root (rather than nesting the schema under a new JSON
    // object) so local references in the parameter schema keep their meaning.
    let prefix = format!("{{\"name\":\"{name}\",\"args\":");
    let prefix = serde_json::to_string(&prefix).map_err(|e| invalid("tools", e))?;
    source.push_str(&format!("inkling-invoke ::= {prefix} root \"}}\"\n"));
    let grammar =
        grammar::parse(&source).map_err(|e| ApiError::grammar_error_for("tools", e.to_string()))?;
    bind(grammar, "inkling-invoke", "tools")
}

impl Constraints {
    pub fn compile(req: &ChatCompletionRequest, tok: &InklingTokenizer) -> Result<Self, ApiError> {
        let choice = request::validate_tool_request(req).map_err(grammar_error)?;
        let required = matches!(
            choice,
            ToolChoiceValue::Function(_) | ToolChoiceValue::Required
        );
        let output = request::compile_request_constraint(req)
            .map_err(grammar_error)?
            .map(|grammar| bind(grammar, "root", "grammar"))
            .transpose()?;
        if required && output.is_some() {
            return Err(invalid(
                "tool_choice",
                "cannot require both a tool and a constrained text response",
            ));
        }
        let mut tools = Vec::new();
        // Automatic choice is made at the native header. TEXT binds the
        // response grammar; CALL binds only the selected author's schema.
        if !matches!(choice, ToolChoiceValue::None) {
            for tool in req.tools.iter().flatten() {
                let f = &tool.function;
                if matches!(&choice, ToolChoiceValue::Function(wanted) if wanted != &f.name) {
                    continue;
                }
                tools.push(Function {
                    author: tok.ordinary(&f.name).map_err(|e| invalid("tools", e))?,
                    initial: invocation(&f.name, f.parameters.as_ref())?,
                });
            }
        }
        request::validate_stop_with_constraint(req, output.is_some() || !tools.is_empty())
            .map_err(grammar_error)?;
        Ok(Self {
            tools,
            required,
            parallel: req.parallel_tool_calls.unwrap_or(true),
            output,
        })
    }
}

#[test]
fn call_body_is_bound_to_the_chosen_author_and_complete_object() {
    let schema = json!({"type":"object", "properties":{"line":{"type":"integer"}}, "required":["line"], "additionalProperties":false});
    let rule = invocation("replace", Some(&schema)).unwrap();
    let accepts = |raw: &str| {
        let mut state = rule.clone();
        state.accept_token(0, raw.as_bytes()) && state.accept_eog()
    };
    assert!(accepts(r#"{"name":"replace","args":{"line":7}}"#));
    for raw in [
        r#"{"name":"read","args":{"line":7}}"#,
        r#"{"name":"replace","args":{"line":"7"}}"#,
        r#"{"name":"replace","args":{}}"#,
        r#"{"name":"replace","args":{"line":7}"#,
    ] {
        assert!(!accepts(raw), "{raw}");
    }
}
