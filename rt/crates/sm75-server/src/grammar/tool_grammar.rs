//! Compiler translating OpenAI/Anthropic `tools` + `tool_choice` specifications into
//! valid JSON Schema and `llguidance` Lark grammars.

use crate::protocol::OpenAiToolChoice;
use serde_json::{json, Map, Value};
use sm75_core::{Result, Sm75Error};
use sm75_tokenizer::{ParserKind, ToolDefinition, TOK_TOOL_CALL_END, TOK_TOOL_CALL_START};
use std::collections::HashSet;

/// Protocol-agnostic `tool_choice` representation shared by OpenAI and Anthropic gateways.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceSpec {
    Auto,
    None,
    Required,
    Function(String),
}

impl Default for ToolChoiceSpec {
    fn default() -> Self {
        Self::Auto
    }
}

impl ToolChoiceSpec {
    /// Parse OpenAI `tool_choice` (`"auto"` / `"none"` / `"required"` / `"any"` / named function).
    pub fn from_openai(choice: Option<&OpenAiToolChoice>) -> Result<Self> {
        let Some(c) = choice else {
            return Ok(Self::Auto);
        };
        match c {
            OpenAiToolChoice::Mode(mode) => match mode.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" | "any" => Ok(Self::Required),
                other => Err(Sm75Error::InvalidConfig(format!(
                    "unsupported tool_choice mode '{other}'; expected auto, none, required, or function object"
                ))),
            },
            OpenAiToolChoice::Function { r#type, function } => {
                if let Some(ty) = r#type.as_deref() {
                    if !ty.eq_ignore_ascii_case("function") {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "unsupported tool_choice.type '{ty}'; expected 'function'"
                        )));
                    }
                }
                let name = function.name.trim();
                if name.is_empty() {
                    return Err(Sm75Error::InvalidConfig(
                        "tool_choice.function.name must not be empty".to_string(),
                    ));
                }
                Ok(Self::Function(name.to_string()))
            }
        }
    }
}

/// Output plan from compiling `tools` + `tool_choice` + `parallel_tool_calls`.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolGrammarPlan {
    /// No grammar constraint required (e.g., `auto` without `response_format`).
    Unconstrained,
    /// Disallow `<tool_call>` emissions when `tool_choice == "none"` and tools were provided.
    ForbidToolCalls { lark_grammar: String },
    /// Enforce tool-call payload(s) matching `schema` (native XML for `Qwen4`/`Qwen3Coder`).
    ToolCallJsonSchema {
        schema: Value,
        lark_grammar: String,
        parallel_tool_calls: bool,
    },
}

/// Normalize a JSON Schema value so empty `{}` defaults to `{"type": "object"}` and non-object
/// values are rejected cleanly.
pub fn normalize_json_schema(schema: &Value) -> Result<Value> {
    match schema {
        Value::Bool(_) => Ok(schema.clone()),
        Value::Object(map) => {
            if map.is_empty() {
                Ok(json!({ "type": "object" }))
            } else {
                Ok(schema.clone())
            }
        }
        other => Err(Sm75Error::InvalidConfig(format!(
            "JSON Schema must be an object or boolean, got {other}"
        ))),
    }
}

/// Build the JSON Schema for a single Qwen4 tool-call object:
/// `{"name": <const tool.name>, "arguments": <tool.parameters>}`.
pub fn build_tool_call_schema(tool: &ToolDefinition) -> Result<Value> {
    let name = tool.function.name.trim();
    if name.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "tool definition function.name must not be empty".to_string(),
        ));
    }
    let args_schema = normalize_json_schema(&tool.function.parameters)?;
    Ok(json!({
        "type": "object",
        "properties": {
            "name": { "const": name },
            "arguments": args_schema
        },
        "required": ["name", "arguments"],
        "additionalProperties": false
    }))
}

/// Build a pure-DFA `llguidance` Lark grammar rejecting any occurrence of `<tool_call>`.
pub fn build_forbid_tool_calls_lark() -> String {
    // Pure regular language (no lookahead) exact for `¬(Σ* "<tool_call>" Σ*)`.
    // Every negated character class excludes `<` and repeated `<` restarts are handled
    // explicitly as separate chunks so `<<tool_call>`, `<t<tool_call>`, and
    // `<tool_call<tool_call>` can never bypass the constraint.
    let rx = concat!(
        "[^<]*",
        "(<([^t<]",
        "|t[^o<]",
        "|to[^o<]",
        "|too[^l<]",
        "|tool[^_<]",
        "|tool_[^c<]",
        "|tool_c[^a<]",
        "|tool_ca[^l<]",
        "|tool_cal[^l<]",
        "|tool_call[^><])[^<]*",
        "|<(t|to|too|tool|tool_|tool_c|tool_ca|tool_cal|tool_call)?)*"
    );
    format!("start: /{rx}/\n")
}

/// Wrap a tool-call JSON Schema inside a legacy JSON `<tool_call>\n{...}\n</tool_call>` Lark grammar.
///
/// Native Qwen4 and Qwen3-Coder XML grammar compilation uses [`build_xml_tool_call_lark`].
pub fn build_tool_call_lark(schema: &Value, allow_parallel: bool) -> Result<String> {
    let schema_json = serde_json::to_string(schema)
        .map_err(|e| Sm75Error::InvalidConfig(format!("failed to serialize tool schema: {e}")))?;
    let start_rule = if allow_parallel {
        "start: ws tool_call_block (ws tool_call_block)* ws\n"
    } else {
        "start: ws tool_call_block ws\n"
    };
    Ok(format!(
        "{start_rule}\
         tool_call_block: \"{TOK_TOOL_CALL_START}\\n\" tool_call \"\\n{TOK_TOOL_CALL_END}\"\n\
         tool_call: %json {schema_json}\n\
         ws: /[ \\t\\r\\n]*/\n"
    ))
}

fn escape_lark_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Pure regular language (no lookahead) exact for `¬(Σ* "</parameter>" Σ*)`.
/// Forward slashes are escaped as `\/` for Lark `/.../` regex literals.
fn xml_string_value_regex() -> &'static str {
    concat!(
        "[^<]*",
        "(<([^\\/<]",
        "|\\/[^p<]",
        "|\\/p[^a<]",
        "|\\/pa[^r<]",
        "|\\/par[^a<]",
        "|\\/para[^m<]",
        "|\\/param[^e<]",
        "|\\/parame[^t<]",
        "|\\/paramet[^e<]",
        "|\\/paramete[^r<]",
        "|\\/parameter[^><])[^<]*",
        "|<(\\/|\\/p|\\/pa|\\/par|\\/para|\\/param|\\/parame|\\/paramet|\\/paramete|\\/parameter)?)*"
    )
}

#[derive(Default)]
struct XmlGrammarTerminals {
    xml_str: bool,
    xml_int: bool,
    xml_num: bool,
    xml_any_param: bool,
    next_json_id: usize,
}

fn attach_root_defs(schema: &Value, root_defs: &Map<String, Value>) -> Value {
    if root_defs.is_empty() {
        return schema.clone();
    }
    let Ok(serialized) = serde_json::to_string(schema) else {
        return schema.clone();
    };
    if !serialized.contains("\"$ref\"") {
        return schema.clone();
    }
    let mut cloned = schema.clone();
    if let Some(obj) = cloned.as_object_mut() {
        for (k, v) in root_defs {
            obj.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    cloned
}

fn hoist_json_subrule(
    schema: &Value,
    root_defs: &Map<String, Value>,
    rule_prefix: &str,
    terms: &mut XmlGrammarTerminals,
    rules: &mut Vec<String>,
) -> Result<String> {
    let enriched = attach_root_defs(schema, root_defs);
    let schema_json = serde_json::to_string(&enriched)
        .map_err(|e| Sm75Error::InvalidConfig(format!("failed to serialize parameter schema: {e}")))?;
    let sub_name = format!("{rule_prefix}_j_{}", terms.next_json_id);
    terms.next_json_id += 1;
    rules.push(format!("{sub_name}: %json {schema_json}"));
    Ok(sub_name)
}

fn has_numeric_bounds(map: &Map<String, Value>) -> bool {
    [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ]
    .iter()
    .any(|k| map.contains_key(*k))
}

fn scalar_enum_to_xml_literal(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(escape_lark_string(s)),
        Value::Bool(b) => Some(if *b {
            "\"true\"".to_string()
        } else {
            "\"false\"".to_string()
        }),
        Value::Number(n) => Some(escape_lark_string(&n.to_string())),
        Value::Null => Some("\"null\"".to_string()),
        _ => None,
    }
}

fn xml_param_value_with_close_expr(
    schema: &Value,
    root_defs: &Map<String, Value>,
    rule_prefix: &str,
    terms: &mut XmlGrammarTerminals,
    rules: &mut Vec<String>,
) -> Result<String> {
    const CLOSE: &str = "\"\\n</parameter>\\n\"";
    match schema {
        Value::Bool(true) => {
            terms.xml_str = true;
            Ok("xml_str_end".to_string())
        }
        Value::Bool(false) => {
            let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
            Ok(format!("{sub} {CLOSE}"))
        }
        Value::Object(map) => {
            if map.is_empty() {
                terms.xml_str = true;
                return Ok("xml_str_end".to_string());
            }
            if let Some(const_val) = map.get("const") {
                if let Some(lit) = scalar_enum_to_xml_literal(const_val) {
                    return Ok(format!("{lit} {CLOSE}"));
                }
                let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                return Ok(format!("{sub} {CLOSE}"));
            }
            if let Some(enum_arr) = map.get("enum").and_then(Value::as_array) {
                if !enum_arr.is_empty() {
                    let lits: Option<Vec<String>> =
                        enum_arr.iter().map(scalar_enum_to_xml_literal).collect();
                    if let Some(list) = lits {
                        return if list.len() == 1 {
                            Ok(format!("{} {CLOSE}", list[0]))
                        } else {
                            Ok(format!("({}) {CLOSE}", list.join(" | ")))
                        };
                    }
                }
                let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                return Ok(format!("{sub} {CLOSE}"));
            }
            if !map.contains_key("allOf") && !map.contains_key("$ref") {
                if let Some(branches) = map
                    .get("anyOf")
                    .or_else(|| map.get("oneOf"))
                    .and_then(Value::as_array)
                {
                    if !branches.is_empty() {
                        let mut alts = Vec::with_capacity(branches.len());
                        for br in branches {
                            alts.push(xml_param_value_with_close_expr(
                                br,
                                root_defs,
                                rule_prefix,
                                terms,
                                rules,
                            )?);
                        }
                        return if alts.len() == 1 {
                            Ok(alts[0].clone())
                        } else {
                            Ok(format!("({})", alts.join(" | ")))
                        };
                    }
                }
            }
            if map.contains_key("$ref") || map.contains_key("allOf") {
                let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                return Ok(format!("{sub} {CLOSE}"));
            }
            match map.get("type") {
                Some(Value::String(ty)) => match ty.as_str() {
                    "string" => {
                        terms.xml_str = true;
                        Ok("xml_str_end".to_string())
                    }
                    "integer" => {
                        if has_numeric_bounds(map) {
                            let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                            Ok(format!("{sub} {CLOSE}"))
                        } else {
                            terms.xml_int = true;
                            Ok(format!("XML_INT {CLOSE}"))
                        }
                    }
                    "number" => {
                        if has_numeric_bounds(map) {
                            let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                            Ok(format!("{sub} {CLOSE}"))
                        } else {
                            terms.xml_num = true;
                            Ok(format!("XML_NUM {CLOSE}"))
                        }
                    }
                    "boolean" => Ok(format!("(\"true\" | \"false\") {CLOSE}")),
                    "null" => Ok(format!("\"null\" {CLOSE}")),
                    "object" | "array" => {
                        let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                        Ok(format!("{sub} {CLOSE}"))
                    }
                    _ => {
                        terms.xml_str = true;
                        Ok("xml_str_end".to_string())
                    }
                },
                Some(Value::Array(types)) => {
                    let mut alts = Vec::with_capacity(types.len());
                    for t in types {
                        if let Some(ts) = t.as_str() {
                            let mut branch_map = map.clone();
                            branch_map.insert("type".to_string(), Value::String(ts.to_string()));
                            alts.push(xml_param_value_with_close_expr(
                                &Value::Object(branch_map),
                                root_defs,
                                rule_prefix,
                                terms,
                                rules,
                            )?);
                        }
                    }
                    if alts.is_empty() {
                        terms.xml_str = true;
                        Ok("xml_str_end".to_string())
                    } else if alts.len() == 1 {
                        Ok(alts[0].clone())
                    } else {
                        Ok(format!("({})", alts.join(" | ")))
                    }
                }
                None => {
                    if map.contains_key("properties")
                        || map.contains_key("additionalProperties")
                        || map.contains_key("required")
                        || map.contains_key("items")
                        || map.contains_key("prefixItems")
                    {
                        let sub = hoist_json_subrule(schema, root_defs, rule_prefix, terms, rules)?;
                        Ok(format!("{sub} {CLOSE}"))
                    } else {
                        terms.xml_str = true;
                        Ok("xml_str_end".to_string())
                    }
                }
                _ => {
                    terms.xml_str = true;
                    Ok("xml_str_end".to_string())
                }
            }
        }
        other => Err(Sm75Error::InvalidConfig(format!(
            "parameter JSON Schema must be an object or boolean, got {other}"
        ))),
    }
}

/// Build a native Qwen4 / Qwen3-Coder XML `<tool_call>` Lark grammar matching `encoding_qwen4.py`:
/// `<tool_call>\n<function=NAME>\n<parameter=K1>\nV1\n</parameter>\n...\n</function>\n</tool_call>`.
pub fn build_xml_tool_call_lark(tools: &[&ToolDefinition], allow_parallel: bool) -> Result<String> {
    if tools.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "cannot build XML tool grammar for an empty tool list".to_string(),
        ));
    }

    let mut terms = XmlGrammarTerminals::default();
    let mut rules = Vec::new();
    let mut fn_names = Vec::with_capacity(tools.len());

    for (t_idx, tool) in tools.iter().enumerate() {
        let name = tool.function.name.trim();
        if name.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "tool definition function.name must not be empty".to_string(),
            ));
        }
        let fn_rule = format!("fn_{t_idx}");
        fn_names.push(fn_rule.clone());
        let fn_open = escape_lark_string(&format!("<function={name}>\n"));

        let params_norm = normalize_json_schema(&tool.function.parameters)?;
        let params_obj = params_norm.as_object();
        let mut root_defs = Map::new();
        if let Some(obj) = params_obj {
            for def_key in ["$defs", "definitions"] {
                if let Some(v) = obj.get(def_key) {
                    root_defs.insert(def_key.to_string(), v.clone());
                }
            }
        }
        let mut required_order: Vec<&str> = Vec::new();
        let mut required_set: HashSet<&str> = HashSet::new();
        if let Some(arr) = params_obj
            .and_then(|o| o.get("required"))
            .and_then(Value::as_array)
        {
            for name in arr.iter().filter_map(Value::as_str) {
                if required_set.insert(name) {
                    required_order.push(name);
                }
            }
        }
        let props = params_obj
            .and_then(|o| o.get("properties"))
            .and_then(Value::as_object);

        match props {
            Some(prop_map) if !prop_map.is_empty() => {
                let mut req_rules: Vec<String> = Vec::new();
                let mut opt_rules: Vec<String> = Vec::new();
                let mut prop_rule_by_name: std::collections::HashMap<&str, String> =
                    std::collections::HashMap::with_capacity(prop_map.len());
                for (p_idx, (param_name, param_schema)) in prop_map.iter().enumerate() {
                    let p_rule = format!("{fn_rule}_p_{p_idx}");
                    let val_with_close = xml_param_value_with_close_expr(
                        param_schema,
                        &root_defs,
                        &p_rule,
                        &mut terms,
                        &mut rules,
                    )?;
                    let open_lit = escape_lark_string(&format!("<parameter={param_name}>\n"));
                    rules.push(format!("{p_rule}: {open_lit} {val_with_close}"));
                    prop_rule_by_name.insert(param_name.as_str(), p_rule.clone());
                    if !required_set.contains(param_name.as_str()) {
                        opt_rules.push(p_rule);
                    }
                }
                for req_name in &required_order {
                    if let Some(rule) = prop_rule_by_name.get(req_name) {
                        req_rules.push(rule.clone());
                    }
                }
                let opt_star = if opt_rules.is_empty() {
                    None
                } else {
                    let opt_name = format!("{fn_rule}_opt");
                    let alt = if opt_rules.len() == 1 {
                        opt_rules[0].clone()
                    } else {
                        format!("({})", opt_rules.join(" | "))
                    };
                    rules.push(format!("{opt_name}: {alt}"));
                    Some(format!("{opt_name}*"))
                };
                let body = match (req_rules.as_slice(), opt_star.as_deref()) {
                    ([], Some(opt)) => opt.to_string(),
                    ([], None) => String::new(),
                    ([r0], None) => r0.clone(),
                    ([r0], Some(opt)) => format!("{opt} {r0} {opt}"),
                    ([r0, r1], None) => format!("({r0} {r1} | {r1} {r0})"),
                    ([r0, r1], Some(opt)) => {
                        format!("{opt} ({r0} {opt} {r1} | {r1} {opt} {r0}) {opt}")
                    }
                    ([r0, r1, r2], None) => format!(
                        "({r0} {r1} {r2} | {r0} {r2} {r1} | {r1} {r0} {r2} | {r1} {r2} {r0} | {r2} {r0} {r1} | {r2} {r1} {r0})"
                    ),
                    ([r0, r1, r2], Some(opt)) => format!(
                        "{opt} ({r0} {opt} {r1} {opt} {r2} | {r0} {opt} {r2} {opt} {r1} | {r1} {opt} {r0} {opt} {r2} | {r1} {opt} {r2} {opt} {r0} | {r2} {opt} {r0} {opt} {r1} | {r2} {opt} {r1} {opt} {r0}) {opt}"
                    ),
                    (many, None) => many.join(" "),
                    (many, Some(opt)) => {
                        let mut parts = Vec::with_capacity(many.len() * 2 + 1);
                        parts.push(opt);
                        for r in many {
                            parts.push(r.as_str());
                            parts.push(opt);
                        }
                        parts.join(" ")
                    }
                };
                if body.is_empty() {
                    rules.push(format!("{fn_rule}: {fn_open} \"</function>\\n\""));
                } else {
                    rules.push(format!("{fn_rule}: {fn_open} {body} \"</function>\\n\""));
                }
            }
            _ => {
                let forbid_additional = params_obj
                    .and_then(|o| o.get("additionalProperties"))
                    .and_then(Value::as_bool)
                    == Some(false);
                if forbid_additional {
                    rules.push(format!("{fn_rule}: {fn_open} \"</function>\\n\""));
                } else {
                    terms.xml_str = true;
                    terms.xml_any_param = true;
                    rules.push(format!(
                        "{fn_rule}: {fn_open} xml_any_param* \"</function>\\n\""
                    ));
                }
            }
        }
    }

    let start_rule = if allow_parallel {
        "start: ws tool_call_block (ws tool_call_block)* ws"
    } else {
        "start: ws tool_call_block ws"
    };
    let fn_alt = if fn_names.len() == 1 {
        fn_names[0].clone()
    } else {
        format!("({})", fn_names.join(" | "))
    };
    let mut lines = Vec::with_capacity(rules.len() + 8);
    lines.push(start_rule.to_string());
    lines.push(format!(
        "tool_call_block: \"{TOK_TOOL_CALL_START}\\n\" {fn_alt} \"{TOK_TOOL_CALL_END}\""
    ));
    lines.extend(rules);
    if terms.xml_any_param {
        lines.push("xml_any_param: \"<parameter=\" XML_PARAM_NAME \">\\n\" xml_str_end".to_string());
        lines.push("XML_PARAM_NAME: /[A-Za-z_][A-Za-z0-9_.\\-]*/".to_string());
    }
    if terms.xml_str {
        // Atomic pure-DFA string + closing delimiter eliminates greedy-lexer `\n` competition.
        lines.push(format!(
            "xml_str_end: /(?:{})\\n<\\/parameter>\\n/",
            xml_string_value_regex()
        ));
    }
    if terms.xml_int {
        lines.push("XML_INT: /-?(0|[1-9][0-9]*)/".to_string());
    }
    if terms.xml_num {
        lines.push("XML_NUM: /-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/".to_string());
    }
    lines.push("ws: /[ \\t\\r\\n]*/".to_string());
    Ok(format!("{}\n", lines.join("\n")))
}

/// Compile OpenAI/Anthropic `tools` + `tool_choice` + `parallel_tool_calls` using `ParserKind::Qwen4`.
pub fn compile_tool_grammar(
    tools: &[ToolDefinition],
    tool_choice: &ToolChoiceSpec,
    parallel_tool_calls: Option<bool>,
) -> Result<ToolGrammarPlan> {
    compile_tool_grammar_for_parser(tools, tool_choice, parallel_tool_calls, ParserKind::Qwen4)
}

/// Compile OpenAI/Anthropic `tools` + `tool_choice` + `parallel_tool_calls` for a specific `ParserKind`.
///
/// Both `ParserKind::Qwen4` and `ParserKind::Qwen3Coder` emit native XML `<tool_call>` Lark grammars
/// matching `encoding_qwen4.py`. `ParserKind::MuseGlimmer` validates tool selections and returns
/// `ToolGrammarPlan::Unconstrained` because Muse ATEM framing is non-strict XML.
pub fn compile_tool_grammar_for_parser(
    tools: &[ToolDefinition],
    tool_choice: &ToolChoiceSpec,
    parallel_tool_calls: Option<bool>,
    parser_kind: ParserKind,
) -> Result<ToolGrammarPlan> {
    let allow_parallel = parallel_tool_calls.unwrap_or(true);
    match tool_choice {
        ToolChoiceSpec::Auto => Ok(ToolGrammarPlan::Unconstrained),
        ToolChoiceSpec::None => {
            if tools.is_empty() || parser_kind == ParserKind::MuseGlimmer {
                Ok(ToolGrammarPlan::Unconstrained)
            } else {
                Ok(ToolGrammarPlan::ForbidToolCalls {
                    lark_grammar: build_forbid_tool_calls_lark(),
                })
            }
        }
        ToolChoiceSpec::Required => {
            if tools.is_empty() {
                return Err(Sm75Error::InvalidConfig(
                    "tool_choice 'required'/'any' requires at least one tool definition"
                        .to_string(),
                ));
            }
            let selected: Vec<&ToolDefinition> = tools.iter().collect();
            let schema = if tools.len() == 1 {
                build_tool_call_schema(&tools[0])?
            } else {
                let mut variants = Vec::with_capacity(tools.len());
                for tool in tools {
                    variants.push(build_tool_call_schema(tool)?);
                }
                json!({ "anyOf": variants })
            };
            let lark_grammar = match parser_kind {
                ParserKind::Qwen4 | ParserKind::Qwen3Coder => {
                    build_xml_tool_call_lark(&selected, allow_parallel)?
                }
                ParserKind::MuseGlimmer => {
                    return Ok(ToolGrammarPlan::Unconstrained);
                }
            };
            Ok(ToolGrammarPlan::ToolCallJsonSchema {
                schema,
                lark_grammar,
                parallel_tool_calls: allow_parallel,
            })
        }
        ToolChoiceSpec::Function(target) => {
            let tool = tools
                .iter()
                .find(|t| t.function.name == *target)
                .ok_or_else(|| {
                    Sm75Error::InvalidConfig(format!(
                        "tool_choice references unknown tool '{target}'"
                    ))
                })?;
            let schema = build_tool_call_schema(tool)?;
            let lark_grammar = match parser_kind {
                ParserKind::Qwen4 | ParserKind::Qwen3Coder => {
                    build_xml_tool_call_lark(&[tool], allow_parallel)?
                }
                ParserKind::MuseGlimmer => {
                    return Ok(ToolGrammarPlan::Unconstrained);
                }
            };
            Ok(ToolGrammarPlan::ToolCallJsonSchema {
                schema,
                lark_grammar,
                parallel_tool_calls: allow_parallel,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition::function(
                "get_weather",
                "Fetch forecast",
                json!({
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    },
                    "required": ["city"]
                }),
            ),
            ToolDefinition::function("ping", "Ping endpoint", json!({})),
        ]
    }

    #[test]
    fn compile_tool_grammar_covers_auto_none_required_and_named() {
        let tools = sample_tools();

        assert_eq!(
            compile_tool_grammar(&tools, &ToolChoiceSpec::Auto, None).unwrap(),
            ToolGrammarPlan::Unconstrained
        );

        match compile_tool_grammar(&tools, &ToolChoiceSpec::None, None).unwrap() {
            ToolGrammarPlan::ForbidToolCalls { lark_grammar } => {
                assert!(lark_grammar.contains("start: /"));
            }
            other => panic!("expected ForbidToolCalls, got {other:?}"),
        }

        assert_eq!(
            compile_tool_grammar(&[], &ToolChoiceSpec::None, None).unwrap(),
            ToolGrammarPlan::Unconstrained
        );

        assert!(compile_tool_grammar(&[], &ToolChoiceSpec::Required, None).is_err());

        match compile_tool_grammar(&tools, &ToolChoiceSpec::Required, Some(false)).unwrap() {
            ToolGrammarPlan::ToolCallJsonSchema {
                schema,
                lark_grammar,
                parallel_tool_calls,
            } => {
                assert!(!parallel_tool_calls);
                assert_eq!(schema["anyOf"].as_array().unwrap().len(), 2);
                assert_eq!(
                    schema["anyOf"][1]["properties"]["arguments"],
                    json!({ "type": "object" })
                );
                assert!(lark_grammar.contains("start: ws tool_call_block ws\n"));
                assert!(lark_grammar.contains("<function=get_weather>\\n"));
                assert!(lark_grammar.contains("<parameter=city>\\n"));
                assert!(lark_grammar.contains("fn_0_opt*"));
                assert!(lark_grammar.contains("<function=ping>\\n"));
                assert!(lark_grammar.contains("</function>\\n"));
                assert!(lark_grammar.contains("</tool_call>"));
            }
            other => panic!("expected ToolCallJsonSchema, got {other:?}"),
        }

        match compile_tool_grammar(
            &tools,
            &ToolChoiceSpec::Function("get_weather".to_string()),
            Some(true),
        )
        .unwrap()
        {
            ToolGrammarPlan::ToolCallJsonSchema {
                schema,
                lark_grammar,
                parallel_tool_calls,
            } => {
                assert!(parallel_tool_calls);
                assert_eq!(schema["properties"]["name"]["const"], "get_weather");
                assert!(lark_grammar.contains("start: ws tool_call_block (ws tool_call_block)* ws\n"));
                assert!(lark_grammar.contains("<function=get_weather>\\n"));
                assert!(!lark_grammar.contains("fn_1"));
            }
            other => panic!("expected ToolCallJsonSchema, got {other:?}"),
        }

        assert!(compile_tool_grammar(
            &tools,
            &ToolChoiceSpec::Function("missing".to_string()),
            None,
        )
        .is_err());
    }

    #[test]
    fn openai_tool_choice_parses_all_modes_and_rejects_invalid() {
        assert_eq!(ToolChoiceSpec::from_openai(None).unwrap(), ToolChoiceSpec::Auto);
        assert_eq!(
            ToolChoiceSpec::from_openai(Some(&OpenAiToolChoice::Mode("AUTO".into()))).unwrap(),
            ToolChoiceSpec::Auto
        );
        assert_eq!(
            ToolChoiceSpec::from_openai(Some(&OpenAiToolChoice::Mode("none".into()))).unwrap(),
            ToolChoiceSpec::None
        );
        assert_eq!(
            ToolChoiceSpec::from_openai(Some(&OpenAiToolChoice::Mode("required".into()))).unwrap(),
            ToolChoiceSpec::Required
        );
        assert_eq!(
            ToolChoiceSpec::from_openai(Some(&OpenAiToolChoice::Mode("any".into()))).unwrap(),
            ToolChoiceSpec::Required
        );
        assert!(ToolChoiceSpec::from_openai(Some(&OpenAiToolChoice::Mode("bogus".into()))).is_err());
    }

    #[test]
    fn forbid_tool_calls_lark_blocks_repeated_lt_bypasses() {
        use crate::grammar::{GrammarCompiler, GrammarConstraintSpec};
        use sm75_tokenizer::Sm75Tokenizer;
        use std::sync::Arc;

        let lark = build_forbid_tool_calls_lark();
        for cls in [
            "[^t<]", "[^o<]", "[^l<]", "[^_<]", "[^c<]", "[^a<]", "[^><]",
        ] {
            assert!(
                lark.contains(cls),
                "expected negated class {cls} in forbid grammar: {lark}"
            );
        }

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));

        let accepts = |input: &str| -> bool {
            let mut c = compiler
                .compile(
                    GrammarConstraintSpec::ForbidToolCalls {
                        lark_grammar: lark.clone(),
                    },
                    false,
                    false,
                )
                .unwrap()
                .with_think_bypass(false);
            for tid in tok.encode(input, true) {
                let Some(mask) = c.compute_mask().unwrap() else {
                    return false;
                };
                let idx = tid as usize;
                if ((mask[idx / 32] >> (idx % 32)) & 1) == 0 {
                    return false;
                }
                c.commit_token(tid, &tok).unwrap();
            }
            if c.is_finished() {
                return true;
            }
            match c.compute_mask().unwrap() {
                Some(mask) => {
                    let eos = sp.im_end as usize;
                    ((mask[eos / 32] >> (eos % 32)) & 1) != 0
                }
                None => false,
            }
        };

        for forbidden in [
            "<tool_call>",
            "<<tool_call>",
            "<t<tool_call>",
            "<to<tool_call>",
            "<tool_call<tool_call>",
            "prefix <<tool_call> suffix",
            "prefix <t<tool_call> suffix",
        ] {
            assert!(
                !accepts(forbidden),
                "forbid_tool_calls grammar must reject: {forbidden}"
            );
        }
        for allowed in [
            "",
            "hello world",
            "1 < 2 and 3 < 4",
            "<<a",
            "<t<a",
            "<tool_callx>",
            "<tool_call",
            "trailing <<",
        ] {
            assert!(
                accepts(allowed),
                "forbid_tool_calls grammar must accept: {allowed}"
            );
        }
    }

    #[test]
    fn qwen4_xml_tool_grammar_compiles_enforces_schema_and_single_tool_stop() {
        use crate::grammar::{GrammarCompiler, GrammarConstraintSpec};
        use sm75_tokenizer::Sm75Tokenizer;
        use std::sync::Arc;

        let tools = vec![
            ToolDefinition::function(
                "edit_cfg",
                "Edit config",
                json!({
                    "$defs": {
                        "Entry": {
                            "type": "object",
                            "properties": { "k": { "type": "string" } },
                            "required": ["k"],
                            "additionalProperties": false
                        }
                    },
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "retries": { "type": "integer" },
                        "ratio": { "type": "number" },
                        "dry_run": { "type": "boolean" },
                        "mode": { "type": "string", "enum": ["fast", "safe"] },
                        "note": { "anyOf": [{ "type": "string" }, { "type": "null" }] },
                        "entry": { "$ref": "#/$defs/Entry" }
                    },
                    "required": ["path", "dry_run"]
                }),
            ),
            ToolDefinition::function(
                "ping_strict",
                "Zero-arg strict tool",
                json!({
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }),
            ),
        ];

        let plan = compile_tool_grammar_for_parser(
            &tools,
            &ToolChoiceSpec::Required,
            Some(false),
            ParserKind::Qwen4,
        )
        .unwrap();
        let (schema, lark) = match plan {
            ToolGrammarPlan::ToolCallJsonSchema {
                schema,
                lark_grammar,
                ..
            } => (schema, lark_grammar),
            other => panic!("expected XML tool plan, got {other:?}"),
        };
        assert!(lark.contains("xml_str_end:"));
        assert!(!lark.contains("XML_STR:"));
        assert!(lark.contains("XML_INT:"));
        assert!(lark.contains("XML_NUM:"));
        assert!(lark.contains("\"$defs\""));
        assert!(lark.contains("(\"fast\" | \"safe\")"));
        assert!(lark.contains("(xml_str_end | \"null\" \"\\n</parameter>\\n\")"));
        assert!(!lark.contains("xml_any_param"));

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));

        let accepts = |input: &str| -> bool {
            let mut c = compiler
                .compile(
                    GrammarConstraintSpec::ToolCall {
                        schema: schema.clone(),
                        lark_grammar: lark.clone(),
                    },
                    false,
                    true,
                )
                .unwrap()
                .with_think_bypass(false);
            for tid in tok.encode(input, true) {
                let Some(mask) = c.compute_mask().unwrap() else {
                    return false;
                };
                let idx = tid as usize;
                if ((mask[idx / 32] >> (idx % 32)) & 1) == 0 {
                    return false;
                }
                c.commit_token(tid, &tok).unwrap();
            }
            if c.is_finished() {
                return true;
            }
            match c.compute_mask().unwrap() {
                Some(mask) => {
                    let eos = sp.im_end as usize;
                    ((mask[eos / 32] >> (eos % 32)) & 1) != 0
                }
                None => false,
            }
        };

        // Valid minimal call (required params only, in schema order; multiline HTML/angle brackets allowed)
        assert!(accepts(
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\n<div>a < b\nline2</div>\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>"
        ));
        // Valid empty string parameter value (nullable xml_str rule)
        assert!(accepts(
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\n\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>"
        ));
        // Valid reversed required-param order (independent of serde_json BTreeMap order)
        assert!(accepts(
            "<tool_call>\n<function=edit_cfg>\n<parameter=dry_run>\ntrue\n</parameter>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>"
        ));
        // Valid full call with optional int, number, enum, nullable string, and $ref object
        assert!(accepts(
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na.rs\n</parameter>\n<parameter=retries>\n3\n</parameter>\n<parameter=ratio>\n0.25\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n<parameter=mode>\nsafe\n</parameter>\n<parameter=note>\nnull\n</parameter>\n<parameter=entry>\n{\"k\":\"v\"}\n</parameter>\n</function>\n</tool_call>"
        ));
        // Valid strict zero-arg function
        assert!(accepts(
            "<tool_call>\n<function=ping_strict>\n</function>\n</tool_call>"
        ));
        // Valid leading whitespace/newlines after </think> before <tool_call>
        assert!(accepts(
            "\n\n<tool_call>\n<function=ping_strict>\n</function>\n</tool_call>"
        ));
        // Special token delimiters (<tool_call> and </tool_call>) also accepted directly
        let mut c_sp = compiler
            .compile(
                GrammarConstraintSpec::ToolCall {
                    schema: schema.clone(),
                    lark_grammar: lark.clone(),
                },
                false,
                true,
            )
            .unwrap()
            .with_think_bypass(false);
        let mut seq = vec![sp.tool_call_start];
        seq.extend("\n<function=ping_strict>\n</function>\n".bytes().map(|b| b as u32));
        seq.push(sp.tool_call_end);
        for tid in seq {
            let mask = c_sp.compute_mask().unwrap().expect("expected mask");
            assert_ne!((mask[tid as usize / 32] >> (tid as usize % 32)) & 1, 0, "blocked tid={tid}");
            c_sp.commit_token(tid, &tok).unwrap();
        }
        assert!(c_sp.is_finished(), "SingleToolStopMask must trigger on </tool_call>");

        // Reject JSON payload, missing required param, closing tag injection, bad int/bool/enum, and extra arg on strict zero-arg
        for bad in [
            "<tool_call>\n{\"name\":\"ping_strict\",\"arguments\":{}}\n</tool_call>",
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na</parameter>b\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na<</parameter>\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na.rs\n</parameter>\n<parameter=retries>\nabc\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=edit_cfg>\n<parameter=path>\na.rs\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n<parameter=mode>\ninvalid\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=ping_strict>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
        ] {
            assert!(!accepts(bad), "XML tool grammar must reject: {bad}");
        }
    }

    #[test]
    fn muse_glimmer_never_applies_qwen_xml_tool_grammar() {
        let tools = sample_tools();
        for choice in [
            ToolChoiceSpec::Auto,
            ToolChoiceSpec::None,
            ToolChoiceSpec::Required,
            ToolChoiceSpec::Function("get_weather".to_string()),
        ] {
            let plan = compile_tool_grammar_for_parser(
                &tools,
                &choice,
                Some(false),
                ParserKind::MuseGlimmer,
            )
            .unwrap();
            assert_eq!(plan, ToolGrammarPlan::Unconstrained);
        }
        assert!(compile_tool_grammar_for_parser(
            &[],
            &ToolChoiceSpec::Required,
            None,
            ParserKind::MuseGlimmer,
        )
        .is_err());
        assert!(compile_tool_grammar_for_parser(
            &tools,
            &ToolChoiceSpec::Function("missing".to_string()),
            None,
            ParserKind::MuseGlimmer,
        )
        .is_err());
    }
}
