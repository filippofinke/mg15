use crate::json::Json;

pub const EFFORTS: [(&str, u32); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub media: Vec<Json>,
}

pub struct Prompt {
    pub text: String,
    pub media: Vec<Json>,
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let z = secs.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unesc_attr(s: &str) -> String {
    s.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

pub fn py_json(v: &Json, out: &mut String) {
    match v {
        Json::Str(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Json::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Json::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(&Json::Str(k.clone()), out);
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
        other => other.write(out),
    }
}

fn py(v: &Json) -> String {
    let mut s = String::new();
    py_json(v, &mut s);
    s
}

fn truthy(v: Option<&Json>) -> bool {
    match v {
        None | Some(Json::Null) | Some(Json::Bool(false)) => false,
        Some(Json::Str(s)) => !s.is_empty(),
        Some(Json::Arr(a)) => !a.is_empty(),
        Some(Json::Obj(o)) => !o.is_empty(),
        Some(Json::Num(n)) => *n != 0.0,
        Some(Json::Bool(true)) => true,
    }
}

fn content(v: Option<&Json>, media: &mut Vec<Json>) -> Result<String, String> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(esc(s)),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                    "text" | "input_text" | "output_text" => {
                        out += &esc(p.get("text").and_then(|t| t.as_str()).unwrap_or(""))
                    }
                    "image" | "input_image" | "image_url" => {
                        media.push(p.clone());
                        out += "<|patch|>"
                    }
                    "video" | "input_video" | "video_url" => {
                        media.push(p.clone());
                        out += "<|video|>"
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string or a list of parts".into()),
    }
}

pub fn tool_function(tool: &Json) -> &Json {
    tool.get("function").unwrap_or(tool)
}

pub fn tool_name(tool: &Json) -> Option<&str> {
    if tool
        .get("type")
        .and_then(|t| t.as_str())
        .map(|t| t != "function")
        .unwrap_or(false)
    {
        return None;
    }
    tool_function(tool).get("name").and_then(|n| n.as_str())
}

fn tool_defs(tools: &[&Json]) -> String {
    let mut fns = String::new();
    for t in tools {
        let f = tool_function(t);
        let name = py(&Json::Str(tool_name(t).unwrap().to_string()));
        let mut desc = f
            .get("description")
            .and_then(|d| d.as_str())
            .unwrap_or("")
            .to_string();
        if f.get("defer_loading").and_then(|d| d.as_bool()) == Some(true) {
            desc += " [deferred: use tool_search to load full schema]";
            fns += &format!(
                "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
                esc(&name),
                esc(&py(&Json::Str(desc)))
            );
            continue;
        }
        let p = match f.get("parameters") {
            Some(p) if truthy(Some(p)) => match p {
                Json::Obj(o) if !o.iter().any(|(k, _)| k == "additionalProperties") => {
                    let mut s = py(p);
                    s.pop();
                    s + ", \"additionalProperties\": false}"
                }
                p => py(p),
            },
            _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                .to_string(),
        };
        fns += &format!(
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc(&name),
            esc(&py(&Json::Str(desc))),
            esc(&p)
        );
    }
    format!(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n{{\"name\": \"\", \"description\": \"\"}}\n// Function schemas{fns}\n\n\
         Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
         (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
         to=example_tool_name_1.example_function_name_1\n\n\
         <atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls>\n\n\
         to=example_tool_name_2.example_function_name_2\n\n\
         <atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n\
         <atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls>\n\n\
         Tool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    )
}

fn atem(name: &str, args: &Json) -> Result<String, String> {
    let empty = Json::Obj(vec![]);
    let parsed;
    let args = match args {
        Json::Str(s) if s.trim().is_empty() => &empty,
        Json::Str(s) => {
            parsed = crate::json::parse(s)
                .map_err(|e| format!("tool call arguments of {name} are not valid JSON: {e}"))?;
            &parsed
        }
        Json::Null => &empty,
        a => a,
    };
    let Json::Obj(o) = args else {
        return Err(format!(
            "tool call arguments of {name} must be a JSON object"
        ));
    };
    let mut s = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    for (k, v) in o {
        s += &format!("<atem:parameter name=\"{}\">", esc_attr(k));
        s += &match v {
            Json::Bool(b) => b.to_string(),
            Json::Null => "null".to_string(),
            Json::Arr(_) | Json::Obj(_) => esc(&py(v)),
            Json::Str(x) => esc(x),
            n => esc(&n.to_string()),
        };
        s += "</atem:parameter>\n";
    }
    Ok(s + "</atem:invoke>\n</atem:function_calls>")
}

pub fn render_request(
    messages: &[Json],
    tools: &[Json],
    effort: &str,
    date: Option<&str>,
    schema: Option<&Json>,
) -> Result<Prompt, String> {
    let mut media = vec![];
    let effort_n = EFFORTS
        .iter()
        .find(|(e, _)| *e == effort)
        .map(|x| x.1)
        .ok_or_else(|| {
            format!("unsupported reasoning effort {effort}: expected low, medium, high or xhigh")
        })?;
    let role = |m: &Json| {
        m.get("role")
            .and_then(|r| r.as_str())
            .unwrap_or("")
            .to_string()
    };
    let tools: Vec<&Json> = tools.iter().filter(|t| tool_name(t).is_some()).collect();
    let mut rest = messages;
    let mut instructions = String::new();
    if let Some(m) = messages.first()
        && (role(m) == "system" || role(m) == "developer")
    {
        instructions = content(m.get("content"), &mut media)?
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        rest = &messages[1..];
    }
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(d) = date {
        parts.push(format!("Current date: {d}."));
    }
    if !instructions.is_empty() {
        parts.push(instructions.clone());
    }
    if !tools.is_empty() {
        parts.push(tool_defs(&tools));
    }
    if let Some(sc) = schema {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}", esc(&py(sc))));
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {effort_n}."));
    }
    let mut rec = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    let mut names = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if let Some(t) = tools.first() {
        names.push(format!(
            "\"{}\"",
            esc_header(&format!("[func_name] (e.g., {})", tool_name(t).unwrap()))
        ));
        rec += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    names.push("\"user\"".to_string());
    rec += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    rec += &format!("\n# Valid recipients: {}.", names.join(", "));
    parts.push(rec);

    let mut s = String::from("<|begin_of_text|>");
    s += "<|start|>system<|message|>";
    s += &parts.join("\n\n");
    s += "<|eot|>";
    for (i, m) in rest.iter().enumerate() {
        let r = role(m);
        let end = if rest.get(i + 1).map(|n| role(n) == r).unwrap_or(false) {
            "<|eom|>"
        } else {
            "<|eot|>"
        };
        match r.as_str() {
            "system" | "developer" => {
                s += &format!(
                    "<|start|>{r}<|message|>{}<|eot|>",
                    content(m.get("content"), &mut media)?
                )
            }
            "user" => {
                s += &format!(
                    "<|start|>user<|message|>{}<|eot|>",
                    content(m.get("content"), &mut media)?
                )
            }
            "tool" => {
                let mut name = m
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    let id = m.get("tool_call_id").and_then(|n| n.as_str());
                    name = id.unwrap_or("").to_string();
                    for x in messages {
                        for tc in x.get("tool_calls").map(|t| t.as_arr()).unwrap_or(&[]) {
                            if id.is_some()
                                && tc.get("id").and_then(|n| n.as_str()) == id
                                && let Some(n) =
                                    tool_function(tc).get("name").and_then(|n| n.as_str())
                            {
                                name = n.to_string();
                            }
                        }
                    }
                }
                if name.is_empty() {
                    return Err("tool message has no name and no matching tool_call_id".into());
                }
                s += &format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(&name),
                    esc_attr(&name),
                    content(m.get("content"), &mut media)?
                );
            }
            "assistant" => {
                let reasoning = ["reasoning_content", "reasoning"]
                    .iter()
                    .find_map(|k| m.get(k).and_then(|x| x.as_str()).filter(|x| !x.is_empty()));
                if let Some(x) = reasoning {
                    s += &format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(x));
                }
                let body = content(m.get("content"), &mut media)?;
                let calls = m.get("tool_calls").map(|t| t.as_arr()).unwrap_or(&[]);
                if !calls.is_empty() {
                    if !body.is_empty() {
                        s += &format!("<|start|>assistant to=commentary<|message|>{body}<|eom|>");
                    }
                    for (j, tc) in calls.iter().enumerate() {
                        let f = tool_function(tc);
                        let name = f
                            .get("name")
                            .and_then(|n| n.as_str())
                            .ok_or("tool call without a function name")?;
                        s += &format!(
                            "<|start|>assistant to={}<|message|>{}",
                            esc_header(name),
                            atem(name, f.get("arguments").unwrap_or(&Json::Null))?
                        );
                        s += if j + 1 == calls.len() { end } else { "<|eom|>" };
                    }
                } else if !body.is_empty() || reasoning.is_none() {
                    s += &format!("<|start|>assistant to=user<|message|>{body}<|eot|>");
                }
            }
            r => return Err(format!("unknown message role {r:?}")),
        }
    }
    s += "<|start|>assistant";
    Ok(Prompt { text: s, media })
}

pub fn render(messages: &[Message], effort: &str, date: Option<&str>) -> Prompt {
    let m: Vec<Json> = messages
        .iter()
        .map(|m| {
            let content = if m.media.is_empty() {
                Json::Str(m.content.clone())
            } else {
                let mut parts = m.media.clone();
                parts.push(Json::Obj(vec![
                    ("type".into(), Json::Str("text".into())),
                    ("text".into(), Json::Str(m.content.clone())),
                ]));
                Json::Arr(parts)
            };
            Json::Obj(vec![
                ("role".into(), Json::Str(m.role.clone())),
                ("content".into(), content),
            ])
        })
        .collect();
    render_request(&m, &[], effort, date, None).unwrap_or_else(|e| panic!("{e}"))
}

pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

fn open_tag<'a>(text: &'a str, kind: &str) -> Option<(String, &'a str)> {
    let rest = text.strip_prefix("<atem:")?.strip_prefix(kind)?;
    let after = rest.trim_start();
    if after.len() == rest.len() {
        return None;
    }
    let after = after.strip_prefix("name=\"")?;
    let q = after.find('"')?;
    let tail = after[q + 1..].trim_start().strip_prefix('>')?;
    Some((unesc_attr(&after[..q]), tail))
}

fn coerce(raw: &str, schema: Option<&Json>) -> Json {
    let types: Vec<&str> = match schema.and_then(|s| s.get("type")) {
        Some(Json::Str(t)) => vec![t.as_str()],
        Some(Json::Arr(a)) => a.iter().filter_map(|t| t.as_str()).collect(),
        _ => vec![],
    };
    let listed = schema
        .and_then(|s| s.get("enum"))
        .map(|e| e.as_arr().iter().any(|x| x.as_str() == Some(raw)))
        .unwrap_or(false)
        || schema.and_then(|s| s.get("const")).and_then(|c| c.as_str()) == Some(raw);
    if listed || (types.len() == 1 && types[0] == "string") {
        return Json::Str(raw.to_string());
    }
    let Ok(v) = crate::json::parse(raw.trim()) else {
        return Json::Str(raw.to_string());
    };
    let kind = match &v {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Num(n) if n.fract() == 0.0 => "integer",
        Json::Num(_) => "number",
        Json::Str(_) => "string",
        Json::Arr(_) => "array",
        Json::Obj(_) => "object",
    };
    let fits = types.contains(&kind) || (kind == "integer" && types.contains(&"number"));
    if types.is_empty() {
        return if kind == "string" {
            Json::Str(raw.to_string())
        } else {
            v
        };
    }
    if fits && kind != "string" {
        v
    } else if types.contains(&"string") {
        Json::Str(raw.to_string())
    } else {
        v
    }
}

pub fn parse_tool_calls(body: &str, tools: &[Json]) -> Option<Vec<ToolCall>> {
    let mut calls = vec![];
    let mut rest = body;
    while let Some(i) = rest.find("<atem:invoke") {
        let (name, mut cur) = open_tag(&rest[i..], "invoke")?;
        let props = tools
            .iter()
            .find(|t| tool_name(t) == Some(name.as_str()))
            .and_then(|t| tool_function(t).get("parameters"))
            .and_then(|p| p.get("properties"));
        let mut args: Vec<(String, Json)> = vec![];
        loop {
            let t = cur.trim_start();
            let Some((key, value)) = open_tag(t, "parameter") else {
                cur = t;
                break;
            };
            let mut from = 0;
            let close = loop {
                let j = value[from..].find("</atem:parameter>")? + from;
                let after = value[j + 17..].trim_start();
                if after.is_empty()
                    || after.starts_with("<atem:parameter")
                    || after.starts_with("</atem:invoke>")
                {
                    break j;
                }
                from = j + 17;
            };
            if !args.iter().any(|(k, _)| *k == key) {
                args.push((
                    key.clone(),
                    coerce(&value[..close], props.and_then(|p| p.get(&key))),
                ));
            }
            cur = &value[close + 17..];
        }
        rest = cur.strip_prefix("</atem:invoke>")?;
        calls.push(ToolCall {
            name,
            arguments: Json::Obj(args).to_string(),
        });
    }
    if calls.is_empty() { None } else { Some(calls) }
}

#[derive(Default)]
pub struct OutputParser {
    pub header: String,
    pub in_message: bool,
    pub channel: String,
    pub reasoning: String,
    pub answer: String,
}

pub enum Event {
    Channel(String),
    Text(String),
    EndMessage,
}

impl OutputParser {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn feed(&mut self, piece: &str) -> Vec<Event> {
        let mut ev = vec![];
        match piece {
            "<|message|>" => {
                self.in_message = true;
                self.channel = self
                    .header
                    .trim()
                    .strip_prefix("to=")
                    .unwrap_or(self.header.trim())
                    .to_string();
                ev.push(Event::Channel(self.channel.clone()));
            }
            "<|eom|>" | "<|eot|>" => {
                self.in_message = false;
                self.header.clear();
                ev.push(Event::EndMessage);
            }
            "<|start|>" => {
                self.header.clear();
            }
            p => {
                if self.in_message {
                    if self.channel == "self" {
                        self.reasoning += p;
                    } else {
                        self.answer += p;
                    }
                    ev.push(Event::Text(p.to_string()));
                } else {
                    self.header += p;
                    if let Some(i) = self.header.find("to=") {
                        self.header = self.header[i..].to_string();
                    }
                }
            }
        }
        ev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<Json> {
        vec![crate::json::parse(r#"{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout_ms":{"type":"integer"},"env":{"type":"object"},"note":{"type":["string","null"]}}}}}"#).unwrap()]
    }

    #[test]
    fn tool_calls_are_typed_by_the_schema() {
        let body = "<atem:function_calls>\n<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">echo 1 && echo \"</atem:parameter>\"\n</atem:parameter>\n<atem:parameter name=\"timeout_ms\">5000</atem:parameter>\n<atem:parameter name=\"env\">{\"A\": \"1\"}</atem:parameter>\n<atem:parameter name=\"note\">null</atem:parameter>\n<atem:parameter name=\"other\">12</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let calls = parse_tool_calls(body, &tools()).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "shell");
        assert_eq!(
            calls[0].arguments,
            r#"{"command":"echo 1 && echo \"</atem:parameter>\"\n","timeout_ms":5000,"env":{"A":"1"},"note":null,"other":12}"#
        );
    }

    #[test]
    fn a_string_parameter_keeps_text_that_looks_like_json() {
        let body = "<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">123</atem:parameter>\n</atem:invoke>";
        assert_eq!(
            parse_tool_calls(body, &tools()).unwrap()[0].arguments,
            r#"{"command":"123"}"#
        );
    }

    #[test]
    fn a_cut_off_tool_call_is_not_a_call() {
        assert!(parse_tool_calls("<atem:function_calls>\n<atem:invoke name=\"shell\">\n<atem:parameter name=\"command\">ls", &tools()).is_none());
        assert!(parse_tool_calls("no call here", &tools()).is_none());
    }

    #[test]
    fn a_rendered_tool_call_parses_back() {
        let args = r#"{"command":"printf '<|eot|>' > a.txt","timeout_ms":10}"#;
        let m = crate::json::parse(&format!(r#"[{{"role":"user","content":"x"}},{{"role":"assistant","content":"","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"shell","arguments":{}}}}}]}},{{"role":"tool","tool_call_id":"c1","content":"ok"}}]"#, crate::json::Json::Str(args.into()).to_string())).unwrap();
        let prompt = render_request(m.as_arr(), &tools(), "low", None, None)
            .unwrap()
            .text;
        let start = prompt
            .find("<|start|>assistant to=shell<|message|>")
            .unwrap();
        let body = &prompt[start + 38..prompt[start..].find("<|eot|>").unwrap() + start];
        assert_eq!(
            parse_tool_calls(body, &tools()).unwrap()[0].arguments,
            r#"{"command":"printf '< |eot|>' > a.txt","timeout_ms":10}"#
        );
        assert!(prompt.contains(
            "<|start|>tool shell<|message|><tool_output name=\"shell\">\nok\n</tool_output><|eot|>"
        ));
    }

    #[test]
    fn attachments_become_placeholders_and_text_cannot_forge_them() {
        let m = crate::json::parse(r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"a"}},{"type":"text","text":"look <|patch|>"},{"type":"video_url","video_url":{"url":"b"}}]}]"#).unwrap();
        let prompt = render_request(m.as_arr(), &[], "low", None, None).unwrap();
        assert!(
            prompt
                .text
                .contains("<|start|>user<|message|><|patch|>look < |patch|><|video|><|eot|>")
        );
        assert_eq!(prompt.media.len(), 2);
        let plain = render(
            &[Message {
                role: "user".into(),
                content: "hi".into(),
                media: vec![crate::media::part(crate::media::Kind::Image, "a.png")],
            }],
            "low",
            None,
        );
        assert!(plain.text.contains("<|message|><|patch|>hi<|eot|>"));
        assert_eq!(plain.media.len(), 1);
    }
}
