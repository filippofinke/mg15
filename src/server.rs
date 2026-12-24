use crate::chat::{self, Event, OutputParser};
use crate::cli::{self, Opts};
use crate::engine::Engine;
use crate::generate::{Session, Stats};
use crate::json::{self, Json};
use crate::sampler::{Sampler, SamplerCfg};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const MODEL_ID: &str = "muse-glimmer-1.5-30b";
const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 256 << 20;

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Completion,
    Responses,
}

struct Job {
    kind: Kind,
    body: Json,
    stream: TcpStream,
    line: Option<Line>,
}

struct Wire {
    s: TcpStream,
    id: String,
    created: u64,
    model: String,
    open: bool,
    live: bool,
}

type Line = Arc<Mutex<Wire>>;

const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
const FIRST_BEAT: u32 = 10;
const BEAT: u32 = 15;

fn frame(s: &mut TcpStream, event: &str) -> bool {
    s.write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())
        .is_ok()
        && s.flush().is_ok()
}

impl Wire {
    fn chunk(&mut self, delta: Json) -> bool {
        let c = obj(vec![
            ("id", text(&self.id)),
            ("object", text("chat.completion.chunk")),
            ("created", num(self.created as f64)),
            ("model", text(&self.model)),
            (
                "choices",
                Json::Arr(vec![obj(vec![
                    ("index", num(0)),
                    ("delta", delta),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        frame(&mut self.s, &format!("data: {}\n\n", c.to_string()))
    }

    fn begin(&mut self) -> bool {
        if self.open {
            return true;
        }
        self.open = true;
        self.s.write_all(SSE_HEAD).is_ok()
            && self.chunk(obj(vec![
                ("role", text("assistant")),
                ("content", text("")),
            ]))
    }
}

fn pulse(line: Line) {
    let mut quiet = 0;
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let mut w = line.lock().unwrap();
        if w.live {
            return;
        }
        quiet += 1;
        if quiet < if w.open { BEAT } else { FIRST_BEAT } {
            continue;
        }
        quiet = 0;
        let ok = if w.open {
            w.chunk(obj(vec![("content", text(""))]))
        } else {
            w.begin()
        };
        if !ok {
            return;
        }
    }
}

fn hush(line: &Option<Line>) -> bool {
    match line {
        Some(l) => {
            let mut w = l.lock().unwrap();
            w.live = true;
            w.open
        }
        None => false,
    }
}

struct Fail {
    status: u16,
    code: &'static str,
    message: String,
}

fn bad(message: impl Into<String>) -> Fail {
    Fail {
        status: 400,
        code: "invalid_request_error",
        message: message.into(),
    }
}

fn obj(fields: Vec<(&str, Json)>) -> Json {
    Json::Obj(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn text(s: &str) -> Json {
    Json::Str(s.to_string())
}

fn num(n: impl Into<f64>) -> Json {
    Json::Num(n.into())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn new_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let mut x = t ^ n.wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51AFD7ED558CCD);
    x ^= x >> 33;
    format!("{prefix}{x:016x}{n:08x}")
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn dechunk(raw: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let mut out = vec![];
    let mut i = 0;
    loop {
        let Some(e) = find(&raw[i..], b"\r\n") else {
            return Ok(None);
        };
        let line = std::str::from_utf8(&raw[i..i + e]).map_err(|_| "bad chunk size")?;
        let n = usize::from_str_radix(line.split(';').next().unwrap().trim(), 16)
            .map_err(|_| "bad chunk size")?;
        i += e + 2;
        if n == 0 {
            return Ok(Some(out));
        }
        if out.len() + n > MAX_BODY {
            return Err("request body too large".into());
        }
        if raw.len() < i + n + 2 {
            return Ok(None);
        }
        out.extend_from_slice(&raw[i..i + n]);
        i += n + 2;
    }
}

fn read_request(s: &mut TcpStream) -> Result<Request, String> {
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf = vec![];
    let mut tmp = vec![0u8; 1 << 16];
    let head = loop {
        if let Some(i) = find(&buf, b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err("request headers too large".into());
        }
        let n = s.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err(String::new());
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head_text = String::from_utf8_lossy(&buf[..head]).into_owned();
    let mut lines = head_text.split("\r\n");
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("").to_string();
    let path = first.next().unwrap_or("").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
        .collect();
    let header = |k: &str| {
        headers
            .iter()
            .find(|(h, _)| h == k)
            .map(|(_, v)| v.as_str())
    };
    let mut body = buf[head + 4..].to_vec();
    if header("expect")
        .map(|v| v.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    if header("transfer-encoding")
        .map(|v| v.to_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        loop {
            if let Some(b) = dechunk(&body)? {
                body = b;
                break;
            }
            let n = s.read(&mut tmp).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("request body ended early".into());
            }
            body.extend_from_slice(&tmp[..n]);
        }
    } else {
        let len: usize = header("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if len > MAX_BODY {
            return Err("request body too large".into());
        }
        while body.len() < len {
            let n = s.read(&mut tmp).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("request body ended early".into());
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(len);
    }
    Ok(Request {
        method,
        path,
        headers,
        body,
    })
}

fn respond(s: &mut TcpStream, status: u16, body: &Json) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    };
    let b = body.to_string();
    let _ = s.write_all(format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes());
    let _ = s.flush();
}

fn respond_error(s: &mut TcpStream, f: &Fail) {
    let kind = if f.status == 401 {
        "authentication_error"
    } else if f.status == 404 {
        "not_found_error"
    } else {
        "invalid_request_error"
    };
    respond(
        s,
        f.status,
        &obj(vec![(
            "error",
            obj(vec![
                ("message", text(&f.message)),
                ("type", text(kind)),
                ("param", Json::Null),
                ("code", text(f.code)),
            ]),
        )]),
    );
}

fn model_object() -> Json {
    obj(vec![
        ("id", text(MODEL_ID)),
        ("object", text("model")),
        ("created", num(1767225600u32)),
        ("owned_by", text("mg15")),
    ])
}

fn connection(mut s: TcpStream, tx: mpsc::Sender<Job>, key: Option<String>) {
    let req = match read_request(&mut s) {
        Ok(r) => r,
        Err(e) => {
            if !e.is_empty() {
                respond_error(&mut s, &bad(e));
            }
            return;
        }
    };
    let path = req
        .path
        .split('?')
        .next()
        .unwrap_or("")
        .trim_end_matches('/')
        .to_string();
    let path = path.strip_prefix("/v1").unwrap_or(&path).to_string();
    if let (Some(k), true) = (
        &key,
        req.method != "OPTIONS" && path != "/health" && !path.is_empty(),
    ) {
        let given = req
            .headers
            .iter()
            .find(|(h, _)| h == "authorization")
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        if given.strip_prefix("Bearer ").map(|g| g.trim()) != Some(k.as_str()) {
            respond_error(
                &mut s,
                &Fail {
                    status: 401,
                    code: "invalid_api_key",
                    message: "missing or wrong API key".into(),
                },
            );
            return;
        }
    }
    match (req.method.as_str(), path.as_str()) {
        ("GET", "" | "/health") => respond(&mut s, 200, &obj(vec![("status", text("ok"))])),
        ("GET", "/models") => respond(
            &mut s,
            200,
            &obj(vec![
                ("object", text("list")),
                ("data", Json::Arr(vec![model_object()])),
            ]),
        ),
        ("GET", p) if p.starts_with("/models/") => respond(&mut s, 200, &model_object()),
        ("POST", "/chat/completions" | "/completions" | "/responses") => {
            let body = match std::str::from_utf8(&req.body)
                .map_err(|e| e.to_string())
                .and_then(json::parse)
            {
                Ok(b @ Json::Obj(_)) => b,
                Ok(_) => {
                    return respond_error(&mut s, &bad("the request body must be a JSON object"));
                }
                Err(e) => {
                    return respond_error(
                        &mut s,
                        &bad(format!("the request body is not valid JSON: {e}")),
                    );
                }
            };
            let kind = match path.as_str() {
                "/chat/completions" => Kind::Chat,
                "/completions" => Kind::Completion,
                _ => Kind::Responses,
            };
            let stream = body.get("stream").and_then(|b| b.as_bool()) == Some(true);
            let line = match s.try_clone() {
                Ok(c) if stream && matches!(kind, Kind::Chat) => Some(Arc::new(Mutex::new(Wire {
                    s: c,
                    id: new_id("chatcmpl-"),
                    created: now(),
                    model: body
                        .get("model")
                        .and_then(|m| m.as_str())
                        .unwrap_or(MODEL_ID)
                        .to_string(),
                    open: false,
                    live: false,
                }))),
                _ => None,
            };
            crate::live::queued();
            let _ = tx.send(Job {
                kind,
                body,
                stream: s,
                line: line.clone(),
            });
            if let Some(line) = line {
                pulse(line);
            }
        }
        ("OPTIONS", _) => {
            let _ = s.write_all(b"HTTP/1.1 204 No Content\r\nAllow: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
        _ => respond_error(
            &mut s,
            &Fail {
                status: 404,
                code: "not_found",
                message: format!("no route for {} {}", req.method, req.path),
            },
        ),
    }
}

fn alive(s: &TcpStream) -> bool {
    let _ = s.set_nonblocking(true);
    let mut b = [0u8; 1];
    let r = match s.peek(&mut b) {
        Ok(0) => false,
        Ok(_) => true,
        Err(e) => e.kind() == std::io::ErrorKind::WouldBlock,
    };
    let _ = s.set_nonblocking(false);
    r
}

struct Sse<'a> {
    s: &'a mut TcpStream,
    ok: bool,
    line: Option<Line>,
}

impl Sse<'_> {
    fn open(s: &mut TcpStream) -> Sse<'_> {
        let ok = s.write_all(SSE_HEAD).is_ok();
        Sse { s, ok, line: None }
    }
    fn join(s: &mut TcpStream, line: Line) -> Sse<'_> {
        let ok = line.lock().unwrap().begin();
        Sse {
            s,
            ok,
            line: Some(line),
        }
    }
    fn data(&mut self, payload: &str) {
        if self.ok {
            let line = self.line.take();
            let _held = line.as_ref().map(|l| {
                let mut w = l.lock().unwrap();
                w.live = true;
                w
            });
            self.ok = frame(self.s, &format!("data: {payload}\n\n"));
        }
    }
    fn event(&mut self, kind: &str, payload: &str) {
        if self.ok {
            self.ok = frame(self.s, &format!("event: {kind}\ndata: {payload}\n\n"));
        }
    }
    fn end(&mut self) {
        let _ = self.s.write_all(b"0\r\n\r\n");
        let _ = self.s.flush();
    }
    fn close(&mut self) {
        self.data("[DONE]");
        self.end();
    }
}

struct StopFilter {
    stops: Vec<String>,
    held: String,
    hit: bool,
}

impl StopFilter {
    fn push(&mut self, t: &str) -> String {
        if self.stops.is_empty() || self.hit {
            return if self.hit {
                String::new()
            } else {
                t.to_string()
            };
        }
        self.held += t;
        if let Some(i) = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()))
            .min()
        {
            self.hit = true;
            self.held.truncate(i);
            return std::mem::take(&mut self.held);
        }
        let keep = self.stops.iter().map(|s| s.len()).max().unwrap() - 1;
        let mut cut = self.held.len().saturating_sub(keep);
        while !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        let rest = self.held.split_off(cut);
        std::mem::replace(&mut self.held, rest)
    }
    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

fn stop_strings(body: &Json) -> Vec<String> {
    match body.get("stop") {
        Some(Json::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(Json::Arr(a)) => a
            .iter()
            .filter_map(|s| s.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => vec![],
    }
}

fn sampler_cfg(body: &Json, base: SamplerCfg) -> SamplerCfg {
    let f = |k: &str| body.get(k).and_then(|v| v.as_f64());
    SamplerCfg {
        temperature: f("temperature")
            .map(|v| v as f32)
            .unwrap_or(base.temperature)
            .max(0.0),
        top_k: f("top_k")
            .filter(|v| *v >= 1.0)
            .map(|v| v as usize)
            .unwrap_or(base.top_k),
        top_p: f("top_p")
            .map(|v| v as f32)
            .filter(|v| *v > 0.0 && *v <= 1.0)
            .unwrap_or(base.top_p),
        seed: f("seed")
            .map(|v| (v as i64 as u64).max(1))
            .unwrap_or(base.seed),
    }
}

fn usage(st: &Stats) -> Json {
    obj(vec![
        ("prompt_tokens", num(st.prompt_tokens as f64)),
        ("completion_tokens", num(st.gen_tokens as f64)),
        (
            "total_tokens",
            num((st.prompt_tokens + st.gen_tokens) as f64),
        ),
        (
            "prompt_tokens_details",
            obj(vec![("cached_tokens", num(st.reused_tokens as f64))]),
        ),
    ])
}

fn timings(st: &Stats) -> Json {
    let r = |x: f64| Json::Num((x * 100.0).round() / 100.0);
    obj(vec![
        ("cache_n", num(st.reused_tokens as f64)),
        (
            "prompt_n",
            num((st.prompt_tokens - st.reused_tokens) as f64),
        ),
        ("prompt_ms", r(st.prefill_s * 1e3)),
        ("prompt_per_second", r(st.prefill_tps())),
        ("predicted_n", num(st.gen_tokens as f64)),
        ("predicted_ms", r(st.decode_s * 1e3)),
        ("predicted_per_second", r(st.decode_tps())),
        ("draft_n", num(st.drafted as f64)),
        ("draft_n_accepted", num(st.accepted as f64)),
    ])
}

struct Ctx {
    tok: Tokenizer,
    eng: Engine,
    session: Session,
    o: Opts,
}

struct Limits {
    prompt: Vec<u32>,
    max_new: usize,
}

impl Ctx {
    fn limits(&self, body: &Json, prompt: Vec<u32>) -> Result<Limits, Fail> {
        let room = self.eng.max_ctx.saturating_sub(prompt.len() + 1);
        if room < 16 {
            return Err(Fail {
                status: 400,
                code: "context_length_exceeded",
                message: format!(
                    "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages, or start the server with a larger --ctx.",
                    self.eng.max_ctx,
                    prompt.len()
                ),
            });
        }
        let asked = ["max_completion_tokens", "max_tokens"]
            .iter()
            .find_map(|k| body.get(k).and_then(|v| v.as_f64()))
            .filter(|v| *v >= 1.0)
            .map(|v| v as usize);
        let max_new = asked
            .unwrap_or(if self.o.max_new_set {
                self.o.max_new
            } else {
                usize::MAX
            })
            .min(room);
        Ok(Limits { prompt, max_new })
    }
}

#[derive(Clone)]
enum Part {
    Reasoning(String),
    Text(String, bool),
    Call {
        id: String,
        name: String,
        arguments: String,
    },
}

trait Sink {
    fn open(&mut self, index: usize, part: &Part);
    fn delta(&mut self, index: usize, part: &Part, t: &str);
    fn close(&mut self, index: usize, part: &Part);
    fn alive(&self) -> bool;
}

struct Turn<'a> {
    tools: &'a [Json],
    parser: OutputParser,
    dec: StreamDecoder,
    channel: String,
    tool_text: String,
    parts: Vec<Part>,
    open: bool,
    single: bool,
    halt: bool,
    filter: StopFilter,
    sink: &'a mut dyn Sink,
}

impl Turn<'_> {
    fn doing(&self) -> String {
        use crate::live::tail;
        if !matches!(self.channel.as_str(), "" | "self" | "user" | "commentary") {
            return format!("writing a tool call: {}", tail(&self.tool_text));
        }
        match self.parts.last() {
            Some(Part::Reasoning(x)) if self.open => format!("thinking: {}", tail(x)),
            Some(Part::Text(x, _)) if self.open => format!("answering: {}", tail(x)),
            Some(Part::Call { name, .. }) => format!("called the tool {name}"),
            _ => "writing".into(),
        }
    }
    fn end_part(&mut self) {
        if self.open {
            self.open = false;
            let i = self.parts.len() - 1;
            self.sink.close(i, &self.parts[i]);
        }
    }
    fn append(&mut self, reasoning: bool, t: &str) {
        if t.is_empty() {
            return;
        }
        if !self.open {
            self.parts.push(if reasoning {
                Part::Reasoning(String::new())
            } else {
                Part::Text(String::new(), self.channel == "commentary")
            });
            self.open = true;
            self.sink
                .open(self.parts.len() - 1, self.parts.last().unwrap());
        }
        let i = self.parts.len() - 1;
        match &mut self.parts[i] {
            Part::Reasoning(x) | Part::Text(x, _) => *x += t,
            Part::Call { .. } => {}
        }
        self.sink.delta(i, &self.parts[i], t);
    }
    fn visible(&mut self, t: &str) {
        let t = self.filter.push(t);
        self.append(false, &t);
    }
    fn piece(&mut self, piece: &str) {
        for ev in self.parser.feed(piece) {
            match ev {
                Event::Channel(c) => {
                    self.end_part();
                    self.channel = c;
                    self.tool_text.clear();
                }
                Event::Text(t) => match self.channel.as_str() {
                    "self" => self.append(true, &t),
                    "" | "user" | "commentary" => self.visible(&t),
                    _ => self.tool_text += &t,
                },
                Event::EndMessage => {
                    if !matches!(self.channel.as_str(), "" | "self" | "user" | "commentary") {
                        let body = std::mem::take(&mut self.tool_text);
                        match chat::parse_tool_calls(&body, self.tools) {
                            Some(calls) => {
                                self.halt = self.single;
                                for c in
                                    calls
                                        .into_iter()
                                        .take(if self.single { 1 } else { usize::MAX })
                                {
                                    self.parts.push(Part::Call {
                                        id: new_id("call_"),
                                        name: c.name,
                                        arguments: c.arguments,
                                    });
                                    let i = self.parts.len() - 1;
                                    self.sink.open(i, &self.parts[i]);
                                    self.sink.close(i, &self.parts[i]);
                                }
                            }
                            None => self.visible(&body),
                        }
                    }
                    self.end_part();
                    self.channel.clear();
                }
            }
        }
    }
    fn token(&mut self, tok: &Tokenizer, id: u32) {
        if id >= 200000 {
            let pending = self.dec.flush();
            if !pending.is_empty() {
                self.piece(&pending);
            }
            self.piece(&String::from_utf8_lossy(&tok.token_bytes(id)));
        } else {
            let p = self.dec.push(tok, id);
            if !p.is_empty() {
                self.piece(&p);
            }
        }
    }
}

struct Outcome {
    parts: Vec<Part>,
    st: Stats,
    finish: &'static str,
    gone: bool,
}

fn run_turn(
    ctx: &mut Ctx,
    lim: &Limits,
    tools: &[Json],
    body: &Json,
    watch: Option<TcpStream>,
    sink: &mut dyn Sink,
) -> Outcome {
    let cfg = sampler_cfg(body, ctx.o.sampler);
    let mut sampler = Sampler::new(cfg);
    let mut turn = Turn {
        tools,
        parser: OutputParser::new(),
        dec: StreamDecoder::new(),
        channel: String::new(),
        tool_text: String::new(),
        parts: vec![],
        open: false,
        single: body.get("parallel_tool_calls").and_then(|p| p.as_bool()) == Some(false),
        halt: false,
        filter: StopFilter {
            stops: stop_strings(body),
            held: String::new(),
            hit: false,
        },
        sink,
    };
    let Ctx {
        tok, eng, session, ..
    } = ctx;
    let mut n = 0usize;
    let mut gone = false;
    let mut first = None;
    let st = session.generate(
        eng,
        &lim.prompt,
        &mut sampler,
        lim.max_new,
        &cli::STOP,
        |t| {
            turn.token(tok, t);
            n += 1;
            let t1 = *first.get_or_insert_with(std::time::Instant::now);
            crate::live::status(|| {
                let rate = match t1.elapsed().as_secs_f64() {
                    s if n > 1 && s > 0.0 => format!(", {:.1} tok/s", (n - 1) as f64 / s),
                    _ => String::new(),
                };
                format!("{n} tokens{rate}, {}", turn.doing())
            });
            if (n.is_multiple_of(8) && !watch.as_ref().map(alive).unwrap_or(true))
                || !turn.sink.alive()
            {
                gone = true;
            }
            !gone && !turn.filter.hit && !turn.halt
        },
    );
    let pending = turn.dec.flush();
    if !pending.is_empty() {
        turn.piece(&pending);
    }
    let tail = turn.filter.flush();
    if matches!(turn.channel.as_str(), "" | "user" | "commentary") {
        turn.append(false, &tail);
    }
    turn.end_part();
    let finish = if turn.parts.iter().any(|p| matches!(p, Part::Call { .. })) {
        "tool_calls"
    } else if turn.filter.hit || (st.gen_tokens < lim.max_new && !gone) {
        "stop"
    } else {
        "length"
    };
    Outcome {
        parts: turn.parts,
        st,
        finish,
        gone,
    }
}

fn log_line(what: &str, o: &Outcome) -> String {
    let calls: Vec<&str> = o
        .parts
        .iter()
        .filter_map(|p| {
            if let Part::Call { name, .. } = p {
                Some(name.as_str())
            } else {
                None
            }
        })
        .collect();
    format!(
        "{what}: prompt {} tok ({} cached) {:.2}s = {:.0} tok/s | generated {} tok in {:.2}s = {:.1} tok/s | {}{}",
        o.st.prompt_tokens,
        o.st.reused_tokens,
        o.st.prefill_s,
        o.st.prefill_tps(),
        o.st.gen_tokens,
        o.st.decode_s,
        o.st.decode_tps(),
        if o.gone { "client left" } else { o.finish },
        if calls.is_empty() {
            String::new()
        } else {
            format!(" ({})", calls.join(", "))
        }
    )
}

fn dump(kind: &str, body: &Json, prompt: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Ok(dir) = std::env::var("MG15_DUMP") {
        let n = N.fetch_add(1, Ordering::Relaxed);
        let _ = std::fs::write(format!("{dir}/{n:04}-{kind}.json"), body.to_string());
        let _ = std::fs::write(format!("{dir}/{n:04}-prompt.txt"), prompt);
    }
}

fn effort<'a>(ctx: &'a Ctx, asked: Option<&'a str>) -> &'a str {
    match asked {
        Some("none" | "minimal") => "low",
        Some(e) if chat::EFFORTS.iter().any(|x| x.0 == e) => e,
        _ => ctx.o.effort.as_str(),
    }
}

fn json_schema(format: Option<&Json>) -> Option<&Json> {
    let f = format.filter(|f| f.get("type").and_then(|t| t.as_str()) == Some("json_schema"))?;
    f.get("json_schema")
        .and_then(|j| j.get("schema"))
        .or_else(|| f.get("schema"))
        .filter(|x| matches!(x, Json::Obj(_)))
}

struct ChatSink<'b> {
    sse: Option<Sse<'b>>,
    base: Vec<(&'static str, Json)>,
    texts: usize,
    calls: usize,
}

impl ChatSink<'_> {
    fn chunk(&mut self, delta: Json, finish: Option<&str>, extra: Option<(&'static str, Json)>) {
        if let Some(sse) = &mut self.sse {
            let mut f = self.base.clone();
            f.push((
                "choices",
                Json::Arr(vec![obj(vec![
                    ("index", num(0)),
                    ("delta", delta),
                    ("finish_reason", finish.map(text).unwrap_or(Json::Null)),
                ])]),
            ));
            f.extend(extra);
            sse.data(&obj(f).to_string());
        }
    }
}

impl Sink for ChatSink<'_> {
    fn open(&mut self, _: usize, part: &Part) {
        if let Part::Text(..) = part {
            if self.texts > 0 {
                self.chunk(obj(vec![("content", text("\n\n"))]), None, None);
            }
            self.texts += 1;
        }
    }
    fn delta(&mut self, _: usize, part: &Part, t: &str) {
        match part {
            Part::Reasoning(_) => self.chunk(obj(vec![("reasoning_content", text(t))]), None, None),
            Part::Text(..) => self.chunk(obj(vec![("content", text(t))]), None, None),
            Part::Call { .. } => {}
        }
    }
    fn close(&mut self, _: usize, part: &Part) {
        if let Part::Call {
            id,
            name,
            arguments,
        } = part
        {
            let call = obj(vec![
                ("index", num(self.calls as f64)),
                ("id", text(id)),
                ("type", text("function")),
                (
                    "function",
                    obj(vec![("name", text(name)), ("arguments", text(arguments))]),
                ),
            ]);
            self.chunk(obj(vec![("tool_calls", Json::Arr(vec![call]))]), None, None);
            self.calls += 1;
        }
    }
    fn alive(&self) -> bool {
        self.sse.as_ref().map(|x| x.ok).unwrap_or(true)
    }
}

fn chat_request(
    ctx: &mut Ctx,
    body: &Json,
    s: &mut TcpStream,
    line: Option<Line>,
) -> Result<String, Fail> {
    let none = Json::Null;
    let messages = body.get("messages").unwrap_or(&none).as_arr();
    if messages.is_empty() {
        return Err(bad("messages must be a non-empty list"));
    }
    let choice = body.get("tool_choice").and_then(|c| c.as_str());
    let tools: &[Json] = if choice == Some("none") {
        &[]
    } else {
        body.get("tools").unwrap_or(&none).as_arr()
    };
    let asked = body
        .get("reasoning_effort")
        .or_else(|| body.get("reasoning").and_then(|r| r.get("effort")))
        .and_then(|e| e.as_str());
    let prompt = chat::render_request(
        messages,
        tools,
        effort(ctx, asked),
        Some(&chat::today()),
        json_schema(body.get("response_format")),
    )
    .map_err(bad)?;
    dump("chat", body, &prompt.text);
    let ids = ctx
        .eng
        .prompt_tokens(&ctx.tok, &prompt, false)
        .map_err(bad)?;
    let lim = ctx.limits(body, ids)?;
    let stream = body
        .get("stream")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(MODEL_ID)
        .to_string();
    let (id, created) = match &line {
        Some(l) => {
            let w = l.lock().unwrap();
            (w.id.clone(), w.created)
        }
        None => (new_id("chatcmpl-"), now()),
    };
    let watch = s.try_clone().ok();
    let greeted = line.is_some();
    let mut sink = ChatSink {
        sse: match line {
            Some(l) => Some(Sse::join(s, l)),
            None if stream => Some(Sse::open(s)),
            None => None,
        },
        base: vec![
            ("id", text(&id)),
            ("object", text("chat.completion.chunk")),
            ("created", num(created as f64)),
            ("model", text(&model)),
        ],
        texts: 0,
        calls: 0,
    };
    if !greeted {
        sink.chunk(
            obj(vec![("role", text("assistant")), ("content", text(""))]),
            None,
            None,
        );
    }
    let out = run_turn(ctx, &lim, tools, body, watch, &mut sink);
    let log = log_line("chat", &out);
    if stream {
        sink.chunk(
            obj(vec![]),
            Some(out.finish),
            Some(("timings", timings(&out.st))),
        );
        let mut sse = sink.sse.take().unwrap();
        if include_usage {
            let mut f = sink.base.clone();
            f.push(("choices", Json::Arr(vec![])));
            f.push(("usage", usage(&out.st)));
            sse.data(&obj(f).to_string());
        }
        sse.close();
        return Ok(log);
    }
    drop(sink);
    let join = |want_reasoning: bool| {
        let v: Vec<&str> = out
            .parts
            .iter()
            .filter_map(|p| match p {
                Part::Reasoning(t) if want_reasoning => Some(t.as_str()),
                Part::Text(t, _) if !want_reasoning => Some(t.as_str()),
                _ => None,
            })
            .collect();
        v.join("\n\n").trim().to_string()
    };
    let calls: Vec<Json> = out
        .parts
        .iter()
        .filter_map(|p| match p {
            Part::Call {
                id,
                name,
                arguments,
            } => Some(obj(vec![
                ("id", text(id)),
                ("type", text("function")),
                (
                    "function",
                    obj(vec![("name", text(name)), ("arguments", text(arguments))]),
                ),
            ])),
            _ => None,
        })
        .collect();
    let (answer, reasoning) = (join(false), join(true));
    let mut message = vec![
        ("role", text("assistant")),
        (
            "content",
            if answer.is_empty() && !calls.is_empty() {
                Json::Null
            } else {
                text(&answer)
            },
        ),
    ];
    if !reasoning.is_empty() {
        message.push(("reasoning_content", text(&reasoning)));
    }
    if !calls.is_empty() {
        message.push(("tool_calls", Json::Arr(calls)));
    }
    let reply = obj(vec![
        ("id", text(&id)),
        ("object", text("chat.completion")),
        ("created", num(created as f64)),
        ("model", text(&model)),
        (
            "choices",
            Json::Arr(vec![obj(vec![
                ("index", num(0)),
                ("message", obj(message)),
                ("finish_reason", text(out.finish)),
            ])]),
        ),
        ("usage", usage(&out.st)),
        ("timings", timings(&out.st)),
    ]);
    respond(s, 200, &reply);
    Ok(log)
}

const REASONING_MARK: &str = "glimmer:";

fn item_text(v: Option<&Json>) -> String {
    match v {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(parts)) => parts
            .iter()
            .map(
                |p| match p.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                    "input_text" | "output_text" | "text" | "reasoning_text" | "summary_text" => p
                        .get("text")
                        .and_then(|t| t.as_str())
                        .unwrap_or("")
                        .to_string(),
                    "refusal" => p
                        .get("refusal")
                        .and_then(|t| t.as_str())
                        .unwrap_or("")
                        .to_string(),
                    _ => String::new(),
                },
            )
            .collect(),
        Some(Json::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn item_content(v: Option<&Json>) -> Json {
    match v {
        Some(Json::Arr(parts)) if parts.iter().any(|p| crate::media::part_kind(p).is_some()) => {
            Json::Arr(
                parts
                    .iter()
                    .map(|p| {
                        if crate::media::part_kind(p).is_some() {
                            p.clone()
                        } else {
                            obj(vec![
                                ("type", text("text")),
                                ("text", text(&item_text(Some(&Json::Arr(vec![p.clone()]))))),
                            ])
                        }
                    })
                    .collect(),
            )
        }
        other => text(&item_text(other)),
    }
}

#[derive(Default)]
struct Pending {
    reasoning: String,
    content: String,
    calls: Vec<Json>,
    used: bool,
}

impl Pending {
    fn flush(&mut self, out: &mut Vec<Json>) {
        if self.used {
            let mut m = vec![("role", text("assistant"))];
            if !self.reasoning.is_empty() {
                m.push(("reasoning_content", text(&self.reasoning)));
            }
            m.push(("content", text(&self.content)));
            if !self.calls.is_empty() {
                m.push(("tool_calls", Json::Arr(std::mem::take(&mut self.calls))));
            }
            out.push(obj(m));
        }
        *self = Pending::default();
    }
}

fn responses_messages(body: &Json) -> Result<Vec<Json>, Fail> {
    let mut out = vec![];
    if let Some(i) = body
        .get("instructions")
        .and_then(|i| i.as_str())
        .filter(|i| !i.is_empty())
    {
        out.push(obj(vec![("role", text("system")), ("content", text(i))]));
    }
    let items = match body.get("input") {
        Some(Json::Str(s)) => {
            return Ok({
                out.push(obj(vec![("role", text("user")), ("content", text(s))]));
                out
            });
        }
        Some(Json::Arr(a)) => a,
        _ => return Err(bad("input must be a string or a list of items")),
    };
    let mut cur = Pending::default();
    for it in items {
        let kind = it
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or(if it.get("role").is_some() {
                "message"
            } else {
                ""
            });
        let call_id = || text(it.get("call_id").and_then(|c| c.as_str()).unwrap_or(""));
        match kind {
            "message" => {
                let role = it.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                if role == "assistant" {
                    if !cur.calls.is_empty() || !cur.content.is_empty() {
                        cur.flush(&mut out);
                    }
                    cur.content = item_text(it.get("content"));
                    cur.used = true;
                } else {
                    cur.flush(&mut out);
                    out.push(obj(vec![
                        ("role", text(role)),
                        ("content", item_content(it.get("content"))),
                    ]));
                }
            }
            "reasoning" => {
                if !cur.calls.is_empty() || !cur.content.is_empty() {
                    cur.flush(&mut out);
                }
                let t = match it
                    .get("encrypted_content")
                    .and_then(|e| e.as_str())
                    .and_then(|e| e.strip_prefix(REASONING_MARK))
                {
                    Some(t) => t.to_string(),
                    None => {
                        let c = item_text(it.get("content"));
                        if c.is_empty() {
                            item_text(it.get("summary"))
                        } else {
                            c
                        }
                    }
                };
                if !t.is_empty() {
                    cur.reasoning += &t;
                    cur.used = true;
                }
            }
            "function_call" | "custom_tool_call" => {
                let name = it.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let args = if kind == "custom_tool_call" {
                    obj(vec![(
                        "input",
                        text(it.get("input").and_then(|n| n.as_str()).unwrap_or("")),
                    )])
                } else {
                    it.get("arguments").cloned().unwrap_or(Json::Null)
                };
                cur.calls.push(obj(vec![
                    ("id", call_id()),
                    ("type", text("function")),
                    (
                        "function",
                        obj(vec![("name", text(name)), ("arguments", args)]),
                    ),
                ]));
                cur.used = true;
            }
            "function_call_output" | "custom_tool_call_output" => {
                cur.flush(&mut out);
                out.push(obj(vec![
                    ("role", text("tool")),
                    ("tool_call_id", call_id()),
                    ("content", item_content(it.get("output"))),
                ]));
            }
            _ => {}
        }
    }
    cur.flush(&mut out);
    Ok(out)
}

fn responses_tools(body: &Json) -> (Vec<Json>, Vec<String>) {
    let mut tools = vec![];
    let mut custom = vec![];
    for t in body.get("tools").map(|t| t.as_arr()).unwrap_or(&[]) {
        match t.get("type").and_then(|x| x.as_str()) {
            Some("function") => tools.push(t.clone()),
            Some("custom") => {
                let Some(name) = t.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                let input = obj(vec![
                    ("type", text("string")),
                    (
                        "description",
                        text("The whole input of the tool, as plain text."),
                    ),
                ]);
                let params = obj(vec![
                    ("type", text("object")),
                    ("properties", obj(vec![("input", input)])),
                    ("required", Json::Arr(vec![text("input")])),
                ]);
                tools.push(obj(vec![
                    ("type", text("function")),
                    ("name", text(name)),
                    (
                        "description",
                        t.get("description").cloned().unwrap_or(text("")),
                    ),
                    ("parameters", params),
                ]));
                custom.push(name.to_string());
            }
            _ => {}
        }
    }
    (tools, custom)
}

struct ResponsesSink<'b> {
    sse: Option<Sse<'b>>,
    seq: u64,
    ids: Vec<String>,
    custom: Vec<String>,
}

impl ResponsesSink<'_> {
    fn event(&mut self, kind: &str, mut fields: Vec<(&str, Json)>) {
        if let Some(sse) = &mut self.sse {
            fields.insert(0, ("type", text(kind)));
            fields.push(("sequence_number", num(self.seq as f64)));
            self.seq += 1;
            sse.event(kind, &obj(fields).to_string());
        }
    }
    fn item(&self, index: usize, part: &Part, done: bool) -> Json {
        let id = text(&self.ids[index]);
        let status = text(if done { "completed" } else { "in_progress" });
        match part {
            Part::Reasoning(t) => {
                let summary = if done {
                    vec![obj(vec![("type", text("summary_text")), ("text", text(t))])]
                } else {
                    vec![]
                };
                let mut f = vec![
                    ("id", id),
                    ("type", text("reasoning")),
                    ("summary", Json::Arr(summary)),
                ];
                if done {
                    f.push(("encrypted_content", text(&format!("{REASONING_MARK}{t}"))));
                }
                obj(f)
            }
            Part::Text(t, commentary) => {
                let content = if done {
                    vec![obj(vec![
                        ("type", text("output_text")),
                        ("text", text(t)),
                        ("annotations", Json::Arr(vec![])),
                    ])]
                } else {
                    vec![]
                };
                obj(vec![
                    ("id", id),
                    ("type", text("message")),
                    ("status", status),
                    ("role", text("assistant")),
                    (
                        "phase",
                        text(if *commentary {
                            "commentary"
                        } else {
                            "final_answer"
                        }),
                    ),
                    ("content", Json::Arr(content)),
                ])
            }
            Part::Call {
                id: call,
                name,
                arguments,
            } => {
                if self.custom.contains(name) {
                    let input = json::parse(arguments)
                        .ok()
                        .and_then(|a| {
                            a.get("input").map(|i| {
                                i.as_str()
                                    .map(|x| x.to_string())
                                    .unwrap_or_else(|| i.to_string())
                            })
                        })
                        .unwrap_or_default();
                    obj(vec![
                        ("id", id),
                        ("type", text("custom_tool_call")),
                        ("status", status),
                        ("call_id", text(call)),
                        ("name", text(name)),
                        ("input", text(if done { &input } else { "" })),
                    ])
                } else {
                    obj(vec![
                        ("id", id),
                        ("type", text("function_call")),
                        ("status", status),
                        ("call_id", text(call)),
                        ("name", text(name)),
                        ("arguments", text(if done { arguments } else { "" })),
                    ])
                }
            }
        }
    }
}

impl Sink for ResponsesSink<'_> {
    fn open(&mut self, index: usize, part: &Part) {
        self.ids.push(new_id(match part {
            Part::Reasoning(_) => "rs_",
            Part::Text(..) => "msg_",
            Part::Call { .. } => "fc_",
        }));
        let (id, i) = (text(&self.ids[index]), num(index as f64));
        self.event(
            "response.output_item.added",
            vec![
                ("output_index", i.clone()),
                ("item", self.item(index, part, false)),
            ],
        );
        match part {
            Part::Reasoning(_) => self.event(
                "response.reasoning_summary_part.added",
                vec![
                    ("item_id", id),
                    ("output_index", i),
                    ("summary_index", num(0)),
                    (
                        "part",
                        obj(vec![("type", text("summary_text")), ("text", text(""))]),
                    ),
                ],
            ),
            Part::Text(..) => self.event(
                "response.content_part.added",
                vec![
                    ("item_id", id),
                    ("output_index", i),
                    ("content_index", num(0)),
                    (
                        "part",
                        obj(vec![
                            ("type", text("output_text")),
                            ("text", text("")),
                            ("annotations", Json::Arr(vec![])),
                        ]),
                    ),
                ],
            ),
            Part::Call { .. } => {}
        }
    }
    fn delta(&mut self, index: usize, part: &Part, t: &str) {
        let (id, i) = (text(&self.ids[index]), num(index as f64));
        match part {
            Part::Reasoning(_) => self.event(
                "response.reasoning_summary_text.delta",
                vec![
                    ("item_id", id),
                    ("output_index", i),
                    ("summary_index", num(0)),
                    ("delta", text(t)),
                ],
            ),
            Part::Text(..) => self.event(
                "response.output_text.delta",
                vec![
                    ("item_id", id),
                    ("output_index", i),
                    ("content_index", num(0)),
                    ("delta", text(t)),
                ],
            ),
            Part::Call { .. } => {}
        }
    }
    fn close(&mut self, index: usize, part: &Part) {
        let (id, i) = (text(&self.ids[index]), num(index as f64));
        let item = self.item(index, part, true);
        match part {
            Part::Reasoning(t) => {
                self.event(
                    "response.reasoning_summary_text.done",
                    vec![
                        ("item_id", id.clone()),
                        ("output_index", i.clone()),
                        ("summary_index", num(0)),
                        ("text", text(t)),
                    ],
                );
                self.event(
                    "response.reasoning_summary_part.done",
                    vec![
                        ("item_id", id),
                        ("output_index", i.clone()),
                        ("summary_index", num(0)),
                        (
                            "part",
                            obj(vec![("type", text("summary_text")), ("text", text(t))]),
                        ),
                    ],
                );
            }
            Part::Text(t, _) => {
                self.event(
                    "response.output_text.done",
                    vec![
                        ("item_id", id.clone()),
                        ("output_index", i.clone()),
                        ("content_index", num(0)),
                        ("text", text(t)),
                    ],
                );
                self.event(
                    "response.content_part.done",
                    vec![
                        ("item_id", id),
                        ("output_index", i.clone()),
                        ("content_index", num(0)),
                        (
                            "part",
                            obj(vec![
                                ("type", text("output_text")),
                                ("text", text(t)),
                                ("annotations", Json::Arr(vec![])),
                            ]),
                        ),
                    ],
                );
            }
            Part::Call { arguments, .. } => {
                if let Some(input) = item.get("input").and_then(|x| x.as_str()) {
                    self.event(
                        "response.custom_tool_call_input.delta",
                        vec![
                            ("item_id", id.clone()),
                            ("output_index", i.clone()),
                            ("delta", text(input)),
                        ],
                    );
                    self.event(
                        "response.custom_tool_call_input.done",
                        vec![
                            ("item_id", id),
                            ("output_index", i.clone()),
                            ("input", text(input)),
                        ],
                    );
                } else {
                    self.event(
                        "response.function_call_arguments.delta",
                        vec![
                            ("item_id", id.clone()),
                            ("output_index", i.clone()),
                            ("delta", text(arguments)),
                        ],
                    );
                    self.event(
                        "response.function_call_arguments.done",
                        vec![
                            ("item_id", id),
                            ("output_index", i.clone()),
                            ("arguments", text(arguments)),
                        ],
                    );
                }
            }
        }
        self.event(
            "response.output_item.done",
            vec![("output_index", i), ("item", item)],
        );
    }
    fn alive(&self) -> bool {
        self.sse.as_ref().map(|x| x.ok).unwrap_or(true)
    }
}

fn responses_request(ctx: &mut Ctx, body: &Json, s: &mut TcpStream) -> Result<String, Fail> {
    if body
        .get("previous_response_id")
        .map(|p| !p.is_null())
        .unwrap_or(false)
    {
        return Err(bad(
            "previous_response_id is not supported: this server keeps no conversations, send the whole input",
        ));
    }
    let messages = responses_messages(body)?;
    if messages.is_empty() {
        return Err(bad("input must not be empty"));
    }
    let (mut tools, custom) = responses_tools(body);
    if body.get("tool_choice").and_then(|c| c.as_str()) == Some("none") {
        tools.clear();
    }
    let asked = body
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str());
    let schema = json_schema(body.get("text").and_then(|t| t.get("format")));
    let prompt = chat::render_request(
        &messages,
        &tools,
        effort(ctx, asked),
        Some(&chat::today()),
        schema,
    )
    .map_err(bad)?;
    dump("responses", body, &prompt.text);
    let mut limit_body = vec![];
    if let Some(m) = body.get("max_output_tokens") {
        limit_body.push(("max_tokens", m.clone()));
    }
    let ids = ctx
        .eng
        .prompt_tokens(&ctx.tok, &prompt, false)
        .map_err(bad)?;
    let lim = ctx.limits(&obj(limit_body), ids)?;
    let stream = body
        .get("stream")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(MODEL_ID)
        .to_string();
    let id = new_id("resp_");
    let created = now();
    let watch = s.try_clone().ok();
    let response = |status: &str, output: Vec<Json>, st: Option<&Stats>| {
        let mut f = vec![
            ("id", text(&id)),
            ("object", text("response")),
            ("created_at", num(created as f64)),
            ("status", text(status)),
            ("error", Json::Null),
            (
                "incomplete_details",
                if status == "incomplete" {
                    obj(vec![("reason", text("max_output_tokens"))])
                } else {
                    Json::Null
                },
            ),
            ("model", text(&model)),
            ("output", Json::Arr(output)),
            (
                "parallel_tool_calls",
                Json::Bool(
                    body.get("parallel_tool_calls").and_then(|p| p.as_bool()) != Some(false),
                ),
            ),
            ("tool_choice", text("auto")),
            ("tools", Json::Arr(vec![])),
        ];
        if let Some(st) = st {
            f.push((
                "usage",
                obj(vec![
                    ("input_tokens", num(st.prompt_tokens as f64)),
                    (
                        "input_tokens_details",
                        obj(vec![("cached_tokens", num(st.reused_tokens as f64))]),
                    ),
                    ("output_tokens", num(st.gen_tokens as f64)),
                    (
                        "output_tokens_details",
                        obj(vec![("reasoning_tokens", num(0))]),
                    ),
                    (
                        "total_tokens",
                        num((st.prompt_tokens + st.gen_tokens) as f64),
                    ),
                ]),
            ));
            f.push(("timings", timings(st)));
        }
        obj(f)
    };
    let mut sink = ResponsesSink {
        sse: if stream { Some(Sse::open(s)) } else { None },
        seq: 0,
        ids: vec![],
        custom,
    };
    sink.event(
        "response.created",
        vec![("response", response("in_progress", vec![], None))],
    );
    sink.event(
        "response.in_progress",
        vec![("response", response("in_progress", vec![], None))],
    );
    let out = run_turn(ctx, &lim, &tools, body, watch, &mut sink);
    let log = log_line("responses", &out);
    let items: Vec<Json> = out
        .parts
        .iter()
        .enumerate()
        .map(|(i, p)| sink.item(i, p, true))
        .collect();
    let status = if out.finish == "length" {
        "incomplete"
    } else {
        "completed"
    };
    let done = response(status, items, Some(&out.st));
    if stream {
        sink.event(
            if status == "completed" {
                "response.completed"
            } else {
                "response.incomplete"
            },
            vec![("response", done)],
        );
        let mut sse = sink.sse.take().unwrap();
        sse.end();
        return Ok(log);
    }
    drop(sink);
    respond(s, 200, &done);
    Ok(log)
}

fn completion_request(ctx: &mut Ctx, body: &Json, s: &mut TcpStream) -> Result<String, Fail> {
    let prompt = match body.get("prompt") {
        Some(Json::Str(p)) => p.as_str(),
        Some(Json::Arr(a)) if a.len() == 1 && a[0].as_str().is_some() => a[0].as_str().unwrap(),
        _ => return Err(bad("prompt must be a string")),
    };
    let lim = ctx.limits(body, ctx.tok.encode(prompt, true, true))?;
    let stream = body
        .get("stream")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(MODEL_ID)
        .to_string();
    let id = new_id("cmpl-");
    let created = now();
    let mut sampler = Sampler::new(sampler_cfg(body, ctx.o.sampler));
    let watch = s.try_clone().ok();
    let frame = |t: &str, finish: Option<&str>, extra: Option<(&'static str, Json)>| {
        let mut f = vec![
            ("id", text(&id)),
            ("object", text("text_completion")),
            ("created", num(created as f64)),
            ("model", text(&model)),
            (
                "choices",
                Json::Arr(vec![obj(vec![
                    ("index", num(0)),
                    ("text", text(t)),
                    ("finish_reason", finish.map(text).unwrap_or(Json::Null)),
                ])]),
            ),
        ];
        f.extend(extra);
        obj(f)
    };
    let mut sse = if stream { Some(Sse::open(s)) } else { None };
    let mut filter = StopFilter {
        stops: stop_strings(body),
        held: String::new(),
        hit: false,
    };
    let mut dec = StreamDecoder::new();
    let mut all = String::new();
    let Ctx {
        tok, eng, session, ..
    } = ctx;
    let mut n = 0usize;
    let mut gone = false;
    let mut first = None;
    let st = session.generate(
        eng,
        &lim.prompt,
        &mut sampler,
        lim.max_new,
        &cli::STOP,
        |t| {
            let t1 = *first.get_or_insert_with(std::time::Instant::now);
            crate::live::status(|| {
                let n = n + 1;
                let rate = match t1.elapsed().as_secs_f64() {
                    s if n > 1 && s > 0.0 => format!(", {:.1} tok/s", (n - 1) as f64 / s),
                    _ => String::new(),
                };
                format!("{n} tokens{rate}, writing: {}", crate::live::tail(&all))
            });
            let piece = if cli::STOP.contains(&t) {
                dec.flush()
            } else if t >= 200000 {
                dec.flush() + &String::from_utf8_lossy(&tok.token_bytes(t))
            } else {
                dec.push(tok, t)
            };
            let piece = filter.push(&piece);
            if !piece.is_empty() {
                all += &piece;
                if let Some(x) = &mut sse {
                    x.data(&frame(&piece, None, None).to_string());
                }
            }
            n += 1;
            if (n.is_multiple_of(8) && !watch.as_ref().map(alive).unwrap_or(true))
                || sse.as_ref().map(|x| !x.ok).unwrap_or(false)
            {
                gone = true;
            }
            !gone && !filter.hit
        },
    );
    let tail = dec.flush() + &filter.flush();
    all += &tail;
    let finish = if filter.hit || (st.gen_tokens < lim.max_new && !gone) {
        "stop"
    } else {
        "length"
    };
    let log = format!(
        "completion: prompt {} tok ({} cached) {:.2}s = {:.0} tok/s | generated {} tok in {:.2}s = {:.1} tok/s | {}",
        st.prompt_tokens,
        st.reused_tokens,
        st.prefill_s,
        st.prefill_tps(),
        st.gen_tokens,
        st.decode_s,
        st.decode_tps(),
        if gone { "client left" } else { finish }
    );
    if let Some(mut x) = sse.take() {
        let mut last = frame(&tail, Some(finish), Some(("timings", timings(&st))));
        if let Json::Obj(f) = &mut last {
            f.push(("usage".to_string(), usage(&st)));
        }
        x.data(&last.to_string());
        x.close();
        return Ok(log);
    }
    let mut reply = frame(&all, Some(finish), Some(("timings", timings(&st))));
    if let Json::Obj(f) = &mut reply {
        f.push(("usage".to_string(), usage(&st)));
    }
    respond(s, 200, &reply);
    Ok(log)
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const u8,
        old: *mut u64,
        len: *mut usize,
        new: *const u8,
        newlen: usize,
    ) -> i32;
}

fn chat_memory(asked: Option<f64>) -> f64 {
    let mut bytes = 0u64;
    let mut len = 8usize;
    unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr().cast(),
            &mut bytes,
            &mut len,
            std::ptr::null(),
            0,
        );
    }
    let spare = (bytes as f64 / (1u64 << 30) as f64 - 24.0) / 4.0;
    asked.unwrap_or(spare.clamp(1.0, 16.0)).max(0.0)
}

fn describe(job: &Job) -> String {
    let count = |key: &str| job.body.get(key).map(|v| v.as_arr().len()).unwrap_or(0);
    let mut what = match job.kind {
        Kind::Chat => match count("messages") {
            1 => "chat request: 1 message".into(),
            n => format!("chat request: {n} messages"),
        },
        Kind::Responses => match count("input") {
            0 => "responses request".into(),
            1 => "responses request: 1 input item".into(),
            n => format!("responses request: {n} input items"),
        },
        Kind::Completion => "completion request".into(),
    };
    match count("tools") {
        0 => {}
        1 => what += ", 1 tool",
        n => what += &format!(", {n} tools"),
    }
    if job.body.get("stream").and_then(|b| b.as_bool()) == Some(true) {
        what += ", streaming";
    }
    what
}

pub fn serve(args: &[String]) {
    let mut o = cli::parse_opts(args);
    crate::setup::ensure(&mut o);
    let o = o;
    let listener = TcpListener::bind((o.host.as_str(), o.port)).unwrap_or_else(|e| {
        eprintln!("mg15: cannot listen on {}:{}: {e}", o.host, o.port);
        std::process::exit(1);
    });
    let (tok, eng) = cli::load(&o);
    let (tx, rx) = mpsc::channel::<Job>();
    let key = o.api_key.clone();
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let (tx, key) = (tx.clone(), key.clone());
            std::thread::spawn(move || connection(s, tx, key));
        }
    });
    crate::live::start();
    let room = chat_memory(o.chat_memory);
    crate::live::note(format!(
        "serving http://{}:{}/v1 (model {MODEL_ID}, context {} tokens, effort {}{}, {room:.0} GB for other chats)",
        o.host,
        o.port,
        eng.max_ctx,
        o.effort,
        if eng.draft.is_some() {
            ", speculative decoding"
        } else {
            ""
        }
    ));
    let mut session = Session::new();
    session.room = room * 1e9;
    let mut ctx = Ctx {
        tok,
        eng,
        session,
        o,
    };
    for mut job in rx {
        crate::live::taken();
        if !alive(&job.stream) {
            hush(&job.line);
            crate::live::note("request dropped: the client left before its turn");
            continue;
        }
        crate::live::begin();
        crate::live::note(describe(&job));
        crate::live::status(|| "preparing the prompt".into());
        let _ = job.stream.set_write_timeout(Some(Duration::from_secs(30)));
        let r = match job.kind {
            Kind::Chat => chat_request(&mut ctx, &job.body, &mut job.stream, job.line.clone()),
            Kind::Completion => completion_request(&mut ctx, &job.body, &mut job.stream),
            Kind::Responses => responses_request(&mut ctx, &job.body, &mut job.stream),
        };
        crate::live::end();
        if r.is_ok() {
            hush(&job.line);
        }
        match r {
            Ok(log) => crate::live::note(log),
            Err(f) => {
                crate::live::note(format!("{} {}: {}", f.status, f.code, f.message));
                if hush(&job.line) {
                    let e = obj(vec![(
                        "error",
                        obj(vec![
                            ("message", text(&f.message)),
                            ("type", text("invalid_request_error")),
                            ("code", text(f.code)),
                        ]),
                    )]);
                    frame(&mut job.stream, &format!("data: {}\n\n", e.to_string()));
                    frame(&mut job.stream, "data: [DONE]\n\n");
                    let _ = job.stream.write_all(b"0\r\n\r\n");
                } else {
                    respond_error(&mut job.stream, &f);
                }
            }
        }
    }
}
