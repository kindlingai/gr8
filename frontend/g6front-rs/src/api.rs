//! HTTP routes, shaped like vLLM 0.30:
//! POST /v1/chat/completions, /v1/completions, /tokenize, /detokenize; GET /v1/models, /health, /metrics.
//!
//! Responses are written directly as JSON text into one buffer per response or per SSE event; a stream's events
//! go to hyper through a bounded channel (backpressure), and a client that goes away drops the channel, which
//! drops the engine stream, which sends `cancel`.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::{Body, Frame, Incoming};
use hyper::{header, Method, Request, Response, StatusCode};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::dialect::{self, AnyParser, Dialect};
use crate::engine::Admit;
use crate::gen::{think_open, Budget, Generation, Res, Step, StepStats, StopReason};
use crate::guard;
use crate::jsonmode;
use crate::parser::Delta;
use crate::pyjson::{self, truthy};
use crate::template::{build_template_kwargs, normalize_tools};
use crate::tool_choice::ToolChoice;
use crate::util::{new_id, now_secs};
use crate::wire::InsertRule;
use crate::{logprobs as L, metrics, sampling, thinking, State};

const MAX_BODY: usize = 512 << 20;
const BODY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

// ---- errors ------------------------------------------------------------------------------------------------------

#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub param: Option<String>,
    /// seconds for the Retry-After response header (the busy guard's 429; PROTOCOL.md `finish`), None elsewhere
    pub retry_after: Option<u32>,
}

impl ApiError {
    pub fn new(status: u16, message: &str, param: Option<&str>) -> ApiError {
        ApiError { status, message: message.to_string(), param: param.map(str::to_string), retry_after: None }
    }

    /// The busy guard's refusal: an OpenAI-shaped 429 body with Retry-After (docs/ENV.md GR8_BUSY_*).
    pub fn busy(message: &str, retry_after: u32) -> ApiError {
        ApiError { status: 429, message: message.to_string(), param: None, retry_after: Some(retry_after) }
    }

    pub fn bad(message: impl Into<String>, param: Option<&str>) -> ApiError {
        ApiError { status: 400, message: message.into(), param: param.map(str::to_string), retry_after: None }
    }

    fn body(&self) -> Vec<u8> {
        let ty = match self.status {
            404 => "NotFoundError",
            429 => "RateLimitError",
            500 => "InternalServerError",
            503 => "ServiceUnavailableError",
            _ => "BadRequestError",
        };
        let mut o = Vec::with_capacity(self.message.len() + 96);
        o.extend_from_slice(b"{\"error\":{\"message\":");
        pyjson::string(&mut o, &self.message);
        o.extend_from_slice(b",\"type\":\"");
        o.extend_from_slice(ty.as_bytes());
        o.extend_from_slice(b"\",\"param\":");
        match &self.param {
            Some(p) => pyjson::string(&mut o, p),
            None => o.extend_from_slice(b"null"),
        }
        o.extend_from_slice(b",\"code\":");
        pyjson::int(&mut o, self.status);
        o.extend_from_slice(b"}}");
        o
    }

    fn response(&self) -> Response<HttpBody> {
        let mut r = json_response(self.status, self.body());
        if let Some(secs) = self.retry_after {
            if let Ok(v) = header::HeaderValue::from_str(&secs.to_string()) {
                r.headers_mut().insert(header::RETRY_AFTER, v);
            }
        }
        r
    }

    fn sse(&self) -> Bytes {
        sse_bytes(self.body())
    }
}

impl From<crate::template::TemplateError> for ApiError {
    fn from(e: crate::template::TemplateError) -> Self {
        ApiError::bad(e.0, None)
    }
}

// ---- bodies ------------------------------------------------------------------------------------------------------

pub enum HttpBody {
    Full(Option<Bytes>),
    Chan(mpsc::Receiver<Bytes>),
}

impl Body for HttpBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        match self.get_mut() {
            HttpBody::Full(b) => Poll::Ready(b.take().map(|b| Ok(Frame::data(b)))),
            HttpBody::Chan(rx) => rx.poll_recv(cx).map(|o| o.map(|b| Ok(Frame::data(b)))),
        }
    }

    fn is_end_stream(&self) -> bool {
        matches!(self, HttpBody::Full(None))
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        match self {
            HttpBody::Full(Some(b)) => hyper::body::SizeHint::with_exact(b.len() as u64),
            HttpBody::Full(None) => hyper::body::SizeHint::with_exact(0),
            HttpBody::Chan(_) => hyper::body::SizeHint::default(),
        }
    }
}

fn response(status: u16, ctype: &'static str, body: Vec<u8>) -> Response<HttpBody> {
    let mut r = Response::new(HttpBody::Full(Some(Bytes::from(body))));
    *r.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    r.headers_mut().insert(header::CONTENT_TYPE, header::HeaderValue::from_static(ctype));
    r
}

fn json_response(status: u16, body: Vec<u8>) -> Response<HttpBody> {
    response(status, "application/json; charset=utf-8", body)
}

fn json_value(status: u16, v: Value) -> Response<HttpBody> {
    json_response(status, serde_json::to_vec(&v).unwrap_or_default())
}

fn sse_bytes(json: Vec<u8>) -> Bytes {
    let mut b = Vec::with_capacity(json.len() + 8);
    b.extend_from_slice(b"data: ");
    b.extend_from_slice(&json);
    b.extend_from_slice(b"\n\n");
    Bytes::from(b)
}

/// The SSE side of a stream: events go out through a bounded channel; `Err` = the client is gone.
struct Sse(mpsc::Sender<Bytes>);

impl Sse {
    fn open() -> (Sse, Response<HttpBody>) {
        let (tx, rx) = mpsc::channel(64);
        let mut r = Response::new(HttpBody::Chan(rx));
        let h = r.headers_mut();
        h.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("text/event-stream; charset=utf-8"));
        h.insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-cache"));
        (Sse(tx), r)
    }

    async fn send(&self, b: Bytes) -> Result<(), ()> {
        self.0.send(b).await.map_err(|_| ())
    }

    async fn json(&self, json: Vec<u8>) -> Result<(), ()> {
        self.send(sse_bytes(json)).await
    }
}

// ---- JSON writing helpers ----------------------------------------------------------------------------------------

/// Writes `"key":` (with a leading comma after the first key) and returns the buffer for the value.
struct Obj<'a> {
    o: &'a mut Vec<u8>,
    first: bool,
}

impl<'a> Obj<'a> {
    fn new(o: &'a mut Vec<u8>) -> Obj<'a> {
        o.push(b'{');
        Obj { o, first: true }
    }
    fn key(&mut self, k: &str) -> &mut Vec<u8> {
        if !self.first {
            self.o.push(b',');
        }
        self.first = false;
        self.o.push(b'"');
        self.o.extend_from_slice(k.as_bytes());
        self.o.extend_from_slice(b"\":");
        self.o
    }
    fn raw(&mut self, k: &str, v: &[u8]) {
        self.key(k).extend_from_slice(v);
    }
    fn str(&mut self, k: &str, v: &str) {
        pyjson::string(self.key(k), v);
    }
    fn opt_str(&mut self, k: &str, v: Option<&str>) {
        match v {
            Some(s) => self.str(k, s),
            None => self.raw(k, b"null"),
        }
    }
    fn int<I: itoa::Integer>(&mut self, k: &str, v: I) {
        pyjson::int(self.key(k), v);
    }
    fn end(self) {
        self.o.push(b'}');
    }
}

fn ids_json(o: &mut Vec<u8>, ids: &[u32]) {
    o.push(b'[');
    for (i, t) in ids.iter().enumerate() {
        if i > 0 {
            o.push(b',');
        }
        pyjson::int(o, *t);
    }
    o.push(b']');
}

fn stop_reason_json(o: &mut Vec<u8>, s: &Option<StopReason>) {
    match s {
        Some(StopReason::Id(i)) => pyjson::int(o, *i),
        Some(StopReason::Str(s)) => pyjson::string(o, s),
        Some(StopReason::None) | None => o.extend_from_slice(b"null"),
    }
}

/// `reasoning`: a chat reply's reasoning tokens, as `completion_tokens_details.reasoning_tokens` (OpenAI's field), so
/// a client can tell visible output from reasoning. `stats`: `step_stats`, for a request that asked for it.
#[allow(clippy::too_many_arguments)]
fn usage(
    o: &mut Vec<u8>,
    prompt: usize,
    completion: usize,
    cached: Option<u64>,
    details: bool,
    full: bool,
    reasoning: Option<usize>,
    stats: Option<&StepStats>,
) {
    let mut u = Obj::new(o);
    u.int("prompt_tokens", prompt);
    u.int("total_tokens", prompt + completion);
    u.int("completion_tokens", completion);
    if details {
        let d = u.key("prompt_tokens_details");
        d.extend_from_slice(b"{\"cached_tokens\":");
        pyjson::int(d, cached.unwrap_or(0));
        d.push(b'}');
    } else if full {
        u.raw("prompt_tokens_details", b"null");
    }
    if let Some(r) = reasoning {
        let d = u.key("completion_tokens_details");
        d.extend_from_slice(b"{\"reasoning_tokens\":");
        pyjson::int(d, r);
        d.push(b'}');
    }
    if let Some(s) = stats {
        step_stats_json(u.key("step_stats"), s);
    }
    u.end();
}

/// `usage.step_stats` (`return_step_stats`): the request's share of the `/metrics` speculative-decoding counters and
/// request times. The times are left out when the engine did not report them.
fn step_stats_json(o: &mut Vec<u8>, s: &StepStats) {
    let mut x = Obj::new(o);
    x.int("steps", s.steps);
    x.int("draft_tokens", s.draft_tokens);
    x.int("accepted_tokens", s.accepted_tokens);
    let p = x.key("accepted_per_pos");
    p.push(b'[');
    for (i, n) in s.accepted_per_pos.iter().enumerate() {
        if i > 0 {
            p.push(b',');
        }
        pyjson::int(p, *n);
    }
    p.push(b']');
    x.int("generated_tokens", s.generated_tokens);
    if let Some(t) = s.prefill_s {
        pyjson::float(x.key("prefill_s"), t);
    }
    if let Some(t) = s.decode_s {
        pyjson::float(x.key("decode_s"), t);
    }
    x.end();
}

/// `{"id", "object", "created", "model"` -- the shared head of every chunk/response (object left open).
fn head<'a>(o: &'a mut Vec<u8>, id: &str, object: &str, created: u64, model: &str) -> Obj<'a> {
    let mut c = Obj::new(o);
    c.str("id", id);
    c.str("object", object);
    c.int("created", created);
    c.str("model", model);
    c
}

// ---- request plumbing --------------------------------------------------------------------------------------------

async fn read_json(req: Request<Incoming>) -> Result<Map<String, Value>, ApiError> {
    read_json_raw(req).await.map(|(m, _)| m)
}

/// The body as a JSON object, plus its raw bytes (sampling re-reads integers too large for serde's numbers).
async fn read_json_raw(req: Request<Incoming>) -> Result<(Map<String, Value>, Bytes), ApiError> {
    // a deadline for the whole body: a client that trickles it would otherwise hold its connection forever
    let body = tokio::time::timeout(BODY_TIMEOUT, http_body_util::Limited::new(req.into_body(), MAX_BODY).collect())
        .await
        .map_err(|_| ApiError::new(408, "request body not received in time", None))?
        .map_err(|e| ApiError::new(413, &format!("request body too large or unreadable: {e}"), None))?
        .to_bytes();
    match serde_json::from_slice::<Value>(&body) {
        Ok(Value::Object(m)) => Ok((m, body)),
        Ok(_) => Err(ApiError::bad("request body must be a JSON object", None)),
        Err(e) => Err(ApiError::bad(format!("invalid JSON body: {e}"), None)),
    }
}

/// A nonzero penalty needs an engine whose hello says `"penalties": true`, a think-end boost one that says
/// `"think_end_boost": true` (PROTOCOL.md). The thinking penalties and the boost apply inside the think block the prompt
/// leaves open, and the sequence penalty's answer scope outside it, so the frame names its close (`think_end`) when
/// there is one. A boost or a thinking scope with no open block is dropped.
fn check_penalties(st: &State, prompt: &[u32], g: &mut crate::wire::GenParams) -> Result<(), ApiError> {
    if g.think_end_boost.is_some() && !st.engine.think_end_boost() {
        return Err(ApiError::bad("think_end_boost is not supported by this engine", Some("think_end_boost")));
    }
    if (g.seq_thinking.is_some() || g.seq_answer.is_some() || g.seq_guard.is_some()) && !st.engine.sequence_penalty() {
        return Err(ApiError::bad("sequence_penalty is not supported by this engine", Some("sequence_penalty")));
    }
    let named = [
        ("presence_penalty", g.presence_penalty),
        ("frequency_penalty", g.frequency_penalty),
        ("thinking_presence_penalty", g.thinking_presence_penalty),
        ("thinking_frequency_penalty", g.thinking_frequency_penalty),
    ];
    if let Some((k, _)) = named.iter().find(|(_, v)| *v != 0.0) {
        if !st.engine.penalties() {
            return Err(ApiError::bad(format!("{k} is not supported by this engine"), Some(k)));
        }
    }
    if g.thinking_presence_penalty != 0.0
        || g.thinking_frequency_penalty != 0.0
        || g.think_end_boost.is_some()
        || g.seq_thinking.is_some()
        || g.seq_answer.is_some()
    {
        g.think_end = match (st.tok.think_start, st.tok.think_end) {
            (Some(s), Some(e)) if think_open(prompt, s, e) => Some(e),
            _ => None,
        };
        if g.think_end.is_none() {
            g.think_end_boost = None;
            g.seq_thinking = None;
        }
    }
    Ok(())
}

impl State {
    /// The jinja chat template (used by the `glm` and `hf` dialects).
    fn tpl(&self) -> &crate::template::ChatTemplate {
        self.template.as_ref().expect("a template-backed State has a chat template")
    }

    fn check_model(&self, body: &Map<String, Value>) -> Result<(), ApiError> {
        match body.get("model") {
            None | Some(Value::Null) => Ok(()),
            Some(Value::String(m)) if self.served.iter().any(|s| s == m) => Ok(()),
            Some(m) => {
                let m = m.as_str().map_or_else(|| m.to_string(), str::to_string);
                Err(ApiError::new(404, &format!("The model `{m}` does not exist."), Some("model")))
            }
        }
    }

    /// Waits through a scale's hold (`/internal/hold`); then 503 with Retry-After when the engine is not connected.
    /// The guard counts the request as running for a drain until its route is registered (Generation::start).
    async fn require_engine(&self) -> Result<Admit, ApiError> {
        match self.engine.admit().await {
            Some(a) => Ok(a),
            None => {
                Err(ApiError { status: 503, message: "engine not connected".into(), param: None, retry_after: Some(5) })
            }
        }
    }

    pub fn max_model_len(&self) -> u64 {
        if self.max_model_len_override > 0 {
            return self.max_model_len_override;
        }
        self.engine.hello().and_then(|h| h.get("max_model_len").and_then(Value::as_u64)).unwrap_or(0)
    }

    pub fn chat_default_max_tokens(&self, prompt_len: usize) -> Option<u64> {
        sampling::chat_default_max_tokens(self.default_max_tokens, self.share_tokens, prompt_len)
    }

    fn max_logprobs(&self) -> i64 {
        self.engine.hello().and_then(|h| h.get("max_logprobs").and_then(Value::as_i64)).unwrap_or(20)
    }

    fn steering(&self) -> Option<Value> {
        self.engine.hello().and_then(|h| h.get("steering").cloned())
    }
}

pub async fn route(
    st: &'static State,
    req: Request<Incoming>,
    peer: std::net::SocketAddr,
) -> Result<Response<HttpBody>, Infallible> {
    let path = req.uri().path().to_owned();
    let deep = req.uri().query().is_some_and(|q| q.split('&').any(|x| x == "deep" || x.starts_with("deep=")));
    let m = req.method().clone();
    let r = match (path.as_str(), &m) {
        ("/v1/chat/completions", &Method::POST) => chat(st, req).await,
        (p, &Method::POST) if st.sessions.is_some() && p.starts_with("/v1/sessions/") && p.ends_with("/forks") => {
            let id = &p[13..p.len() - 6];
            session_forks(st, id, req).await
        }
        (p, &Method::DELETE) if st.sessions.is_some() && p.starts_with("/v1/sessions/") => {
            let id = &p[13..];
            match st.sessions.as_ref().unwrap().delete(id) {
                Ok(()) => json_value(200, serde_json::json!({"id": id, "deleted": true})),
                Err(e) => e.response(),
            }
        }
        ("/v1/completions", &Method::POST) => completions(st, req).await,
        ("/v1/embeddings", &Method::POST) => embeddings(st, req).await,
        ("/v1/audio/speech", &Method::POST) => audio_speech(st, req).await,
        ("/v1/audio/voices", &Method::POST) => audio_voices_create(st, req).await,
        ("/v1/audio/voices", &Method::GET | &Method::HEAD) => audio_voices_list(st).await,
        (p, &Method::DELETE) if p.starts_with("/v1/audio/voices/") => {
            let name = &p["/v1/audio/voices/".len()..];
            audio_voices_delete(st, name).await
        }
        ("/tokenize", &Method::POST) => tokenize(st, req).await,
        ("/detokenize", &Method::POST) => detokenize(st, req).await,
        ("/v1/models", &Method::GET | &Method::HEAD) => models(st),
        ("/health", &Method::GET | &Method::HEAD) if deep => health_deep(st, peer).await,
        ("/health", &Method::GET | &Method::HEAD) => health(st),
        ("/internal/hold", &Method::GET | &Method::POST) => hold(st, &req, peer),
        ("/metrics", &Method::GET | &Method::HEAD) => metrics_route(st).await,
        (
            "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings" | "/v1/audio/speech" | "/tokenize"
            | "/detokenize",
            _,
        ) => {
            let mut r = response(405, "text/plain; charset=utf-8", b"405: Method Not Allowed".to_vec());
            r.headers_mut().insert(header::ALLOW, header::HeaderValue::from_static("POST"));
            r
        }
        ("/v1/audio/voices", _) => {
            let mut r = response(405, "text/plain; charset=utf-8", b"405: Method Not Allowed".to_vec());
            r.headers_mut().insert(header::ALLOW, header::HeaderValue::from_static("GET,HEAD,POST"));
            r
        }
        ("/v1/models" | "/health" | "/metrics", _) => {
            let mut r = response(405, "text/plain; charset=utf-8", b"405: Method Not Allowed".to_vec());
            r.headers_mut().insert(header::ALLOW, header::HeaderValue::from_static("GET,HEAD"));
            r
        }
        _ => response(404, "text/plain; charset=utf-8", b"404: Not Found".to_vec()),
    };
    Ok(r)
}

async fn session_forks(st: &'static State, id: &str, req: Request<Incoming>) -> Response<HttpBody> {
    let (body, _) = match read_json_raw(req).await {
        Ok(b) => b,
        Err(e) => return e.response(),
    };
    let count = match body.get("count").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()) {
        Some(n) => n,
        None => return ApiError::bad("count must be between 1 and 16", Some("count")).response(),
    };
    if !(1..=16).contains(&count) {
        return ApiError::bad("count must be between 1 and 16", Some("count")).response();
    }
    let (messages, parent_prompt, mut render, rev) = match st.sessions.as_ref().unwrap().snapshot(id) {
        Ok(s) => s,
        Err(e) => return e.response(),
    };
    render.insert("messages".into(), Value::Array(messages));
    render.insert("max_tokens".into(), Value::from(1));
    let raw = serde_json::to_vec(&render).unwrap_or_default();
    let candidate = match chat_prepare(st, &render, &raw).await {
        Ok(c) => c,
        Err(e) => return e.response(),
    };
    let prefix = parent_prompt.iter().zip(&candidate.prompt).take_while(|(a, b)| a == b).count();
    match st.sessions.as_ref().unwrap().fork(id, count, prefix, rev) {
        Ok(v) => json_value(200, v),
        Err(e) => e.response(),
    }
}

fn session_render(body: &Map<String, Value>) -> Map<String, Value> {
    const KEYS: &[&str] = &[
        "model",
        "tools",
        "tool_choice",
        "chat_template_kwargs",
        "documents",
        "reasoning_effort",
        "thinking",
        "enable_thinking",
        "add_generation_prompt",
        "continue_final_message",
        "response_format",
    ];
    KEYS.iter().filter_map(|&k| body.get(k).map(|v| (k.to_owned(), v.clone()))).collect()
}

// ---- /v1/chat/completions ----------------------------------------------------------------------------------------

struct ChatReq {
    tools: Option<Value>,
    choice: ToolChoice,
    /// what the insert rule puts in place of the reply's first token (empty: nothing is forced)
    force: Vec<u32>,
    prompt: Vec<u32>,
    params: sampling::Params,
    /// the thinking budget in reply tokens; 0: none
    budget: u64,
    /// the validated response_format ('text' enforces nothing)
    rf: jsonmode::Rf,
    /// whether thinking was explicitly turned off for this request
    thinking_off: bool,
    /// whether the rendered prompt leaves `<think>` open for the assistant turn
    prompt_think_open: bool,
    /// `continue_final_message`: the reply goes on from the prompt's last assistant message
    cfm_on: bool,
    /// `--dialect inkling` with thinking off prefilled `<|message_model|><|content_text|>`, so the reply starts inside text
    ink_content_first: bool,
    admit: Admit,
}

async fn chat_prepare(st: &'static State, body: &Map<String, Value>, raw: &[u8]) -> Result<ChatReq, ApiError> {
    st.check_model(body)?;
    let admit = st.require_engine().await?;
    if truthy(body.get("echo")) {
        return Err(ApiError::bad("echo is not supported by the gr8 front end", Some("echo")));
    }
    let tools = normalize_tools(body.get("tools"))?;
    let choice = ToolChoice::parse(tools.as_ref(), body.get("tool_choice"))?;
    let rf = jsonmode::parse_response_format(body.get("response_format"), &st.grammars)?;
    let ds = st.dialect == Dialect::Ds41;
    let (mut th, ds_effort, hf_enable, ink_effort) = match st.dialect {
        Dialect::Ds41 => {
            let (th, e) = dialect::resolve_ds(body, st.thinking, st.ds_effort, st.ds_thinking_default)?;
            (th, e, None, None)
        }
        Dialect::Hf | Dialect::Qwen => {
            let (th, en) = dialect::resolve_hf(body, &st.tpl().levels, st.thinking)?;
            (th, st.ds_effort, en, None)
        }
        Dialect::Inkling => {
            let (th, e) = dialect::resolve_inkling(body, st.thinking, st.ink_effort.as_ref())?;
            (th, st.ds_effort, None, e)
        }
        Dialect::Hy4 => (dialect::resolve_hy4(body, &st.tpl().levels, st.thinking)?, st.ds_effort, None, None),
        Dialect::Glm => (st.tpl().resolve_thinking(body, st.thinking)?, st.ds_effort, None, None),
    };
    let agp_val = body.get("add_generation_prompt").cloned().unwrap_or(Value::Bool(true));
    let cfm_val = body.get("continue_final_message").cloned().unwrap_or(Value::Bool(false));
    let agp_on = truthy(Some(&agp_val));
    let cfm_on = truthy(Some(&cfm_val));
    let mut kw = if ds {
        Map::new() // the prompt is rendered by dschat from the messages alone
    } else {
        build_template_kwargs(body.get("chat_template_kwargs"), agp_val, cfm_val, th.effort, body.get("documents"))?
    };
    if let Some(en) = hf_enable {
        kw.insert("enable_thinking".into(), Value::Bool(en));
    }
    // Inkling's template takes the effort as a name or a number, and effort 0 is its thinking off
    if let Some(e) = ink_effort {
        kw.insert("reasoning_effort".into(), e);
    }
    if truthy(body.get("chat_template")) {
        return Err(ApiError::bad("custom chat_template is not supported", Some("chat_template")));
    }
    // a JSON mode asks the model for JSON up front (post-hoc extraction stays the enforcement)
    let messages = match jsonmode::response_format_hint(&rf) {
        Some(h) => append_hint(body.get("messages"), &h)?,
        None => body.get("messages").cloned().unwrap_or(Value::Array(Vec::new())),
    };
    // A forced call cannot generate reasoning before its token-zero insert. Use native chat mode unless the
    // request or its history needs thinking; keep that history's prompt prefix unchanged.
    if ds
        && !st.forced_tool_thinking
        && choice.is_forced()
        && !cfm_on
        && !th.off
        && !dialect::ds_explicit_thinking_on(body)
        && !dialect::ds_has_prior_reasoning(Some(&messages))
    {
        th.off = true;
    }
    let t0 = std::time::Instant::now();
    let kw_system = kw.clone();
    let mut images = Vec::new();
    let mut ink_content_first = false;
    let text = if ds {
        let (agp, cfm) = dialect::ds_gen_flags(body)?;
        let (text, im) = dialect::ds_prompt(Some(&messages), tools.as_ref(), !th.off, ds_effort, agp, cfm)?;
        images = im;
        text
    } else {
        // image parts: the template's placeholders and the parts in their order (GLM-5.3-Flash image input)
        let mut text = if crate::template::has_images(&messages) {
            let (text, im) = st.tpl().render_images(Some(&messages), tools.as_ref(), kw)?;
            images = im;
            text
        } else {
            st.tpl().render(Some(&messages), tools.as_ref(), kw)?
        };
        // GLM renders its lowest effort with the think block open. HF/Qwen close an open `<think>` here, and Inkling
        // prefills `<|message_model|><|content_text|>` (or an empty thinking block when tools are offered) so effort
        // none / 0 cannot still open a hidden `<|content_thinking|>` block.
        if th.off && matches!(st.dialect, Dialect::Hf | Dialect::Qwen) {
            text = dialect::hf_thinking_off(text, agp_on);
        } else if th.off && st.dialect == Dialect::Inkling && !cfm_on && !choice.is_forced() {
            let allow_tools = tools.as_ref().and_then(Value::as_array).is_some_and(|a| !a.is_empty())
                && !matches!(choice, ToolChoice::None);
            let (t, cf) = dialect::ink_thinking_off(text, agp_on, allow_tools);
            text = t;
            ink_content_first = cf;
        } else if th.off
            && st.dialect == Dialect::Glm
            && !images.is_empty()
            && image_model(st) == crate::vision::Model::Glm53v
            && !cfm_on
        {
            text = dialect::glm_thinking_off(text, agp_on);
        }
        text
    };
    let hf_prompt_ends_think = matches!(st.dialect, Dialect::Hf | Dialect::Qwen) && !cfm_on && pyjson::py_rstrip(&text).ends_with("<think>");
    let thinking_off = th.off || (matches!(st.dialect, Dialect::Hf | Dialect::Qwen) && pyjson::py_rstrip(&text).ends_with("</think>"));
    let (t1, chars) = (std::time::Instant::now(), text.len());
    // The same Tok checkpoint cache serves chat, /tokenize previews and the shorter system-span query.
    // The DeepSeek prompt text opens with its BOS, so no special tokens are added to it
    let add_special = !ds && truthy(body.get("add_special_tokens"));
    let prompt = st.tok.aencode(text, add_special).await.map_err(|e| ApiError::new(500, &e, None))?;
    let t2 = std::time::Instant::now();
    let system = if ds {
        ds_system_span(st, body.get("messages"), tools.as_ref(), !th.off, ds_effort, &prompt).await
    } else {
        system_span(st, body.get("messages"), tools.as_ref(), kw_system, add_special, &prompt).await
    };
    let (prompt, system, spans) = if images.is_empty() {
        (prompt, system, Vec::new())
    } else {
        let model = image_model(st);
        let (ids, spans, n_spans) = with_images(st, model, &images, &prompt).await?;
        let system = system.map(|n| crate::vision::expanded_index(&prompt, n as usize, &n_spans, model.token()) as u64);
        (ids, system, spans)
    };
    log::debug!(
        "chat prompt: {chars} bytes -> {} tokens; template {:.2} ms, encode {:.2} ms, system span {system:?} tokens {:.2} ms",
        prompt.len(),
        (t1 - t0).as_secs_f64() * 1e3,
        (t2 - t1).as_secs_f64() * 1e3,
        t2.elapsed().as_secs_f64() * 1e3
    );
    let mut params = sampling::build(
        body,
        raw,
        prompt.len(),
        st.max_model_len(),
        &st.tok.eos_ids,
        st.tok.vocab_size,
        &st.tok.gen_defaults,
        &st.penalties,
        st.boost.as_ref(),
        st.sequence.as_ref(),
        st.chat_default_max_tokens(prompt.len()),
        st.clamp_max_tokens,
        st.max_logprobs(),
        true,
    )?;
    // a forced choice rides the engine's insert rule, and an inserted token has no logprob (PROTOCOL.md `insert`)
    if choice.is_forced() && params.gen.logprobs.is_some() {
        return Err(ApiError::bad("a forced tool_choice cannot be combined with logprobs", Some("tool_choice")));
    }
    // the close a budget puts in is an insert rule too, and a request carries at most one: one that asks for both is
    // refused, while the server's default budget steps aside, as it does for logprobs
    let budget = match (th.budget_tokens(params.gen.max_tokens), params.gen.logprobs.is_some() || choice.is_forced()) {
        (b, true) if b > 0 && th.budget_explicit => {
            return Err(ApiError::bad(
                if choice.is_forced() {
                    "thinking_budget cannot be combined with a forced tool_choice"
                } else {
                    "thinking_budget cannot be combined with logprobs"
                },
                Some("thinking_budget"),
            ))
        }
        (_, true) => 0,
        (b, false) => b,
    };
    if choice.is_forced() && !st.engine.inserts() {
        return Err(ApiError::bad("the engine does not support a forced tool_choice", Some("tool_choice")));
    }
    check_penalties(st, &prompt, &mut params.gen)?;
    let tok_think_open = match (st.tok.think_start, st.tok.think_end) {
        (Some(s), Some(e)) => think_open(&prompt, s, e),
        _ => false,
    };
    // An Inkling prompt ends at `<|end_message|>`: the model opens its own thinking block in the reply.
    let prompt_think_open = match st.dialect {
        Dialect::Hf | Dialect::Qwen if !cfm_on => hf_prompt_ends_think,
        Dialect::Inkling => false,
        _ => tok_think_open,
    };
    // The template leaves `<think>` open at the end of a chat prompt, so the reply's first token sits in the reasoning
    // span: the forced opener has to follow the close, or the call it opens is reasoning and the parser reads prose.
    let close = if prompt_think_open { st.tok.think_close.as_slice() } else { &[] };
    let force = match st.dialect {
        Dialect::Ds41 => choice.forced_ids_ds(&st.tok, close)?,
        Dialect::Hf => choice.forced_ids_hf(&st.tok, close)?,
        Dialect::Qwen => choice.forced_ids_qwen(&st.tok, close)?,
        Dialect::Inkling => choice.forced_ids_ink(tools.as_ref(), &st.tok, close)?,
        Dialect::Hy4 => choice.forced_ids_hy4(&st.tok, close)?,
        Dialect::Glm => choice.forced_ids(&st.tok, close)?,
    };
    params.gen.system_tokens = system;
    // a JSON mode with no tools: the engine masks the reply to the grammar (after the think close while the prompt leaves
    // the think block open); the extraction after generation still runs. With tools the grammar would forbid a call
    if rf.kind != "text" && tools.is_none() && st.engine.grammars() {
        let after_token = if prompt_think_open { st.tok.think_end } else { None };
        params.gen.grammar = Some(crate::wire::GrammarReq {
            kind: if rf.kind == "json_schema" { "json_schema" } else { "json" },
            schema: rf.schema.as_ref().map(Value::to_string),
            strict: rf.strict,
            after_token,
        });
    }
    (params.gen.steering_profile, params.gen.steering_scale) = sampling::steering(body, st.steering().as_ref())?;
    if !spans.is_empty() {
        // the engine runs image rows only through its prefill chunks, which prompt logprobs and steering do not use
        if params.gen.prompt_logprobs.is_some() {
            return Err(ApiError::bad("images cannot be combined with prompt_logprobs", Some("prompt_logprobs")));
        }
        if params.gen.steering_profile.is_some() {
            return Err(ApiError::bad("images cannot be combined with steering", Some("messages")));
        }
        params.gen.images = std::sync::Arc::new(spans);
    }
    Ok(ChatReq { tools, choice, force, prompt, params, budget, rf, thinking_off, prompt_think_open, cfm_on, ink_content_first, admit })
}

fn image_err(e: crate::vision::VisionError) -> ApiError {
    ApiError::bad(e.0, Some("messages"))
}

/// The image processor and image token of the served model: uses the engine's advertised `hello.vision_model` when
/// present (distinguishing `glm53v` from `glm5v` on the shared `glm` dialect), else falls back to the dialect.
fn image_model(st: &State) -> crate::vision::Model {
    if let Some(vm) = st.engine.vision_model() {
        match vm.as_str() {
            "glm53v" => return crate::vision::Model::Glm53v,
            "glm5v" => return crate::vision::Model::Glm5v,
            "ds41" => return crate::vision::Model::Ds41,
            "ink2" => return crate::vision::Model::Ink2,
            "qw38" => return crate::vision::Model::Qw38,
            _ => {}
        }
    }
    if st.engine.embeddings() && matches!(st.dialect, Dialect::Hf | Dialect::Qwen) {
        return crate::vision::Model::Qwen3Vl;
    }
    if let Some(vm) = st.engine.vision_model() {
        match vm.as_str() {
            "hy4" => return crate::vision::Model::Hy4,
            "qw38" => return crate::vision::Model::Qw38,
            "ink2" => return crate::vision::Model::Ink2,
            "glm5v" => return crate::vision::Model::Glm5v,
            "ds41" => return crate::vision::Model::Ds41,
            _ => {}
        }
    }
    match st.dialect {
        Dialect::Ds41 => crate::vision::Model::Ds41,
        Dialect::Inkling => crate::vision::Model::Ink2,
        Dialect::Qwen => crate::vision::Model::Qw38,
        Dialect::Hy4 => crate::vision::Model::Hy4,
        _ => crate::vision::Model::Glm5v,
    }
}

/// The request's images (blocks in prompt order) -> the prompt with each placeholder token grown to its span, the
/// spans for the engine, and each span's length. Decoding and resizing run off the async threads.
async fn with_images(
    st: &'static State,
    model: crate::vision::Model,
    images: &[Value],
    prompt: &[u32],
) -> Result<(Vec<u32>, Vec<crate::vision::Span>, Vec<usize>), ApiError> {
    use crate::vision;
    if !st.engine.vision() {
        return Err(ApiError::bad("this engine takes no images", Some("messages")));
    }
    let b64: Vec<String> =
        images.iter().map(|b| vision::block_b64(b).map(str::to_string)).collect::<Result<_, _>>().map_err(image_err)?;
    vision::check_budget(&b64).map_err(image_err)?;
    let prepared =
        tokio::task::spawn_blocking(move || b64.iter().map(|s| model.prepare_b64(s)).collect::<Result<Vec<_>, _>>())
            .await
            .map_err(|e| ApiError::new(500, &e.to_string(), None))?
            .map_err(image_err)?;
    let n_spans: Vec<usize> = prepared.iter().map(|p| p.n_span).collect();
    let (ids, pos) = vision::expand(prompt, &n_spans, model.token()).map_err(image_err)?;
    let spans: Vec<vision::Span> = prepared
        .into_iter()
        .zip(pos)
        .map(|(p, pos)| vision::Span {
            pos,
            vit_h: p.vit_h,
            vit_w: p.vit_w,
            rgb_b64: vision::b64_encode(&p.rgb),
            key: p.key,
        })
        .collect();
    // Match frontend/g6s2shim.py IMAGES_B64_MAX so oversized decoded RGB payloads return 400 instead of shim 500.
    const IMAGES_RGB_B64_MAX: usize = 96 << 20;
    let total_rgb_b64: usize = spans.iter().map(|s| s.rgb_b64.len()).sum();
    if total_rgb_b64 > IMAGES_RGB_B64_MAX {
        return Err(ApiError::bad(
            &format!("decoded images exceed {} MiB base64 budget", IMAGES_RGB_B64_MAX >> 20),
            Some("messages"),
        ));
    }
    Ok((ids, spans, n_spans))
}

/// Append a one-line instruction after the last user or tool message (vLLM's chat-ml injection shape).
fn append_hint(messages: Option<&Value>, hint: &str) -> Result<Value, ApiError> {
    let Some(Value::Array(items)) = messages else {
        return Err(ApiError::bad("response_format needs at least one message", Some("response_format")));
    };
    let mut out = items.clone();
    for m in out.iter_mut().rev() {
        let role = m.get("role").and_then(Value::as_str);
        if !matches!(role, Some("user" | "tool")) {
            continue;
        }
        let Some(o) = m.as_object_mut() else { break };
        match o.get_mut("content") {
            Some(Value::String(s)) => *s = format!("{s}\n\n{hint}"),
            Some(Value::Array(parts)) => {
                let mut p = Map::new();
                p.insert("type".into(), Value::from("text"));
                p.insert("text".into(), Value::from(hint));
                parts.push(Value::Object(p));
            }
            None | Some(Value::Null) => {
                o.insert("content".into(), Value::from(hint));
            }
            _ => break, // a non-text content form the hint cannot join; render unchanged
        }
        return Ok(Value::Array(out));
    }
    Ok(Value::Array(out))
}

/// The prompt's system span (PROTOCOL.md `system_tokens`): its tokens up to where the first message after the leading
/// system ones begins, found by rendering those messages and the tools alone. The engine's KV stores keep system
/// prefixes by it. None when the template cannot render them alone.
async fn system_span(
    st: &'static State,
    messages: Option<&Value>,
    tools: Option<&Value>,
    mut kw: Map<String, Value>,
    add_special: bool,
    prompt: &[u32],
) -> Option<u64> {
    let lead: Vec<Value> = messages?
        .as_array()?
        .iter()
        .take_while(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")))
        .cloned()
        .collect();
    if lead.is_empty() && tools.is_none() {
        return Some(0);
    }
    kw.insert("add_generation_prompt".into(), Value::Bool(false));
    kw.insert("continue_final_message".into(), Value::Bool(false));
    let text = st.tpl().render(Some(&Value::Array(lead)), tools, kw).ok()?;
    let ids = st.tok.aencode(text, add_special).await.ok()?;
    Some(ids.iter().zip(prompt).take_while(|(a, b)| a == b).count() as u64)
}

/// `system_span` for the ds41 dialect: the leading system messages and the tools rendered alone, and how many of their
/// tokens open the whole prompt.
async fn ds_system_span(
    st: &'static State,
    messages: Option<&Value>,
    tools: Option<&Value>,
    thinking: bool,
    effort: u32,
    prompt: &[u32],
) -> Option<u64> {
    let has_lead = messages?
        .as_array()?
        .first()
        .is_some_and(|m| matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")));
    if !has_lead && tools.is_none() {
        return Some(0);
    }
    let text = dialect::ds_system_text(messages, tools, thinking, effort)?;
    let ids = st.tok.aencode(text, false).await.ok()?;
    Some(ids.iter().zip(prompt).take_while(|(a, b)| a == b).count() as u64)
}

async fn chat(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let (mut body, raw) = match read_json_raw(req).await {
        Ok(b) => b,
        Err(e) => return e.response(),
    };
    let mut session: Option<(String, bool, Vec<Value>)> = None;
    let create = st.sessions.is_some()
        && body.get("session").and_then(Value::as_object).and_then(|v| v.get("create")) == Some(&Value::Bool(true));
    if let Some(store) = &st.sessions {
        if create && body.contains_key("session_id") {
            return ApiError::bad("session.create and session_id are exclusive", Some("session")).response();
        }
        if let Some(id) = body.get("session_id").and_then(Value::as_str).map(str::to_owned) {
            let append = match body.get("append_messages").and_then(Value::as_array) {
                Some(a) if !a.is_empty() => a.clone(),
                _ => {
                    return ApiError::bad("append_messages must be a nonempty array", Some("append_messages"))
                        .response()
                }
            };
            let model = body.get("model").and_then(Value::as_str);
            let (messages, render) = match store.begin(&id, &append, model) {
                Ok(m) => m,
                Err(e) => return e.response(),
            };
            for (k, v) in render {
                body.entry(k).or_insert(v);
            }
            body.insert("messages".into(), Value::Array(messages));
            session = Some((id, false, append));
        } else if create {
            let messages = match body.get("messages").and_then(Value::as_array) {
                Some(a) => a.clone(),
                None => return ApiError::bad("messages must be an array", Some("messages")).response(),
            };
            session = Some((String::new(), true, messages));
        }
    }
    let cr = match chat_prepare(st, &body, &raw).await {
        Ok(c) => c,
        Err(e) => {
            if let Some((id, false, _)) = &session {
                st.sessions.as_ref().unwrap().abort(id, false);
            }
            return e.response();
        }
    };
    if let Some((id, true, messages)) = &mut session {
        *id = st.sessions.as_ref().unwrap().create(
            messages.clone(),
            cr.prompt.clone(),
            body.get("model").and_then(Value::as_str).unwrap_or(&st.model_name).to_owned(),
            session_render(&body),
        );
    }
    let rid = new_id("chatcmpl");
    // thinking off withholds the reasoning, whatever the model still writes in its think block
    let include_reasoning = !cr.thinking_off && body.get("include_reasoning").is_none_or(|v| truthy(Some(v)));
    let choice_value = cr.choice.as_value();
    let content_first = match (st.tok.think_start, st.tok.think_end) {
        (Some(start), Some(end)) => !think_open(&cr.prompt, start, end),
        _ => false,
    };
    let prompt_think_open = cr.prompt_think_open;
    let thinking_off = cr.thinking_off;
    // the repeated-tool-call guard (guard.rs): GLM/Hy4 parser, tools offered, no forced call (that is the client's own)
    let guard_on = body.get("tool_repeat_guard").filter(|v| !v.is_null()).map_or(st.guard.on, |v| truthy(Some(v)));
    let mut guard = (matches!(st.dialect, Dialect::Glm | Dialect::Hy4) && cr.tools.is_some() && cr.force.is_empty())
        .then(|| guard::Guard::new(st.guard, guard_on, body.get("messages")))
        .flatten();
    let guard_names = guard.as_ref().map(guard::Guard::names).unwrap_or_default();
    let new_parser = || {
        let p = AnyParser::new(st.dialect, cr.tools.as_ref(), &choice_value, include_reasoning)
            .emit_undeclared(st.emit_undeclared)
            .guard_names(guard_names.clone());
        if matches!(st.dialect, Dialect::Hf | Dialect::Qwen) {
            if prompt_think_open {
                p.in_think()
            } else if thinking_off {
                p.content_first()
            } else {
                p
            }
        } else if st.dialect == Dialect::Inkling {
            // the reply names its own blocks; a continued message or thinking-off text prefill starts inside text
            if cr.cfm_on || cr.ink_content_first {
                p.content_first()
            } else {
                p
            }
        } else if content_first {
            p.content_first()
        } else {
            p
        }
    };
    let parser = new_parser();
    let stream = truthy(body.get("stream"));
    // the GLM reasoning parser forces skip_special_tokens=False (vLLM parser_engine.adjust_request)
    let mut gen = Generation::new(&st.tok, rid, cr.prompt, cr.params, false, !stream);
    gen.admit = Some(cr.admit);
    if truthy(body.get("return_step_stats")) {
        gen.want_step_stats();
    }
    if guard.is_some() {
        gen.keep_reply();
    }
    let rf = cr.rf;
    if st.dialect == Dialect::Inkling {
        // The model opens its thinking block itself (`<|message_model|><|content_thinking|>`, two tokens), so the
        // budget counts from the reply's start and is at least 3: the close then lands inside the block. A reply that
        // ended its thinking earlier has emitted `<|end_message|>`, and the rule does not fire.
        let limit = usize::try_from(cr.budget).unwrap_or(usize::MAX);
        let on = !thinking_off && !cr.cfm_on && cr.force.is_empty() && limit > 0 && !st.tok.think_close.is_empty();
        if let Some(end) = st.tok.think_end.filter(|_| on) {
            let limit = limit.max(3);
            if st.engine.inserts() {
                gen.params.gen.insert = Some(InsertRule {
                    after_tokens: limit as u64 - 1,
                    unless_emitted: Some(end),
                    tokens: st.tok.think_close.clone(),
                });
                gen.thinking(end, None);
            } else {
                gen.thinking(end, Some(Budget { limit, close: &st.tok.think_close }));
            }
        }
    } else if prompt_think_open {
        if let Some(end) = st.tok.think_end {
            let limit = usize::try_from(cr.budget).unwrap_or(usize::MAX);
            if limit > 0 && !st.tok.think_close.is_empty() && st.engine.inserts() {
                // the engine puts the close in place of the budget-th reply token itself: no second run
                gen.params.gen.insert = Some(InsertRule {
                    after_tokens: limit as u64 - 1,
                    unless_emitted: Some(end),
                    tokens: st.tok.think_close.clone(),
                });
                gen.thinking(end, None);
            } else {
                gen.thinking(end, (limit > 0).then_some(Budget { limit, close: &st.tok.think_close }));
            }
            // GLM-5.3 vision beta checkpoints may hit EOS inside `<think>` without emitting `</think>`. If that
            // happens on a multimodal request, inject `think_close` and run one continuation so clients receive a
            // populated `content` reply; replies that close `</think>` naturally incur zero overhead.
            if !thinking_off
                && !cr.cfm_on
                && cr.force.is_empty()
                && st.dialect == Dialect::Glm
                && !gen.params.gen.images.is_empty()
                && image_model(st) == crate::vision::Model::Glm53v
                && gen.params.gen.logprobs.is_none()
            {
                gen.close_think_on_eos(&st.tok.think_close);
            }
        }
    }
    if !cr.force.is_empty() {
        // `tool_choice: required` (or a named function): the engine puts the thinking close and the opener -- and the
        // name -- in place of the reply's first token, so the reply is a call and cannot be text. A budget cannot also
        // be in force here (the combination is refused above), so this is the request's one rule, and it replaces the
        // thinking state that block set: the close is in the insert now.
        gen.params.gen.insert = Some(InsertRule { after_tokens: 0, unless_emitted: None, tokens: cr.force.clone() });
    }
    if stream {
        // the engine's refusal (the busy guard's HTTP 429, PROTOCOL.md finish.status) and any error before the first
        // streamed event must be an HTTP status, not an SSE event after the 200 is out: the response starts only once
        // the engine answered something (PROTOCOL.md "the front end fails them with HTTP 500 / a stream error chunk")
        if let Err(e) = gen.start(&st.engine) {
            if let Some((id, created, _)) = &session {
                st.sessions.as_ref().unwrap().abort(id, *created);
            }
            return e.response();
        }
        let pre = match gen.next().await {
            Ok(p) => p,
            Err(e) => {
                if let Some((id, created, _)) = &session {
                    st.sessions.as_ref().unwrap().abort(id, *created);
                }
                return e.response();
            }
        };
        if pre.as_ref().is_some_and(|s| !s.ids.is_empty()) {
            if let Some((id, _, _)) = &session {
                st.sessions.as_ref().unwrap().ready(id);
            }
        }
        let session_parser = session.as_ref().map(|_| new_parser());
        let (sse, mut resp) = Sse::open();
        if let Some((id, _, _)) = &session {
            if let Ok(v) = header::HeaderValue::from_str(id) {
                resp.headers_mut().insert("x-session-id", v);
            }
        }
        tokio::spawn(
            async move { chat_stream(st, body, gen, parser, guard, rf, sse, pre, session, session_parser).await },
        );
        return resp;
    }
    let created = now_secs();
    // a second parser watches the reply as it arrives, so a closed call block ends the generation (chat_full parses the
    // whole text afterwards, which reads the same call), and the guard reads a held call before the reply ends
    let mut watch = (st.dialect == Dialect::Ds41 || guard.is_some()).then(new_parser);
    if let Err(e) = run_to_end(st, &mut gen, watch.as_mut(), guard.as_mut()).await {
        if let Some((id, created, _)) = &session {
            st.sessions.as_ref().unwrap().abort(id, *created);
        }
        return e.response();
    }
    let resp = chat_full(st, &body, &gen, parser, &rf, created, session.as_ref().map(|x| x.0.as_str()));
    if let Some((id, made, append)) = &session {
        if let Some(message) = response_message(&resp) {
            st.sessions.as_ref().unwrap().finish(
                id,
                if *made { &[] } else { append },
                message,
                gen.prompt.clone(),
                session_render(&body),
            );
        } else {
            st.sessions.as_ref().unwrap().abort(id, *made);
        }
    }
    resp
}

fn response_message(resp: &Response<HttpBody>) -> Option<Value> {
    let HttpBody::Full(Some(bytes)) = resp.body() else { return None };
    let v: Value = serde_json::from_slice(bytes).ok()?;
    v.get("choices")?.as_array()?.first()?.get("message").cloned()
}

async fn run_to_end(
    st: &State,
    gen: &mut Generation,
    mut watch: Option<&mut AnyParser>,
    mut guard: Option<&mut guard::Guard>,
) -> Result<(), ApiError> {
    gen.start(&st.engine)?;
    while let Some(step) = gen.next().await? {
        if let Some(w) = watch.as_deref_mut() {
            let finished = step.finish_reason.is_some();
            if finished {
                if let (Some(g), Some(p)) = (guard.as_deref_mut(), w.glm_mut()) {
                    p.delta(&step.text, false);
                    if guard::take_back(gen, p, g).await? {
                        continue; // the reply goes on from before the call
                    }
                    p.delta("", true);
                    continue;
                }
            }
            w.delta(&step.text, finished);
            if !finished && w.call_closed() {
                gen.end_now();
                break;
            }
        }
    }
    gen.finish_stats().await;
    Ok(())
}

fn reasoning_fields(st: &State, o: &mut Obj, r: Option<&str>) {
    for f in st.reasoning_fields {
        o.opt_str(f, r);
    }
}

fn chat_full(
    st: &State,
    body: &Map<String, Value>,
    gen: &Generation,
    mut parser: AnyParser,
    rf: &jsonmode::Rf,
    created: u64,
    session_id: Option<&str>,
) -> Response<HttpBody> {
    let res = &gen.res;
    let mut p = parser.parse_full(&res.text);
    let mut warnings: Vec<String> = Vec::new();
    if p.calls.is_empty() {
        let (content, warns) = jsonmode::enforce(p.content.as_deref(), rf);
        p.content = content;
        warnings = warns;
    }
    let reasoning = if parser.include_reasoning() { p.reasoning } else { None };
    let mut o = Vec::with_capacity(1024 + res.text.len() * 2);
    let mut c = head(&mut o, &gen.id, "chat.completion", created, &st.model_name);
    {
        let ch = c.key("choices");
        ch.push(b'[');
        let mut x = Obj::new(ch);
        x.int("index", 0);
        {
            let m = x.key("message");
            let mut msg = Obj::new(m);
            msg.str("role", "assistant");
            msg.opt_str("content", p.content.as_deref());
            for k in ["refusal", "annotations", "audio", "function_call"] {
                msg.raw(k, b"null");
            }
            if !p.calls.is_empty() {
                let tc = msg.key("tool_calls");
                tc.push(b'[');
                for (i, (id, name, args)) in p.calls.iter().enumerate() {
                    if i > 0 {
                        tc.push(b',');
                    }
                    let mut t = Obj::new(tc);
                    t.str("id", id);
                    t.str("type", "function");
                    let f = t.key("function");
                    let mut fo = Obj::new(f);
                    fo.str("name", name);
                    fo.str("arguments", args);
                    fo.end();
                    t.end();
                }
                tc.push(b']');
            }
            reasoning_fields(st, &mut msg, reasoning.as_deref());
            msg.end();
        }
        match gen.params.gen.logprobs {
            Some(k) => {
                let as_ids = truthy(body.get("return_tokens_as_token_ids"));
                L::chat_logprobs(x.key("logprobs"), &res.ids, &res.logprobs, k, &st.tok, as_ids);
            }
            None => x.raw("logprobs", b"null"),
        }
        x.str("finish_reason", finish_with_calls(!p.calls.is_empty(), res.finish_reason.unwrap_or("stop")));
        stop_reason_json(x.key("stop_reason"), &res.stop_reason);
        let ret_ids = truthy(body.get("return_token_ids"));
        if ret_ids {
            ids_json(x.key("token_ids"), &res.ids);
        } else {
            x.raw("token_ids", b"null");
        }
        x.end();
        ch.push(b']');
    }
    c.raw("service_tier", b"null");
    c.raw("system_fingerprint", b"null");
    usage(
        c.key("usage"),
        res.prompt_tokens,
        res.completion_tokens,
        Some(res.cached_tokens),
        st.prompt_tokens_details,
        true,
        Some(res.reasoning_tokens),
        res.step_stats.as_ref(),
    );
    if let Err(e) = L::prompt_logprobs(c.key("prompt_logprobs"), res.prompt_logprobs.as_deref(), &gen.prompt, &st.tok) {
        return ApiError::new(500, &e, None).response();
    }
    if truthy(body.get("return_token_ids")) {
        ids_json(c.key("prompt_token_ids"), &gen.prompt);
    } else {
        c.raw("prompt_token_ids", b"null");
    }
    c.raw("kv_transfer_params", b"null");
    if let Some(id) = session_id {
        c.str("session_id", id);
    }
    if !warnings.is_empty() {
        let w = c.key("warnings");
        w.push(b'[');
        for (i, s) in warnings.iter().enumerate() {
            if i > 0 {
                w.push(b',');
            }
            pyjson::string(w, s);
        }
        w.push(b']');
    }
    c.end();
    json_response(200, o)
}

fn delta_json(st: &State, o: &mut Vec<u8>, d: Option<&Delta>) {
    let mut x = Obj::new(o);
    if let Some(d) = d {
        if let Some(c) = &d.content {
            x.str("content", c);
        }
        if !d.tool_calls.is_empty() {
            let tc = x.key("tool_calls");
            tc.push(b'[');
            for (i, t) in d.tool_calls.iter().enumerate() {
                if i > 0 {
                    tc.push(b',');
                }
                let mut to = Obj::new(tc);
                to.int("index", t.index);
                if let Some(id) = &t.id {
                    to.str("id", id);
                    to.str("type", "function");
                }
                let f = to.key("function");
                let mut fo = Obj::new(f);
                if let Some(n) = &t.name {
                    fo.str("name", n);
                }
                if let Some(a) = &t.arguments {
                    fo.str("arguments", a);
                }
                fo.end();
                to.end();
            }
            tc.push(b']');
        }
        if let Some(r) = &d.reasoning {
            for f in st.reasoning_fields {
                x.str(f, r);
            }
        }
    }
    x.end();
}

async fn chat_stream(
    st: &'static State,
    body: Map<String, Value>,
    mut gen: Generation,
    mut parser: AnyParser,
    mut guard: Option<guard::Guard>,
    rf: jsonmode::Rf,
    sse: Sse,
    mut pre: Option<Step>,
    session: Option<(String, bool, Vec<Value>)>,
    mut session_parser: Option<AnyParser>,
) {
    let created = now_secs();
    let so = body.get("stream_options").and_then(Value::as_object);
    let include_usage = so.is_some_and(|s| truthy(s.get("include_usage")));
    let continuous = include_usage && so.is_some_and(|s| truthy(s.get("continuous_usage_stats")));
    let ret_ids = truthy(body.get("return_token_ids"));
    let as_ids = truthy(body.get("return_tokens_as_token_ids"));
    let lp_k = gen.params.gen.logprobs;
    let mut first = true;
    let mut tools_streamed = false;
    let json_mode = rf.kind != "text";
    let mut held_content = String::new(); // JSON mode: content is withheld until the end, then extracted
    let mut committed = false;
    let r: Result<(), ApiError> = async {
        // the engine request is already started and its first frame is `pre` (the handler held the HTTP response back
        // for it, so a refusal arrives as the status); None = the engine finished without a token
        loop {
            // a client that goes away while nothing is being sent (prefill, held-back text) still cancels at once
            let step = match pre.take() {
                Some(s) => Some(s),
                None => tokio::select! {
                    biased;
                    _ = sse.0.closed() => return Ok(()),
                    s = gen.next() => s?,
                },
            };
            let Some(step) = step else { break };
            if !step.ids.is_empty() {
                if let Some((id, _, _)) = &session { st.sessions.as_ref().unwrap().ready(id); }
            }
            if first {
                first = false;
                let mut o = Vec::with_capacity(256);
                let mut c = head(&mut o, &gen.id, "chat.completion.chunk", created, &st.model_name);
                c.raw(
                    "choices",
                    b"[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]",
                );
                if ret_ids {
                    ids_json(c.key("prompt_token_ids"), &gen.prompt);
                }
                if let Some((id, _, _)) = &session { c.str("session_id", id); }
                if continuous {
                    usage(c.key("usage"), gen.res.prompt_tokens, 0, None, false, false, None, None);
                }
                c.end();
                if sse.json(o).await.is_err() {
                    return Ok(());
                }
            }
            let last = step.finish_reason.is_some();
            // the guard: the final text goes to the parser short of `finished`, so a held call stays held while the
            // guard reads it. Taken back, the reply goes on. Otherwise an empty final step lets the call out
            let step = match (last, guard.as_mut(), parser.glm_mut()) {
                (true, Some(g), Some(_)) => {
                    let pre = Step { text: step.text.clone(), ids: step.ids.clone(), logprobs: step.logprobs.clone(), ..Default::default() };
                    if chat_step(st, &gen, &mut parser, &pre, &sse, created, lp_k, ret_ids, as_ids, continuous,
                                 &mut tools_streamed, json_mode, &mut held_content, &rf)
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                    if guard::take_back(&mut gen, parser.glm_mut().unwrap(), g).await? {
                        continue;
                    }
                    Step { finish_reason: step.finish_reason, stop_reason: step.stop_reason, ..Default::default() }
                }
                _ => step,
            };
            if chat_step(st, &gen, &mut parser, &step, &sse, created, lp_k, ret_ids, as_ids, continuous,
                         &mut tools_streamed, json_mode, &mut held_content, &rf)
                .await
                .is_err()
            {
                return Ok(()); // client went away; dropping `gen` cancels the engine request
            }
            if !last && parser.call_closed() {
                // the call block is complete: end the generation here, whatever the model would write next
                let end = gen.end_now();
                if chat_step(st, &gen, &mut parser, &end, &sse, created, lp_k, ret_ids, as_ids, continuous,
                             &mut tools_streamed, json_mode, &mut held_content, &rf)
                    .await
                    .is_err()
                {
                    return Ok(());
                }
                break;
            }
        }
        gen.finish_stats().await;
        if let Some((id, made, append)) = &session {
            if let Some(p) = session_parser.as_mut() {
                let parsed = p.parse_full(&gen.res.text);
                let mut message = Map::new();
                message.insert("role".into(), Value::String("assistant".into()));
                message.insert("content".into(), parsed.content.map(Value::String).unwrap_or(Value::Null));
                if !parsed.calls.is_empty() {
                    message.insert("tool_calls".into(), Value::Array(parsed.calls.into_iter().map(|(id, name, arguments)|
                        serde_json::json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})).collect()));
                }
                st.sessions.as_ref().unwrap().finish(id, if *made { &[] } else { append }, Value::Object(message), gen.prompt.clone(), session_render(&body));
                committed = true;
            }
        }
        if include_usage {
            let res = &gen.res;
            let mut o = Vec::with_capacity(256);
            let mut c = head(&mut o, &gen.id, "chat.completion.chunk", created, &st.model_name);
            c.raw("choices", b"[]");
            usage(
                c.key("usage"),
                res.prompt_tokens,
                res.completion_tokens,
                Some(res.cached_tokens),
                st.prompt_tokens_details,
                false,
                Some(res.reasoning_tokens),
                res.step_stats.as_ref(),
            );
            c.end();
            if sse.json(o).await.is_err() {
                return Ok(());
            }
        }
        Ok(())
    }
    .await;
    if !committed {
        if let Some((id, made, _)) = &session {
            st.sessions.as_ref().unwrap().abort(id, *made);
        }
    }
    if let Err(e) = r {
        if sse.send(e.sse()).await.is_err() {
            return;
        }
    }
    if sse.0.is_closed() {
        log::info!("{}: client went away", gen.id);
        return;
    }
    let _ = sse.send(Bytes::from_static(b"data: [DONE]\n\n")).await;
}

#[allow(clippy::too_many_arguments)]
async fn chat_step(
    st: &State,
    gen: &Generation,
    parser: &mut AnyParser,
    step: &Step,
    sse: &Sse,
    created: u64,
    lp_k: Option<i64>,
    ret_ids: bool,
    as_ids: bool,
    continuous: bool,
    tools_streamed: &mut bool,
    json_mode: bool,
    held_content: &mut String,
    rf: &jsonmode::Rf,
) -> Result<(), ()> {
    let finished = step.finish_reason.is_some();
    let was_reasoning = parser.in_reasoning();
    let mut delta = parser.delta(&step.text, finished);
    let has_visible = delta.is_some();
    let first_call = !*tools_streamed && delta.as_ref().is_some_and(|d| !d.tool_calls.is_empty());
    if first_call {
        *tools_streamed = true;
        // a call ends JSON mode: the withheld text goes out ahead of it unextracted, as chat_full keeps it
        if let Some(d) = delta.as_mut().filter(|_| json_mode && !held_content.is_empty()) {
            d.content = Some(std::mem::take(held_content) + d.content.as_deref().unwrap_or(""));
        }
    }
    let mut warnings: Option<Vec<String>> = None;
    if json_mode && !*tools_streamed {
        // response_format JSON mode: content is withheld until the end, then extracted once
        if let Some(d) = &mut delta {
            if let Some(c) = d.content.take() {
                held_content.push_str(&c);
            }
            // an all-buffered step leaves nothing to stream; skip the chunk like the Python front end
            if d.reasoning.is_none() && d.tool_calls.is_empty() && !finished {
                delta = None;
            }
        }
        if finished {
            let (content, w): (Option<String>, Vec<String>) =
                jsonmode::enforce((!held_content.is_empty()).then_some(held_content.as_str()), rf);
            if let Some(c) = content {
                let d = delta.get_or_insert_with(crate::parser::Delta::default);
                d.content = Some(c);
            }
            if !w.is_empty() {
                warnings = Some(w);
            }
        }
    }
    let want_lp = lp_k.is_some()
        && !step.ids.is_empty()
        && (parser.include_reasoning() || has_visible || (!was_reasoning && !parser.in_reasoning()));
    if delta.is_none() && !finished && !want_lp && !ret_ids {
        return Ok(());
    }
    let mut o = Vec::with_capacity(256 + step.text.len() * 2);
    let mut c = head(&mut o, &gen.id, "chat.completion.chunk", created, &st.model_name);
    {
        let ch = c.key("choices");
        ch.push(b'[');
        let mut x = Obj::new(ch);
        x.int("index", 0);
        delta_json(st, x.key("delta"), delta.as_ref());
        if want_lp {
            L::chat_logprobs(x.key("logprobs"), &step.ids, &step.logprobs, lp_k.unwrap(), &st.tok, as_ids);
        } else {
            x.raw("logprobs", b"null");
        }
        match step.finish_reason {
            Some(fr) => x.str("finish_reason", finish_with_calls(*tools_streamed, fr)),
            None => x.raw("finish_reason", b"null"),
        }
        if ret_ids {
            ids_json(x.key("token_ids"), &step.ids);
        } else {
            x.raw("token_ids", b"null");
        }
        if finished {
            stop_reason_json(x.key("stop_reason"), &step.stop_reason);
        }
        if let Some(ws) = &warnings {
            let w = x.key("warnings");
            w.push(b'[');
            for (i, s) in ws.iter().enumerate() {
                if i > 0 {
                    w.push(b',');
                }
                pyjson::string(w, s);
            }
            w.push(b']');
        }
        x.end();
        ch.push(b']');
    }
    if continuous {
        usage(c.key("usage"), gen.res.prompt_tokens, gen.res.completion_tokens, None, false, false, None, None);
    }
    c.end();
    sse.json(o).await
}

// ---- /v1/completions ---------------------------------------------------------------------------------------------

async fn prompt_ids(st: &'static State, body: &Map<String, Value>) -> Result<Vec<u32>, ApiError> {
    let mut p = body.get("prompt");
    if let Some(Value::Array(a)) = p {
        if a.len() == 1 && (a[0].is_string() || a[0].is_array()) {
            p = Some(&a[0]); // a batch of one
        }
    }
    match p {
        Some(Value::String(s)) => {
            let add_special = body.get("add_special_tokens").is_none_or(|v| truthy(Some(v)));
            st.tok.aencode(s.clone(), add_special).await.map_err(|e| ApiError::new(500, &e, None))
        }
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|i| i.is_i64() || i.is_u64()) => {
            let mut ids = Vec::with_capacity(a.len());
            for i in a {
                match i.as_i64() {
                    Some(i) if i >= 0 && (i as u64) < st.tok.vocab_size as u64 => ids.push(i as u32),
                    _ => {
                        return Err(ApiError::bad("prompt contains a token id out of vocabulary range", Some("prompt")))
                    }
                }
            }
            Ok(ids)
        }
        Some(Value::Array(a)) if a.len() > 1 => Err(ApiError::bad(
            "batched prompts are not supported by the gr8 front end; send one prompt per request",
            Some("prompt"),
        )),
        _ => Err(ApiError::bad("`prompt` must be a string or a non-empty list of token ids", Some("prompt"))),
    }
}

async fn completions(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let (body, raw) = match read_json_raw(req).await {
        Ok(b) => b,
        Err(e) => return e.response(),
    };
    let prep = async {
        st.check_model(&body)?;
        let admit = st.require_engine().await?;
        for k in ["echo", "suffix"] {
            if truthy(body.get(k)) {
                return Err(ApiError::bad(format!("`{k}` is not supported by the gr8 front end"), Some(k)));
            }
        }
        thinking::check_response_format(body.get("response_format"))?;
        let prompt = prompt_ids(st, &body).await?;
        let mut params = sampling::build(
            &body,
            &raw,
            prompt.len(),
            st.max_model_len(),
            &st.tok.eos_ids,
            st.tok.vocab_size,
            &st.tok.gen_defaults,
            &st.penalties,
            st.boost.as_ref(),
            st.sequence.as_ref(),
            Some(16),
            st.clamp_max_tokens,
            st.max_logprobs(),
            false,
        )?;
        (params.gen.steering_profile, params.gen.steering_scale) = sampling::steering(&body, st.steering().as_ref())?;
        check_penalties(st, &prompt, &mut params.gen)?;
        Ok((prompt, params, admit))
    };
    let (prompt, params, admit) = match prep.await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let rid = new_id("cmpl");
    let skip_special = body.get("skip_special_tokens").is_none_or(|v| truthy(Some(v)));
    let stream = truthy(body.get("stream"));
    let mut gen = Generation::new(&st.tok, rid, prompt, params, skip_special, !stream);
    gen.admit = Some(admit);
    if truthy(body.get("return_step_stats")) {
        gen.want_step_stats();
    }
    if stream {
        // the busy guard's refusal and any error before the first streamed event must be an HTTP status (see chat)
        if let Err(e) = gen.start(&st.engine) {
            return e.response();
        }
        let pre = match gen.next().await {
            Ok(p) => p,
            Err(e) => return e.response(),
        };
        let (sse, resp) = Sse::open();
        tokio::spawn(async move { completions_stream(st, body, gen, sse, pre).await });
        return resp;
    }
    let created = now_secs();
    if let Err(e) = run_to_end(st, &mut gen, None, None).await {
        return e.response();
    }
    completions_full(st, &body, &gen, created)
}

fn completions_full(st: &State, body: &Map<String, Value>, gen: &Generation, created: u64) -> Response<HttpBody> {
    let res: &Res = &gen.res;
    let ret_ids = truthy(body.get("return_token_ids"));
    let mut o = Vec::with_capacity(1024 + res.text.len() * 2);
    let mut c = head(&mut o, &gen.id, "text_completion", created, &st.model_name);
    {
        let ch = c.key("choices");
        ch.push(b'[');
        let mut x = Obj::new(ch);
        x.int("index", 0);
        x.str("text", &res.text);
        match gen.params.gen.logprobs {
            Some(k) => {
                let as_ids = truthy(body.get("return_tokens_as_token_ids"));
                L::completion_logprobs(x.key("logprobs"), &res.ids, &res.logprobs, k, &st.tok, as_ids, 0);
            }
            None => x.raw("logprobs", b"null"),
        }
        x.opt_str("finish_reason", res.finish_reason);
        stop_reason_json(x.key("stop_reason"), &res.stop_reason);
        if ret_ids {
            ids_json(x.key("token_ids"), &res.ids);
        } else {
            x.raw("token_ids", b"null");
        }
        if let Err(e) =
            L::prompt_logprobs(x.key("prompt_logprobs"), res.prompt_logprobs.as_deref(), &gen.prompt, &st.tok)
        {
            return ApiError::new(500, &e, None).response();
        }
        if ret_ids {
            ids_json(x.key("prompt_token_ids"), &gen.prompt);
        } else {
            x.raw("prompt_token_ids", b"null");
        }
        x.end();
        ch.push(b']');
    }
    c.raw("service_tier", b"null");
    c.raw("system_fingerprint", b"null");
    usage(
        c.key("usage"),
        res.prompt_tokens,
        res.completion_tokens,
        Some(res.cached_tokens),
        st.prompt_tokens_details,
        true,
        None,
        res.step_stats.as_ref(),
    );
    c.raw("kv_transfer_params", b"null");
    c.end();
    json_response(200, o)
}

async fn completions_stream(
    st: &'static State,
    body: Map<String, Value>,
    mut gen: Generation,
    sse: Sse,
    mut pre: Option<Step>,
) {
    let created = now_secs();
    let so = body.get("stream_options").and_then(Value::as_object);
    let include_usage = so.is_some_and(|s| truthy(s.get("include_usage")));
    let continuous = include_usage && so.is_some_and(|s| truthy(s.get("continuous_usage_stats")));
    let as_ids = truthy(body.get("return_tokens_as_token_ids"));
    let ret_ids = truthy(body.get("return_token_ids"));
    let lp_k = gen.params.gen.logprobs;
    let (mut offset, mut first) = (0usize, true);
    let r: Result<(), ApiError> = async {
        // the engine request is already started and its first frame is `pre` (see chat_stream)
        loop {
            // a client that goes away while nothing is being sent (prefill, held-back text) still cancels at once
            let step = match pre.take() {
                Some(s) => Some(s),
                None => tokio::select! {
                    biased;
                    _ = sse.0.closed() => return Ok(()),
                    s = gen.next() => s?,
                },
            };
            let Some(step) = step else { break };
            let finished = step.finish_reason.is_some();
            let want_lp = lp_k.is_some() && !step.ids.is_empty();
            if step.text.is_empty() && !finished && !want_lp {
                continue;
            }
            let mut o = Vec::with_capacity(256 + step.text.len() * 2);
            let mut c = head(&mut o, &gen.id, "text_completion", created, &st.model_name);
            {
                let ch = c.key("choices");
                ch.push(b'[');
                let mut x = Obj::new(ch);
                x.int("index", 0);
                x.str("text", &step.text);
                if want_lp {
                    offset = L::completion_logprobs(
                        x.key("logprobs"),
                        &step.ids,
                        &step.logprobs,
                        lp_k.unwrap(),
                        &st.tok,
                        as_ids,
                        offset,
                    );
                } else {
                    x.raw("logprobs", b"null");
                }
                x.opt_str("finish_reason", step.finish_reason);
                stop_reason_json(x.key("stop_reason"), &step.stop_reason);
                if ret_ids {
                    ids_json(x.key("token_ids"), &step.ids);
                    if first {
                        ids_json(x.key("prompt_token_ids"), &gen.prompt);
                    }
                }
                if first && gen.res.prompt_logprobs.is_some() {
                    L::prompt_logprobs(
                        x.key("prompt_logprobs"),
                        gen.res.prompt_logprobs.as_deref(),
                        &gen.prompt,
                        &st.tok,
                    )
                    .map_err(|e| ApiError::new(500, &e, None))?;
                }
                x.end();
                ch.push(b']');
            }
            first = false;
            if continuous {
                usage(c.key("usage"), gen.res.prompt_tokens, gen.res.completion_tokens, None, false, false, None, None);
            }
            c.end();
            if sse.json(o).await.is_err() {
                return Ok(());
            }
        }
        gen.finish_stats().await;
        if include_usage {
            let res = &gen.res;
            let mut o = Vec::with_capacity(256);
            let mut c = head(&mut o, &gen.id, "text_completion", created, &st.model_name);
            c.raw("choices", b"[]");
            usage(
                c.key("usage"),
                res.prompt_tokens,
                res.completion_tokens,
                Some(res.cached_tokens),
                st.prompt_tokens_details,
                false,
                None,
                res.step_stats.as_ref(),
            );
            c.end();
            if sse.json(o).await.is_err() {
                return Ok(());
            }
        }
        Ok(())
    }
    .await;
    if let Err(e) = r {
        if sse.send(e.sse()).await.is_err() {
            return;
        }
    }
    if sse.0.is_closed() {
        log::info!("{}: client went away", gen.id);
        return;
    }
    let _ = sse.send(Bytes::from_static(b"data: [DONE]\n\n")).await;
}

// ---- /v1/embeddings ----------------------------------------------------------------------------------------------

fn parse_token_id_list(a: &[Value], vocab_size: usize) -> Result<Vec<u32>, ApiError> {
    if a.is_empty() {
        return Err(ApiError::bad("`input` token id list must not be empty", Some("input")));
    }
    let mut ids = Vec::with_capacity(a.len());
    for v in a {
        match v.as_i64() {
            Some(i) if i >= 0 && (i as u64) < vocab_size as u64 => ids.push(i as u32),
            _ => return Err(ApiError::bad("`input` contains a token id out of vocabulary range", Some("input"))),
        }
    }
    Ok(ids)
}

async fn embed_inputs(
    st: &'static State,
    body: &Map<String, Value>,
) -> Result<Vec<(Vec<u32>, std::sync::Arc<Vec<crate::vision::Span>>)>, ApiError> {
    let empty_spans = std::sync::Arc::new(Vec::new());
    if let Some(inp) = body.get("input") {
        let add_special = body.get("add_special_tokens").is_none_or(|v| truthy(Some(v)));
        return match inp {
            Value::String(s) => {
                let ids = st.tok.aencode(s.clone(), add_special).await.map_err(|e| ApiError::new(500, &e, None))?;
                Ok(vec![(ids, empty_spans)])
            }
            Value::Array(a) if a.is_empty() => {
                Err(ApiError::bad("`input` must not be empty", Some("input")))
            }
            Value::Array(a) if a.iter().all(Value::is_string) => {
                let mut out = Vec::with_capacity(a.len());
                for v in a {
                    let s = v.as_str().unwrap().to_string();
                    let ids = st.tok.aencode(s, add_special).await.map_err(|e| ApiError::new(500, &e, None))?;
                    out.push((ids, empty_spans.clone()));
                }
                Ok(out)
            }
            Value::Array(a) if a.iter().all(|v| v.is_i64() || v.is_u64()) => {
                Ok(vec![(parse_token_id_list(a, st.tok.vocab_size)?, empty_spans)])
            }
            Value::Array(a) if a.iter().all(Value::is_array) => {
                let mut out = Vec::with_capacity(a.len());
                for v in a {
                    out.push((parse_token_id_list(v.as_array().unwrap(), st.tok.vocab_size)?, empty_spans.clone()));
                }
                Ok(out)
            }
            _ => Err(ApiError::bad(
                "`input` must be a string, a non-empty list of strings, a list of token ids, or a list of token id lists",
                Some("input"),
            )),
        };
    }
    if let Some(msgs) = body.get("messages") {
        let agp = body.get("add_generation_prompt").cloned().unwrap_or(Value::Bool(true));
        let cfm = body.get("continue_final_message").cloned().unwrap_or(Value::Bool(false));
        let (text, images) = if st.dialect == Dialect::Ds41 {
            let (agp_b, cfm_b) = dialect::ds_gen_flags(body)?;
            dialect::ds_prompt(Some(msgs), None, false, st.ds_effort, agp_b, cfm_b)?
        } else {
            let kw = build_template_kwargs(body.get("chat_template_kwargs"), agp, cfm, None, None)?;
            if crate::template::has_images(msgs) {
                st.tpl().render_images(Some(msgs), None, kw)?
            } else {
                (st.tpl().render(Some(msgs), None, kw)?, Vec::new())
            }
        };
        let add_special = st.dialect != Dialect::Ds41 && truthy(body.get("add_special_tokens"));
        let ids = st.tok.aencode(text, add_special).await.map_err(|e| ApiError::new(500, &e, None))?;
        if images.is_empty() {
            return Ok(vec![(ids, empty_spans)]);
        }
        let model = image_model(st);
        let (ids, spans, _) = with_images(st, model, &images, &ids).await?;
        return Ok(vec![(ids, std::sync::Arc::new(spans))]);
    }
    Err(ApiError::bad("`input` or `messages` is required", Some("input")))
}

async fn collect_embed_stream(
    mut stream: crate::engine::Stream,
    prompt_len: usize,
) -> Result<(Vec<f32>, usize), ApiError> {
    let mut got: Option<crate::wire::EmbeddingFrame> = None;
    loop {
        match stream.next().await {
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Embedding, bytes)) => {
                let ef: crate::wire::EmbeddingFrame = serde_json::from_slice(&bytes)
                    .map_err(|e| ApiError::new(500, &format!("bad embedding frame: {e}"), None))?;
                got = Some(ef);
            }
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                let fin: crate::wire::Finish = serde_json::from_slice(&bytes)
                    .map_err(|e| ApiError::new(500, &format!("bad finish frame: {e}"), None))?;
                if fin.reason == "error" {
                    let msg = fin.message.unwrap_or_else(|| "engine error".into());
                    return Err(ApiError {
                        status: fin.status.unwrap_or(500),
                        message: msg,
                        param: None,
                        retry_after: fin.retry_after,
                    });
                }
                if fin.reason != "stop" {
                    return Err(ApiError::new(500, &format!("embedding finished with reason {}", fin.reason), None));
                }
                break;
            }
            Some(crate::engine::Msg::Frame(_, _)) => {}
            Some(crate::engine::Msg::Lost(msg)) => return Err(ApiError::new(500, msg, None)),
            None => return Err(ApiError::new(500, "engine stream closed before finish", None)),
        }
    }
    let ef = got.ok_or_else(|| ApiError::new(500, "engine finished without an embedding frame", None))?;
    Ok((ef.embedding, ef.prompt_tokens.unwrap_or(prompt_len)))
}

async fn embeddings(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let r = async {
        let body = read_json(req).await?;
        st.check_model(&body)?;
        let _admit = st.require_engine().await?;
        if !st.engine.embeddings() {
            return Err(ApiError::bad("this engine does not support /v1/embeddings", None));
        }
        let as_base64 = match body.get("encoding_format") {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) if s == "float" => false,
            Some(Value::String(s)) if s == "base64" => true,
            _ => {
                return Err(ApiError::bad(
                    "`encoding_format` must be \"float\" or \"base64\"",
                    Some("encoding_format"),
                ));
            }
        };
        let dimensions = match body.get("dimensions") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let d = v
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .filter(|&d| d > 0)
                    .ok_or_else(|| ApiError::bad("`dimensions` must be a positive integer", Some("dimensions")))?;
                if let Some(max_d) = st.engine.embedding_dim() {
                    if d > max_d {
                        return Err(ApiError::bad(
                            format!("`dimensions` ({d}) exceeds model embedding_dim ({max_d})"),
                            Some("dimensions"),
                        ));
                    }
                }
                Some(d)
            }
        };
        let normalize = match body.get("normalize") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            _ => return Err(ApiError::bad("`normalize` must be a boolean", Some("normalize"))),
        };
        let items = embed_inputs(st, &body).await?;
        let max_len = st.max_model_len() as usize;
        for (ids, _) in &items {
            if ids.is_empty() {
                return Err(ApiError::bad("input tokenized to zero tokens", Some("input")));
            }
            if max_len > 0 && ids.len() > max_len {
                return Err(ApiError::bad(
                    format!("input length {} exceeds max_model_len {max_len}", ids.len()),
                    Some("input"),
                ));
            }
        }
        let n = items.len();
        let (vectors, total_prompt_tokens) = if n == 1 {
            let (prompt, images) = items.into_iter().next().unwrap();
            let prompt_len = prompt.len();
            let p = crate::wire::EmbedParams { dimensions, normalize, images };
            let stream = st.engine.embed(new_id("emb"), &prompt, &p).map_err(|e| ApiError::new(503, &e.0, None))?;
            let (vec, toks) = collect_embed_stream(stream, prompt_len).await?;
            (vec![vec], toks)
        } else {
            // Enqueue all embed frames before awaiting any response so the engine's dynamic batcher receives the
            // full array burst together over one vectored socket write.
            let mut dispatched: Vec<(crate::engine::Stream, usize)> = Vec::with_capacity(n);
            for (prompt, images) in items {
                let prompt_len = prompt.len();
                let p = crate::wire::EmbedParams { dimensions, normalize, images };
                let stream = st.engine.embed(new_id("emb"), &prompt, &p).map_err(|e| ApiError::new(503, &e.0, None))?;
                dispatched.push((stream, prompt_len));
            }
            let mut set = tokio::task::JoinSet::new();
            for (idx, (stream, prompt_len)) in dispatched.into_iter().enumerate() {
                set.spawn(async move { (idx, collect_embed_stream(stream, prompt_len).await) });
            }
            let mut ordered: Vec<Option<Vec<f32>>> = vec![None; n];
            let mut total_prompt_tokens = 0usize;
            while let Some(joined) = set.join_next().await {
                let (idx, res) = joined.map_err(|e| ApiError::new(500, &format!("embed task failed: {e}"), None))?;
                let (vec, toks) = res?;
                total_prompt_tokens += toks;
                ordered[idx] = Some(vec);
            }
            (ordered.into_iter().map(|v| v.unwrap()).collect(), total_prompt_tokens)
        };
        Ok((vectors, total_prompt_tokens, as_base64))
    };
    let (vectors, total_prompt_tokens, as_base64) = match r.await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let mut o = Vec::with_capacity(256 + vectors.iter().map(|v| v.len() * 12).sum::<usize>());
    let mut c = Obj::new(&mut o);
    c.str("id", &new_id("embd"));
    c.str("object", "list");
    {
        let d = c.key("data");
        d.push(b'[');
        for (i, vec) in vectors.iter().enumerate() {
            if i > 0 {
                d.push(b',');
            }
            let mut item = Obj::new(d);
            item.int("index", i);
            item.str("object", "embedding");
            if as_base64 {
                let raw: Vec<u8> = vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                item.str("embedding", &crate::vision::b64_encode(&raw));
            } else {
                let emb = item.key("embedding");
                emb.push(b'[');
                for (j, &x) in vec.iter().enumerate() {
                    if j > 0 {
                        emb.push(b',');
                    }
                    pyjson::float(emb, x as f64);
                }
                emb.push(b']');
            }
            item.end();
        }
        d.push(b']');
    }
    c.str("model", &st.model_name);
    {
        let mut u = Obj::new(c.key("usage"));
        u.int("prompt_tokens", total_prompt_tokens);
        u.int("total_tokens", total_prompt_tokens);
        u.end();
    }
    c.end();
    json_response(200, o)
}

// ---- /v1/audio/speech and /v1/audio/voices -----------------------------------------------------------------------

fn parse_codes_array(v: &Value, num_codebooks: usize, param: &str) -> Result<Vec<i32>, ApiError> {
    let arr = v.as_array().ok_or_else(|| ApiError::bad(format!("`{param}` must be an array of code ints"), Some(param)))?;
    if arr.is_empty() {
        return Err(ApiError::bad(format!("`{param}` must not be empty"), Some(param)));
    }
    let codes = if arr[0].is_array() {
        // Codebook-major 2D array `[num_codebooks][frames]` -> frame-major `[frames * num_codebooks]`.
        if arr.len() != num_codebooks {
            return Err(ApiError::bad(
                format!("`{param}` 2D codes must have {num_codebooks} codebook rows, got {}", arr.len()),
                Some(param),
            ));
        }
        let mut rows_2d: Vec<Vec<i32>> = Vec::with_capacity(num_codebooks);
        let mut n_frames: Option<usize> = None;
        for row in arr {
            let r = row
                .as_array()
                .ok_or_else(|| ApiError::bad(format!("`{param}` rows must be arrays of ints"), Some(param)))?;
            if r.is_empty() {
                return Err(ApiError::bad(format!("`{param}` must contain at least 1 frame"), Some(param)));
            }
            if let Some(prev) = n_frames {
                if r.len() != prev {
                    return Err(ApiError::bad(
                        format!("`{param}` codebook rows have mismatched frame counts ({prev} vs {})", r.len()),
                        Some(param),
                    ));
                }
            } else {
                n_frames = Some(r.len());
            }
            let mut vals = Vec::with_capacity(r.len());
            for x in r {
                let i = x
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| ApiError::bad(format!("`{param}` must contain integers"), Some(param)))?;
                vals.push(i);
            }
            rows_2d.push(vals);
        }
        let frames = n_frames.unwrap_or(0);
        let mut flat = Vec::with_capacity(frames * num_codebooks);
        for f in 0..frames {
            for c in 0..num_codebooks {
                flat.push(rows_2d[c][f]);
            }
        }
        flat
    } else {
        // Flat frame-major array `[frames * num_codebooks]`.
        let mut flat = Vec::with_capacity(arr.len());
        for x in arr {
            let i = x
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| ApiError::bad(format!("`{param}` must contain integers"), Some(param)))?;
            flat.push(i);
        }
        flat
    };
    crate::tts::check_codes(&codes, num_codebooks, param).map_err(|e| ApiError::bad(e, Some(param)))?;
    Ok(codes)
}

async fn decode_and_encode_wav_b64(
    st: &'static State,
    audio_b64: &str,
    param: &'static str,
) -> Result<Vec<i32>, ApiError> {
    let trimmed = audio_b64.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad(format!("`{param}` must not be empty"), Some(param)));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") || trimmed.starts_with("file://") {
        return Err(ApiError::bad(
            "URL references are not supported; pass base64-encoded WAV bytes in `audio`",
            Some(param),
        ));
    }
    let wav_bytes = crate::vision::b64_decode(trimmed)
        .map_err(|e| ApiError::bad(format!("invalid base64 in `{param}`: {}", e.0), Some(param)))?;
    let f32_pcm = tokio::task::spawn_blocking(move || crate::tts::decode_wav_to_f32_44100(&wav_bytes))
        .await
        .map_err(|e| ApiError::new(500, &format!("audio decode task failed: {e}"), None))?
        .map_err(|e| ApiError::bad(e, Some(param)))?;
    let pcm_b64 = crate::tts::f32_to_le_b64(&f32_pcm);
    encode_audio_via_engine(st, &pcm_b64).await
}

async fn encode_audio_via_engine(st: &'static State, pcm_b64: &str) -> Result<Vec<i32>, ApiError> {
    let num_codebooks = st.engine.codebooks();
    let mut stream = st
        .engine
        .encode_audio(new_id("enc"), pcm_b64)
        .map_err(|e| ApiError::new(503, &e.0, None))?;
    let mut got: Option<crate::wire::CodesFrame> = None;
    loop {
        match stream.next().await {
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Codes, bytes)) => {
                let cf: crate::wire::CodesFrame = serde_json::from_slice(&bytes)
                    .map_err(|e| ApiError::new(500, &format!("bad codes frame: {e}"), None))?;
                got = Some(cf);
            }
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                let fin: crate::wire::Finish = serde_json::from_slice(&bytes)
                    .map_err(|e| ApiError::new(500, &format!("bad finish frame: {e}"), None))?;
                if fin.reason == "error" {
                    let msg = fin.message.unwrap_or_else(|| "engine error".into());
                    return Err(ApiError {
                        status: fin.status.unwrap_or(500),
                        message: msg,
                        param: None,
                        retry_after: fin.retry_after,
                    });
                }
                if fin.reason != "stop" {
                    return Err(ApiError::new(
                        500,
                        &format!("encode_audio finished with reason {}", fin.reason),
                        None,
                    ));
                }
                break;
            }
            Some(crate::engine::Msg::Frame(_, _)) => {}
            Some(crate::engine::Msg::Lost(msg)) => return Err(ApiError::new(500, msg, None)),
            None => return Err(ApiError::new(500, "engine stream closed before finish", None)),
        }
    }
    let cf = got.ok_or_else(|| ApiError::new(500, "engine finished without a codes frame", None))?;
    let n_frames = crate::tts::check_codes(&cf.codes, num_codebooks, "codes")
        .map_err(|e| ApiError::new(500, &format!("engine returned invalid codes: {e}"), None))?;
    if let Some(declared) = cf.frames {
        if declared != n_frames {
            return Err(ApiError::new(
                500,
                &format!("engine codes frame count mismatch: declared {declared}, got {n_frames}"),
                None,
            ));
        }
    }
    Ok(cf.codes)
}

fn build_chunk_rows_fitting_history(
    st: &'static State,
    chunk_text: &str,
    refs: &[crate::tts::ReferenceItem],
    history: &crate::tts::Drama3History,
    max_new_tokens: u64,
) -> Result<Vec<i32>, ApiError> {
    let num_codebooks = st.engine.codebooks();
    let cap = st.max_model_len() as usize;
    let max_prompt_rows = if cap > 0 {
        let budget = cap.saturating_sub(max_new_tokens as usize);
        budget.min(crate::tts::DRAMA3_MAX_PROMPT_ROWS)
    } else {
        crate::tts::DRAMA3_MAX_PROMPT_ROWS
    };
    if max_prompt_rows == 0 {
        return Err(ApiError::bad(
            format!("`max_new_tokens` ({max_new_tokens}) leaves no room in max_model_len ({cap})"),
            Some("max_new_tokens"),
        ));
    }
    let mut last_err = String::new();
    for cand in history.candidates() {
        match crate::tts::build_drama3_prompt_rows(
            chunk_text,
            st.tok.tk,
            refs,
            &cand,
            num_codebooks,
            max_prompt_rows,
        ) {
            Ok((rows, _)) => return Ok(rows),
            Err(e) => last_err = e,
        }
    }
    Err(ApiError::bad(last_err, Some("input")))
}

async fn audio_speech(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let prepared = async {
        let body = read_json(req).await?;
        st.check_model(&body)?;
        let admit = st.require_engine().await?;
        if !st.engine.speech() {
            return Err(ApiError::bad("this engine does not support /v1/audio/speech", None));
        }

        // `input`
        let input = match body.get("input") {
            Some(Value::String(s)) => s.clone(),
            _ => return Err(ApiError::bad("`input` must be a non-empty string", Some("input"))),
        };
        crate::tts::validate_drama3_text(&input, "input").map_err(|e| ApiError::bad(e, Some("input")))?;

        // `speed` (only 1.0 supported)
        if let Some(v) = body.get("speed") {
            if !v.is_null() {
                let spd = v
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| ApiError::bad("`speed` must be a number", Some("speed")))?;
                if (spd - 1.0).abs() > 1e-6 {
                    return Err(ApiError::bad("`speed` other than 1 is not supported", Some("speed")));
                }
            }
        }

        // `response_format`: "pcm" (default, streamed) or "wav" (buffered RIFF/WAVE)
        let as_wav = match body.get("response_format") {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) if s == "pcm" => false,
            Some(Value::String(s)) if s == "wav" => true,
            _ => {
                return Err(ApiError::bad(
                    "`response_format` must be \"pcm\" or \"wav\"",
                    Some("response_format"),
                ));
            }
        };

        // Sampling parameters (fish-speech defaults: 0.7 / 0.7 / 30, 600 frames/chunk)
        let temperature = match body.get("temperature") {
            None | Some(Value::Null) => 0.7,
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| ApiError::bad("`temperature` must be a finite number >= 0", Some("temperature")))?,
        };
        let top_p = match body.get("top_p") {
            None | Some(Value::Null) => 0.7,
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
                .ok_or_else(|| ApiError::bad("`top_p` must be a finite number in (0, 1]", Some("top_p")))?,
        };
        let top_k = match body.get("top_k") {
            None | Some(Value::Null) => 30i64,
            Some(v) => v
                .as_i64()
                .filter(|&k| k >= 0)
                .ok_or_else(|| ApiError::bad("`top_k` must be an integer >= 0", Some("top_k")))?,
        };
        let max_new_tokens = match body.get("max_new_tokens") {
            None | Some(Value::Null) => crate::tts::DRAMA3_CHUNK_MAX_NEW_TOKENS,
            Some(v) => v
                .as_u64()
                .filter(|&n| n >= 1)
                .ok_or_else(|| ApiError::bad("`max_new_tokens` must be an integer >= 1", Some("max_new_tokens")))?,
        };
        let seed = match body.get("seed") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_i64().ok_or_else(|| ApiError::bad("`seed` must be an integer", Some("seed")))?,
            ),
        };

        let num_codebooks = st.engine.codebooks();
        let mut refs: Vec<crate::tts::ReferenceItem> = Vec::new();

        // `voice`: "default" (no stored reference) or an uploaded voice name; anything else -> 400
        let voice = match body.get("voice") {
            None | Some(Value::Null) => "default",
            Some(Value::String(s)) => s.as_str(),
            _ => return Err(ApiError::bad("`voice` must be a string", Some("voice"))),
        };
        if voice != "default" {
            crate::tts::validate_voice_name(voice).map_err(|e| ApiError::bad(e, Some("voice")))?;
            let rec = crate::tts::load_voice(&st.voices_dir, voice)
                .map_err(|e| ApiError::new(500, &e, None))?
                .ok_or_else(|| {
                    ApiError::bad(
                        format!(
                            "unknown voice {voice:?}; use \"default\" or upload a voice via POST /v1/audio/voices"
                        ),
                        Some("voice"),
                    )
                })?;
            refs.push(crate::tts::ReferenceItem { text: rec.text, codes: rec.codes });
        }

        // `references`: [{"audio": "<base64 WAV>", "text": "..."}] (no URL / path fetching)
        if let Some(v) = body.get("references") {
            if !v.is_null() {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ApiError::bad("`references` must be a list of objects", Some("references")))?;
                for item in arr {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| ApiError::bad("each reference must be an object", Some("references")))?;
                    if obj.contains_key("audio_path") || obj.contains_key("url") {
                        return Err(ApiError::bad(
                            "URL and path references are not supported; provide base64 WAV in `audio`",
                            Some("references"),
                        ));
                    }
                    let text = obj
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ApiError::bad("reference missing `text` string", Some("references")))?;
                    crate::tts::validate_drama3_text(text, "reference")
                        .map_err(|e| ApiError::bad(e, Some("references")))?;
                    let audio_b64 = obj
                        .get("audio")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ApiError::bad("reference missing base64 WAV `audio`", Some("references")))?;
                    let codes = decode_and_encode_wav_b64(st, audio_b64, "references").await?;
                    refs.push(crate::tts::ReferenceItem { text: text.to_string(), codes });
                }
            }
        }

        // `vq_codes`: pre-encoded reference codes (either [{"text", "codes"}] or raw [10, F] with reference_text)
        if let Some(v) = body.get("vq_codes") {
            if !v.is_null() {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ApiError::bad("`vq_codes` must be an array", Some("vq_codes")))?;
                if !arr.is_empty() && arr[0].is_object() {
                    for item in arr {
                        let obj = item
                            .as_object()
                            .ok_or_else(|| ApiError::bad("each `vq_codes` item must be an object", Some("vq_codes")))?;
                        let text = obj
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| ApiError::bad("`vq_codes` item missing `text`", Some("vq_codes")))?;
                        crate::tts::validate_drama3_text(text, "vq_codes")
                            .map_err(|e| ApiError::bad(e, Some("vq_codes")))?;
                        let cval = obj
                            .get("codes")
                            .ok_or_else(|| ApiError::bad("`vq_codes` item missing `codes`", Some("vq_codes")))?;
                        let codes = parse_codes_array(cval, num_codebooks, "vq_codes")?;
                        refs.push(crate::tts::ReferenceItem { text: text.to_string(), codes });
                    }
                } else {
                    let text = body
                        .get("reference_text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            ApiError::bad(
                                "raw `vq_codes` requires `reference_text` (or pass [{\"text\", \"codes\"}])",
                                Some("vq_codes"),
                            )
                        })?;
                    crate::tts::validate_drama3_text(text, "reference_text")
                        .map_err(|e| ApiError::bad(e, Some("reference_text")))?;
                    let codes = parse_codes_array(v, num_codebooks, "vq_codes")?;
                    refs.push(crate::tts::ReferenceItem { text: text.to_string(), codes });
                }
            }
        }

        // `previous_takes`: optional history turns [{"text", "codes" | "audio"}]
        let mut history = crate::tts::Drama3History::new(crate::tts::DRAMA3_HISTORY_RECENT_TURNS);
        if let Some(v) = body.get("previous_takes") {
            if !v.is_null() {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ApiError::bad("`previous_takes` must be a list", Some("previous_takes")))?;
                for item in arr {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| ApiError::bad("each previous take must be an object", Some("previous_takes")))?;
                    if obj.contains_key("audio_path") || obj.contains_key("url") {
                        return Err(ApiError::bad(
                            "URL and path audio are not supported in `previous_takes`",
                            Some("previous_takes"),
                        ));
                    }
                    let text = obj
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| ApiError::bad("previous take missing `text`", Some("previous_takes")))?;
                    crate::tts::validate_drama3_text(text, "previous_takes")
                        .map_err(|e| ApiError::bad(e, Some("previous_takes")))?;
                    let codes = if let Some(cval) = obj.get("codes") {
                        parse_codes_array(cval, num_codebooks, "previous_takes")?
                    } else if let Some(ab64) = obj.get("audio").and_then(Value::as_str) {
                        decode_and_encode_wav_b64(st, ab64, "previous_takes").await?
                    } else {
                        return Err(ApiError::bad(
                            "previous take needs `codes` or base64 WAV `audio`",
                            Some("previous_takes"),
                        ));
                    };
                    history.push(text.to_string(), codes);
                }
            }
        }

        let chunks = crate::tts::split_drama3_text(
            &input,
            crate::tts::DRAMA3_CHUNK_BYTES,
            crate::tts::DRAMA3_CHUNK_MAX_SPEAKERS,
        );
        if chunks.is_empty() {
            return Err(ApiError::bad("`input` must not be empty", Some("input")));
        }

        let need_codes = chunks.len() > 1;
        let emit = if need_codes { crate::wire::SpeechEmit::Both } else { crate::wire::SpeechEmit::Pcm };
        let params = crate::wire::SpeechParams { max_frames: max_new_tokens, temperature, top_p, top_k, seed, emit };

        // Validate & build chunk 0 rows upfront before starting any streaming HTTP response.
        let first_rows = build_chunk_rows_fitting_history(st, &chunks[0], &refs, &history, max_new_tokens)?;

        Ok((admit, as_wav, chunks, refs, history, params, first_rows, need_codes))
    };

    let (admit, as_wav, chunks, refs, mut history, params, first_rows, need_codes) = match prepared.await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };

    if as_wav {
        let mut all_pcm: Vec<u8> = Vec::new();
        let mut next_rows = Some(first_rows);
        for (idx, chunk_text) in chunks.iter().enumerate() {
            let rows = match next_rows.take() {
                Some(r) => r,
                None => match build_chunk_rows_fitting_history(st, chunk_text, &refs, &history, params.max_frames) {
                    Ok(r) => r,
                    Err(e) => return e.response(),
                },
            };
            let mut stream = match st.engine.speech_stream(new_id("tts"), &rows, &params) {
                Ok(s) => s,
                Err(e) => return ApiError::new(503, &e.0, None).response(),
            };
            let mut chunk_codes: Vec<i32> = Vec::new();
            loop {
                match stream.next().await {
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Audio, bytes)) => {
                        let af: crate::wire::AudioFrame = match serde_json::from_slice(&bytes) {
                            Ok(x) => x,
                            Err(e) => return ApiError::new(500, &format!("bad audio frame: {e}"), None).response(),
                        };
                        if let Some(pcm_b64) = &af.pcm {
                            match crate::vision::b64_decode(pcm_b64) {
                                Ok(raw) => all_pcm.extend_from_slice(&raw),
                                Err(e) => return ApiError::new(500, &format!("bad audio pcm b64: {}", e.0), None).response(),
                            }
                        }
                        if need_codes {
                            if let Some(c) = af.codes {
                                if af.frames > 0 && c.len() != af.frames * st.engine.codebooks() {
                                    return ApiError::new(500, "audio frame codes length mismatch", None).response();
                                }
                                chunk_codes.extend_from_slice(&c);
                            }
                        }
                    }
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                        let fin: crate::wire::Finish = match serde_json::from_slice(&bytes) {
                            Ok(x) => x,
                            Err(e) => return ApiError::new(500, &format!("bad finish frame: {e}"), None).response(),
                        };
                        if fin.reason == "error" {
                            let err = ApiError {
                                status: fin.status.unwrap_or(500),
                                message: fin.message.unwrap_or_else(|| "engine error".into()),
                                param: None,
                                retry_after: fin.retry_after,
                            };
                            return err.response();
                        }
                        break;
                    }
                    Some(crate::engine::Msg::Frame(_, _)) => {}
                    Some(crate::engine::Msg::Lost(msg)) => return ApiError::new(500, msg, None).response(),
                    None => return ApiError::new(500, "engine stream closed before finish", None).response(),
                }
            }
            if need_codes && !chunk_codes.is_empty() && idx + 1 < chunks.len() {
                history.push(chunk_text.clone(), chunk_codes);
            }
        }
        drop(admit);
        let sample_rate = st.engine.sample_rate();
        return match crate::tts::encode_s16le_pcm_to_wav(&all_pcm, sample_rate) {
            Ok(wav) => response(200, "audio/wav", wav),
            Err(e) => ApiError::new(500, &e, None).response(),
        };
    }

    // Streamed chunked `audio/pcm`: start chunk 0 and inspect its first frame before sending HTTP 200 headers
    // so early engine errors (e.g. 400 over-capacity) return proper HTTP status codes with zero added TTFA.
    let mut stream0 = match st.engine.speech_stream(new_id("tts"), &first_rows, &params) {
        Ok(s) => s,
        Err(e) => return ApiError::new(503, &e.0, None).response(),
    };
    let mut first_pcm: Option<Bytes> = None;
    let mut chunk0_codes: Vec<i32> = Vec::new();
    let mut chunk0_done = false;
    loop {
        match stream0.next().await {
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Audio, bytes)) => {
                let af: crate::wire::AudioFrame = match serde_json::from_slice(&bytes) {
                    Ok(x) => x,
                    Err(e) => return ApiError::new(500, &format!("bad audio frame: {e}"), None).response(),
                };
                if need_codes {
                    if let Some(c) = af.codes {
                        chunk0_codes.extend_from_slice(&c);
                    }
                }
                if let Some(pcm_b64) = &af.pcm {
                    match crate::vision::b64_decode(pcm_b64) {
                        Ok(raw) if !raw.is_empty() => {
                            first_pcm = Some(Bytes::from(raw));
                            break;
                        }
                        Ok(_) => {}
                        Err(e) => return ApiError::new(500, &format!("bad audio pcm b64: {}", e.0), None).response(),
                    }
                }
            }
            Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                let fin: crate::wire::Finish = match serde_json::from_slice(&bytes) {
                    Ok(x) => x,
                    Err(e) => return ApiError::new(500, &format!("bad finish frame: {e}"), None).response(),
                };
                if fin.reason == "error" {
                    let err = ApiError {
                        status: fin.status.unwrap_or(500),
                        message: fin.message.unwrap_or_else(|| "engine error".into()),
                        param: None,
                        retry_after: fin.retry_after,
                    };
                    return err.response();
                }
                chunk0_done = true;
                break;
            }
            Some(crate::engine::Msg::Frame(_, _)) => {}
            Some(crate::engine::Msg::Lost(msg)) => return ApiError::new(500, msg, None).response(),
            None => return ApiError::new(500, "engine stream closed before finish", None).response(),
        }
    }

    let (tx, rx) = mpsc::channel::<Bytes>(32);
    tokio::spawn(async move {
        let _admit = admit;
        if let Some(b) = first_pcm {
            if tx.send(b).await.is_err() {
                return;
            }
        }
        // Drain remaining frames of chunk 0.
        if !chunk0_done {
            loop {
                match stream0.next().await {
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Audio, bytes)) => {
                        let Ok(af) = serde_json::from_slice::<crate::wire::AudioFrame>(&bytes) else {
                            return;
                        };
                        if need_codes {
                            if let Some(c) = af.codes {
                                chunk0_codes.extend_from_slice(&c);
                            }
                        }
                        if let Some(pcm_b64) = &af.pcm {
                            if let Ok(raw) = crate::vision::b64_decode(pcm_b64) {
                                if !raw.is_empty() && tx.send(Bytes::from(raw)).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                        if let Ok(fin) = serde_json::from_slice::<crate::wire::Finish>(&bytes) {
                            if fin.reason == "error" {
                                log::warn!("tts stream error: {:?}", fin.message);
                                return;
                            }
                        }
                        break;
                    }
                    Some(crate::engine::Msg::Frame(_, _)) => {}
                    Some(crate::engine::Msg::Lost(_)) | None => return,
                }
            }
        }
        if need_codes && !chunk0_codes.is_empty() && chunks.len() > 1 {
            history.push(chunks[0].clone(), chunk0_codes);
        }

        // Subsequent chunks (1..N)
        for idx in 1..chunks.len() {
            let Ok(rows) = build_chunk_rows_fitting_history(st, &chunks[idx], &refs, &history, params.max_frames) else {
                return;
            };
            let Ok(mut stream) = st.engine.speech_stream(new_id("tts"), &rows, &params) else {
                return;
            };
            let mut chunk_codes: Vec<i32> = Vec::new();
            loop {
                match stream.next().await {
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Audio, bytes)) => {
                        let Ok(af) = serde_json::from_slice::<crate::wire::AudioFrame>(&bytes) else {
                            return;
                        };
                        if need_codes {
                            if let Some(c) = af.codes {
                                if af.frames > 0 && c.len() != af.frames * st.engine.codebooks() {
                                    log::warn!("tts stream chunk {idx} codes length mismatch");
                                    return;
                                }
                                chunk_codes.extend_from_slice(&c);
                            }
                        }
                        if let Some(pcm_b64) = &af.pcm {
                            if let Ok(raw) = crate::vision::b64_decode(pcm_b64) {
                                if !raw.is_empty() && tx.send(Bytes::from(raw)).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    Some(crate::engine::Msg::Frame(crate::engine::Kind::Finish, bytes)) => {
                        if let Ok(fin) = serde_json::from_slice::<crate::wire::Finish>(&bytes) {
                            if fin.reason == "error" {
                                log::warn!("tts stream chunk {idx} error: {:?}", fin.message);
                                return;
                            }
                        }
                        break;
                    }
                    Some(crate::engine::Msg::Frame(_, _)) => {}
                    Some(crate::engine::Msg::Lost(_)) | None => return,
                }
            }
            if need_codes && !chunk_codes.is_empty() && idx + 1 < chunks.len() {
                history.push(chunks[idx].clone(), chunk_codes);
            }
        }
    });

    let mut r = Response::new(HttpBody::Chan(rx));
    *r.status_mut() = StatusCode::OK;
    r.headers_mut().insert(header::CONTENT_TYPE, header::HeaderValue::from_static("audio/pcm"));
    r
}

async fn audio_voices_create(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let r = async {
        let body = read_json(req).await?;
        let _admit = st.require_engine().await?;
        if !st.engine.speech() {
            return Err(ApiError::bad("this engine does not support /v1/audio/voices", None));
        }
        if body.contains_key("audio_path") || body.contains_key("url") {
            return Err(ApiError::bad(
                "URL and path audio are not supported; pass base64 WAV in `audio`",
                Some("audio"),
            ));
        }
        let name = body
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("`name` must be a non-empty string", Some("name")))?;
        crate::tts::validate_voice_name(name).map_err(|e| ApiError::bad(e, Some("name")))?;

        let text = body
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("`text` must be a non-empty string", Some("text")))?;
        crate::tts::validate_drama3_text(text, "text").map_err(|e| ApiError::bad(e, Some("text")))?;

        let audio_b64 = body
            .get("audio")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("`audio` must be base64-encoded WAV data", Some("audio")))?;
        let codes = decode_and_encode_wav_b64(st, audio_b64, "audio").await?;
        let frames = codes.len() / st.engine.codebooks().max(1);

        let rec = crate::tts::VoiceRecord {
            name: name.to_string(),
            text: text.to_string(),
            codes,
            frames,
            sample_rate: st.engine.sample_rate(),
        };
        crate::tts::save_voice(&st.voices_dir, &rec).map_err(|e| ApiError::new(500, &e, None))?;
        Ok(serde_json::json!({
            "name": rec.name,
            "text": rec.text,
            "frames": rec.frames,
            "sample_rate": rec.sample_rate,
        }))
    };
    match r.await {
        Ok(v) => json_value(200, v),
        Err(e) => e.response(),
    }
}

async fn audio_voices_list(st: &'static State) -> Response<HttpBody> {
    let r = async {
        let _admit = st.require_engine().await?;
        if !st.engine.speech() {
            return Err(ApiError::bad("this engine does not support /v1/audio/voices", None));
        }
        let voices = crate::tts::list_voices(&st.voices_dir).map_err(|e| ApiError::new(500, &e, None))?;
        let items: Vec<Value> = voices
            .into_iter()
            .map(|v| {
                serde_json::json!({
                    "name": v.name,
                    "text": v.text,
                    "frames": v.frames,
                    "sample_rate": v.sample_rate,
                })
            })
            .collect();
        Ok(serde_json::json!({"object": "list", "voices": items}))
    };
    match r.await {
        Ok(v) => json_value(200, v),
        Err(e) => e.response(),
    }
}

async fn audio_voices_delete(st: &'static State, name: &str) -> Response<HttpBody> {
    let r = async {
        let _admit = st.require_engine().await?;
        if !st.engine.speech() {
            return Err(ApiError::bad("this engine does not support /v1/audio/voices", None));
        }
        crate::tts::validate_voice_name(name).map_err(|e| ApiError::bad(e, Some("name")))?;
        let existed = crate::tts::delete_voice(&st.voices_dir, name).map_err(|e| ApiError::new(500, &e, None))?;
        if !existed {
            return Err(ApiError::new(404, &format!("voice {name:?} not found"), Some("name")));
        }
        Ok(serde_json::json!({"name": name, "deleted": true}))
    };
    match r.await {
        Ok(v) => json_value(200, v),
        Err(e) => e.response(),
    }
}

// ---- /tokenize, /detokenize, /v1/models, /health, /metrics -------------------------------------------------------

async fn tokenize(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let r = async {
        let body = read_json(req).await?;
        st.check_model(&body)?;
        let ids = if body.contains_key("messages") {
            let agp = body.get("add_generation_prompt").cloned().unwrap_or(Value::Bool(true));
            let cfm = body.get("continue_final_message").cloned().unwrap_or(Value::Bool(false));
            if truthy(Some(&cfm)) && truthy(Some(&agp)) {
                return Err(ApiError::bad(
                    "Cannot set both `continue_final_message` and `add_generation_prompt` to True.",
                    None,
                ));
            }
            if st.dialect == Dialect::Ds41 {
                // the same effort, thinking switch and prompt text as a chat request, so the counts agree
                let (mut th, effort) = dialect::resolve_ds(&body, st.thinking, st.ds_effort, st.ds_thinking_default)?;
                let tools = normalize_tools(body.get("tools"))?;
                let (agp, cfm) = dialect::ds_gen_flags(&body)?;
                if body.contains_key("tool_choice") {
                    let choice = ToolChoice::parse(tools.as_ref(), body.get("tool_choice"))?;
                    if !st.forced_tool_thinking
                        && choice.is_forced()
                        && !cfm
                        && !th.off
                        && !dialect::ds_explicit_thinking_on(&body)
                        && !dialect::ds_has_prior_reasoning(body.get("messages"))
                    {
                        th.off = true;
                    }
                }
                let (text, images) =
                    dialect::ds_prompt(body.get("messages"), tools.as_ref(), !th.off, effort, agp, cfm)?;
                let ids = st.tok.aencode(text, false).await.map_err(|e| ApiError::new(500, &e, None))?;
                if images.is_empty() {
                    ids
                } else {
                    // the span lengths come from the images' headers; the pixels are not built
                    use crate::vision;
                    let b64: Vec<&str> =
                        images.iter().map(vision::block_b64).collect::<Result<_, _>>().map_err(image_err)?;
                    vision::check_budget(&b64).map_err(image_err)?;
                    let n_spans: Vec<usize> = b64
                        .iter()
                        .map(|s| vision::Model::Ds41.n_span_b64(s))
                        .collect::<Result<_, _>>()
                        .map_err(image_err)?;
                    vision::expand(&ids, &n_spans, vision::IMAGE_TOKEN_ID).map_err(image_err)?.0
                }
            } else {
                // the same effort and the same refusals as a chat request, so the counts agree
                let (th, hf_enable, ink_effort) = match st.dialect {
                    Dialect::Hf | Dialect::Qwen => {
                        let (th, en) = dialect::resolve_hf(&body, &st.tpl().levels, st.thinking)?;
                        (th, en, None)
                    }
                    Dialect::Inkling => {
                        let (th, e) = dialect::resolve_inkling(&body, st.thinking, st.ink_effort.as_ref())?;
                        (th, None, e)
                    }
                    Dialect::Hy4 => (dialect::resolve_hy4(&body, &st.tpl().levels, st.thinking)?, None, None),
                    _ => (st.tpl().resolve_thinking(&body, st.thinking)?, None, None),
                };
                let agp_on = truthy(Some(&agp));
                let cfm_on = truthy(Some(&cfm));
                let mut kw = build_template_kwargs(body.get("chat_template_kwargs"), agp, cfm, th.effort, None)?;
                if let Some(en) = hf_enable {
                    kw.insert("enable_thinking".into(), Value::Bool(en));
                }
                if let Some(e) = ink_effort {
                    kw.insert("reasoning_effort".into(), e);
                }
                let tools = normalize_tools(body.get("tools"))?;
                let msgs = body.get("messages").cloned().unwrap_or(Value::Null);
                let (mut text, images) = if crate::template::has_images(&msgs) {
                    st.tpl().render_images(Some(&msgs), tools.as_ref(), kw)?
                } else {
                    (st.tpl().render(Some(&msgs), tools.as_ref(), kw)?, Vec::new())
                };
                if th.off && matches!(st.dialect, Dialect::Hf | Dialect::Qwen) {
                    text = dialect::hf_thinking_off(text, agp_on);
                } else if th.off && st.dialect == Dialect::Inkling && !cfm_on {
                    // Only Inkling effort=none needs tool_choice to select the prefill opener; keep other dialects'
                    // /tokenize validation unchanged. Note: like all dialects here, /tokenize renders raw messages
                    // without response_format JSON-hint injection.
                    let choice = ToolChoice::parse(tools.as_ref(), body.get("tool_choice"))?;
                    if !choice.is_forced() {
                        let allow_tools = tools.as_ref().and_then(Value::as_array).is_some_and(|a| !a.is_empty())
                            && !matches!(choice, ToolChoice::None);
                        text = dialect::ink_thinking_off(text, agp_on, allow_tools).0;
                    }
                } else if th.off
                    && st.dialect == Dialect::Glm
                    && !images.is_empty()
                    && image_model(st) == crate::vision::Model::Glm53v
                    && !cfm_on
                {
                    text = dialect::glm_thinking_off(text, agp_on);
                }
                let ids = st
                    .tok
                    .aencode(text, truthy(body.get("add_special_tokens")))
                    .await
                    .map_err(|e| ApiError::new(500, &e, None))?;
                if images.is_empty() {
                    ids
                } else {
                    // the span lengths come from the images' headers, without building the pixels
                    use crate::vision;
                    let b64: Vec<&str> =
                        images.iter().map(vision::block_b64).collect::<Result<_, _>>().map_err(image_err)?;
                    vision::check_budget(&b64).map_err(image_err)?;
                    let model = image_model(st);
                    let n_spans: Vec<usize> =
                        b64.iter().map(|s| model.n_span_b64(s)).collect::<Result<_, _>>().map_err(image_err)?;
                    vision::expand(&ids, &n_spans, model.token()).map_err(image_err)?.0
                }
            }
        } else if let Some(Value::String(p)) = body.get("prompt") {
            let add_special = body.get("add_special_tokens").is_none_or(|v| truthy(Some(v)));
            st.tok.aencode(p.clone(), add_special).await.map_err(|e| ApiError::new(500, &e, None))?
        } else {
            return Err(ApiError::bad("`prompt` (string) or `messages` is required", None));
        };
        Ok((body, ids))
    };
    let (body, ids) = match r.await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let mut o = Vec::with_capacity(64 + ids.len() * 8);
    let mut c = Obj::new(&mut o);
    c.int("count", ids.len());
    c.int("max_model_len", st.max_model_len());
    ids_json(c.key("tokens"), &ids);
    if truthy(body.get("return_token_strs")) {
        let s = c.key("token_strs");
        s.push(b'[');
        for (i, &t) in ids.iter().enumerate() {
            if i > 0 {
                s.push(b',');
            }
            match st.tok.id_to_token(t) {
                Some(x) => pyjson::string(s, &x),
                None => s.extend_from_slice(b"null"),
            }
        }
        s.push(b']');
    } else {
        c.raw("token_strs", b"null");
    }
    c.end();
    json_response(200, o)
}

async fn detokenize(st: &'static State, req: Request<Incoming>) -> Response<HttpBody> {
    let r = async {
        let body = read_json(req).await?;
        st.check_model(&body)?;
        let bad = || ApiError::bad("`tokens` must be a list of token ids", Some("tokens"));
        let Some(Value::Array(a)) = body.get("tokens") else { return Err(bad()) };
        let mut ids = Vec::with_capacity(a.len());
        for t in a {
            match t {
                Value::Number(n) if n.is_i64() || n.is_u64() => {
                    ids.push(n.as_u64().map_or(u32::MAX, |u| u.min(u32::MAX as u64) as u32))
                }
                Value::Bool(b) => ids.push(*b as u32),
                _ => return Err(bad()),
            }
        }
        Ok(ids)
    };
    let ids = match r.await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let mut o = Vec::new();
    let mut c = Obj::new(&mut o);
    c.str("prompt", &st.tok.decode(&ids, false));
    c.end();
    json_response(200, o)
}

fn models(st: &State) -> Response<HttpBody> {
    let mut o = Vec::new();
    let mut c = Obj::new(&mut o);
    c.str("object", "list");
    {
        let d = c.key("data");
        d.push(b'[');
        for (i, name) in st.served.iter().enumerate() {
            if i > 0 {
                d.push(b',');
            }
            let mut m = Obj::new(d);
            m.str("id", name);
            m.str("object", "model");
            m.int("created", st.started);
            m.str("owned_by", "gr8");
            m.str("root", &st.model_dir);
            m.raw("parent", b"null");
            m.int("max_model_len", st.max_model_len());
            m.raw("permission", b"[]");
            m.end();
        }
        d.push(b']');
    }
    c.end();
    json_response(200, o)
}

fn health(st: &State) -> Response<HttpBody> {
    health_response(st.engine.ready(), st.steering().as_ref())
}

fn health_response(ready: bool, capability: Option<&Value>) -> Response<HttpBody> {
    let digest = |c: &Value| c.get("digest").and_then(Value::as_str).unwrap_or("").chars().take(12).collect::<String>();
    let steering = match capability {
        Some(c) => {
            let mut s = serde_json::json!({
                "enabled": true,
                "forced": c.get("forced").and_then(Value::as_bool).unwrap_or(false),
                "profile": c.get("profile").and_then(Value::as_str).unwrap_or(""),
                "digest": digest(c),
                "scope": c.get("scope").and_then(Value::as_str).unwrap_or(""),
                "layers": c.get("layers").and_then(Value::as_u64).unwrap_or(0),
            });
            // several loaded profiles: the fields above are the first one's, and this lists all of them in load order
            if let Some(ps) = c.get("profiles").and_then(Value::as_array) {
                s["profiles"] = ps
                    .iter()
                    .map(|p| {
                        serde_json::json!({
                            "profile": p.get("profile").and_then(Value::as_str).unwrap_or(""),
                            "digest": digest(p),
                            "layers": p.get("layers").and_then(Value::as_u64).unwrap_or(0),
                        })
                    })
                    .collect();
            }
            s
        }
        None => serde_json::json!({"enabled": false, "forced": false}),
    };
    let body = serde_json::to_vec(&serde_json::json!({"ready": ready, "steering": steering})).unwrap();
    json_response(if ready { 200 } else { 503 }, body)
}

/// /health?deep: the head's supervisor checks every rank (weights against the engine's sealed sums, while it serves) and
/// answers with one JSON object; 200 when every rank passes, else 503. Each check reads every weight byte once, so it
/// answers localhost only.
async fn health_deep(st: &State, peer: std::net::SocketAddr) -> Response<HttpBody> {
    if !peer.ip().is_loopback() {
        return json_value(403, serde_json::json!({"ok": false, "error": "/health?deep answers localhost only"}));
    }
    let Some(addr) = st.supervisor.as_deref() else {
        return json_value(503, serde_json::json!({"ok": false, "error": "no supervisor (--supervisor HOST:PORT)"}));
    };
    match tokio::time::timeout(Duration::from_secs(90), ask_supervisor(addr, r#"{"t": "check_all"}"#)).await {
        Ok(Ok(v)) => {
            let ok = v.get("ok").and_then(Value::as_bool) == Some(true);
            json_value(if ok { 200 } else { 503 }, v)
        }
        Ok(Err(e)) => json_value(503, serde_json::json!({"ok": false, "error": format!("supervisor {addr}: {e}")})),
        Err(_) => {
            json_value(503, serde_json::json!({"ok": false, "error": format!("supervisor {addr}: no answer in 90 s")}))
        }
    }
}

/// /internal/hold (localhost only; the supervisor's `scale`): POST `?seconds=N` holds new requests up to N s while the
/// engine is replaced (0 releases them). Both methods answer the hold and the request counts.
fn hold(st: &State, req: &Request<Incoming>, peer: std::net::SocketAddr) -> Response<HttpBody> {
    if !peer.ip().is_loopback() {
        return json_value(403, serde_json::json!({"error": "/internal/hold answers localhost only"}));
    }
    if req.method() == Method::POST {
        let secs = req.uri().query().and_then(|q| q.split('&').find_map(|x| x.strip_prefix("seconds=")));
        match secs.and_then(|s| s.parse::<u64>().ok()) {
            Some(n) => st.engine.hold(n),
            None => return json_value(400, serde_json::json!({"error": "POST /internal/hold?seconds=N"})),
        }
    }
    let (hold, running, waiting) = st.engine.counts();
    json_value(200, serde_json::json!({"hold": hold, "running": running, "waiting": waiting}))
}

/// One JSON line to a supervisor's control port, one JSON line back.
async fn ask_supervisor(addr: &str, msg: &str) -> Result<Value, String> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let mut s = tokio::net::TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    s.write_all(format!("{msg}\n").as_bytes()).await.map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(s).read_line(&mut line).await.map_err(|e| e.to_string())?;
    serde_json::from_str(&line).map_err(|e| format!("bad answer: {e}"))
}

async fn metrics_route(st: &State) -> Response<HttpBody> {
    match st.engine.metrics(Duration::from_secs(5)).await {
        Ok(snap) => {
            let front = metrics::Front {
                guard_retries: guard::RETRIES.load(std::sync::atomic::Ordering::Relaxed),
                guard_given_up: guard::GIVEN_UP.load(std::sync::atomic::Ordering::Relaxed),
            };
            response(200, "text/plain; charset=utf-8", metrics::render(&snap, &st.model_name, front).into_bytes())
        }
        Err(e) => {
            response(503, "text/plain; charset=utf-8", format!("engine metrics unavailable: {}\n", e.0).into_bytes())
        }
    }
}

/// A reply that ends normally with a tool call finishes as `tool_calls`. Any other reason stays: a call that
/// `max_tokens` cut off finishes as `length`, so a client does not run its truncated arguments.
fn finish_with_calls(has_calls: bool, reason: &'static str) -> &'static str {
    if has_calls && reason == "stop" {
        "tool_calls"
    } else {
        reason
    }
}

#[cfg(test)]
mod finish_tests {
    use super::finish_with_calls;

    #[test]
    fn a_cut_off_call_finishes_as_length() {
        assert_eq!(finish_with_calls(true, "stop"), "tool_calls");
        assert_eq!(finish_with_calls(true, "length"), "length");
        assert_eq!(finish_with_calls(false, "stop"), "stop");
        assert_eq!(finish_with_calls(false, "length"), "length");
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    #[test]
    fn step_stats_are_in_usage_only_when_given() {
        let mut o = Vec::new();
        usage(&mut o, 10, 5, Some(4), true, true, None, None);
        let v: Value = serde_json::from_slice(&o).unwrap();
        assert!(v.get("step_stats").is_none());
        let s = StepStats {
            steps: 3,
            draft_tokens: 9,
            accepted_tokens: 4,
            accepted_per_pos: vec![2, 1, 1],
            generated_tokens: 7,
            prefill_s: Some(0.125),
            decode_s: None,
        };
        let mut o = Vec::new();
        usage(&mut o, 10, 5, Some(4), true, true, None, Some(&s));
        let v: Value = serde_json::from_slice(&o).unwrap();
        assert_eq!(v["completion_tokens"], 5);
        assert_eq!(
            v["step_stats"],
            serde_json::json!({"steps": 3, "draft_tokens": 9, "accepted_tokens": 4, "accepted_per_pos": [2, 1, 1],
                               "generated_tokens": 7, "prefill_s": 0.125})
        );
    }
}

#[cfg(test)]
mod steering_health_tests {
    use super::*;

    #[tokio::test]
    async fn health_reports_disabled_or_the_loaded_receipt_with_readiness_status() {
        for (ready, status) in [(true, 200), (false, 503)] {
            let r = health_response(ready, None);
            assert_eq!(r.status().as_u16(), status);
            let body = r.into_body().collect().await.unwrap().to_bytes();
            let v: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v, serde_json::json!({"ready":ready,"steering":{"enabled":false,"forced":false}}));
        }
        let cap = serde_json::json!({"profile":"example","digest":"a".repeat(64),"scope":"full",
                                    "layers":2,"forced":true,"forced_scale":2.0});
        let r = health_response(true, Some(&cap));
        let body = r.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            v["steering"],
            serde_json::json!({"enabled":true,"forced":true,"profile":"example",
                                                   "digest":"a".repeat(12),"scope":"full","layers":2})
        );
        let one = |name: &str, d: &str, layers: u64| serde_json::json!({"profile":name,"digest":d.repeat(64),"layers":layers});
        let mut two = one("en-zh", "a", 78);
        two["scope"] = "full".into();
        two["forced"] = false.into();
        two["profiles"] = serde_json::json!([one("en-zh", "a", 78), one("zh-en", "b", 77)]);
        let r = health_response(true, Some(&two));
        let body = r.into_body().collect().await.unwrap().to_bytes();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["steering"]["profile"], "en-zh");
        assert_eq!(
            v["steering"]["profiles"],
            serde_json::json!([{"profile":"en-zh","digest":"a".repeat(12),"layers":78},
                                                                 {"profile":"zh-en","digest":"b".repeat(12),"layers":77}])
        );
    }
}

#[cfg(test)]
mod http_tokenize_chat_tests {
    //! HTTP-level: a multi-turn DS41 prompt goes through /tokenize and then /v1/chat/completions on the real router.
    //! The ids each endpoint produces must equal the sequential encode, and the checkpoint cache must be reused.
    use std::sync::{Arc, Mutex};

    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream, UnixListener};

    use super::*;
    use crate::engine::Engine;
    use crate::wire::FrameReader;

    fn frame(v: Value) -> Vec<u8> {
        let b = serde_json::to_vec(&v).unwrap();
        let mut out = (b.len() as u32).to_be_bytes().to_vec();
        out.extend(b);
        out
    }

    /// A PROTOCOL.md engine that records each generate frame and answers it with `reply`, ending at `length`.
    async fn fake_engine(reply: Vec<u32>) -> (Arc<Engine>, Arc<Mutex<Vec<Value>>>) {
        // /tmp, not temp_dir(): macOS runners have a long temp_dir and a socket path must fit SUN_LEN (104 bytes)
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::path::PathBuf::from(format!("/tmp/g6f-{}-{n}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let gens = Arc::new(Mutex::new(Vec::new()));
        let g2 = gens.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (rd, mut wr) = sock.into_split();
            wr.write_all(&frame(json!({"type": "hello", "version": 1, "max_model_len": 1 << 20}))).await.unwrap();
            let mut r = FrameReader::new(rd);
            while let Ok(Some(f)) = r.next().await {
                let v: Value = serde_json::from_slice(&f).unwrap();
                if v["type"] != "generate" {
                    continue;
                }
                g2.lock().unwrap().push(v.clone());
                let n = (v["max_tokens"].as_u64().unwrap() as usize).min(reply.len());
                let id = v["id"].clone();
                if v["logprobs"].is_number() {
                    let lps: Vec<Value> = reply[..n]
                        .iter()
                        .map(|&tid| json!({"lp": -0.25, "rank": 1, "top": [[tid, -0.25]]}))
                        .collect();
                    wr.write_all(&frame(json!({"type": "tokens", "id": id, "ids": &reply[..n], "logprobs": lps})))
                        .await
                        .unwrap();
                } else {
                    wr.write_all(&frame(json!({"type": "tokens", "id": id, "ids": &reply[..n]}))).await.unwrap();
                }
                let fin = json!({"type": "finish", "id": id, "reason": "length", "stop_id": null,
                                 "cached_tokens": 0, "completion_tokens": n});
                wr.write_all(&frame(fin)).await.unwrap();
            }
        });
        let engine = Engine::new(path.to_string_lossy().into_owned());
        engine.start();
        for _ in 0..500 {
            if engine.ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(engine.ready(), "the fake engine did not connect");
        (engine, gens)
    }

    /// One HTTP/1.1 POST with Connection: close; the status and the JSON body.
    async fn post(addr: std::net::SocketAddr, path: &str, body: &Value) -> (u16, Value) {
        let (status, payload) = post_raw(addr, path, body).await;
        (status, serde_json::from_slice(&payload).unwrap_or(Value::Null))
    }

    async fn post_raw(addr: std::net::SocketAddr, path: &str, body: &Value) -> (u16, Vec<u8>) {
        let b = serde_json::to_vec(body).unwrap();
        let mut s = TcpStream::connect(addr).await.unwrap();
        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            b.len()
        )
        .into_bytes();
        req.extend_from_slice(&b);
        s.write_all(&req).await.unwrap();
        let mut raw = Vec::new();
        // On BSD/macOS, when the server sends an early error response (e.g. 404) without draining the request body
        // and closes the socket, the kernel follows the response bytes with a TCP RST (ECONNRESET).
        match s.read_to_end(&mut raw).await {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset && !raw.is_empty() => {}
            Err(e) => panic!("read_to_end failed: {e}"),
        }
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        let mut payload = raw[split + 4..].to_vec();
        if head.contains("transfer-encoding: chunked") {
            let (mut out, mut rest) = (Vec::new(), &payload[..]);
            loop {
                let eol = rest.windows(2).position(|w| w == b"\r\n").unwrap();
                let n = usize::from_str_radix(std::str::from_utf8(&rest[..eol]).unwrap().trim(), 16).unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&rest[eol + 2..eol + 2 + n]);
                rest = &rest[eol + 4 + n..];
            }
            payload = out;
        }
        (status, payload)
    }

    /// The prompt text both handlers render for a DS41 request without tools (dialect::resolve_ds + ds_prompt).
    fn prompt_text(st: &State, body: &Value) -> String {
        let body = body.as_object().unwrap();
        let (th, effort) = dialect::resolve_ds(body, st.thinking, st.ds_effort, st.ds_thinking_default).unwrap();
        let (agp, cfm) = dialect::ds_gen_flags(body).unwrap();
        dialect::ds_prompt(body.get("messages"), None, !th.off, effort, agp, cfm).unwrap().0
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tokenize_then_chat_reuses_turn_checkpoints_with_exact_ids() {
        let mut tok = crate::tok::prefix_tests::fixture(true);
        assert!(tok.cache_on_for_test());
        tok.use_single_think_close();
        let dir = std::env::temp_dir().join(format!("g6front-http-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let reply: Vec<u32> = "answer".bytes().map(|b| tok.tk.token_to_id(&(b as char).to_string()).unwrap()).collect();
        let (engine, gens) = fake_engine(reply).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["deepseek-v4.1-flash".into()],
            model_name: "deepseek-v4.1-flash".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        let (off_status, off_body) = post_raw(addr, "/v1/sessions/absent/forks", &json!({"count": 1})).await;
        assert_eq!((off_status, off_body.as_slice()), (404, b"404: Not Found".as_slice()));
        let base = json!({"model": st.model_name, "messages": [{"role": "user", "content": "same"}]});
        let mut with_session = base.clone();
        with_session["session"] = json!({"create": true});
        let a = post_raw(addr, "/tokenize", &base).await;
        let b = post_raw(addr, "/tokenize", &with_session).await;
        assert_eq!(a, b, "knob off: existing route bytes must not change");

        let system = "system tools schema: read files, run commands, edit code\n".repeat(120);
        let mut messages = vec![json!({"role": "system", "content": system})];
        let mut last_hits = st.tok.cache_hits_for_test();
        for turn in 0..4 {
            messages.push(json!({"role": "user", "content": format!("turn {turn}: {}", "a b c d word ".repeat(80))}));
            let req = json!({"model": "deepseek-v4.1-flash", "messages": messages.clone()});
            let want = st.tok.encode_seq_for_test(&prompt_text(st, &req));

            let (code, v) = post(addr, "/tokenize", &req).await;
            assert_eq!(code, 200, "/tokenize turn {turn}: {v}");
            let ids: Vec<u32> = v["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            assert_eq!(ids, want, "/tokenize turn {turn} ids differ from the sequential encode");
            let hits = st.tok.cache_hits_for_test();
            if turn > 0 {
                assert!(hits > last_hits, "/tokenize turn {turn} did not reuse an earlier turn's checkpoint");
            }
            last_hits = hits;

            let mut chat = req.clone();
            chat["max_tokens"] = json!(6);
            let (code, v) = post(addr, "/v1/chat/completions", &chat).await;
            assert_eq!(code, 200, "chat turn {turn}: {v}");
            assert_eq!(v["usage"]["prompt_tokens"].as_u64().unwrap() as usize, want.len());
            let sent: Vec<u32> = gens.lock().unwrap().last().unwrap()["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(sent, want, "chat turn {turn}: engine prompt differs from the sequential encode");
            let hits = st.tok.cache_hits_for_test();
            assert!(hits > last_hits, "chat turn {turn} did not hit the prompt /tokenize cached");
            last_hits = hits;
            let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
            messages.push(json!({"role": "assistant", "content": content}));
        }
        assert_eq!(gens.lock().unwrap().len(), 4);
        eprintln!("HTTP_TOKENIZE_CHAT turns=4 cache_hits={last_hits}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn session_http_lifecycle() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-session-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let reply: Vec<u32> = "answer".bytes().map(|b| tok.tk.token_to_id(&(b as char).to_string()).unwrap()).collect();
        let (engine, gens) = fake_engine(reply).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["model".into()],
            model_name: "model".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: Some(crate::sessions::Sessions::new(Duration::from_secs(60))),
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        let (status, made) = post(addr, "/v1/chat/completions", &json!({
            "model":"model", "session":{"create":true}, "messages":[{"role":"user","content":"base"}], "max_tokens":6
        })).await;
        assert_eq!(status, 200, "{made}");
        let parent = made["session_id"].as_str().unwrap();
        let (status, forked) = post(addr, &format!("/v1/sessions/{parent}/forks"), &json!({"count":3})).await;
        assert_eq!(status, 200, "{forked}");
        assert!(forked["prefix_tokens"].as_u64().unwrap() > 0);
        let ids = forked["fork_ids"].as_array().unwrap();
        assert_eq!(ids.len(), 3);
        let (status, first) = post(addr, "/v1/chat/completions", &json!({
            "model":"model", "session_id":ids[0], "append_messages":[{"role":"user","content":"branch A"}], "max_tokens":6
        })).await;
        assert_eq!(status, 200, "{first}");
        assert_eq!(first["session_id"], ids[0]);
        let mut sock = TcpStream::connect(addr).await.unwrap();
        sock.write_all(
            format!("DELETE /v1/sessions/{parent} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n").as_bytes(),
        )
        .await
        .unwrap();
        let mut deleted = Vec::new();
        sock.read_to_end(&mut deleted).await.unwrap();
        assert!(String::from_utf8_lossy(&deleted).contains("200 OK"), "{}", String::from_utf8_lossy(&deleted));
        let (status, second) = post(addr, "/v1/chat/completions", &json!({
            "model":"model", "session_id":ids[1], "append_messages":[{"role":"user","content":"branch B"}], "max_tokens":6
        })).await;
        assert_eq!(status, 200, "{second}");
        assert_eq!(gens.lock().unwrap().len(), 3);
        let (status, unknown) = post(addr, "/v1/sessions/missing/forks", &json!({"count":1})).await;
        assert_eq!(status, 404, "{unknown}");
        let (status, streamed) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model":"model", "session":{"create":true}, "messages":[{"role":"user","content":"stream"}],
                "max_tokens":6, "stream":true
            }),
        )
        .await;
        assert_eq!(status, 200);
        let stream_text = String::from_utf8(streamed).unwrap();
        assert!(stream_text.contains("\"session_id\":\"sess-"), "{stream_text}");
        assert!(stream_text.contains("data: [DONE]"), "{stream_text}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stream_logprobs_kept_when_thinking_off_and_hidden_reasoning_not_leaked() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-stream-lp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:\n{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}",
        )
        .unwrap();
        let template = crate::template::ChatTemplate::load(&dir, tok.eos_token.clone(), tok.pad_token.clone()).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let reply: Vec<u32> = "answer".bytes().map(|b| tok.tk.token_to_id(&(b as char).to_string()).unwrap()).collect();
        let (engine, _gens) = fake_engine(reply).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: Some(template),
            dialect: Dialect::Qwen,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["model".into()],
            model_name: "model".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        // Thinking off (enable_thinking: false) + stream: true + logprobs: true MUST emit content logprobs.
        let (status, raw) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 6,
                "stream": true,
                "logprobs": true,
                "top_logprobs": 1,
                "chat_template_kwargs": {"enable_thinking": false}
            }),
        )
        .await;
        assert_eq!(status, 200);
        let sse = String::from_utf8(raw).unwrap();
        assert!(sse.contains("\"logprobs\":{\"content\":["), "thinking_off streaming dropped logprobs: {sse}");
        assert!(sse.contains("\"token\":\"a\""), "{sse}");

        // Thinking ON + include_reasoning: false MUST NOT leak withheld reasoning tokens via logprobs.
        let (status, raw_hidden) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 6,
                "stream": true,
                "logprobs": true,
                "include_reasoning": false
            }),
        )
        .await;
        assert_eq!(status, 200);
        let sse_hidden = String::from_utf8(raw_hidden).unwrap();
        assert!(!sse_hidden.contains("\"logprobs\":{\"content\":["), "hidden reasoning leaked via logprobs: {sse_hidden}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn inkling_effort_none_prefills_content_and_streams_immediately() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-ink-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}\
             <|message_system|><|content_text|>Thinking effort level: {{ 0 if eff == 'none' else eff }}<|end_message|>\
             {% for m in messages %}<|message_user|><|content_text|>\
             {% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}\
             <|end_message|>{% endfor %}",
        )
        .unwrap();
        let template = crate::template::ChatTemplate::load(&dir, tok.eos_token.clone(), tok.pad_token.clone()).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let reply: Vec<u32> = "ok".bytes().map(|b| tok.tk.token_to_id(&(b as char).to_string()).unwrap()).collect();
        let (engine, gens) = fake_engine(reply).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: Some(template),
            dialect: Dialect::Inkling,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["inkling-2-mini".into()],
            model_name: "inkling-2-mini".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        let json_ids = |v: &Value| -> Vec<u32> {
            v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
        };
        let base_prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>hi<|end_message|>";
        let text_opener_ids = st.tok.aencode("<|message_model|><|content_text|>".into(), false).await.unwrap();
        let think_opener_ids =
            st.tok.aencode("<|message_model|><|content_thinking|><|end_message|>".into(), false).await.unwrap();
        let expected_no_tools =
            st.tok.aencode(format!("{base_prompt}<|message_model|><|content_text|>"), false).await.unwrap();
        let expected_with_tools = st
            .tok
            .aencode(format!("{base_prompt}<|message_model|><|content_thinking|><|end_message|>"), false)
            .await
            .unwrap();
        assert!(expected_no_tools.ends_with(&text_opener_ids));
        assert!(expected_with_tools.ends_with(&think_opener_ids));
        assert_ne!(expected_no_tools, expected_with_tools);

        // 1. Streaming without tools + chat_template_kwargs effort=none: prompt ends with <|message_model|><|content_text|>
        //    and raw text reply "ok" streams immediately as content with zero reasoning.
        let (status, raw) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": true,
                "chat_template_kwargs": {"reasoning_effort": "none"}
            }),
        )
        .await;
        assert_eq!(status, 200);
        let sse = String::from_utf8(raw).unwrap();
        assert!(sse.contains("\"content\":\"ok\""), "effort=none streaming failed to emit content: {sse}");
        assert!(!sse.contains("\"reasoning_content\""), "effort=none leaked reasoning: {sse}");
        let sent_ids_0 = json_ids(gens.lock().unwrap()[0].get("prompt").unwrap());
        assert_eq!(sent_ids_0, expected_no_tools, "chat prompt must end with Inkling text opener");
        // Verify /tokenize matches the prefilled prompt ID-for-ID (for requests without response_format hints)
        let (tstatus, traw) = post_raw(
            addr,
            "/tokenize",
            &json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"reasoning_effort": "none"}
            }),
        )
        .await;
        assert_eq!(tstatus, 200);
        let tok_json: Value = serde_json::from_slice(&traw).unwrap();
        assert_eq!(tok_json["count"].as_u64().unwrap() as usize, expected_no_tools.len());
        assert_eq!(json_ids(&tok_json["tokens"]), expected_no_tools);

        // 2. Non-streaming with top-level reasoning_effort=none and tools offered: prompt ends with empty thinking block
        let tools_def = json!([{"type": "function", "function": {"name": "ping", "parameters": {}}}]);
        let (status2, raw2) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools_def,
                "max_tokens": 8,
                "stream": false,
                "reasoning_effort": "none"
            }),
        )
        .await;
        assert_eq!(status2, 200);
        let resp2: Value = serde_json::from_slice(&raw2).unwrap();
        assert_eq!(resp2["choices"][0]["message"]["content"], "ok");
        assert!(resp2["choices"][0]["message"]["reasoning_content"].is_null());
        let sent_ids_1 = json_ids(gens.lock().unwrap()[1].get("prompt").unwrap());
        assert_eq!(sent_ids_1, expected_with_tools, "chat prompt with tools must end with empty thinking block");
        let (tstatus2, traw2) = post_raw(
            addr,
            "/tokenize",
            &json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools_def,
                "reasoning_effort": "none"
            }),
        )
        .await;
        assert_eq!(tstatus2, 200);
        let tok_json2: Value = serde_json::from_slice(&traw2).unwrap();
        assert_eq!(json_ids(&tok_json2["tokens"]), expected_with_tools);

        // 3. Tools offered with tool_choice="none": selects the text opener rather than empty thinking block
        let (tstatus3, traw3) = post_raw(
            addr,
            "/tokenize",
            &json!({
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools_def,
                "tool_choice": "none",
                "reasoning_effort": "none"
            }),
        )
        .await;
        assert_eq!(tstatus3, 200);
        let tok_json3: Value = serde_json::from_slice(&traw3).unwrap();
        assert_eq!(json_ids(&tok_json3["tokens"]), expected_no_tools);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn tokenize_non_inkling_leaves_tool_choice_unvalidated() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-hf-tok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}",
        )
        .unwrap();
        let template = crate::template::ChatTemplate::load(&dir, tok.eos_token.clone(), tok.pad_token.clone()).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let (engine, _gens) = fake_engine(vec![]).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: Some(template),
            dialect: Dialect::Hf,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["hf-test".into()],
            model_name: "hf-test".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        // Non-Inkling /tokenize must remain unchanged: tool_choice="required" without tools still previews tokens (200)
        let (status, raw) = post_raw(
            addr,
            "/tokenize",
            &json!({
                "model": "hf-test",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "required"
            }),
        )
        .await;
        assert_eq!(status, 200, "HF /tokenize should not reject tool_choice without tools: {}", String::from_utf8_lossy(&raw));
        let tok_json: Value = serde_json::from_slice(&raw).unwrap();
        assert!(tok_json["count"].as_u64().unwrap() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The literal-content gate: every case in `literal_golden.json` was tokenized by the release's own tokenizer
    /// (`frontend/tests/literal_golden.py`), so these ids are what the model was trained to see. Each one goes
    /// through the real router on /v1/chat/completions, and the prompt the engine receives must equal them id for id
    /// -- rendering and encoding together, not just the encode. Skipped unless the release is at hand:
    /// GR8_TEST_TOKENIZER_DIR=<the release directory> cargo test --release
    #[tokio::test]
    async fn literal_content_golden_ids_through_the_http_path() {
        let Some(dir) = gr8knobs::TEST_TOKENIZER_DIR.get() else {
            eprintln!("GR8_TEST_TOKENIZER_DIR not set; skipping");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let golden: Value = serde_json::from_str(include_str!("literal_golden.json")).unwrap();
        let cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap()).unwrap();
        let declared = &cfg["auto_map"]["AutoTokenizer"];
        let declared = declared.as_str().or_else(|| declared.get(0).and_then(|v| v.as_str()));
        if declared != golden["auto_map"].as_str() {
            eprintln!(
                "GR8_TEST_TOKENIZER_DIR declares {declared:?}, not the {:?} literal_golden.json was built from; skipping",
                golden["auto_map"].as_str()
            );
            return;
        }

        let tok = crate::tok::Tok::load(&dir).unwrap();
        let spellings = tok.literal_spellings();
        assert!(spellings.is_some(), "the release declares its own tokenizer but literal content stayed off");
        let template = crate::template::ChatTemplate::load(&dir, tok.eos_token.clone(), tok.pad_token.clone())
            .unwrap()
            .with_literal_content(spellings);
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();
        let reply = tok.tk.encode("ok", false).unwrap().get_ids().to_vec();
        let (engine, gens) = fake_engine(reply).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: Some(template),
            dialect: Dialect::Glm,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["literal-golden".into()],
            model_name: "literal-golden".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        let cases = golden["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for c in cases {
            let name = c["name"].as_str().unwrap();
            let mut req = json!({"model": "literal-golden", "messages": c["request"]["messages"], "max_tokens": 1});
            if c["request"]["tools"].as_array().is_some_and(|t| !t.is_empty()) {
                req["tools"] = c["request"]["tools"].clone();
            }
            let (code, v) = post(addr, "/v1/chat/completions", &req).await;
            assert_eq!(code, 200, "{name}: {v}");
            let want: Vec<u32> =
                c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
            let sent: Vec<u32> = gens.lock().unwrap().last().unwrap()["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let at = sent.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(
                sent,
                want,
                "{name}: the prompt the engine received is not the release's own tokenization \
                 ({} ids against {}, first difference at {at:?})",
                sent.len(),
                want.len()
            );
            assert_eq!(v["usage"]["prompt_tokens"].as_u64().unwrap() as usize, want.len(), "{name}: usage");
            eprintln!("LITERAL_GOLDEN {name} ids={} exact", want.len());
        }
        assert_eq!(gens.lock().unwrap().len(), cases.len());
    }

    async fn fake_embed_engine(enabled: bool, dim: usize) -> (Arc<Engine>, Arc<Mutex<Vec<Value>>>) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(100);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::path::PathBuf::from(format!("/tmp/g6f-emb-{}-{n}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let r2 = reqs.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (rd, mut wr) = sock.into_split();
            let mut hello = json!({"type": "hello", "version": 1, "max_model_len": 1024});
            if enabled {
                hello["embeddings"] = json!(true);
                hello["embedding_dim"] = json!(dim);
                hello["matryoshka"] = json!(true);
            }
            wr.write_all(&frame(hello)).await.unwrap();
            let mut r = FrameReader::new(rd);
            while let Ok(Some(f)) = r.next().await {
                let v: Value = serde_json::from_slice(&f).unwrap();
                if v["type"] != "embed" {
                    continue;
                }
                r2.lock().unwrap().push(v.clone());
                let id = v["id"].clone();
                let prompt = v["prompt"].as_array().unwrap();
                let d = v.get("dimensions").and_then(Value::as_u64).map_or(dim, |x| x as usize);
                let norm = v.get("normalize").and_then(Value::as_bool).unwrap_or(true);
                let mut vec: Vec<f32> = (0..d)
                    .map(|i| ((i + 1) as f32) * (prompt.len() as f32))
                    .collect();
                if norm {
                    let s: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in &mut vec {
                        *x /= s;
                    }
                }
                wr.write_all(&frame(json!({"type": "embedding", "id": id, "embedding": vec, "prompt_tokens": prompt.len()})))
                    .await
                    .unwrap();
                wr.write_all(&frame(json!({"type": "finish", "id": id, "reason": "stop", "stop_id": null,
                                           "prompt_tokens": prompt.len(), "cached_tokens": 0, "completion_tokens": 0})))
                    .await
                    .unwrap();
            }
        });
        let engine = Engine::new(path.to_string_lossy().into_owned());
        engine.start();
        for _ in 0..500 {
            if engine.ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(engine.ready(), "fake embed engine did not connect");
        (engine, reqs)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn embeddings_http_endpoint_end_to_end_and_capability_gate() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-emb-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();

        // 1. Engine WITHOUT embeddings capability returns 400
        let (eng_off, _) = fake_embed_engine(false, 16).await;
        let st_off: &'static State = Box::leak(Box::new(State {
            tok: crate::tok::prefix_tests::fixture(true),
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine: eng_off,
            served: vec!["qwen3-vl-embedding-2b".into()],
            model_name: "qwen3-vl-embedding-2b".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: false,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars: crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap(),
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let l_off = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr_off = l_off.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = l_off.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st_off, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        let (code, err) = post(addr_off, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": "hello"})).await;
        assert_eq!(code, 400, "{err}");

        // 2. Engine WITH embeddings capability serves single, batch, token ids, MRL, base64, messages
        let (eng, reqs) = fake_embed_engine(true, 16).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine: eng,
            served: vec!["qwen3-vl-embedding-2b".into()],
            model_name: "qwen3-vl-embedding-2b".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: false,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let l = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = l.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        let (code, v) = post(addr, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": "hello"})).await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["object"], "list");
        assert_eq!(v["model"], "qwen3-vl-embedding-2b");
        let emb: Vec<f64> = v["data"][0]["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(emb.len(), 16);
        let norm: f64 = emb.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
        assert_eq!(v["usage"]["prompt_tokens"], v["usage"]["total_tokens"]);

        // Batch + MRL dimensions
        let (code, b) = post(
            addr,
            "/v1/embeddings",
            &json!({"model": "qwen3-vl-embedding-2b", "input": ["hello", "world"], "dimensions": 8}),
        )
        .await;
        assert_eq!(code, 200, "{b}");
        assert_eq!(b["data"].as_array().unwrap().len(), 2);
        assert_eq!(b["data"][0]["index"], 0);
        assert_eq!(b["data"][1]["index"], 1);
        assert_eq!(b["data"][0]["embedding"].as_array().unwrap().len(), 8);
        assert_eq!(b["data"][1]["embedding"].as_array().unwrap().len(), 8);

        // Base64 encoding_format
        let (code, b64) = post(
            addr,
            "/v1/embeddings",
            &json!({"model": "qwen3-vl-embedding-2b", "input": "hello", "encoding_format": "base64"}),
        )
        .await;
        assert_eq!(code, 200, "{b64}");
        let raw = crate::vision::b64_decode(b64["data"][0]["embedding"].as_str().unwrap()).unwrap();
        assert_eq!(raw.len(), 16 * 4);
        let dec: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        for (x, y) in emb.iter().zip(&dec) {
            assert!((*x - *y as f64).abs() < 1e-6);
        }

        // Token-id input & messages input
        let (code, tid) = post(addr, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": [1, 2, 3]})).await;
        assert_eq!(code, 200, "{tid}");
        assert_eq!(tid["usage"]["prompt_tokens"], 3);
        let (code, msg_r) = post(
            addr,
            "/v1/embeddings",
            &json!({"model": "qwen3-vl-embedding-2b", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(code, 200, "{msg_r}");

        // Validation errors: dimensions > embedding_dim, 0, bad model, empty input
        assert_eq!(post(addr, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": "hi", "dimensions": 32})).await.0, 400);
        assert_eq!(post(addr, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": "hi", "dimensions": 0})).await.0, 400);
        assert_eq!(post(addr, "/v1/embeddings", &json!({"model": "nope", "input": "hi"})).await.0, 404);
        assert_eq!(post(addr, "/v1/embeddings", &json!({"model": "qwen3-vl-embedding-2b", "input": []})).await.0, 400);
        assert_eq!(reqs.lock().unwrap().len(), 6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn embeddings_array_inputs_are_pipelined_concurrently_and_preserve_order() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-emb-pipe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();

        let sock_path = std::path::PathBuf::from(format!("/tmp/g6f-emb-pipe-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        // Barrier mock engine: refuses to reply until ALL 4 embed frames have arrived concurrently,
        // then replies in REVERSE order so the test proves both pipelined dispatch and index-order preservation.
        const BATCH: usize = 4;
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (rd, mut wr) = sock.into_split();
            wr.write_all(&frame(json!({
                "type": "hello",
                "version": 1,
                "max_model_len": 1024,
                "embeddings": true,
                "embedding_dim": 4,
                "matryoshka": true
            })))
            .await
            .unwrap();
            let mut r = FrameReader::new(rd);
            let mut pending: Vec<(Value, Vec<u64>)> = Vec::with_capacity(BATCH);
            while pending.len() < BATCH {
                let f = tokio::time::timeout(Duration::from_secs(3), r.next())
                    .await
                    .expect("expected all array embed frames to arrive concurrently before any reply")
                    .unwrap()
                    .unwrap();
                let v: Value = serde_json::from_slice(&f).unwrap();
                if v["type"] == "embed" {
                    let ids: Vec<u64> = v["prompt"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                    pending.push((v["id"].clone(), ids));
                }
            }
            for (id, prompt) in pending.into_iter().rev() {
                let tag = prompt[0] as f32;
                let vec = vec![tag, tag + 1.0, tag + 2.0, tag + 3.0];
                wr.write_all(&frame(json!({
                    "type": "embedding",
                    "id": id,
                    "embedding": vec,
                    "prompt_tokens": prompt.len()
                })))
                .await
                .unwrap();
                wr.write_all(&frame(json!({
                    "type": "finish",
                    "id": id,
                    "reason": "stop",
                    "stop_id": null,
                    "prompt_tokens": prompt.len(),
                    "cached_tokens": 0,
                    "completion_tokens": 0
                })))
                .await
                .unwrap();
            }
        });

        let eng = Engine::new(sock_path.to_string_lossy().into_owned());
        eng.start();
        for _ in 0..500 {
            if eng.ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(eng.ready(), "barrier embed engine did not connect");

        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine: eng,
            served: vec!["qwen3-vl-embedding-2b".into()],
            model_name: "qwen3-vl-embedding-2b".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: false,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let l = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = l.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        let (code, v) = post(
            addr,
            "/v1/embeddings",
            &json!({
                "model": "qwen3-vl-embedding-2b",
                "input": [[10, 11], [20, 21, 22], [30], [40, 41, 42, 43]],
                "normalize": false
            }),
        )
        .await;
        assert_eq!(code, 200, "{v}");
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), BATCH);
        let expected_tags = [10.0, 20.0, 30.0, 40.0];
        for (i, &tag) in expected_tags.iter().enumerate() {
            assert_eq!(data[i]["index"], i);
            assert_eq!(data[i]["embedding"][0].as_f64().unwrap(), tag);
            assert_eq!(data[i]["embedding"][3].as_f64().unwrap(), tag + 3.0);
        }
        assert_eq!(v["usage"]["prompt_tokens"], 2 + 3 + 1 + 4);
        assert_eq!(v["usage"]["total_tokens"], 10);

        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn fake_speech_engine(enabled: bool) -> (Arc<Engine>, Arc<Mutex<Vec<Value>>>) {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::path::PathBuf::from(format!("/tmp/g6f-tts-{}-{n}.sock", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let r2 = reqs.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (rd, mut wr) = sock.into_split();
            let mut hello = json!({"type": "hello", "version": 1, "max_model_len": 4096});
            if enabled {
                hello["speech"] = json!(true);
                hello["sample_rate"] = json!(44100);
                hello["codebooks"] = json!(10);
                hello["frame_samples"] = json!(2048);
                hello["eos_ids"] = json!([248046]);
            }
            wr.write_all(&frame(hello)).await.unwrap();
            let mut r = FrameReader::new(rd);
            let mut call_idx = 0i32;
            while let Ok(Some(f)) = r.next().await {
                let v: Value = serde_json::from_slice(&f).unwrap();
                let ty = v["type"].as_str().unwrap_or("");
                if ty != "speech" && ty != "encode_audio" {
                    continue;
                }
                r2.lock().unwrap().push(v.clone());
                let id = v["id"].clone();
                if ty == "encode_audio" {
                    let raw = crate::vision::b64_decode(v["pcm"].as_str().unwrap()).unwrap();
                    let n_samples = raw.len() / 4;
                    let n_frames = (n_samples + 2047) / 2048;
                    let n_frames = n_frames.max(1);
                    let mut codes = Vec::with_capacity(n_frames * 10);
                    for fi in 0..n_frames {
                        for c in 0..10 {
                            codes.push(((fi * 10 + c + 7) % 1024) as i32);
                        }
                    }
                    wr.write_all(&frame(json!({"type": "codes", "id": id, "frames": n_frames, "codes": codes})))
                        .await
                        .unwrap();
                    wr.write_all(&frame(json!({
                        "type": "finish", "id": id, "reason": "stop", "stop_id": null,
                        "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": n_frames
                    })))
                    .await
                    .unwrap();
                    continue;
                }

                // `speech` request
                call_idx += 1;
                let max_frames = v["max_frames"].as_u64().unwrap();
                if max_frames == 3333 {
                    wr.write_all(&frame(json!({
                        "type": "finish", "id": id, "reason": "error", "status": 400,
                        "message": "request exceeds KV capacity"
                    })))
                    .await
                    .unwrap();
                    continue;
                }
                let emit = v["emit"].as_str().unwrap_or("pcm");
                let prompt_rows = v["rows"].as_array().unwrap().len() / 11;
                for chunk_i in 0..2i16 {
                    let sample_val = (call_idx as i16) * 100 + chunk_i + 1;
                    let pcm_bytes: Vec<u8> = (0..2048).flat_map(|_| sample_val.to_le_bytes()).collect();
                    let mut af = json!({"type": "audio", "id": id, "frames": 1});
                    if emit == "pcm" || emit == "both" {
                        af["pcm"] = json!(crate::vision::b64_encode(&pcm_bytes));
                    }
                    if emit == "codes" || emit == "both" {
                        let base = (call_idx * 20 + chunk_i as i32) % 900;
                        let codes: Vec<i32> = (0..10).map(|c| base + c).collect();
                        af["codes"] = json!(codes);
                    }
                    wr.write_all(&frame(af)).await.unwrap();
                }
                wr.write_all(&frame(json!({
                    "type": "finish", "id": id, "reason": "stop", "stop_id": 248046,
                    "prompt_tokens": prompt_rows, "cached_tokens": 0, "completion_tokens": 2
                })))
                .await
                .unwrap();
            }
        });
        let engine = Engine::new(path.to_string_lossy().into_owned());
        engine.start();
        for _ in 0..500 {
            if engine.ready() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(engine.ready(), "fake speech engine did not connect");
        (engine, reqs)
    }

    async fn http_raw(addr: std::net::SocketAddr, method: &str, path: &str, body: Option<&Value>) -> (u16, String, Vec<u8>) {
        let b = body.map(|v| serde_json::to_vec(v).unwrap()).unwrap_or_default();
        let mut s = TcpStream::connect(addr).await.unwrap();
        let mut req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                b.len()
            )
            .into_bytes()
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n").into_bytes()
        };
        req.extend_from_slice(&b);
        s.write_all(&req).await.unwrap();
        let mut raw = Vec::new();
        match s.read_to_end(&mut raw).await {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset && !raw.is_empty() => {}
            Err(e) => panic!("read_to_end failed: {e}"),
        }
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        let mut payload = raw[split + 4..].to_vec();
        if head.contains("transfer-encoding: chunked") {
            let (mut out, mut rest) = (Vec::new(), &payload[..]);
            loop {
                let eol = rest.windows(2).position(|w| w == b"\r\n").unwrap();
                let n = usize::from_str_radix(std::str::from_utf8(&rest[..eol]).unwrap().trim(), 16).unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&rest[eol + 2..eol + 2 + n]);
                rest = &rest[eol + 4 + n..];
            }
            payload = out;
        }
        (status, head, payload)
    }

    fn test_wav_b64(sample_rate: u32, channels: u16, duration_frames: usize) -> String {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cur = std::io::Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut cur, spec).unwrap();
            for i in 0..duration_frames {
                let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / sample_rate as f64).sin() * 12000.0) as i16;
                for _ in 0..channels {
                    w.write_sample(s).unwrap();
                }
            }
            w.finalize().unwrap();
        }
        crate::vision::b64_encode(&cur.into_inner())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn speech_http_endpoint_end_to_end_and_capability_gate() {
        let tok = crate::tok::prefix_tests::fixture(true);
        let dir = std::env::temp_dir().join(format!("g6front-tts-model-{}", crate::util::new_id("m")));
        let voices_dir = std::env::temp_dir().join(format!("g6front-tts-voices-{}", crate::util::new_id("v")));
        std::fs::create_dir_all(&dir).unwrap();
        tok.tk.save(dir.join("tokenizer.json"), false).unwrap();
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();

        // 1. Engine WITHOUT speech capability returns 400 on /v1/audio/speech and /v1/audio/voices
        let (eng_off, _) = fake_speech_engine(false).await;
        let st_off: &'static State = Box::leak(Box::new(State {
            tok: crate::tok::prefix_tests::fixture(true),
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine: eng_off,
            served: vec!["drama-3".into()],
            model_name: "drama-3".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: false,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars: crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap(),
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: voices_dir.clone(),
        }));
        let l_off = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr_off = l_off.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = l_off.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st_off, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });
        assert_eq!(
            post(addr_off, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hello"})).await.0,
            400
        );
        assert_eq!(http_raw(addr_off, "GET", "/v1/audio/voices", None).await.0, 400);
        assert_eq!(http_raw(addr_off, "DELETE", "/v1/audio/voices/alice", None).await.0, 400);

        // 2. Engine WITH speech capability
        let (eng, reqs) = fake_speech_engine(true).await;
        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: None,
            dialect: Dialect::Ds41,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine: eng,
            served: vec!["drama-3".into()],
            model_name: "drama-3".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: false,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: voices_dir.clone(),
        }));
        let l = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = l.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        // Default PCM streaming
        let (code, head, pcm) =
            http_raw(addr, "POST", "/v1/audio/speech", Some(&json!({"model": "drama-3", "input": "Hello world!"})))
                .await;
        assert_eq!(code, 200);
        assert!(head.contains("content-type: audio/pcm"), "{head}");
        assert!(head.contains("transfer-encoding: chunked"), "{head}");
        assert_eq!(pcm.len(), 2 * 2048 * 2);
        {
            let r = reqs.lock().unwrap();
            assert_eq!(r.len(), 1);
            assert_eq!(r[0]["type"], "speech");
            assert_eq!(r[0]["emit"], "pcm");
            assert_eq!(r[0]["max_frames"], 600);
            assert_eq!(r[0]["top_k"], 30);
            assert_eq!(r[0]["rows"].as_array().unwrap().len() % 11, 0);
        }

        // Buffered WAV response
        let (code, head, wav) = http_raw(
            addr,
            "POST",
            "/v1/audio/speech",
            Some(&json!({"model": "drama-3", "input": "Hello wav!", "response_format": "wav", "seed": 7})),
        )
        .await;
        assert_eq!(code, 200);
        assert!(head.contains("content-type: audio/wav"), "{head}");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let reader = hound::WavReader::new(std::io::Cursor::new(&wav)).unwrap();
        assert_eq!(reader.spec().sample_rate, 44_100);
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(reader.duration(), 4096);

        // Multi-chunk long input: emits "both" and passes chunk 0 codes as history into chunk 1
        let before = reqs.lock().unwrap().len();
        let long_input = "This is a sentence meant to push the prompt beyond three hundred bytes. ".repeat(6);
        let (code, _, multi_pcm) = http_raw(
            addr,
            "POST",
            "/v1/audio/speech",
            Some(&json!({"model": "drama-3", "input": long_input, "response_format": "pcm"})),
        )
        .await;
        assert_eq!(code, 200);
        assert_eq!(multi_pcm.len(), 2 * 2 * 2048 * 2);
        {
            let r = reqs.lock().unwrap();
            assert_eq!(r.len(), before + 2);
            assert_eq!(r[before]["emit"], "both");
            assert_eq!(r[before + 1]["emit"], "both");
            let rows1: Vec<i64> = r[before + 1]["rows"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let audio_rows = rows1.chunks_exact(11).filter(|row| row[0] >= 248_099).count();
            assert_eq!(audio_rows, 2, "expected 2 history audio rows from chunk 0");
        }

        // Voices CRUD: create (48 kHz stereo -> resampled mono 44.1 kHz -> encode_audio), list, synthesize, delete
        let wav48_b64 = test_wav_b64(48_000, 2, 4800);
        let (code, v) = post(
            addr,
            "/v1/audio/voices",
            &json!({"name": "narrator", "audio": wav48_b64, "text": "Reference clip text."}),
        )
        .await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["name"], "narrator");
        assert!(voices_dir.join("narrator.json").exists());

        let (code, _, body) = http_raw(addr, "GET", "/v1/audio/voices", None).await;
        assert_eq!(code, 200);
        let list_v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(list_v["voices"].as_array().unwrap().len(), 1);
        assert_eq!(list_v["voices"][0]["name"], "narrator");

        // Synthesize with uploaded voice -> speech rows include reference audio rows
        let before = reqs.lock().unwrap().len();
        let (code, _, _) = http_raw(
            addr,
            "POST",
            "/v1/audio/speech",
            Some(&json!({"model": "drama-3", "input": "Using narrator voice.", "voice": "narrator"})),
        )
        .await;
        assert_eq!(code, 200);
        {
            let r = reqs.lock().unwrap();
            let rows: Vec<i64> = r[before]["rows"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            assert!(rows.chunks_exact(11).any(|row| row[0] >= 248_099), "voice reference audio rows missing");
        }

        // Inline reference + vq_codes + previous_takes
        let wav44_b64 = test_wav_b64(44_100, 1, 2048);
        let (code, _, _) = http_raw(
            addr,
            "POST",
            "/v1/audio/speech",
            Some(&json!({
                "model": "drama-3",
                "input": "Inline refs test.",
                "references": [{"audio": wav44_b64, "text": "Inline ref."}],
                "vq_codes": [{"text": "Pre-encoded ref.", "codes": [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]}],
                "previous_takes": [{"text": "Earlier take.", "codes": [10, 1, 2, 3, 4, 5, 6, 7, 8, 9]}]
            })),
        )
        .await;
        assert_eq!(code, 200);

        // Delete voice -> 200, second delete -> 404, synthesize with deleted voice -> 400
        let (code, _, body) = http_raw(addr, "DELETE", "/v1/audio/voices/narrator", None).await;
        assert_eq!(code, 200);
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["deleted"], true);
        assert_eq!(http_raw(addr, "DELETE", "/v1/audio/voices/narrator", None).await.0, 404);
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "voice": "narrator"})).await.0,
            400
        );

        // Validation & error cases
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "voice": "alloy"})).await.0,
            400
        );
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "speed": 1.25})).await.0,
            400
        );
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "bad <|im_start|> token"})).await.0,
            400
        );
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "response_format": "mp3"}))
                .await
                .0,
            400
        );
        assert_eq!(
            post(
                addr,
                "/v1/audio/speech",
                &json!({"model": "drama-3", "input": "hi", "references": [{"audio": "https://example.com/a.wav", "text": "x"}]})
            )
            .await
            .0,
            400
        );
        assert_eq!(
            post(
                addr,
                "/v1/audio/speech",
                &json!({"model": "drama-3", "input": "hi", "references": [{"audio_path": "/etc/passwd", "text": "x"}]})
            )
            .await
            .0,
            400
        );
        assert_eq!(post(addr, "/v1/audio/speech", &json!({"model": "nope", "input": "hi"})).await.0, 404);
        // Reject > 60s voice upload
        let over60_b64 = test_wav_b64(8_000, 1, 61 * 8_000);
        assert_eq!(
            post(addr, "/v1/audio/voices", &json!({"name": "too_long", "audio": over60_b64, "text": "Long."})).await.0,
            400
        );
        // Client-side max_model_len guard (9999 > 4096) returns 400
        assert_eq!(
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "max_new_tokens": 9999})).await.0,
            400
        );
        // Engine-side error (status: 400, sentinel max_new_tokens=3333) propagates as HTTP 400 even for streaming pcm
        let (eng_err_code, eng_err_body) =
            post(addr, "/v1/audio/speech", &json!({"model": "drama-3", "input": "hi", "max_new_tokens": 3333})).await;
        assert_eq!(eng_err_code, 400, "{eng_err_body}");
        assert!(
            eng_err_body["error"]["message"].as_str().unwrap_or("").contains("KV capacity"),
            "{eng_err_body}"
        );

        let _ = std::fs::remove_dir_all(&voices_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn hy4_dialect_chat_stream_tool_calls_thinking_and_tokenize() {
        let dir = std::env::temp_dir().join(format!("g6front-hy4-api-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let added = |id: u32, c: &str, special: bool| {
            json!({"id": id, "content": c, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": false, "special": special})
        };
        let mut vocab = serde_json::Map::new();
        for b in 32u8..=126u8 {
            let k = if b == b' ' { "Ġ".to_string() } else { (b as char).to_string() };
            vocab.insert(k, json!(b - 32));
        }
        vocab.insert("Ċ".into(), json!(95));
        let tk = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                added(96, "<｜hy_start:opensource｜>", true),
                added(97, "<｜hy_middle:opensource｜>", true),
                added(98, "<｜hy_end:opensource｜>", true),
                added(99, "<｜reasoning_mode:opensource｜>", true),
                added(100, "<think:opensource>", false),
                added(101, "</think:opensource>", false),
                added(102, "<tool_call:opensource>", false),
                added(103, "</tool_call:opensource>", false),
                added(104, "<tool_calls:opensource>", false),
                added(105, "</tool_calls:opensource>", false),
                added(106, "<arg_key:opensource>", false),
                added(107, "</arg_key:opensource>", false),
                added(108, "<arg_value:opensource>", false),
                added(109, "</arg_value:opensource>", false),
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": []}
        });
        std::fs::write(dir.join("tokenizer.json"), tk.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token": "<｜hy_end:opensource｜>"}"#).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures": ["HYV4FlashForCausalLM"], "model_type": "hy_v4_flash"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            concat!(
                "{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = 'high' -%}",
                "{%- elif reasoning_effort not in ['max', 'high', 'no_think'] -%}",
                "{{- raise_exception('bad reasoning_effort: ' ~ reasoning_effort) -}}{%- endif -%}",
                "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>",
                "<｜reasoning_mode:opensource｜>reasoning_effort:{{ reasoning_effort }}<｜hy_end:opensource｜>",
                "{%- for m in messages -%}",
                "<｜hy_start:opensource｜>{{ m.role }}<｜hy_middle:opensource｜>",
                "{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for p in m.content -%}{{ p.text }}{%- endfor -%}{%- endif -%}",
                "<｜hy_end:opensource｜>",
                "{%- endfor -%}",
                "{%- if add_generation_prompt -%}",
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
                "{%- if reasoning_effort == 'no_think' -%}<think:opensource></think:opensource>",
                "{%- else -%}<think:opensource>{%- endif -%}",
                "{%- endif -%}"
            ),
        )
        .unwrap();

        let mut tok = crate::tok::Tok::load(&dir).unwrap();
        tok.use_hy4_thinking();
        assert_eq!(Dialect::detect(&dir, false), Dialect::Hy4);
        assert_eq!((tok.think_start, tok.think_end, tok.think_close.as_slice()), (Some(100), Some(101), &[101][..]));
        let template = crate::template::ChatTemplate::load(&dir, tok.eos_token.clone(), tok.pad_token.clone()).unwrap();
        assert_eq!(template.levels, vec!["max", "high"]);
        let grammars = crate::grammar::Grammars::load(&dir, tok.vocab_size).unwrap();

        let tool_reply = tok
            .encode(
                "plan</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
                 <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>\
                 <arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>\
                 </tool_call:opensource></tool_calls:opensource>",
                false,
            )
            .unwrap();
        let plain_reply = tok.encode("4", false).unwrap();

        // Fake engine that advertises inserts=true and streams 1 token per frame (choosing plain_reply when thinking is closed).
        let sock_path = std::path::PathBuf::from(format!("/tmp/g6f-hy4-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        let gens = Arc::new(Mutex::new(Vec::<Value>::new()));
        let g2 = gens.clone();
        let tr = tool_reply.clone();
        let pr = plain_reply.clone();
        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let (rd, mut wr) = sock.into_split();
            wr.write_all(&frame(json!({"type": "hello", "version": 1, "max_model_len": 1 << 20, "insert": true})))
                .await
                .unwrap();
            let mut r = FrameReader::new(rd);
            while let Ok(Some(f)) = r.next().await {
                let v: Value = serde_json::from_slice(&f).unwrap();
                if v["type"] != "generate" {
                    continue;
                }
                g2.lock().unwrap().push(v.clone());
                let prompt = v["prompt"].as_array().unwrap();
                let closed = prompt.last().and_then(Value::as_u64) == Some(101);
                let seq = if closed { &pr } else { &tr };
                let id = v["id"].clone();
                for &tid in seq {
                    wr.write_all(&frame(json!({"type": "tokens", "id": id, "ids": [tid]}))).await.unwrap();
                }
                let fin = json!({"type": "finish", "id": id, "reason": "stop", "stop_id": 98,
                                 "cached_tokens": 0, "completion_tokens": seq.len()});
                wr.write_all(&frame(fin)).await.unwrap();
            }
        });
        let engine = Engine::new(sock_path.to_string_lossy().into_owned());
        engine.start();
        for _ in 0..100 {
            if engine.ready() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(engine.ready());

        let st: &'static State = Box::leak(Box::new(State {
            tok,
            template: Some(template),
            dialect: Dialect::Hy4,
            ds_effort: dialect::DS_DEFAULT_EFFORT,
            ds_thinking_default: true,
            forced_tool_thinking: false,
            ink_effort: None,
            engine,
            served: vec!["hy4-flash".into(), "hy4".into()],
            model_name: "hy4-flash".into(),
            model_dir: dir.to_string_lossy().into_owned(),
            reasoning_fields: &["reasoning_content"],
            prompt_tokens_details: true,
            max_model_len_override: 0,
            default_max_tokens: 0,
            share_tokens: 0,
            clamp_max_tokens: false,
            thinking: thinking::Defaults { effort: None, budget: sampling::Limit::Tokens(0), allow_off: true },
            grammars,
            emit_undeclared: true,
            guard: guard::Config::default(),
            penalties: sampling::Penalties::default(),
            boost: None,
            sequence: None,
            started: now_secs(),
            supervisor: None,
            sessions: None,
            voices_dir: crate::tts::default_voices_dir(),
        }));
        let http_listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = http_listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (sock, peer) = http_listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| route(st, req, peer));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(sock), svc).await;
                });
            }
        });

        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                }
            }
        }]);

        // 1. Non-stream tool call with thinking split
        let (code, body) = post(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "Paris weather?"}],
                "tools": tools,
                "max_tokens": 128
            }),
        )
        .await;
        assert_eq!(code, 200, "{body}");
        let ch = &body["choices"][0];
        assert_eq!(ch["finish_reason"], "tool_calls");
        assert_eq!(ch["message"]["reasoning_content"], "plan");
        assert!(ch["message"]["content"].is_null(), "leaked content: {body}");
        assert_eq!(ch["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(ch["message"]["tool_calls"][0]["function"]["arguments"], r#"{"city": "Paris", "days": 3}"#);

        // 2. Streaming tool call (1 token per frame)
        let (code, raw_sse) = post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "Paris weather?"}],
                "tools": tools,
                "stream": true,
                "max_tokens": 128
            }),
        )
        .await;
        assert_eq!(code, 200);
        let sse = String::from_utf8(raw_sse).unwrap();
        assert!(!sse.contains(":opensource>"), "raw tag leaked into SSE: {sse}");
        let (mut r_acc, mut c_acc, mut name_acc, mut args_acc, mut fin) =
            (String::new(), String::new(), String::new(), String::new(), String::new());
        for line in sse.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(data).unwrap();
                let c0 = &v["choices"][0];
                if let Some(r) = c0["delta"]["reasoning_content"].as_str() {
                    r_acc.push_str(r);
                }
                if let Some(c) = c0["delta"]["content"].as_str() {
                    c_acc.push_str(c);
                }
                if let Some(tcs) = c0["delta"]["tool_calls"].as_array() {
                    for tc in tcs {
                        if let Some(n) = tc["function"]["name"].as_str() {
                            name_acc.push_str(n);
                        }
                        if let Some(a) = tc["function"]["arguments"].as_str() {
                            args_acc.push_str(a);
                        }
                    }
                }
                if let Some(f) = c0["finish_reason"].as_str() {
                    fin = f.to_string();
                }
            }
        }
        assert_eq!((r_acc.as_str(), c_acc.as_str(), name_acc.as_str(), args_acc.as_str(), fin.as_str()),
            ("plan", "", "get_weather", r#"{"city": "Paris", "days": 3}"#, "tool_calls"));

        // 3. Thinking off (enable_thinking: false / reasoning_effort: none / no_think) -> native no_think + content_first
        for extra in [
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "no_think"}),
        ] {
            let mut req = json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "2+2?"}],
                "max_tokens": 32
            });
            for (k, v) in extra.as_object().unwrap() {
                req[k] = v.clone();
            }
            let (code, body) = post(addr, "/v1/chat/completions", &req).await;
            assert_eq!(code, 200, "{extra}: {body}");
            assert_eq!(body["choices"][0]["message"]["content"], "4", "{extra}: {body}");
            assert!(body["choices"][0]["message"]["reasoning_content"].is_null(), "{extra}: {body}");
            let last_prompt = gens.lock().unwrap().last().unwrap()["prompt"].as_array().unwrap().clone();
            assert_eq!(last_prompt.last().and_then(Value::as_u64), Some(101), "expected closed think token: {extra}");
        }

        // 4. Forced tool_choice (required + named) inserts </think:opensource><tool_calls:opensource><tool_call:opensource>...
        let (code, _) = post(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "Paris?"}],
                "tools": tools,
                "tool_choice": "required",
                "max_tokens": 64
            }),
        )
        .await;
        assert_eq!(code, 200);
        let ins = gens.lock().unwrap().last().unwrap()["insert"][0].clone();
        assert_eq!(ins["tokens"], json!([101, 104, 102]));

        // 5. thinking_budget inserts </think:opensource> (101)
        let (code, _) = post(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "Think briefly"}],
                "thinking_budget": 12,
                "max_tokens": 64
            }),
        )
        .await;
        assert_eq!(code, 200);
        let ins_b = gens.lock().unwrap().last().unwrap()["insert"][0].clone();
        assert_eq!(ins_b, json!({"after_tokens": 11, "unless_emitted": 101, "tokens": [101]}));

        // 6. /tokenize agrees with /v1/chat/completions for low/max/none
        for effort in ["low", "max", "none"] {
            let req = json!({
                "model": "hy4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": effort,
                "max_tokens": 16
            });
            let (c1, b1) = post(addr, "/tokenize", &req).await;
            let (c2, _) = post(addr, "/v1/chat/completions", &req).await;
            assert_eq!((c1, c2), (200, 200), "{effort}: {b1}");
            let chat_prompt = gens.lock().unwrap().last().unwrap()["prompt"].clone();
            assert_eq!(b1["tokens"], chat_prompt, "tokenize mismatch for {effort}");
        }

        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
