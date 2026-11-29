//! GLM 5.3 output parser: reasoning split + tool calls, matching vLLM 0.30
//! `--reasoning-parser glm45 --tool-call-parser glm47`. Same states, holdback and coercion rules:
//! - Output starts in REASONING (the prompt ends with `<think>`); `</think>` -> CONTENT; stray `<think>` in
//!   REASONING / `</think>` in CONTENT are swallowed; `<think>` in CONTENT re-enters REASONING.
//! - `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` -> {name, arguments JSON}; values
//!   coerced by the tool's JSON schema (null > integer > number > boolean > object > array > string).
//! - Streaming: partial tags held back; trailing whitespace of reasoning held until more reasoning arrives;
//!   whitespace-only content held until non-whitespace content arrives.
//! - A call in the answer, outside a code fence, that follows text directly or starts the answer is live: once its
//!   name is read and names a tool, its name and then its arguments stream as they are generated. Any other call is
//!   held until the reply ends.
//! - With the repeated-tool-call guard (guard.rs) a call whose name is one of `guard_names` never goes live: it is
//!   held until the reply ends, when `pending_calls` lets the guard read it before the client does.
//! - A call to a name the request did not declare is prose, tags and all, unless `emit_undeclared`
//!   (`--undeclared-tool-calls emit`, the front end's default) takes it as a call when the name looks like a function name (`plausible_name`),
//!   so the client sees the call and can answer it with its own "unknown tool" error. Such a call is never live: it is
//!   held until the reply ends with it.
//!
//! Tags are ASCII, so all scanning is on bytes; text is only ever cut at tag boundaries.

use serde_json::{Map, Value};

use crate::pyjson::{self, is_py_space, py_rstrip, py_strip};

#[derive(Clone, Copy)]
struct Tags {
    think_start: &'static str,
    think_end: &'static str,
    calls_start: Option<&'static str>,
    calls_end: Option<&'static str>,
    tool_start: &'static str,
    tool_end: &'static str,
    arg_key: &'static str,
    arg_key_end: &'static str,
    arg_value: &'static str,
    arg_value_end: &'static str,
}

const GLM_TAGS: Tags = Tags {
    think_start: "<think>",
    think_end: "</think>",
    calls_start: None,
    calls_end: None,
    tool_start: "<tool_call>",
    tool_end: "</tool_call>",
    arg_key: "<arg_key>",
    arg_key_end: "</arg_key>",
    arg_value: "<arg_value>",
    arg_value_end: "</arg_value>",
};

const HY4_TAGS: Tags = Tags {
    think_start: "<think:opensource>",
    think_end: "</think:opensource>",
    calls_start: Some("<tool_calls:opensource>"),
    calls_end: Some("</tool_calls:opensource>"),
    tool_start: "<tool_call:opensource>",
    tool_end: "</tool_call:opensource>",
    arg_key: "<arg_key:opensource>",
    arg_key_end: "</arg_key:opensource>",
    arg_value: "<arg_value:opensource>",
    arg_value_end: "</arg_value:opensource>",
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
}

/// How a pending run resolved; see `GlmParser::region_step`.
enum Step {
    Hold,
    Text,
    Calls,
    Done,
}

/// A run of the reply that might be tool calls: from a `<tool_call>` on, held until it is decided either way.
///
/// A reply *writing about* a call and a reply *making* one are the same bytes, so nothing about the text itself tells
/// them apart -- only what follows. A call the model makes is the reply's last segment (the model stops right after
/// `</tool_call>`); a call it writes about is followed by prose, by a code fence's closing backticks, or by a `</think>`.
/// So the run is text unless the reply ends with it, and when it is text its raw bytes go back where they came from
/// instead of being dropped. That is also why a call's deltas are emitted when the run is decided rather than as it is
/// read: a call that turns out to be prose cannot be taken back from the client.
///
/// A live run is the exception: an opener in the answer, outside a code fence, that starts the answer or follows text
/// with no space between (the chat template writes a call straight after the content) is taken at its word once it
/// names a tool. Prose about a call almost always follows a space or a newline, sits in a fence or in the reasoning;
/// a live call's tokens reach the client as the model writes them, and text after it is ordinary content.
#[derive(Clone)]
struct Region {
    state: State,            // the state at the opener: where the raw text goes if the run is not a call
    text: String,            // the raw reply text from the opener on
    at: usize,               // how much of `text` the scan has consumed
    slot0: usize,            // the first slot this run pushed
    open: bool,              // an opener whose closer has not been seen
    wrapped: bool,           // inside a `<tool_calls:...>` wrapper (Hy4)
    wrapper_closed: bool,    // `</tool_calls:...>` closed the wrapper inside this held run
    live: bool,              // the opener may start a live call
    prev_last: Option<char>, // `last` before the opener, for `drop_pending`
}

#[derive(Clone, Default)]
struct Slot {
    body: String,
    name: Option<String>,
    id: Option<String>,
    streamed: String,
    valid: bool,
    args: Option<ArgStream>, // set once the call is live
}

/// How far a live call's arguments have streamed, in bytes of its body.
#[derive(Clone, Default)]
struct ArgStream {
    at: usize, // the end of the last complete pair
    keys: usize,
    value: Option<OpenValue>,
}

#[derive(Clone)]
struct OpenValue {
    start: usize,
    types: Option<Vec<String>>, // None: a JSON string, streamed as it arrives; else coerced once it ends
    sent: usize,
}

/// One tool-call delta, fields in the order Python's coalesced dict has them.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Default, Debug, PartialEq)]
pub struct Delta {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolDelta>,
}

pub struct FullParse {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub calls: Vec<(String, String, String)>, // id, name, arguments
}

pub fn tool_call_id() -> String {
    format!("chatcmpl-tool-{}", crate::util::hex_id())
}

#[derive(Clone)]
pub struct GlmParser {
    tools: Map<String, Value>, // name -> function object
    parse_tools: bool,
    pub include_reasoning: bool,
    tags: Tags,
    state: State,
    buf: String,
    slots: Vec<Slot>,
    region: Option<Region>,
    last: Option<char>,
    reasoning_ended: bool,
    deferred_reasoning: String,
    deferred_content: String,
    content_has_nonws: bool,
    fresh: bool,            // only whitespace since the reply start, a think tag or a live call
    in_calls_wrapper: bool, // inside `<tool_calls:...>` after a live call closed, awaiting next call or closer
    fence: bool,            // the answer is inside a ``` fence
    ticks: usize,           // backticks in a row
    undeclared: bool,       // a call may name a tool the request did not declare (`emit_undeclared`)
    guard: Vec<String>,     // names whose calls are held until the reply ends (the repeated-tool-call guard)
    fed: usize,             // bytes fed so far, a position in the reply's text
}

impl GlmParser {
    pub fn new(tools: Option<&Value>, tool_choice: &Value, include_reasoning: bool) -> GlmParser {
        let mut map = Map::new();
        let mut any = false;
        if let Some(Value::Array(ts)) = tools {
            any = !ts.is_empty();
            for t in ts {
                if let Some(f) = t.get("function") {
                    if let Some(n) = f.get("name").and_then(Value::as_str) {
                        map.insert(n.to_string(), f.clone());
                    }
                }
            }
        }
        GlmParser {
            tools: map,
            parse_tools: any && tool_choice.as_str() != Some("none"),
            include_reasoning,
            tags: GLM_TAGS,
            state: State::Reasoning,
            buf: String::new(),
            slots: Vec::new(),
            region: None,
            last: None,
            reasoning_ended: false,
            deferred_reasoning: String::new(),
            deferred_content: String::new(),
            content_has_nonws: false,
            fresh: true,
            in_calls_wrapper: false,
            fence: false,
            ticks: 0,
            undeclared: false,
            guard: Vec::new(),
            fed: 0,
        }
    }

    /// Hy4-flash uses the same `<arg_key>`/`<arg_value>` call format as GLM with `:opensource` suffixes on its tags
    /// and a `<tool_calls:opensource>...</tool_calls:opensource>` wrapper around call runs.
    pub fn with_hy4_tags(mut self) -> GlmParser {
        self.tags = HY4_TAGS;
        self
    }

    /// The repeated-tool-call guard (guard.rs): a call to one of `names` is never live, so the reply ends before the
    /// client sees any of it and `pending_calls` can read it first.
    pub fn guard_names(mut self, names: Vec<String>) -> GlmParser {
        self.guard = names;
        self
    }

    /// Whether the parser is currently inside the reasoning block.
    pub fn in_reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    /// Bytes of reply text fed so far.
    pub fn fed_bytes(&self) -> usize {
        self.fed
    }

    /// The bytes of the pending run (from its first opener on), or None without one.
    pub fn pending_bytes(&self) -> Option<usize> {
        self.region.as_ref().map(|r| r.text.len())
    }

    /// The calls the pending run would resolve to if the reply ended here, as (name, arguments JSON), or None when it
    /// would be prose, there is none, or the reply already streamed a call (that one cannot be taken back, and the
    /// reply's calls are more than the pending ones).
    pub fn pending_calls(&self) -> Option<Vec<(String, String)>> {
        let reg = self.region.as_ref()?;
        if self.slots.iter().enumerate().any(|(i, s)| s.args.is_some() || (i < reg.slot0 && s.valid)) {
            return None;
        }
        let mut probe = self.clone();
        probe.feed("", true);
        if probe.region.is_some() || probe.slots.len() <= reg.slot0 {
            return None;
        }
        let calls: Vec<(String, String)> = probe.slots[reg.slot0..]
            .iter()
            .filter(|s| s.valid)
            .map(|s| (s.name.clone().unwrap_or_default(), s.streamed.clone()))
            .collect();
        (!calls.is_empty()).then_some(calls)
    }

    /// Drop the pending run as if its text had never arrived: the reply goes on from just before its opener.
    pub fn drop_pending(&mut self) {
        let Some(reg) = self.region.take() else { return };
        self.slots.truncate(reg.slot0);
        self.state = reg.state;
        self.buf.clear();
        self.last = reg.prev_last;
        self.in_calls_wrapper = false;
        self.fed -= reg.text.len();
    }

    /// A call may name a function the request did not declare (`--undeclared-tool-calls emit`): such a call is read
    /// like any other instead of staying prose, when its name looks like a function name (`plausible_name`). Its
    /// arguments are strings, having no schema to coerce them by. Such a call never goes live: it is held until the
    /// reply ends with it, so the rules that tell a call the model makes from one it writes about apply in full.
    pub fn emit_undeclared(mut self, on: bool) -> GlmParser {
        self.undeclared = on;
        self
    }

    /// The reply starts as content: its prompt closed the think block (thinking turned off).
    pub fn content_first(mut self) -> GlmParser {
        self.state = State::Content;
        self.reasoning_ended = true;
        self
    }

    fn terms(&self) -> ([&'static str; 5], usize) {
        let mut out = [""; 5];
        let mut n = 0;
        out[n] = self.tags.think_start;
        n += 1;
        out[n] = self.tags.think_end;
        n += 1;
        if self.parse_tools {
            if let Some(cs) = self.tags.calls_start {
                out[n] = cs;
                n += 1;
            }
            out[n] = self.tags.tool_start;
            n += 1;
            if self.in_calls_wrapper {
                if let Some(ce) = self.tags.calls_end {
                    out[n] = ce;
                    n += 1;
                }
            }
        }
        (out, n)
    }

    // ---- core ---------------------------------------------------------------------------------------------------

    /// Route text to where the reply is: reasoning before `</think>`, content after. `last` is the last character the
    /// reply produced anywhere, which the backtick rule reads (an opener right after a backtick is inline code).
    fn emit_text(&mut self, t: &str, state: State, reasoning: &mut String, content: &mut String) {
        if t.is_empty() {
            return;
        }
        match state {
            State::Reasoning => reasoning.push_str(t),
            State::Content => content.push_str(t),
        }
        for c in t.chars() {
            self.ticks = if c == '`' { self.ticks + 1 } else { 0 };
            if self.ticks == 3 && state == State::Content {
                self.fence = !self.fence;
            }
            if !is_py_space(c) {
                self.fresh = false;
                self.in_calls_wrapper = false;
            }
        }
        self.last = t.chars().next_back();
    }

    fn feed(&mut self, text: &str, final_: bool) -> (String, String, Vec<ToolDelta>) {
        let (mut reasoning, mut content, mut tools) = (String::new(), String::new(), Vec::new());
        self.buf.push_str(text);
        self.fed += text.len();
        let mut pos = 0;
        loop {
            if let Some(mut reg) = self.region.take() {
                // a pending run absorbs what arrives; nothing about it is emitted until it is decided
                reg.text.push_str(&self.buf);
                self.buf.clear();
                match self.region_step(&mut reg, final_, &mut tools) {
                    Step::Hold => {
                        self.region = Some(reg);
                        break;
                    }
                    Step::Text => {
                        // the run was prose: its raw text goes back where it came from, and what follows it is read
                        // again from there -- a `</think>` inside it still closes the reasoning, a fence still counts
                        let rest = reg.text.split_off(reg.at);
                        self.emit_text(&reg.text, reg.state, &mut reasoning, &mut content);
                        self.slots.truncate(reg.slot0);
                        self.state = reg.state;
                        self.buf.clear();
                        self.buf.push_str(&rest);
                        pos = 0;
                        continue;
                    }
                    Step::Calls => {
                        // the reply ended with the run: the calls are real, and their deltas go out together
                        self.emit_calls(reg.slot0, &mut tools);
                        if reg.state == State::Reasoning {
                            self.reasoning_ended = true;
                        }
                        self.state = State::Content;
                        self.in_calls_wrapper = false;
                        break;
                    }
                    Step::Done => {
                        // a live call ended: what follows it is ordinary text (or, in Hy4, another call / `</tool_calls:opensource>`)
                        let rest = reg.text.split_off(reg.at);
                        self.fresh = true;
                        self.in_calls_wrapper = reg.wrapped;
                        self.buf.push_str(&rest);
                        pos = 0;
                        continue;
                    }
                }
            }
            if pos >= self.buf.len() {
                break;
            }
            let (terms_arr, terms_len) = self.terms();
            let terms = &terms_arr[..terms_len];
            let rest = &self.buf[pos..];
            let mut best: Option<(usize, &'static str)> = None;
            for &tag in terms {
                if let Some(i) = rest.find(tag) {
                    if best.is_none_or(|(b, _)| i < b) {
                        best = Some((i, tag));
                    }
                }
            }
            if let Some((i, tag)) = best {
                if i > 0 {
                    let t = self.buf[pos..pos + i].to_string();
                    let st = self.state;
                    self.emit_text(&t, st, &mut reasoning, &mut content);
                }
                pos += i + tag.len();
                if Some(tag) == self.tags.calls_start {
                    if self.last == Some('`') {
                        let st = self.state;
                        self.emit_text(tag, st, &mut reasoning, &mut content);
                    } else {
                        self.buf.drain(..pos);
                        pos = 0;
                        self.in_calls_wrapper = false;
                        self.region = Some(Region {
                            state: self.state,
                            text: tag.to_string(),
                            at: tag.len(),
                            slot0: self.slots.len(),
                            open: false,
                            wrapped: true,
                            wrapper_closed: false,
                            live: self.state == State::Content
                                && !self.fence
                                && (self.fresh || !self.last.is_some_and(is_py_space)),
                            prev_last: self.last,
                        });
                        self.last = Some('>');
                    }
                } else if Some(tag) == self.tags.calls_end {
                    self.in_calls_wrapper = false;
                    self.last = Some('>');
                    self.fresh = true;
                } else if tag == self.tags.tool_start {
                    // an opener right after a backtick is code the model is writing about, not a call it makes
                    if self.last == Some('`') {
                        let st = self.state;
                        self.emit_text(tag, st, &mut reasoning, &mut content);
                    } else {
                        self.buf.drain(..pos);
                        pos = 0;
                        let wrapped = self.in_calls_wrapper;
                        self.in_calls_wrapper = false;
                        self.slots.push(Slot::default());
                        self.region = Some(Region {
                            state: self.state,
                            text: tag.to_string(),
                            at: tag.len(),
                            slot0: self.slots.len() - 1,
                            open: true,
                            wrapped,
                            wrapper_closed: false,
                            live: self.state == State::Content
                                && !self.fence
                                && (self.fresh || !self.last.is_some_and(is_py_space)),
                            prev_last: self.last,
                        });
                        self.last = Some('>');
                    }
                } else {
                    self.on_think(tag);
                }
                continue;
            }
            let keep = match final_ {
                true => 0,
                false => terms.iter().map(|t| partial_tag(rest, t)).max().unwrap_or(0),
            };
            let end = self.buf.len().saturating_sub(keep).max(pos);
            if end > pos {
                let t = self.buf[pos..end].to_string();
                let st = self.state;
                self.emit_text(&t, st, &mut reasoning, &mut content);
            }
            pos = end;
            break; // `buf[end..]` is a partial tag: it waits for the next delta
        }
        self.buf.drain(..pos); // what was emitted or fed to a region is done with
        (reasoning, content, tools)
    }

    /// Advance a pending run as far as its text allows: `Hold` (more input may still decide it), `Text` (it was never a
    /// call: prose the model wrote about one, or a call it left unfinished or named a non-tool in), or `Calls` (it was,
    /// decided only when the reply ends with it). A live call streams instead and gives `Done` at its closer.
    fn region_step(&mut self, reg: &mut Region, final_: bool, deltas: &mut Vec<ToolDelta>) -> Step {
        let tags = self.tags;
        loop {
            if reg.open {
                let closer = find_tag(&reg.text, reg.at, tags.tool_end, &tags);
                let idx = self.slots.len() - 1;
                if reg.live && self.slots[idx].args.is_none() {
                    self.go_live(idx, &reg.text[reg.at..closer.unwrap_or(reg.text.len())], closer.is_some(), deltas);
                }
                if self.slots[idx].args.is_some() {
                    let end = closer.unwrap_or(reg.text.len());
                    let done = closer.is_some() || final_;
                    self.stream_args(idx, &reg.text[reg.at..end], done, deltas);
                    if !done {
                        return Step::Hold;
                    }
                    self.slots[idx].body = reg.text[reg.at..end].to_string();
                    reg.at = closer.map_or(end, |c| c + tags.tool_end.len());
                    reg.open = false;
                    self.last = Some('>');
                    return Step::Done;
                }
                let think = {
                    let a = find_tag(&reg.text, reg.at, tags.think_start, &tags);
                    let b = find_tag(&reg.text, reg.at, tags.think_end, &tags);
                    match (a, b) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    }
                };
                match (closer, think) {
                    (Some(c), Some(t)) if t < c => return Step::Text, // the reply moved on: never a call
                    (Some(c), _) => {
                        let body = reg.text[reg.at..c].to_string();
                        reg.at = c + tags.tool_end.len();
                        reg.open = false;
                        reg.live = false;
                        self.last = Some('>');
                        if !self.close_call(body) {
                            return Step::Text; // a name no tool of this request has: the text stays prose
                        }
                    }
                    (None, Some(_)) => return Step::Text,
                    // an unterminated opener is prose, not a call, and its text is kept
                    (None, None) => return if final_ { Step::Text } else { Step::Hold },
                }
                continue;
            }
            // between calls only another call, a wrapper closer/opener, or whitespace may follow: anything else proves the run was prose
            let scan = &reg.text[reg.at..];
            match earliest_nonspace(scan) {
                None => {
                    return if final_ {
                        if self.slots.len() > reg.slot0 { Step::Calls } else { Step::Text }
                    } else {
                        Step::Hold
                    };
                }
                Some(n) => {
                    let rest = &scan[n..];
                    if reg.wrapped && !reg.wrapper_closed {
                        if let Some(ce) = tags.calls_end {
                            if rest.starts_with(ce) {
                                if self.slots.len() > reg.slot0 {
                                    reg.at += n + ce.len();
                                    reg.wrapper_closed = true;
                                    self.last = Some('>');
                                    continue;
                                }
                                return Step::Text;
                            }
                            if !final_ && ce.starts_with(rest) {
                                return Step::Hold;
                            }
                        }
                    }
                    if reg.wrapper_closed {
                        if let Some(cs) = tags.calls_start {
                            if rest.starts_with(cs) {
                                if reg.text[..reg.at + n].ends_with('`') {
                                    return Step::Text;
                                }
                                reg.at += n + cs.len();
                                reg.wrapper_closed = false;
                                self.last = Some('>');
                                continue;
                            }
                            if !final_ && cs.starts_with(rest) {
                                return Step::Hold;
                            }
                        }
                        return Step::Text;
                    }
                    if rest.starts_with(tags.tool_start) {
                        if reg.text[..reg.at + n].ends_with('`') {
                            return Step::Text; // inline code again
                        }
                        self.slots.push(Slot::default());
                        reg.at += n + tags.tool_start.len();
                        reg.open = true;
                        self.last = Some('>');
                        continue;
                    }
                    if !final_ && tags.tool_start.starts_with(rest) {
                        return Step::Hold; // a partial opener: wait for the rest of it
                    }
                    return Step::Text;
                }
            }
        }
    }

    /// Take the body between a call's tags: its name (everything before the first `<arg_key>`, or the whole body for a
    /// call with no arguments), and whether that name is a tool this request offered.
    fn close_call(&mut self, body: String) -> bool {
        let idx = self.slots.len() - 1;
        let name = match body.find(self.tags.arg_key) {
            Some(at) => py_strip(&body[..at]).to_string(),
            None => py_strip(&body).to_string(),
        };
        let valid = self.name_valid(&name);
        let s = &mut self.slots[idx];
        s.body = body;
        s.name = Some(name);
        s.valid = valid;
        valid
    }

    /// Make a live run's open call live once its name is complete and names a tool: send the name and the arguments'
    /// opening brace. `body` is the call's text so far, `closed` whether it ends at the closer.
    fn go_live(&mut self, idx: usize, body: &str, closed: bool, deltas: &mut Vec<ToolDelta>) {
        let Some(end) = body.find(self.tags.arg_key).or(closed.then_some(body.len())) else { return };
        let name = py_strip(&body[..end]);
        // only a declared name goes live: an undeclared one (`emit_undeclared`) is held, so prose after it still proves
        // the run was prose -- a client answering it with an unknown-tool error gains nothing from streaming it
        if name.contains(self.tags.think_start)
            || name.contains(self.tags.think_end)
            || !self.declared(name)
            || self.guard.iter().any(|g| g == name)
        {
            return; // the held rules decide it
        }
        let id = tool_call_id();
        let s = &mut self.slots[idx];
        s.name = Some(name.to_string());
        s.id = Some(id.clone());
        s.valid = true;
        s.args = Some(ArgStream::default());
        s.streamed = "{".to_string();
        deltas.push(ToolDelta { index: idx, id: Some(id), name: Some(name.to_string()), arguments: Some("{".into()) });
    }

    /// Send what `body`, a live call's text so far, settles of its arguments: each key once it is complete, a string
    /// value as it arrives, any other value once it ends, and the closing brace when `done`. The pieces join to
    /// `args_json` of the whole body, except that a repeated key is sent twice (JSON readers keep the last, as
    /// `args_json` does) and a value cut off by the end of the reply is closed rather than dropped.
    fn stream_args(&mut self, idx: usize, body: &str, done: bool, deltas: &mut Vec<ToolDelta>) {
        let tags = self.tags;
        let mut st = self.slots[idx].args.take().unwrap_or_default();
        let mut out = Vec::new();
        loop {
            if let Some(v) = st.value.as_mut() {
                let text = &body[v.start..];
                let (end, closed) = match text.find(tags.arg_value_end) {
                    Some(e) => (e, true),
                    None if done => (text.len(), true),
                    None => (text.len() - partial_tag(text, tags.arg_value_end), false),
                };
                match &v.types {
                    None => {
                        pyjson::string_body(&mut out, &text[v.sent..end]);
                        v.sent = end;
                        if closed {
                            out.push(b'"');
                        }
                    }
                    Some(types) if closed => coerce_str(&mut out, &text[..end], types),
                    Some(_) => {}
                }
                if !closed {
                    break;
                }
                st.at = (v.start + end + tags.arg_value_end.len()).min(body.len());
                st.value = None;
            }
            let Some(i) = body[st.at..].find(tags.arg_key) else { break };
            let kstart = st.at + i + tags.arg_key.len();
            match value_start(body, kstart, done, &tags) {
                Err(()) => break,
                Ok(None) => st.at = kstart - tags.arg_key.len() + 1,
                Ok(Some((kend, vstart))) => {
                    if st.keys > 0 {
                        out.extend_from_slice(b", ");
                    }
                    st.keys += 1;
                    let key = py_strip(&body[kstart..kend]);
                    pyjson::string(&mut out, key);
                    out.extend_from_slice(b": ");
                    let types = self.coerced_types(idx, key);
                    if types.is_none() {
                        out.push(b'"');
                    }
                    st.value = Some(OpenValue { start: vstart, types, sent: 0 });
                }
            }
        }
        if done {
            out.push(b'}');
        }
        self.slots[idx].args = Some(st);
        if out.is_empty() {
            return;
        }
        let piece = String::from_utf8(out).unwrap();
        self.slots[idx].streamed.push_str(&piece);
        deltas.push(ToolDelta { index: idx, id: None, name: None, arguments: Some(piece) });
    }

    /// The schema types `coerce_str` reads for `key` of slot `idx`'s tool, or None when any value comes out as a JSON
    /// string.
    fn coerced_types(&self, idx: usize, key: &str) -> Option<Vec<String>> {
        let name = self.slots[idx].name.as_deref()?;
        let schema = self.properties(name)?.get(key).filter(|s| s.is_object())?;
        let types = schema_types(schema);
        let other =
            |t: &String| matches!(alias(t).as_str(), "null" | "integer" | "number" | "boolean" | "object" | "array");
        types.iter().any(other).then_some(types)
    }

    fn properties(&self, name: &str) -> Option<&Map<String, Value>> {
        self.tools
            .get(name)
            .and_then(|f| f.get("parameters"))
            .and_then(Value::as_object)
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
    }

    /// The deltas for a run's calls, one each: nothing about them was streamed while the run was pending.
    fn emit_calls(&mut self, slot0: usize, deltas: &mut Vec<ToolDelta>) {
        let tags = self.tags;
        for i in slot0..self.slots.len() {
            if !self.slots[i].valid {
                continue;
            }
            let name = self.slots[i].name.clone().unwrap_or_default();
            let args = self.args_json(&name, &pairs(&self.slots[i].body, &tags));
            let id = self.slots[i].id.clone().unwrap_or_else(tool_call_id);
            self.slots[i].id = Some(id.clone());
            self.slots[i].streamed = args.clone();
            deltas.push(ToolDelta { index: i, id: Some(id), name: Some(name), arguments: Some(args) });
        }
        self.last = Some('>');
    }

    fn on_think(&mut self, tag: &str) {
        // A think tag separates the next opener from any preceding backtick in the raw reply.
        self.last = Some('>');
        self.fresh = true;
        self.in_calls_wrapper = false;
        match self.state {
            State::Reasoning => {
                if tag == self.tags.think_end {
                    self.state = State::Content;
                    self.reasoning_ended = true;
                }
            }
            State::Content => {
                if tag == self.tags.think_start {
                    self.state = State::Reasoning;
                }
            }
        }
    }

    /// A name the request offered (any name when it lists no functions, as before).
    fn declared(&self, name: &str) -> bool {
        !name.is_empty() && (self.tools.is_empty() || self.tools.contains_key(name))
    }
    /// A name a held run may call: a declared one, or with `emit_undeclared` one that looks like a function name.
    fn name_valid(&self, name: &str) -> bool {
        self.declared(name) || (self.undeclared && plausible_name(name))
    }
    fn args_json(&self, name: &str, pairs: &[(String, String)]) -> String {
        let mut params: Map<String, Value> = Map::new();
        for (k, v) in pairs {
            params.insert(k.clone(), Value::from(v.as_str()));
        }
        let props = self.properties(name);
        let mut out = Vec::with_capacity(64);
        out.push(b'{');
        for (i, (k, v)) in params.iter().enumerate() {
            if i > 0 {
                out.extend_from_slice(b", ");
            }
            pyjson::string(&mut out, k);
            out.extend_from_slice(b": ");
            match props.and_then(|p| p.get(k)).filter(|s| s.is_object()) {
                Some(schema) => coerce_str(&mut out, v.as_str().unwrap(), &schema_types(schema)),
                None => pyjson::value(&mut out, v),
            }
        }
        out.push(b'}');
        String::from_utf8(out).unwrap()
    }

    // ---- streaming API ------------------------------------------------------------------------------------------

    /// Feed newly decoded text; returns the DeltaMessage fields (None if empty).
    pub fn delta(&mut self, text: &str, finished: bool) -> Option<Delta> {
        let (mut reasoning, content, tools) = self.feed(text, finished);
        // a run still pending is not a call yet: only a decided or live one trims the whitespace-only content before it
        let valid_tools = self.slots.iter().any(|s| s.args.is_some())
            || (self.region.is_none() && self.slots.iter().any(|s| s.valid));
        if !reasoning.is_empty() {
            let comb = std::mem::take(&mut self.deferred_reasoning) + &reasoning;
            let trimmed = py_rstrip(&comb).len();
            self.deferred_reasoning = comb[trimmed..].to_string();
            reasoning = comb[..trimmed].to_string();
        } else if self.reasoning_ended {
            self.deferred_reasoning.clear();
        }
        let mut content = std::mem::take(&mut self.deferred_content) + &content;
        if !content.is_empty() && !self.content_has_nonws {
            if !content.chars().all(is_py_space) {
                self.content_has_nonws = true;
            } else if valid_tools {
                content.clear();
            } else if !finished {
                self.deferred_content = std::mem::take(&mut content);
            }
        }
        let d = Delta {
            content: (!content.is_empty()).then_some(content),
            reasoning: (!reasoning.is_empty() && self.include_reasoning).then_some(reasoning),
            tool_calls: coalesce(tools),
        };
        if d.content.is_none() && d.reasoning.is_none() && d.tool_calls.is_empty() {
            None
        } else {
            Some(d)
        }
    }

    // ---- non-streaming API --------------------------------------------------------------------------------------

    /// On a fresh parser: the whole output at once.
    pub fn parse_full(&mut self, text: &str) -> FullParse {
        let (r, c, _) = self.feed(text, true);
        let tags = self.tags;
        let mut calls = Vec::new();
        for s in &self.slots {
            if let (true, Some(name)) = (s.valid, s.name.as_deref().filter(|n| !n.is_empty())) {
                let id = s.id.clone().unwrap_or_else(tool_call_id);
                let args = match s.args {
                    Some(_) => s.streamed.clone(),
                    None => self.args_json(name, &pairs(&s.body, &tags)),
                };
                calls.push((id, name.to_string(), args));
            }
        }
        let reasoning = py_rstrip(&r);
        let content = if calls.is_empty() { c.as_str() } else { py_strip(&c) };
        FullParse {
            reasoning: (self.include_reasoning && !reasoning.is_empty()).then(|| reasoning.to_string()),
            content: (!content.is_empty()).then(|| content.to_string()),
            calls,
        }
    }
}

/// The first `tag` at or after `from` that does not sit inside an `<arg_value>...</arg_value>`.
///
/// The format has no escape, so an argument value may hold the tag as text; that text is part of the value and does not
/// end the call (or the reply's reasoning). `from` and the result are byte indices into `text`.
fn find_tag(text: &str, from: usize, tag: &str, tags: &Tags) -> Option<usize> {
    let mut at = from;
    while let Some(i) = text[at..].find(tag) {
        let abs = at + i;
        if !inside_value(&text[..abs], tags) {
            return Some(abs);
        }
        at = abs + tag.len();
    }
    None
}

/// The length of the longest proper prefix of `tag` that `text` ends with: bytes that may be the start of the tag.
fn partial_tag(text: &str, tag: &str) -> usize {
    let (t, g) = (text.as_bytes(), tag.as_bytes());
    (1..g.len().min(t.len() + 1)).rev().find(|&n| t.ends_with(&g[..n])).unwrap_or(0)
}

/// For a key whose text starts at `kstart`: where the key ends and its value starts, by `pairs`' rule (the first
/// `</arg_key>` followed by whitespace and `<arg_value>`). `Ok(None)` if no value follows the key, `Err` while more
/// text could still decide it.
fn value_start(body: &str, kstart: usize, done: bool, tags: &Tags) -> Result<Option<(usize, usize)>, ()> {
    let k1 = tags.arg_key_end;
    let v0 = tags.arg_value;
    let mut search = kstart;
    while let Some(j) = body[search..].find(k1) {
        let kend = search + j;
        let rest = body[kend + k1.len()..].trim_start_matches(is_py_space);
        if rest.starts_with(v0) {
            return Ok(Some((kend, body.len() - rest.len() + v0.len())));
        }
        if !done && v0.starts_with(rest) {
            return Err(());
        }
        search = kend + 1;
    }
    if done {
        Ok(None)
    } else {
        Err(())
    }
}

/// Whether `before` ends inside an `<arg_value>` that no `</arg_value>` has closed yet.
fn inside_value(before: &str, tags: &Tags) -> bool {
    match (before.rfind(tags.arg_value), before.rfind(tags.arg_value_end)) {
        (Some(v), Some(e)) => v > e,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// Longest undeclared name `plausible_name` takes, in bytes.
const NAME_MAX: usize = 128;

/// Whether `name`, which no tool of the request has, could be a function the model means to call: an identifier of
/// 1 to `NAME_MAX` bytes that starts with an ASCII letter or `_` and goes on with letters, digits, `_`, `-`, `.` and
/// `:` (OpenAI's `[a-zA-Z0-9_-]`, plus the separators namespaced tool names use). Prose between the tags -- spaces,
/// markup, a placeholder like `...` or `-`, a number -- stays prose.
pub(crate) fn plausible_name(name: &str) -> bool {
    name.len() <= NAME_MAX
        && name.bytes().next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
}

/// The byte index of the first character `str.strip()` would keep, if any.
fn earliest_nonspace(t: &str) -> Option<usize> {
    t.char_indices().find(|(_, c)| !is_py_space(*c)).map(|(i, _)| i)
}

fn coalesce(deltas: Vec<ToolDelta>) -> Vec<ToolDelta> {
    let mut merged: Vec<ToolDelta> = Vec::new();
    for d in deltas {
        match merged.iter_mut().find(|m| m.index == d.index) {
            None => merged.push(d),
            Some(m) => {
                if m.id.is_none() {
                    m.id = d.id;
                }
                if m.name.is_none() {
                    m.name = d.name;
                }
                if let Some(a) = d.arguments {
                    m.arguments.get_or_insert_with(String::new).push_str(&a);
                }
            }
        }
    }
    merged
}

/// `re.finditer(r'<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>', body, re.DOTALL)` -> (key.strip(), value)
fn pairs(body: &str, tags: &Tags) -> Vec<(String, String)> {
    let (k0, k1, v0, v1) = (tags.arg_key, tags.arg_key_end, tags.arg_value, tags.arg_value_end);
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = body[at..].find(k0) {
        let start = at + i;
        let kstart = start + k0.len();
        let mut found = None;
        // the lazy key group backtracks over every later </arg_key> until \s*<arg_value>...</arg_value> follows
        let mut search = kstart;
        while let Some(j) = body[search..].find(k1) {
            let kend = search + j;
            let after = &body[kend + k1.len()..];
            let ws = after.len() - after.trim_start_matches(is_py_space).len();
            let vstart = kend + k1.len() + ws;
            if body[vstart..].starts_with(v0) {
                if let Some(e) = body[vstart + v0.len()..].find(v1) {
                    let vend = vstart + v0.len() + e;
                    found = Some((kend, vstart + v0.len(), vend));
                    break;
                }
            }
            search = kend + 1;
        }
        match found {
            Some((kend, vs, ve)) => {
                out.push((py_strip(&body[kstart..kend]).to_string(), body[vs..ve].to_string()));
                at = ve + v1.len();
            }
            None => at = start + 1,
        }
    }
    out
}

// ---- schema coercion (vLLM tool_parsers/utils.py semantics) --------------------------------------------------------

fn schema_types(schema: &Value) -> Vec<String> {
    let mut types: Vec<String> = Vec::new();
    let add = |t: &str, types: &mut Vec<String>| {
        if !types.iter().any(|x| x == t) {
            types.push(t.to_string());
        }
    };
    let Some(o) = schema.as_object() else { return vec!["string".into()] };
    match o.get("type") {
        Some(Value::String(t)) => add(t, &mut types),
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).for_each(|t| add(t, &mut types)),
        _ => {}
    }
    if let Some(Value::Array(e)) = o.get("enum") {
        for v in e {
            let t = match v {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            };
            add(t, &mut types);
        }
    }
    for k in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(subs)) = o.get(k) {
            for s in subs {
                for t in schema_types(s) {
                    add(&t, &mut types);
                }
            }
        }
    }
    if types.is_empty() {
        types.push("string".into());
    }
    types
}

fn alias(t: &str) -> String {
    let t = py_strip(t).to_lowercase();
    match t.as_str() {
        "int" => "integer".into(),
        "float" => "number".into(),
        "bool" => "boolean".into(),
        "dict" => "object".into(),
        "list" => "array".into(),
        "str" => "string".into(),
        _ => t,
    }
}

/// Unicode decimal digits (category Nd): the code point of each block's zero (Unicode 16, CPython 3.14's table).
const ND_ZEROS: [u32; 76] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6, 0xE50, 0xED0,
    0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620,
    0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136,
    0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950, 0x11BF0,
    0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE, 0x1D7D8,
    0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
];

/// What CPython's int()/float() parse after `_PyUnicode_TransformDecimalAndSpaceToASCII`: Unicode digits become
/// ASCII digits, Unicode whitespace a space; any other non-ASCII character makes the text invalid.
fn py_ascii_numeric(s: &str) -> Option<String> {
    s.chars()
        .map(|c| {
            if c.is_ascii() {
                return Some(c);
            }
            if is_py_space(c) {
                return Some(' ');
            }
            let u = c as u32;
            let z = ND_ZEROS.iter().rev().find(|&&z| z <= u)?;
            (u - z < 10).then(|| char::from(b'0' + (u - z) as u8))
        })
        .collect()
}

/// Python `int(s)`: surrounding whitespace, a sign, digits with single underscores between digits.
/// Returns the canonical decimal text (arbitrary size, like a Python int).
fn py_int(s: &str) -> Option<String> {
    let s = py_ascii_numeric(s)?;
    let s = py_strip(&s);
    let (neg, digits) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let b = digits.as_bytes();
    if b.is_empty() || b[0] == b'_' || b[b.len() - 1] == b'_' {
        return None;
    }
    let mut clean = String::with_capacity(b.len());
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'0'..=b'9' => clean.push(c as char),
            b'_' if b[i - 1] != b'_' => {}
            _ => return None,
        }
    }
    let trimmed = clean.trim_start_matches('0');
    if trimmed.is_empty() {
        return Some("0".into());
    }
    Some(if neg { format!("-{trimmed}") } else { trimmed.to_string() })
}

/// Python `float(s)`.
fn py_float(s: &str) -> Option<f64> {
    let s = py_ascii_numeric(s)?;
    let s = py_strip(&s);
    let s: std::borrow::Cow<str> = if s.contains('_') {
        let b = s.as_bytes();
        for (i, &c) in b.iter().enumerate() {
            if c == b'_' && !(i > 0 && b[i - 1].is_ascii_digit() && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
                return None;
            }
        }
        s.replace('_', "").into()
    } else {
        s.into()
    };
    let l = s.to_ascii_lowercase();
    let body = l.trim_start_matches(['+', '-']);
    if body.len() + 1 < l.len() {
        return None; // more than one sign
    }
    if matches!(body, "inf" | "infinity" | "nan") {
        let neg = l.starts_with('-');
        return Some(match (body, neg) {
            ("nan", _) => f64::NAN,
            (_, true) => f64::NEG_INFINITY,
            _ => f64::INFINITY,
        });
    }
    if body.is_empty() || !body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'+' | b'-')) {
        return None;
    }
    s.parse::<f64>().ok()
}

fn coerce_str(out: &mut Vec<u8>, value: &str, types: &[String]) {
    let types: Vec<String> = types.iter().map(|t| alias(t)).collect();
    let has = |t: &str| types.iter().any(|x| x == t);
    for cand in ["null", "integer", "number", "boolean", "object", "array", "string"] {
        if !has(cand) {
            continue;
        }
        match cand {
            "null" => {
                if value.to_lowercase() == "null" {
                    out.extend_from_slice(b"null");
                    return;
                }
            }
            "string" => {
                pyjson::string(out, value);
                return;
            }
            "integer" => {
                if let Some(i) = py_int(value) {
                    out.extend_from_slice(i.as_bytes());
                    return;
                }
            }
            "number" => {
                if let Some(f) = py_float(value) {
                    if f.is_finite() {
                        if f == f.trunc() {
                            out.extend_from_slice(pyjson::integral_float_text(f).as_bytes());
                        } else {
                            pyjson::float(out, f);
                        }
                        return;
                    }
                }
            }
            "boolean" => {
                let v = value.to_lowercase();
                match py_strip(&v) {
                    "true" | "1" => {
                        out.extend_from_slice(b"true");
                        return;
                    }
                    "false" | "0" => {
                        out.extend_from_slice(b"false");
                        return;
                    }
                    _ => {}
                }
            }
            _ => {
                if let Ok(p) = serde_json::from_str::<Value>(value) {
                    if (cand == "object" && p.is_object()) || (cand == "array" && p.is_array()) {
                        pyjson::value(out, &p);
                        return;
                    }
                }
            }
        }
    }
    pyjson::string(out, value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_current_date", "description": null, "parameters": {}}},
               {"type": "function", "function": {"name": "get_weather", "description": null, "parameters": {
                   "type": "object", "properties": {"city": {"type": "string"}, "date": {"type": "string"},
                                                     "days": {"type": "integer"}, "metric": {"type": "boolean"}}}}}])
    }

    fn full(text: &str) -> FullParse {
        GlmParser::new(Some(&tools()), &json!("auto"), true).parse_full(text)
    }

    #[test]
    fn reasoning_and_content() {
        let r = full("Let me think.  \n</think>\n\nThe answer.");
        assert_eq!(r.reasoning.as_deref(), Some("Let me think."));
        assert_eq!(r.content.as_deref(), Some("\n\nThe answer."));
        assert!(r.calls.is_empty());
    }

    /// Thinking off withholds the reasoning: none of it reaches `reasoning` or `content`, whole or streamed.
    #[test]
    fn include_reasoning_false_drops_the_reasoning_without_leaking_it_to_content() {
        let cases: [(&str, Option<&str>, usize); 4] = [
            ("Secret reasoning step.</think>Clean chat answer.", Some("Clean chat answer."), 0),
            ("<think>Secret reasoning step.</think>Clean chat answer.", Some("Clean chat answer."), 0),
            (
                "Secret reasoning</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                 </tool_call>",
                None,
                1,
            ),
            ("Unfinished secret thought", None, 0),
        ];
        let new = || GlmParser::new(Some(&tools()), &json!("auto"), false);
        for (text, want, n_calls) in cases {
            let f = new().parse_full(text);
            assert_eq!((f.reasoning.as_deref(), f.content.as_deref(), f.calls.len()), (None, want, n_calls), "{text}");
            if n_calls == 1 {
                assert_eq!((f.calls[0].1.as_str(), f.calls[0].2.as_str()), ("get_weather", r#"{"city": "Paris"}"#));
            }
            let chars: Vec<char> = text.chars().collect();
            for size in [1, 2, 5, 64] {
                let mut p = new();
                let (mut content, mut calls) = (String::new(), 0);
                for (i, ch) in chars.chunks(size).enumerate() {
                    let s: String = ch.iter().collect();
                    if let Some(d) = p.delta(&s, (i + 1) * size >= chars.len()) {
                        assert!(d.reasoning.is_none(), "{text} by {size}");
                        content += d.content.as_deref().unwrap_or("");
                        calls += d.tool_calls.iter().filter(|t| t.name.is_some()).count();
                    }
                }
                assert!(!content.contains("ecret"), "{text} by {size}: {content}");
                assert_eq!((content.as_str(), calls), (want.unwrap_or(""), n_calls), "{text} by {size}");
            }
        }
    }

    #[test]
    fn content_first_has_no_reasoning() {
        let r = GlmParser::new(Some(&tools()), &json!("auto"), true).content_first().parse_full("Hi there!");
        assert!(r.reasoning.is_none());
        assert_eq!(r.content.as_deref(), Some("Hi there!"));
    }

    #[test]
    fn tool_call_coerced() {
        let r = full(
            "hmm</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
             <arg_key>days</arg_key>\n<arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>True</arg_value></tool_call>",
        );
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].1, "get_weather");
        assert_eq!(r.calls[0].2, r#"{"city": "Paris", "days": 3, "metric": true}"#);
        assert!(r.content.is_none());
    }

    #[test]
    fn stream_equals_full() {
        let text = "Think a bit.</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                    <arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let f = full(text);
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true);
        let chars: Vec<char> = text.chars().collect();
        let (mut args, mut reasoning, mut content) = (String::new(), String::new(), String::new());
        for (i, ch) in chars.chunks(3).enumerate() {
            let s: String = ch.iter().collect();
            if let Some(d) = p.delta(&s, (i + 1) * 3 >= chars.len()) {
                reasoning += d.reasoning.as_deref().unwrap_or("");
                content += d.content.as_deref().unwrap_or("");
                for t in d.tool_calls {
                    args += t.arguments.as_deref().unwrap_or("");
                }
            }
        }
        assert_eq!(args, f.calls[0].2);
        assert_eq!(Some(reasoning), f.reasoning);
        assert_eq!(content, "Sure.");
    }

    #[test]
    fn python_int_and_float() {
        assert_eq!(py_int(" 1_000 ").as_deref(), Some("1000"));
        assert_eq!(py_int("-007").as_deref(), Some("-7"));
        assert_eq!(py_int("1__0"), None);
        assert_eq!(py_int("1.0"), None);
        assert_eq!(py_float("1e3"), Some(1000.0));
        assert_eq!(py_float(" -Infinity "), Some(f64::NEG_INFINITY));
        assert_eq!(py_float("1_0.5"), Some(10.5));
        assert_eq!(py_float("abc"), None);
        assert_eq!(py_float("--1"), None);
        assert_eq!(py_int("３").as_deref(), Some("3"));
        assert_eq!(py_int("\u{3000}-١٢\u{a0}").as_deref(), Some("-12"));
        assert_eq!(py_float("１.５"), Some(1.5));
        assert_eq!(py_int("3x"), None);
        assert_eq!(py_int("三"), None);
    }

    #[test]
    fn arg_regex_backtracks_like_python() {
        let p = pairs("<arg_key>a</arg_key>x</arg_key> <arg_value>1</arg_value>", &GLM_TAGS);
        assert_eq!(p, vec![("a</arg_key>x".to_string(), "1".to_string())]);
        assert!(pairs("<arg_key>a</arg_key><arg_value>1", &GLM_TAGS).is_empty());
    }
    /// Feed `text` in `chunk`-sized pieces and accumulate what a client would (ids differ per run, so compare names and
    /// arguments, as `stream_equals_full` does).
    fn streamed(text: &str, chunk: usize) -> FullParse {
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true);
        let chars: Vec<char> = text.chars().collect();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + chunk).min(chars.len());
            let s: String = chars[i..end].iter().collect();
            i = end;
            if let Some(d) = p.delta(&s, i >= chars.len()) {
                reasoning += d.reasoning.as_deref().unwrap_or("");
                content += d.content.as_deref().unwrap_or("");
                for t in d.tool_calls {
                    while calls.len() <= t.index {
                        calls.push((String::new(), String::new(), String::new()));
                    }
                    if let Some(n) = t.name {
                        calls[t.index].1 = n;
                    }
                    if let Some(a) = t.arguments {
                        calls[t.index].2 += &a;
                    }
                }
            }
        }
        FullParse {
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            content: (!content.is_empty()).then_some(content),
            calls,
        }
    }

    // A reply the model *writes about* a call and one it *makes* are the same bytes: what tells them apart is that a
    // call it makes is the reply's last segment. Everything below is prose, and none of it may lose text.

    /// A documented example in the answer is content, not a call (it used to end the reasoning and be promoted).
    #[test]
    fn prose_example_is_not_a_call() {
        let text = "</think>Call it like <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                    </tool_call> in your code.";
        let r = full(text);
        assert!(r.calls.is_empty());
        assert_eq!(r.reasoning, None);
        assert_eq!(
            r.content.as_deref(),
            Some(
                "Call it like <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> \
                  in your code."
            )
        );
    }

    /// The same inside reasoning: the raw text goes back to the reasoning, which the later `</think>` still closes.
    #[test]
    fn prose_example_in_reasoning_stays_reasoning() {
        let r = full(
            "Think about <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> \
                      a bit.</think>Here.",
        );
        assert!(r.calls.is_empty());
        assert_eq!(
            r.reasoning.as_deref(),
            Some("Think about <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> a bit.")
        );
        assert_eq!(r.content.as_deref(), Some("Here."));
    }

    /// A backtick before a think tag is not adjacent to the tool opener after that tag.
    #[test]
    fn backtick_before_think_end_does_not_quote_a_call() {
        let text = "Use `get_weather`</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
        let r = full(text);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.reasoning.as_deref(), Some("Use `get_weather`"));
        assert_eq!(r.calls[0].2, r#"{"city": "Paris"}"#);
        for chunk in [1, 2, 7, 11, 4096] {
            let s = streamed(text, chunk);
            assert_eq!(s.calls.len(), 1, "chunk {chunk}");
            assert_eq!(s.calls[0].2, r.calls[0].2);
            assert_eq!(s.reasoning, r.reasoning);
            assert_eq!(s.content, r.content);
        }
    }

    /// An opener right after a backtick is inline code, even when the reply ends with it (the trailing rule cannot tell).
    #[test]
    fn inline_code_opener_is_not_a_call() {
        let quoted = "</think>Write `<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                      </tool_call>";
        let r = full(quoted);
        assert!(r.calls.is_empty());
        assert_eq!(
            r.content.as_deref(),
            Some("Write `<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>")
        );
        // without the backtick the same text is the model's call
        let plain = quoted.replacen("`<tool_call>", "<tool_call>", 1);
        let r = full(&plain);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].2, r#"{"city": "Paris"}"#);
    }

    /// An opener the reply never closes is prose, and the text after it is kept (`used to be swallowed whole`).
    #[test]
    fn unterminated_opener_keeps_its_text() {
        let text = "</think>The format is <tool_call>get_weather and then the arguments.";
        let r = full(text);
        assert!(r.calls.is_empty());
        assert_eq!(r.content.as_deref(), Some("The format is <tool_call>get_weather and then the arguments."));
    }

    /// A call whose name is not one of the request's tools is prose, tags and all (the text used to be dropped).
    #[test]
    fn unknown_name_keeps_its_text() {
        let text = "</think>Use <tool_call>nope<arg_key>a</arg_key><arg_value>1</arg_value></tool_call> here.";
        let r = full(text);
        assert!(r.calls.is_empty());
        assert_eq!(
            r.content.as_deref(),
            Some("Use <tool_call>nope<arg_key>a</arg_key><arg_value>1</arg_value></tool_call> here.")
        );
    }

    fn emitting() -> GlmParser {
        GlmParser::new(Some(&tools()), &json!("auto"), true).emit_undeclared(true)
    }

    /// Feed `text` to `p` in `chunk`-sized pieces; return (content, [(name, arguments)]) as a client would assemble them.
    fn stream_with(mut p: GlmParser, text: &str, chunk: usize) -> (String, Vec<(String, String)>) {
        let chars: Vec<char> = text.chars().collect();
        let mut content = String::new();
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + chunk).min(chars.len());
            let s: String = chars[i..end].iter().collect();
            i = end;
            if let Some(d) = p.delta(&s, i >= chars.len()) {
                content += d.content.as_deref().unwrap_or("");
                for t in d.tool_calls {
                    while calls.len() <= t.index {
                        calls.push(Default::default());
                    }
                    if let Some(n) = t.name {
                        calls[t.index].0 = n;
                    }
                    calls[t.index].1 += t.arguments.as_deref().unwrap_or("");
                }
            }
        }
        (content, calls)
    }

    /// `--undeclared-tool-calls emit`: a call to a name the request did not declare is a call, whole and streamed, when
    /// the reply ends with it (it is held even where a declared call would go live). Its arguments are strings: there is
    /// no schema to coerce by.
    #[test]
    fn undeclared_name_is_a_call_when_emitting() {
        for text in [
            "</think><tool_call>tool_describe<arg_key>names</arg_key><arg_value>web_search</arg_value>\
             <arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
            "</think>Let me look. <tool_call>tool_describe<arg_key>names</arg_key><arg_value>web_search</arg_value>\
             <arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
            "Plan.\n<tool_call>tool_describe<arg_key>names</arg_key><arg_value>web_search</arg_value>\
             <arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
        ] {
            let r = emitting().parse_full(text);
            assert_eq!(r.calls.len(), 1, "{text:?}");
            assert_eq!(r.calls[0].1, "tool_describe");
            assert_eq!(r.calls[0].2, r#"{"names": "web_search", "n": "3"}"#);
            assert!(r.content.as_deref().is_none_or(|c| !c.contains("<tool_call>")), "{text:?}");
            for chunk in [1, 2, 3, 7, 4096] {
                let (content, calls) = stream_with(emitting(), text, chunk);
                assert_eq!(calls, vec![(r.calls[0].1.clone(), r.calls[0].2.clone())], "chunk {chunk} of {text:?}");
                assert!(!content.contains("<tool_call>"), "chunk {chunk} of {text:?}");
            }
        }
        // a declared call next to an undeclared one: both are calls, in order
        let r = emitting().parse_full(
            "</think><tool_call>get_current_date</tool_call><tool_call>mcp.files:read<arg_key>path</arg_key>\
             <arg_value>a</arg_value></tool_call>",
        );
        let names: Vec<&str> = r.calls.iter().map(|c| c.1.as_str()).collect();
        assert_eq!(names, ["get_current_date", "mcp.files:read"]);
    }

    /// Emitting changes only which names count: prose about a call stays prose, and so does a "name" that is not one.
    #[test]
    fn emitting_keeps_prose_prose() {
        for text in [
            "</think>Use <tool_call>nope<arg_key>a</arg_key><arg_value>1</arg_value></tool_call> here.",
            "</think>Like this:\n```\n<tool_call>nope</tool_call>\n```\n",
            "</think>Write `<tool_call>nope</tool_call>",
            "</think>The tags are <tool_call>the name, then the arguments</tool_call>",
            "</think><tool_call>a <b>c</b></tool_call>",
            "</think>The format is <tool_call>nope and then the arguments.",
            "Think <tool_call>nope here</think>Done.",
            // not identifiers: placeholders, numbers, words with spaces or slashes
            "</think>The placeholder is <tool_call>...</tool_call>",
            "</think>Done.<tool_call>-</tool_call>",
            "</think>Score:<tool_call>10</tool_call>",
            "</think><tool_call>.hidden</tool_call>",
            "</think><tool_call>get weather</tool_call>",
            "</think><tool_call>fs/read</tool_call>",
            // an undeclared call where a declared one would go live is held: prose after it makes it prose
            "</think>I agree.<tool_call>yes</tool_call> That is all.",
            "</think>I'd write it as:<tool_call>example_tool<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>\n\
             That's the format.",
        ] {
            let off = full(text);
            let on = emitting().parse_full(text);
            assert!(on.calls.is_empty(), "{text:?}");
            assert_eq!((on.reasoning, on.content), (off.reasoning, off.content), "{text:?}");
            for chunk in [1, 3, 4096] {
                let (_, calls) = stream_with(emitting(), text, chunk);
                assert!(calls.is_empty(), "chunk {chunk} of {text:?}");
            }
        }
        let long = format!("</think><tool_call>{}</tool_call>", "a".repeat(NAME_MAX + 1));
        assert!(emitting().parse_full(&long).calls.is_empty());
        let longest = format!("</think><tool_call>{}</tool_call>", "a".repeat(NAME_MAX));
        assert_eq!(emitting().parse_full(&longest).calls.len(), 1);
    }

    /// The flag off is today's behaviour: the undeclared call is prose, whole and streamed.
    #[test]
    fn undeclared_name_is_text_by_default() {
        let text =
            "</think><tool_call>tool_describe<arg_key>names</arg_key><arg_value>web_search</arg_value></tool_call>";
        let r = full(text);
        assert!(r.calls.is_empty());
        assert_eq!(r.content.as_deref(), Some(&text["</think>".len()..]));
        let (content, calls) = stream_with(GlmParser::new(Some(&tools()), &json!("auto"), true), text, 2);
        assert!(calls.is_empty());
        assert_eq!(content, &text["</think>".len()..]);
    }

    /// A held call followed by prose is prose too (the model writes about the call, then goes on).
    #[test]
    fn a_held_call_followed_by_prose_is_prose() {
        let r = full(
            "</think>See <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> \
                      and that is how you ask.",
        );
        assert!(r.calls.is_empty());
        assert_eq!(
            r.content.as_deref(),
            Some(
                "See <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> and that \
                  is how you ask."
            )
        );
    }

    /// A live call stays a call when prose follows it: the prose is content.
    #[test]
    fn a_live_call_followed_by_prose_is_a_call() {
        let r = full(
            "</think>\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> \
                      and that is how you ask.",
        );
        assert_eq!(r.calls[0].2, r#"{"city": "Paris"}"#);
        assert_eq!(r.content.as_deref(), Some("and that is how you ask."));
    }

    /// A live call's name goes out once it is read, a string value as it arrives, any other value once it ends.
    #[test]
    fn live_call_streams_as_it_is_generated() {
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true);
        let mut step = |text: &str| {
            let d = p.delta(text, false).unwrap_or_default();
            let t = d.tool_calls.first();
            (t.and_then(|t| t.name.clone()), t.and_then(|t| t.arguments.clone()), d.content)
        };
        assert_eq!(step("Checking.</think>\n<tool_call>get_wea"), (None, None, None));
        assert_eq!(step("ther<arg_key>ci"), (Some("get_weather".into()), Some("{".into()), None));
        assert_eq!(step("ty</arg_key><arg_value>Par"), (None, Some(r#""city": "Par"#.into()), None));
        assert_eq!(step("is \"x\"</arg_val"), (None, Some(r#"is \"x\""#.into()), None));
        assert_eq!(step("ue><arg_key>days</arg_key><arg_value>3"), (None, Some(r#"", "days": "#.into()), None));
        assert_eq!(step("</arg_value></tool_call>"), (None, Some("3}".into()), None));
    }

    /// The repeated-tool-call guard: a guarded name never streams, the guard reads the held call, and dropping it
    /// leaves the parser where it was before the opener.
    #[test]
    fn a_guarded_call_is_held_and_can_be_taken_back() {
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true).guard_names(vec!["get_weather".into()]);
        let d = p.delta("Checking.</think>Sure.", false).unwrap();
        assert_eq!(d.content.as_deref(), Some("Sure."));
        let fed = p.fed_bytes();
        assert_eq!(p.pending_calls(), None);
        assert!(p.delta("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Par", false).is_none());
        assert_eq!(p.pending_calls(), None); // unfinished: prose if the reply ended here
        assert!(p.delta("is</arg_value></tool_call>", false).is_none());
        assert_eq!(p.pending_calls(), Some(vec![("get_weather".into(), r#"{"city": "Paris"}"#.into())]));
        let block = p.pending_bytes().unwrap();
        assert_eq!(p.fed_bytes() - block, fed);
        p.drop_pending();
        assert_eq!((p.fed_bytes(), p.pending_calls(), p.pending_bytes()), (fed, None, None));
        // the reply goes on from before the opener: an unguarded call streams live as before
        let d = p.delta("<tool_call>get_current_date</tool_call>", false).unwrap();
        assert_eq!(d.tool_calls[0].name.as_deref(), Some("get_current_date"));
        // the guarded call left alone goes out at the end, as a held call does
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true).guard_names(vec!["get_weather".into()]);
        assert!(p
            .delta(
                "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
                false
            )
            .is_none());
        let d = p.delta("", true).unwrap();
        assert_eq!((d.tool_calls.len(), d.tool_calls[0].name.as_deref()), (1, Some("get_weather")));
        // a live call already streamed cannot be taken back, even with a guarded call after it
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true).guard_names(vec!["get_weather".into()]);
        let d = p.delta("</think><tool_call>get_current_date</tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", false).unwrap();
        assert_eq!(d.tool_calls[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(p.pending_calls(), None);
    }

    /// Calls after a space or newline in the answer, in reasoning or in a fence are held until the reply ends.
    #[test]
    fn other_calls_are_held() {
        for text in [
            "</think>Sure. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "</think>Sure:\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "Plan.\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "</think>```\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        ] {
            let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true);
            let d = p.delta(text, false).unwrap_or_default();
            assert!(d.tool_calls.is_empty(), "{text:?}");
        }
    }

    /// A live call cut off by the end of the reply keeps the arguments it streamed, closed.
    #[test]
    fn cut_off_live_call_is_closed() {
        let r = full("</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Par");
        assert_eq!(r.calls[0].2, r#"{"city": "Par"}"#);
        assert_eq!(r.content, None);
    }

    /// A fenced example: the closing fence is text after the call, so the run is prose.
    #[test]
    fn fenced_example_is_prose() {
        let text = "</think>Like this:\n```\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                    </tool_call>\n```\n";
        let r = full(text);
        assert!(r.calls.is_empty());
        assert!(r.content.as_deref().unwrap().contains("```"));
    }

    /// The format has no escape, so an argument value may hold the closing tag: it is part of the value, not the end.
    #[test]
    fn closer_inside_an_argument_value() {
        let r = full(
            "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>a </tool_call> \
                      b</arg_value></tool_call>",
        );
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].2, r#"{"city": "a </tool_call> b"}"#);
        assert_eq!(r.content, None);
    }

    /// A think tag inside an open call means the reply moved on: the "call" was reasoning, and the answer follows.
    #[test]
    fn think_tag_in_an_open_call_is_prose() {
        let r = full("Think <tool_call>get_weather here</think>Done.");
        assert!(r.calls.is_empty());
        assert_eq!(r.reasoning.as_deref(), Some("Think <tool_call>get_weather here"));
        assert_eq!(r.content.as_deref(), Some("Done."));
    }

    /// Two real calls in a row are both calls (a zero-argument one included).
    #[test]
    fn trailing_calls_are_all_reported() {
        let r = full(
            "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>\
                      <tool_call>get_current_date</tool_call>",
        );
        assert_eq!(r.calls.len(), 2);
        assert_eq!(r.calls[0].1, "get_weather");
        assert_eq!(r.calls[0].2, r#"{"city": "Paris"}"#);
        assert_eq!(r.calls[1].1, "get_current_date");
        assert_eq!(r.calls[1].2, "{}");
    }

    /// A held run gives the same answer streamed, whatever the chunk size.
    #[test]
    fn prose_streams_the_same_as_a_whole_reply() {
        let cases = [
            "</think>Call it like <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> in your code.",
            "Think <tool_call>get_weather here</think>Done.",
            "</think>The format is <tool_call>get_weather and then the arguments.",
            "</think>Use `<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> sure.",
            "Think <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call> a bit.</think>Done.",
            "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call><tool_call>get_current_date</tool_call>",
            "</think>Like this:\n```\n<tool_call>get_current_date</tool_call>\n```\n",
            "hmm</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Pa<ris</arg_value>\
             <arg_key>days</arg_key>\n<arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>True</arg_value></tool_call>",
            "</think>\n<tool_call>get_weather<arg_key>a</arg_key>x</arg_key> <arg_value>1</arg_value></tool_call>",
            "</think>\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris",
        ];
        // streamed content after a call keeps whitespace that a whole reply strips
        let strip = |c: Option<String>| c.map(|c| py_strip(&c).to_string()).filter(|c| !c.is_empty());
        for text in cases {
            let f = full(text);
            for chunk in [1usize, 2, 3, 5, 11] {
                let s = streamed(text, chunk);
                assert_eq!(
                    (
                        s.reasoning,
                        strip(s.content),
                        s.calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect::<Vec<_>>()
                    ),
                    (
                        f.reasoning.clone(),
                        strip(f.content.clone()),
                        f.calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect()
                    ),
                    "chunk {chunk} of {text:?}"
                );
            }
        }
    }

    fn hy4_full(text: &str) -> FullParse {
        GlmParser::new(Some(&tools()), &json!("auto"), true).with_hy4_tags().parse_full(text)
    }

    fn hy4_streamed(text: &str, chunk: usize) -> FullParse {
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true).with_hy4_tags();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for (i, ch) in chars.chunks(chunk).enumerate() {
            let s: String = ch.iter().collect();
            if let Some(d) = p.delta(&s, (i + 1) * chunk >= chars.len()) {
                if let Some(r) = d.reasoning {
                    reasoning.push_str(&r);
                }
                if let Some(c) = d.content {
                    content.push_str(&c);
                }
                for td in d.tool_calls {
                    while calls.len() <= td.index {
                        calls.push((String::new(), String::new(), String::new()));
                    }
                    if let Some(id) = td.id {
                        calls[td.index].0 = id;
                    }
                    if let Some(name) = td.name {
                        calls[td.index].1 = name;
                    }
                    if let Some(args) = td.arguments {
                        calls[td.index].2.push_str(&args);
                    }
                }
            }
        }
        FullParse {
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            content: (!content.is_empty()).then_some(content),
            calls: calls.into_iter().filter(|c| !c.1.is_empty()).collect(),
        }
    }

    #[test]
    fn hy4_reasoning_and_wrapped_tool_calls_full_and_streamed() {
        // Exact repro shapes from live Hy4-flash output: single call with coercion, parallel calls after prose,
        // zero-arg call, whitespace around wrapper, and bare unwrapped call.
        let single = "We need to call get_weather.</think:opensource>\
            <tool_calls:opensource><tool_call:opensource>get_weather\
            <arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>\
            <arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>\
            <arg_key:opensource>metric</arg_key:opensource><arg_value:opensource>true</arg_value:opensource>\
            </tool_call:opensource></tool_calls:opensource>";
        let r = hy4_full(single);
        assert_eq!(r.reasoning.as_deref(), Some("We need to call get_weather."));
        assert_eq!(r.content, None);
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.calls[0].1, "get_weather");
        assert_eq!(r.calls[0].2, r#"{"city": "Paris", "days": 3, "metric": true}"#);

        let multi = "</think:opensource>I'll check both.<tool_calls:opensource>\
            <tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource>\
            <tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource>";
        let rm = hy4_full(multi);
        assert_eq!(rm.reasoning, None);
        assert_eq!(rm.content.as_deref(), Some("I'll check both."));
        assert_eq!(rm.calls.len(), 2);
        assert_eq!((rm.calls[0].1.as_str(), rm.calls[0].2.as_str()), ("get_weather", r#"{"city": "Paris"}"#));
        assert_eq!((rm.calls[1].1.as_str(), rm.calls[1].2.as_str()), ("get_current_date", "{}"));

        // Closer inside an argument value must stay part of the argument value.
        let nested = "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather\
            <arg_key:opensource>city</arg_key:opensource>\
            <arg_value:opensource>a </tool_call:opensource></tool_calls:opensource> b</arg_value:opensource>\
            </tool_call:opensource></tool_calls:opensource>";
        let rn = hy4_full(nested);
        assert_eq!(rn.content, None);
        assert_eq!(rn.calls.len(), 1);
        assert_eq!(rn.calls[0].2, r#"{"city": "a </tool_call:opensource></tool_calls:opensource> b"}"#);

        // Prose, reasoning, code fence, inline code, and empty wrapper stay verbatim text.
        let fenced = "</think:opensource>Example:\n```\n<tool_calls:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource>\n```\n";
        let rf = hy4_full(fenced);
        assert!(rf.calls.is_empty());
        assert!(rf.content.as_deref().unwrap().contains("<tool_calls:opensource>"));
        assert!(rf.content.as_deref().unwrap().contains("</tool_calls:opensource>"));

        let in_reasoning = "Consider <tool_calls:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource> first.</think:opensource>No call needed.";
        let rr = hy4_full(in_reasoning);
        assert!(rr.calls.is_empty());
        assert_eq!(rr.reasoning.as_deref(), Some("Consider <tool_calls:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource> first."));
        assert_eq!(rr.content.as_deref(), Some("No call needed."));

        let empty_wrap = "</think:opensource><tool_calls:opensource></tool_calls:opensource>";
        let re = hy4_full(empty_wrap);
        assert!(re.calls.is_empty());
        assert_eq!(re.content.as_deref(), Some("<tool_calls:opensource></tool_calls:opensource>"));

        // Truncated live call is closed cleanly without leaking tags.
        let cut = "</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par";
        let rc = hy4_full(cut);
        assert_eq!(rc.content, None);
        assert_eq!(rc.calls.len(), 1);
        assert_eq!(rc.calls[0].2, r#"{"city": "Par"}"#);

        // Held call after newline (whitespace before `<tool_calls:opensource>`): decided at EOF.
        let after_nl = "plan</think:opensource>Here:\n<tool_calls:opensource>\n<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Lyon</arg_value:opensource></tool_call:opensource>\n</tool_calls:opensource>";
        let rnl = hy4_full(after_nl);
        assert_eq!(rnl.reasoning.as_deref(), Some("plan"));
        assert_eq!(rnl.content.as_deref(), Some("Here:"));
        assert_eq!(rnl.calls.len(), 1);
        assert_eq!(rnl.calls[0].2, r#"{"city": "Lyon"}"#);

        // Bare call without `<tool_calls:opensource>` wrapper also works.
        let bare = "</think:opensource><tool_call:opensource>get_current_date</tool_call:opensource>";
        let rb = hy4_full(bare);
        assert_eq!(rb.content, None);
        assert_eq!(rb.calls.len(), 1);
        assert_eq!((rb.calls[0].1.as_str(), rb.calls[0].2.as_str()), ("get_current_date", "{}"));

        // Every case streams identically to full parse at every chunk size.
        let cases = [
            single,
            multi,
            nested,
            fenced,
            in_reasoning,
            empty_wrap,
            cut,
            after_nl,
            bare,
            "</think:opensource>Use `<tool_calls:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource>` here.",
            "</think:opensource>Call <tool_calls:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource> then continue.",
            "hmm</think:opensource>\n<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource><tool_call:opensource>get_current_date</tool_call:opensource></tool_calls:opensource>",
        ];
        let strip = |c: Option<String>| c.map(|c| py_strip(&c).to_string()).filter(|c| !c.is_empty());
        for text in cases {
            let f = hy4_full(text);
            for chunk in [1usize, 2, 3, 5, 11, 17] {
                let s = hy4_streamed(text, chunk);
                assert_eq!(
                    (
                        s.reasoning,
                        strip(s.content),
                        s.calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect::<Vec<_>>()
                    ),
                    (
                        f.reasoning.clone(),
                        strip(f.content.clone()),
                        f.calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect()
                    ),
                    "hy4 chunk {chunk} of {text:?}"
                );
            }
        }
    }

    #[test]
    fn hy4_no_tools_and_undeclared_and_guard_pending() {
        // Without tools (or tool_choice=none), think tags still split but tool tags stay literal text.
        let raw = "thought</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather</tool_call:opensource></tool_calls:opensource>";
        let no_tools = GlmParser::new(None, &json!("auto"), true).with_hy4_tags().parse_full(raw);
        assert_eq!(no_tools.reasoning.as_deref(), Some("thought"));
        assert_eq!(no_tools.content.as_deref(), Some("<tool_calls:opensource><tool_call:opensource>get_weather</tool_call:opensource></tool_calls:opensource>"));
        assert!(no_tools.calls.is_empty());

        let tc_none = GlmParser::new(Some(&tools()), &json!("none"), true).with_hy4_tags().parse_full(raw);
        assert!(tc_none.calls.is_empty());
        assert_eq!(tc_none.content.as_deref(), no_tools.content.as_deref());

        // Undeclared tool call: emitted when emit_undeclared(true), kept as prose when false.
        let unk = "</think:opensource><tool_calls:opensource><tool_call:opensource>custom_fn<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let emitted = GlmParser::new(Some(&tools()), &json!("auto"), true).with_hy4_tags().emit_undeclared(true).parse_full(unk);
        assert_eq!(emitted.content, None);
        assert_eq!(emitted.calls.len(), 1);
        assert_eq!((emitted.calls[0].1.as_str(), emitted.calls[0].2.as_str()), ("custom_fn", r#"{"k": "v"}"#));
        let kept = GlmParser::new(Some(&tools()), &json!("auto"), true).with_hy4_tags().emit_undeclared(false).parse_full(unk);
        assert!(kept.calls.is_empty());
        assert_eq!(kept.content.as_deref(), Some("<tool_calls:opensource><tool_call:opensource>custom_fn<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"));

        // Guard holds a guarded call until EOF so pending_calls sees it and drop_pending reverts cleanly.
        let guarded_reply = "ok</think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let mut p = GlmParser::new(Some(&tools()), &json!("auto"), true).with_hy4_tags().guard_names(vec!["get_weather".into()]);
        let d = p.delta(guarded_reply, false);
        assert!(d.as_ref().is_none_or(|d| d.tool_calls.is_empty()));
        assert_eq!(p.pending_calls(), Some(vec![("get_weather".into(), r#"{"city": "Paris"}"#.into())]));
        p.drop_pending();
        assert_eq!(p.pending_calls(), None);
        let after = p.delta("Fallback answer.", true).unwrap();
        assert_eq!(after.content.as_deref(), Some("Fallback answer."));
        assert!(after.tool_calls.is_empty());
    }
}
