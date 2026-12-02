//! Chat template rendering, token-identical to the old vLLM stacks.
//!
//! Two layers:
//! - `normalize_messages()`: vLLM's message parsing for an "openai"-content-format template (string content -> text
//!   parts, tool results -> one string, assistant `reasoning_content` or `reasoning` -> both, tool-call `arguments` JSON
//!   strings -> objects, `developer` -> merged `system`).
//! - `ChatTemplate::render()`: minijinja configured like transformers' jinja environment (trim_blocks,
//!   lstrip_blocks, loop controls, Python string/dict methods, `tojson` as `json.dumps(ensure_ascii=False)`,
//!   `raise_exception`, `strftime_now`) + continue_final_message trimming.

use std::cell::RefCell;
use std::path::Path;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value as J};
use serde_json::{Map, Value};

use crate::pyjson::{self, py_strip};

#[derive(Debug)]
pub struct TemplateError(pub String);

impl From<&str> for TemplateError {
    fn from(s: &str) -> Self {
        TemplateError(s.to_string())
    }
}

thread_local! {
    /// The message of the last `raise_exception()` on this thread (minijinja wraps errors with location text).
    static RAISED: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub struct ChatTemplate {
    env: Environment<'static>,
    special: Vec<(&'static str, Value)>,
    supports_developer: bool,
    hf_content: bool,
    /// a content list of one text part goes to the template as its string (`single_text()`)
    single_text: bool,
    /// the reasoning efforts the template names (`thinking::template_levels`), highest first
    pub levels: Vec<&'static str>,
    /// the text the template writes for one image part: `<|image|>`, or `processor_config.json`'s `image_token`
    pub image_mark: String,
    /// the template writes `<|video|>` for a video part (GLM), so `render_images` can probe with video parts
    video_parts: bool,
    /// the template source holds the rule that infers reasoning from a `</think>` in an assistant content
    inline_reasoning: bool,
    /// a release that keeps control-token spellings in content literal breaks them before the render (`literal.rs`)
    protect: Option<crate::literal::Protect>,
}

/// Keyword args the renderer owns; a request cannot override them through chat_template_kwargs.
const RESERVED: [&str; 5] = ["messages", "tools", "documents", "chat_template", "tokenize"];

/// Rewrite HuggingFace's training-only `{% generation %}` / `{% endgeneration %}` tags into no-op
/// `{% if true %}` / `{% endif %}` blocks, preserving `-`/`+` whitespace-control markers verbatim.
fn rewrite_hf_generation_tags(source: String) -> String {
    if !source.contains("generation") {
        return source;
    }
    let mut out = String::with_capacity(source.len());
    let mut rest = source.as_str();
    while let Some(a) = rest.find("{%") {
        out.push_str(&rest[..a]);
        let after = &rest[a + 2..];
        let Some(b) = after.find("%}") else {
            out.push_str(&rest[a..]);
            return out;
        };
        let inner = &after[..b];
        let (lmark, body) = match inner.as_bytes().first() {
            Some(b'-') => ("-", &inner[1..]),
            Some(b'+') => ("+", &inner[1..]),
            _ => ("", inner),
        };
        let (rmark, body) = match body.as_bytes().last() {
            Some(b'-') => ("-", &body[..body.len() - 1]),
            Some(b'+') => ("+", &body[..body.len() - 1]),
            _ => ("", body),
        };
        match body.trim() {
            "generation" => {
                out.push_str("{%");
                out.push_str(lmark);
                out.push_str(" if true ");
                out.push_str(rmark);
                out.push_str("%}");
            }
            "endgeneration" => {
                out.push_str("{%");
                out.push_str(lmark);
                out.push_str(" endif ");
                out.push_str(rmark);
                out.push_str("%}");
            }
            _ => out.push_str(&rest[a..a + 2 + b + 2]),
        }
        rest = &after[b + 2..];
    }
    out.push_str(rest);
    out
}

fn normalize_special_token(v: Value) -> Value {
    match &v {
        Value::Object(_) => crate::tok::token_text(&v).map_or(Value::Null, Value::from),
        _ => v,
    }
}

fn extract_chat_template(cfg: &Value) -> Option<String> {
    match cfg.get("chat_template")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(items) => items
            .iter()
            .find(|it| it.get("name").and_then(Value::as_str) == Some("default"))
            .and_then(|it| it.get("template"))
            .and_then(Value::as_str)
            .map(str::to_string),
        Value::Object(map) => map.get("default").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

impl ChatTemplate {
    pub fn load(dir: &Path, eos_token: Value, pad_token: Value) -> Result<ChatTemplate, String> {
        let p = dir.join("chat_template.jinja");
        let tok_cfg_path = dir.join("tokenizer_config.json");
        let tok_cfg = std::fs::read_to_string(&tok_cfg_path).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok());
        let source = match std::fs::read_to_string(&p) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                match tok_cfg.as_ref().and_then(extract_chat_template) {
                    Some(s) => s,
                    None => {
                        return Err(format!(
                            "{}: {e} (and no chat_template in {})",
                            p.display(),
                            tok_cfg_path.display()
                        ))
                    }
                }
            }
            Err(e) => return Err(format!("{}: {e}", p.display())),
        };
        let mut template = Self::from_source(source, eos_token, pad_token)?;
        if let Some(cfg) = tok_cfg.as_ref() {
            for key in ["bos_token", "unk_token"] {
                if let Some(v) = cfg.get(key).filter(|v| !v.is_null()).cloned() {
                    let norm = normalize_special_token(v);
                    if !norm.is_null() {
                        template.special.push((key, norm));
                    }
                }
            }
        }
        let processor = std::fs::read_to_string(dir.join("processor_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok());
        if let Some(mark) = processor.as_ref().and_then(|c| c.get("image_token")?.as_str()).filter(|m| !m.is_empty()) {
            template.image_mark = mark.to_string();
        } else if template.image_mark == IMAGE_MARK {
            // Qwen3-VL / Qwen3.8 templates emit <|image_pad|> and ship preprocessor_config.json instead of processor_config.json.
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if raw.contains("<|image_pad|>") && !raw.contains(IMAGE_MARK) {
                    template.image_mark = "<|image_pad|>".to_string();
                } else if raw.contains("hy_image▁pad") && !raw.contains(IMAGE_MARK) {
                    template.image_mark = "<｜hy_image▁pad:opensource｜>".to_string();
                }
            }
        }
        Ok(template)
    }

    pub fn from_source(source: String, eos_token: Value, pad_token: Value) -> Result<ChatTemplate, String> {
        let eos_token = normalize_special_token(eos_token);
        let pad_token = normalize_special_token(pad_token);
        let levels = crate::thinking::template_levels(&source);
        let supports_developer = source.contains("\"developer\"") || source.contains("'developer'");
        let video_parts = source.contains(VIDEO_MARK);
        let inline_reasoning = crate::literal::has_inline_reasoning_rule(&source);
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_keep_trailing_newline(false);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_formatter(py_format);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |msg: String| -> Result<J, Error> {
            RAISED.with(|r| *r.borrow_mut() = Some(msg.clone()));
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> Result<String, Error> { Ok(strftime_now(&fmt)) });
        let source = rewrite_hf_generation_tags(source);
        env.add_template_owned("chat", source).map_err(|e| format!("chat_template.jinja: {e:#}"))?;
        Ok(ChatTemplate {
            env,
            special: vec![("eos_token", eos_token), ("pad_token", pad_token)],
            supports_developer,
            hf_content: false,
            single_text: false,
            levels,
            image_mark: IMAGE_MARK.to_string(),
            video_parts,
            inline_reasoning,
            protect: None,
        })
    }

    /// Break the control-token spellings in the caller's strings before every render, for a release that keeps them
    /// literal in message content (`literal.rs`). The spellings come from the tokenizer (`Tok::literal_spellings`),
    /// which is also what takes the marks out again in its encode; `None`, for every other release, renders as before.
    pub fn with_literal_content(mut self, spellings: Option<crate::literal::Spellings>) -> Self {
        self.protect = spellings.map(|s| crate::literal::Protect::new(s, self.inline_reasoning));
        self
    }

    /// Standard text HF templates consume strings, not GLM's OpenAI content-part lists.
    pub fn hf(mut self) -> Self {
        self.hf_content = true;
        self
    }

    /// Inkling-2's template takes content as a string or as a list of parts, and treats the two differently: an
    /// assistant turn with tool calls and the content `""` has no text block, while one empty text part is an empty
    /// block. A request's string content is one text part after `normalize_messages`, so hand it back as the string.
    pub fn single_text(mut self) -> Self {
        self.single_text = true;
        self
    }

    pub fn resolve_thinking(
        &self,
        body: &Map<String, Value>,
        defaults: crate::thinking::Defaults,
    ) -> Result<crate::thinking::Thinking, crate::api::ApiError> {
        crate::thinking::resolve(body, &self.levels, defaults)
    }

    /// `kw` is the output of `build_template_kwargs()`.
    pub fn render(
        &self,
        messages: Option<&Value>,
        tools: Option<&Value>,
        mut kw: Map<String, Value>,
    ) -> Result<String, TemplateError> {
        let add_generation_prompt = kw.shift_remove("add_generation_prompt").is_none_or(|v| pyjson::truthy(Some(&v)));
        let continue_final_message =
            kw.shift_remove("continue_final_message").is_some_and(|v| pyjson::truthy(Some(&v)));
        let documents = kw.shift_remove("documents").unwrap_or(Value::Null);
        if continue_final_message && add_generation_prompt {
            return Err("Cannot set both `continue_final_message` and `add_generation_prompt` to True.".into());
        }
        let mut conv = normalize_messages(messages, self.supports_developer)?;
        if self.hf_content {
            for m in &mut conv {
                if let Some(parts) = m["content"].as_array() {
                    if parts.iter().all(|p| p["type"] == "text") {
                        m["content"] =
                            Value::from(parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"));
                    }
                }
            }
        }
        if self.single_text {
            for m in &mut conv {
                if let Some([part]) = m["content"].as_array().map(Vec::as_slice) {
                    if let (Some("text"), Some(text)) = (part["type"].as_str(), part["text"].as_str()) {
                        m["content"] = Value::from(text);
                    }
                }
            }
        }
        // A release that keeps a control-token spelling in content literal breaks the spellings in every string the
        // template reads, here, where the messages are what it will render (`literal.rs`).
        let (conv, tools, documents) = match &self.protect {
            Some(p) => (p.messages(&conv), tools.map(|t| p.value(t)), p.value(&documents)),
            None => (conv, tools.cloned(), documents),
        };
        // render(messages=, tools=, documents=, add_generation_prompt=, continue_final_message=, **special, **kw)
        let mut ctx = Map::new();
        ctx.insert("messages".into(), Value::Array(conv));
        ctx.insert("tools".into(), tools.unwrap_or(Value::Null));
        ctx.insert("documents".into(), documents);
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_generation_prompt));
        ctx.insert("continue_final_message".into(), Value::Bool(continue_final_message));
        for (k, v) in &self.special {
            ctx.insert((*k).into(), v.clone());
        }
        for (k, v) in kw {
            if !RESERVED.contains(&k.as_str()) {
                ctx.insert(k, v);
            }
        }
        let ctx = Value::Object(ctx);
        let tmpl = self.env.get_template("chat").map_err(|e| TemplateError(e.to_string()))?;
        RAISED.with(|r| *r.borrow_mut() = None);
        let text = match tmpl.render(J::from_serialize(&ctx)) {
            Ok(t) => t,
            Err(e) => {
                if let Some(msg) = RAISED.with(|r| r.borrow_mut().take()) {
                    return Err(TemplateError(msg));
                }
                return Err(TemplateError(format!("chat template error: {}", e.detail().unwrap_or(&e.to_string()))));
            }
        };
        if continue_final_message {
            let conv = ctx.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
            return trim_to_final_message(text, conv);
        }
        Ok(text)
    }
}

// ---- image blocks in the rendered prompt (GLM-5.3-Flash image input) ----------------------------------------------

/// The text a template writes for an image part unless the model's `processor_config.json` names another, and the
/// text GLM's template writes for a video part.
const IMAGE_MARK: &str = "<|image|>";
const VIDEO_MARK: &str = "<|video|>";

/// What a probe render puts in place of an image part that is switched off, on a template with no video parts: a text
/// part with this text. It holds no character a template's JSON or HTML escaping would change.
const OFF_MARK: &str = "[[g6_img_off]]";

/// f on each image part (`image`, `image_url`, `input_image`) in the messages' content and tool outputs, in a fixed walk
/// order.
fn for_each_image(v: &mut Value, f: &mut dyn FnMut(&mut Map<String, Value>)) {
    match v {
        Value::Array(a) => a.iter_mut().for_each(|x| for_each_image(x, f)),
        Value::Object(o) => {
            if matches!(o.get("type").and_then(Value::as_str), Some("image" | "image_url" | "input_image")) {
                f(o);
            } else {
                for k in ["content", "output"] {
                    if let Some(x) = o.get_mut(k) {
                        for_each_image(x, f);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Whether the messages hold an image part (the walk of for_each_image).
pub fn has_images(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.iter().any(has_images),
        Value::Object(o) => {
            matches!(o.get("type").and_then(Value::as_str), Some("image" | "image_url" | "input_image"))
                || ["content", "output"].iter().any(|k| o.get(*k).is_some_and(has_images))
        }
        _ => false,
    }
}

/// The marks of a rendered prompt, in order: true for `image_mark`, false for `off_mark`.
fn marks_of(text: &str, image_mark: &str, off_mark: Option<&str>) -> Vec<bool> {
    let mut out = Vec::new();
    let mut at = 0;
    loop {
        let image = text[at..].find(image_mark);
        let off = off_mark.and_then(|m| text[at..].find(m).map(|i| (i, m.len())));
        match (image, off) {
            (image, Some((o, len))) if image.is_none_or(|i| o < i) => {
                out.push(false);
                at += o + len;
            }
            (Some(i), _) => {
                out.push(true);
                at += i + image_mark.len();
            }
            (None, _) => return out,
        }
    }
}

impl ChatTemplate {
    /// `render()`, and the image parts in the order the prompt holds their placeholders (`image_mark`). An
    /// `input_image` part renders as an `image` part. The template places each part where it likes (it can sort tool
    /// results), so the order comes from the template itself: with n parts, ceil(log2 n) more renders each keep part i
    /// as an image when bit b of i is set and switch it off otherwise, and the bits read off each placeholder name its
    /// part. One more render switches every part off, to find a literal placeholder in the text, which is refused, as
    /// is a template that places a different number of parts between those renders. A part that is off is a video part
    /// when the template writes `<|video|>` for one (GLM), and else a text part that holds a sentinel (a template such
    /// as Inkling-2's raises on a video part).
    pub fn render_images(
        &self,
        messages: Option<&Value>,
        tools: Option<&Value>,
        kw: Map<String, Value>,
    ) -> Result<(String, Vec<Value>), TemplateError> {
        let mut msgs = messages.cloned().unwrap_or(Value::Null);
        let mut blocks = Vec::new();
        for_each_image(&mut msgs, &mut |p| {
            if p.get("type").and_then(Value::as_str) == Some("input_image") {
                p.insert("type".into(), Value::from("image"));
            }
            blocks.push(Value::Object(p.clone()));
        });
        let n = blocks.len();
        let text = self.render(Some(&msgs), tools, kw.clone())?;
        if text.contains(VIDEO_MARK) || text.contains("<|video_pad|>") || text.contains("<｜hy_video▁pad:opensource｜>") {
            return Err("the prompt holds a video placeholder; videos are not supported".into());
        }
        let literal = || TemplateError(format!("the prompt text holds an image placeholder ({})", self.image_mark));
        let placed = marks_of(&text, &self.image_mark, None);
        if n == 0 {
            return if placed.is_empty() { Ok((text, Vec::new())) } else { Err(literal()) };
        }
        // A text-only chat template (such as GLM-5.3's shipped chat_template.jinja, which replaces image parts with a
        // text reminder instead of emitting `<|image|>`) produces zero image marks on the first render. Substitute
        // unique ASCII text sentinels for each image part so the template preserves its own message structure and
        // literal-content protection, then expand each sentinel to `<|begin_of_image|><|image|><|end_of_image|>` (or
        // `self.image_mark` for non-GLM templates) in rendered order.
        if placed.is_empty() {
            let mut prefix = "[[g6_img_slot_".to_string();
            while text.contains(&prefix) || self.image_mark.contains(&prefix) {
                prefix.push('_');
            }
            let mut i = 0usize;
            let mut m = msgs.clone();
            for_each_image(&mut m, &mut |p| {
                p.clear();
                p.insert("type".into(), Value::from("text"));
                p.insert("text".into(), Value::from(format!("{prefix}{i}]]")));
                i += 1;
            });
            let rendered = self.render(Some(&m), tools, kw)?;
            if rendered.contains(VIDEO_MARK) || rendered.contains("<|video_pad|>") {
                return Err("the prompt holds a video placeholder; videos are not supported".into());
            }
            if rendered.contains(&self.image_mark) {
                return Err(literal());
            }
            let replacement = if self.image_mark == IMAGE_MARK {
                "<|begin_of_image|><|image|><|end_of_image|>".to_string()
            } else {
                self.image_mark.clone()
            };
            let mut out = String::with_capacity(rendered.len() + n * replacement.len());
            let mut ordered = Vec::with_capacity(n);
            let mut rest = rendered.as_str();
            while let Some(pos) = rest.find(&prefix) {
                out.push_str(&rest[..pos]);
                let after = &rest[pos + prefix.len()..];
                let Some(end) = after.find("]]") else {
                    return Err("the chat template places the images inconsistently".into());
                };
                let idx: usize = after[..end]
                    .parse()
                    .map_err(|_| TemplateError("the chat template places the images inconsistently".into()))?;
                if idx >= n {
                    return Err("the chat template places the images inconsistently".into());
                }
                out.push_str(&replacement);
                ordered.push(blocks[idx].clone());
                rest = &after[end + 2..];
            }
            out.push_str(rest);
            if ordered.len() != n {
                return Err("the chat template places the images inconsistently".into());
            }
            return Ok((out, ordered));
        }
        // The sentinel must be the probes' own: lengthen it until neither the prompt nor the image mark holds it.
        let mut off_mark = if self.video_parts { VIDEO_MARK.to_string() } else { OFF_MARK.to_string() };
        while !self.video_parts && (text.contains(&off_mark) || self.image_mark.contains(&off_mark)) {
            off_mark.push('_');
        }
        // Probe 0 switches every part off, so a placeholder still there is the text's own. Probe b + 1 keeps part i
        // as an image when bit b of i is set.
        let bits = usize::BITS - (n - 1).leading_zeros();
        let mut index = vec![0usize; placed.len()];
        for probe in 0..=bits {
            let mut i = 0usize;
            let mut m = msgs.clone();
            for_each_image(&mut m, &mut |p| {
                let image = probe > 0 && (i >> (probe - 1)) & 1 == 1;
                if !image && self.video_parts {
                    p.insert("type".into(), Value::from("video"));
                } else if !image {
                    p.clear();
                    p.insert("type".into(), Value::from("text"));
                    p.insert("text".into(), Value::from(off_mark.as_str()));
                }
                i += 1;
            });
            let got = marks_of(&self.render(Some(&m), tools, kw.clone())?, &self.image_mark, Some(&off_mark));
            if got.len() != placed.len() {
                return Err("the chat template places the images inconsistently".into());
            }
            for (k, &m) in got.iter().enumerate() {
                if probe == 0 && m {
                    return Err(literal());
                }
                if probe > 0 {
                    index[k] |= (m as usize) << (probe - 1);
                }
            }
        }
        if index.iter().any(|&i| i >= n) {
            return Err("the chat template places the images inconsistently".into());
        }
        Ok((text, index.into_iter().map(|i| blocks[i].clone()).collect()))
    }
}

fn strftime_now(fmt: &str) -> String {
    let Ok(cfmt) = std::ffi::CString::new(fmt) else { return String::new() };
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let mut buf = vec![0u8; 256 + fmt.len() * 8];
        let n = libc::strftime(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), cfmt.as_ptr(), &tm);
        buf.truncate(n);
        String::from_utf8_lossy(&buf).into_owned()
    }
}

// ---- {{ value }}: what jinja2 prints, i.e. Python str() --------------------------------------------------------

fn py_format(out: &mut minijinja::Output, _: &minijinja::State, v: &J) -> Result<(), Error> {
    let s = match v.kind() {
        ValueKind::String => return out.write_str(v.as_str().unwrap_or("")).map_err(Error::from),
        ValueKind::Undefined => return Ok(()),
        _ => {
            let mut s = String::new();
            py_repr(&mut s, v)?;
            s
        }
    };
    out.write_str(&s).map_err(Error::from)
}

/// Python's printable test for repr(), close enough for prompt text: controls, separators other than the space,
/// format characters, private use and the noncharacters are escaped. U+FDD0..U+FDEF and U+FFFE..U+FFFF are
/// unassigned (category Cn), so CPython escapes them, and the mark `literal.rs` writes is two of them: a mapping
/// a template prints with str() therefore holds `\ufdd0\ufdd1` as twelve ASCII characters, as it does under the
/// release's own tokenizer.
fn py_printable(c: char) -> bool {
    !matches!(c as u32,
        0..=0x1f | 0x7f..=0xa0 | 0xad | 0x1680 | 0x180e | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064
        | 0x3000 | 0xd800..=0xf8ff | 0xfdd0..=0xfdef | 0xfeff | 0xfff9..=0xfffb | 0xfffe..=0xffff | 0xf0000..)
}

fn py_repr_str(out: &mut String, s: &str) {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if c == ' ' || py_printable(c) => out.push(c),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(q);
}

/// `str(x)` for non-strings and `repr(x)` inside containers, as Python prints values parsed from JSON.
fn py_repr(out: &mut String, v: &J) -> Result<(), Error> {
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("None"),
        ValueKind::Bool => out.push_str(if v.is_true() { "True" } else { "False" }),
        ValueKind::Number if v.is_integer() => out.push_str(&v.to_string()),
        ValueKind::Number => out.push_str(&pyjson::float_string(f64::try_from(v.clone()).unwrap_or(f64::NAN))),
        ValueKind::String => py_repr_str(out, v.as_str().unwrap_or("")),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            for (i, x) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr(out, &x)?;
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, k) in v.try_iter()?.enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr(out, &k)?;
                out.push_str(": ");
                py_repr(out, &v.get_item(&k)?)?;
            }
            out.push('}');
        }
        _ => out.push_str(&v.to_string()),
    }
    Ok(())
}

// ---- tojson: json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False) -------------------

struct Dump {
    ensure_ascii: bool,
    indent: Option<String>,
    item: String,
    kv: String,
    sort_keys: bool,
}

fn tojson(v: J, kwargs: Kwargs) -> Result<J, Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<J> = kwargs.get("indent")?;
    let separators: Option<J> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let indent = match indent {
        None => None,
        Some(i) if i.is_none() || i.is_undefined() => None,
        Some(i) => Some(match i.as_i64() {
            Some(n) => " ".repeat(n.max(0) as usize),
            None => i.as_str().unwrap_or("").to_string(),
        }),
    };
    let (mut item, mut kv) = (if indent.is_some() { "," } else { ", " }.to_string(), ": ".to_string());
    if let Some(s) = separators.filter(|s| !s.is_none() && !s.is_undefined()) {
        let parts: Vec<J> = s.try_iter()?.collect();
        if parts.len() == 2 {
            item = parts[0].as_str().unwrap_or(",").to_string();
            kv = parts[1].as_str().unwrap_or(":").to_string();
        }
    }
    let d =
        Dump { ensure_ascii: ensure_ascii.unwrap_or(false), indent, item, kv, sort_keys: sort_keys.unwrap_or(false) };
    let mut out = Vec::new();
    dump(&d, &mut out, &v, 0)?;
    Ok(J::from(String::from_utf8(out).unwrap()))
}

fn dump_str(d: &Dump, out: &mut Vec<u8>, s: &str) {
    if !d.ensure_ascii || s.is_ascii() {
        pyjson::string(out, s);
        return;
    }
    let mut tmp = Vec::new();
    pyjson::string(&mut tmp, s);
    for c in String::from_utf8(tmp).unwrap().chars() {
        if c.is_ascii() {
            out.push(c as u8);
        } else {
            let mut units = [0u16; 2];
            for u in c.encode_utf16(&mut units) {
                out.extend_from_slice(format!("\\u{:04x}", u).as_bytes());
            }
        }
    }
}

fn newline(d: &Dump, out: &mut Vec<u8>, depth: usize) {
    if let Some(ind) = &d.indent {
        out.push(b'\n');
        for _ in 0..depth {
            out.extend_from_slice(ind.as_bytes());
        }
    }
}

fn dump(d: &Dump, out: &mut Vec<u8>, v: &J, depth: usize) -> Result<(), Error> {
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.extend_from_slice(b"null"),
        ValueKind::Bool => out.extend_from_slice(if v.is_true() { b"true" } else { b"false" }),
        ValueKind::Number => {
            if v.is_integer() {
                out.extend_from_slice(v.to_string().as_bytes());
            } else {
                pyjson::float(out, f64::try_from(v.clone()).unwrap_or(f64::NAN));
            }
        }
        ValueKind::String => dump_str(d, out, v.as_str().unwrap_or("")),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<J> = v.try_iter()?.collect();
            if items.is_empty() {
                out.extend_from_slice(b"[]");
                return Ok(());
            }
            out.push(b'[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(d.item.as_bytes());
                }
                newline(d, out, depth + 1);
                dump(d, out, x, depth + 1)?;
            }
            newline(d, out, depth);
            out.push(b']');
        }
        ValueKind::Map => {
            let mut keys: Vec<J> = v.try_iter()?.collect();
            if keys.is_empty() {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            if d.sort_keys {
                keys.sort_by_key(|a| a.to_string());
            }
            out.push(b'{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(d.item.as_bytes());
                }
                newline(d, out, depth + 1);
                match k.as_str() {
                    Some(s) => dump_str(d, out, s),
                    None => dump_str(d, out, &k.to_string()),
                }
                out.extend_from_slice(d.kv.as_bytes());
                dump(d, out, &v.get_item(k)?, depth + 1)?;
            }
            newline(d, out, depth);
            out.push(b'}');
        }
        _ => dump_str(d, out, &v.to_string()),
    }
    Ok(())
}

// ---- continue_final_message ----------------------------------------------------------------------------------

fn trim_to_final_message(text: String, conv: &[Value]) -> Result<String, TemplateError> {
    let mut final_ = conv.last().and_then(|c| c.get("content")).cloned().unwrap_or(Value::Null);
    if let Value::Array(blocks) = &final_ {
        match blocks.iter().rev().find_map(|b| b.as_object().and_then(|o| o.get("text")).cloned()) {
            Some(t) => final_ = t,
            None => return Err("continue_final_message needs a final message with text content".into()),
        }
    }
    let Some(final_) = final_.as_str() else {
        return Err("continue_final_message: final message not found in the rendered prompt".into());
    };
    let stripped = py_strip(final_);
    let Some(loc) = text.rfind(stripped) else {
        return Err("continue_final_message: final message not found in the rendered prompt".into());
    };
    // Python: text[loc:loc+len(final.lstrip())] == final, which can only hold when final has no leading whitespace
    let lstripped = final_.trim_start_matches(pyjson::is_py_space);
    if lstripped.len() == final_.len() && text[loc..].starts_with(final_) {
        return Ok(text[..loc + final_.len()].to_string());
    }
    Ok(text[..loc + stripped.len()].to_string())
}

// ---- message normalization (vLLM chat_utils behaviour for an "openai"-content-format template) -----------------

fn text_part(t: &Value) -> Value {
    let mut m = Map::new();
    m.insert("type".into(), Value::from("text"));
    m.insert("text".into(), t.clone());
    Value::Object(m)
}

fn parts(content: Option<&Value>) -> Result<Vec<Value>, TemplateError> {
    match content {
        None | Some(Value::Null) => Ok(vec![]),
        Some(s @ Value::String(_)) => Ok(vec![text_part(s)]),
        Some(Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for p in a {
                match p {
                    Value::String(_) => out.push(text_part(p)),
                    Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                        Some("text" | "input_text" | "output_text") => {
                            out.push(text_part(o.get("text").unwrap_or(&Value::from(""))))
                        }
                        Some("refusal") => out.push(text_part(o.get("refusal").unwrap_or(&Value::from("")))),
                        _ => out.push(p.clone()),
                    },
                    _ => return Err("content parts must be objects or strings".into()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string, a list of parts, or null".into()),
    }
}

fn parse_args(f: &Map<String, Value>) -> Value {
    let a = f.get("arguments");
    if !pyjson::truthy(a) {
        return Value::Object(Map::new());
    }
    match a.unwrap() {
        v @ Value::Object(_) => v.clone(),
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(v @ Value::Object(_)) => v,
            _ => Value::Object(Map::new()),
        },
        _ => Value::Object(Map::new()),
    }
}

pub fn normalize_messages(messages: Option<&Value>, supports_developer: bool) -> Result<Vec<Value>, TemplateError> {
    let Some(Value::Array(messages)) = messages else { return Err("`messages` must be a list".into()) };
    let mut conv = Vec::with_capacity(messages.len());
    for m in messages {
        let Some(m) = m.as_object().filter(|m| m.contains_key("role")) else {
            return Err("each message needs a role".into());
        };
        let role = &m["role"];
        let mut c = Map::new();
        c.insert("role".into(), role.clone());
        c.insert("content".into(), Value::Array(parts(m.get("content"))?));
        match role.as_str() {
            Some("assistant") => {
                match m.get("tool_calls") {
                    None | Some(Value::Null) => {}
                    Some(tcs) => {
                        let tcs = match tcs {
                            Value::Array(a) => a.clone(),
                            Value::Object(o) if o.is_empty() => vec![],
                            Value::String(s) if s.is_empty() => vec![],
                            _ => return Err("assistant tool_calls entries must be objects.".into()),
                        };
                        let mut out = Vec::with_capacity(tcs.len());
                        for mut tc in tcs {
                            let Some(o) = tc.as_object_mut() else {
                                return Err("assistant tool_calls entries must be objects.".into());
                            };
                            let is_fn = o.get("type").is_none_or(|t| t.as_str() == Some("function"));
                            match o.get_mut("function") {
                                Some(Value::Object(f)) if is_fn => {
                                    let a = parse_args(f);
                                    f.insert("arguments".into(), a);
                                }
                                _ => {
                                    return Err(
                                        "chat completions only support assistant tool_calls of type 'function'.".into(),
                                    )
                                }
                            }
                            out.push(tc);
                        }
                        if !out.is_empty() {
                            c.insert("tool_calls".into(), Value::Array(out));
                        }
                    }
                }
                // Clients send back whichever field the server wrote (`--reasoning-fields`). Dropping one renders
                // the turn as an empty think block, which GLM 5.3's template keeps on every turn by default.
                let r = m.get("reasoning_content").filter(|r| !r.is_null());
                if let Some(r) = r.or_else(|| m.get("reasoning").filter(|r| !r.is_null())) {
                    c.insert("reasoning".into(), r.clone());
                    c.insert("reasoning_content".into(), r.clone());
                }
            }
            Some("tool") => {
                if let Some(id) = m.get("tool_call_id") {
                    c.insert("tool_call_id".into(), id.clone());
                }
                let ps = c["content"].as_array().unwrap();
                if !ps.iter().any(|p| p.get("type").and_then(Value::as_str) != Some("text")) {
                    let texts: Vec<String> = ps
                        .iter()
                        .map(|p| match p.get("text") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => pyjson::to_string(v),
                            None => String::new(),
                        })
                        .collect();
                    c.insert("content".into(), Value::from(texts.join("\n")));
                }
            }
            _ => {}
        }
        if let Some(n @ Value::String(_)) = m.get("name") {
            c.insert("name".into(), n.clone());
        }
        if role.as_str() == Some("developer") {
            c.insert("tools".into(), m.get("tools").cloned().unwrap_or(Value::Null));
        }
        conv.push(Value::Object(c));
    }
    if !supports_developer && conv.iter().any(|c| c["role"].as_str() == Some("developer")) {
        conv = developer_to_system(conv);
    }
    Ok(conv)
}

fn developer_to_system(conv: Vec<Value>) -> Vec<Value> {
    let mut conv: Vec<Value> = conv
        .into_iter()
        .map(|mut c| {
            if c["role"].as_str() == Some("developer") {
                c["role"] = Value::from("system");
            }
            c
        })
        .collect();
    for c in conv.iter_mut() {
        if c["role"].as_str() == Some("system") {
            c.as_object_mut().unwrap().shift_remove("tools");
        }
    }
    let (mut sys_texts, mut rest, mut needs) = (Vec::<String>::new(), Vec::new(), false);
    for (i, c) in conv.iter().enumerate() {
        if c["role"].as_str() == Some("system") {
            if i > 0 || !sys_texts.is_empty() {
                needs = true;
            }
            let content = match c.get("content") {
                Some(Value::Array(ps)) => ps
                    .iter()
                    .filter_map(|p| match p {
                        Value::String(s) => Some(s.clone()),
                        Value::Object(o) => {
                            o.get("text").map(|t| t.as_str().map_or_else(|| t.to_string(), str::to_string))
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                Some(Value::String(s)) => s.clone(),
                _ => String::new(),
            };
            if !content.is_empty() {
                sys_texts.push(content);
            }
        } else {
            rest.push(c.clone());
        }
    }
    if !needs {
        return conv;
    }
    let mut sys = Map::new();
    sys.insert("role".into(), Value::from("system"));
    sys.insert("content".into(), Value::from(sys_texts.join("\n\n")));
    let mut out = vec![Value::Object(sys)];
    out.extend(rest);
    out
}

/// vLLM's ChatCompletionToolsParam.model_dump(): {type, function:{name, description, parameters[, strict]
/// [, defer_loading]}[, defer_loading]} with null description/parameters kept (the template prints them).
pub fn normalize_tools(tools: Option<&Value>) -> Result<Option<Value>, TemplateError> {
    let tools = match tools {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(a)) => a,
        Some(_) => return Err("`tools` must be a list".into()),
    };
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let f = t.get("function").and_then(Value::as_object).filter(|f| f.contains_key("name"));
        let (Some(t), Some(f)) = (t.as_object(), f) else {
            return Err("each tool needs {\"type\": \"function\", \"function\": {\"name\": ...}}".into());
        };
        if t.get("type").is_some_and(|ty| ty.as_str() != Some("function")) {
            return Err("only tools of type 'function' are supported".into());
        }
        let mut fd = Map::new();
        fd.insert("name".into(), f["name"].clone());
        fd.insert("description".into(), f.get("description").cloned().unwrap_or(Value::Null));
        fd.insert("parameters".into(), f.get("parameters").cloned().unwrap_or(Value::Null));
        // f.get('defer_loading', t.get('defer_loading')): a null on the function wins over the outer value
        let dl = if f.contains_key("defer_loading") { f.get("defer_loading") } else { t.get("defer_loading") };
        let dl = dl.filter(|v| !v.is_null());
        if let Some(s) = f.get("strict").filter(|v| !v.is_null()) {
            fd.insert("strict".into(), s.clone());
        }
        if let Some(dl) = dl {
            fd.insert("defer_loading".into(), dl.clone());
        }
        let mut td = Map::new();
        td.insert("type".into(), Value::from("function"));
        td.insert("function".into(), Value::Object(fd));
        if let Some(dl) = t.get("defer_loading").filter(|v| !v.is_null()) {
            td.insert("defer_loading".into(), dl.clone());
        }
        out.push(Value::Object(td));
    }
    Ok(Some(Value::Array(out)))
}

/// vLLM ChatCompletionRequest.build_chat_params(): request chat_template_kwargs are the defaults; the top-level
/// fields override them unless null/"auto". `reasoning_effort` is the resolved one (`thinking::resolve`), already
/// mapped to the template's levels: it replaces whatever the kwargs held. No `enable_thinking` is added: GLM 5.3's
/// template does not read it.
pub fn build_template_kwargs(
    chat_template_kwargs: Option<&Value>,
    add_generation_prompt: Value,
    continue_final_message: Value,
    reasoning_effort: Option<&str>,
    documents: Option<&Value>,
) -> Result<Map<String, Value>, TemplateError> {
    let mut user = match chat_template_kwargs {
        Some(Value::Object(o)) => o.clone(),
        v if !pyjson::truthy(v) => Map::new(), // dict(x or {})
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    let extra: [(&str, Value); 3] = [
        ("add_generation_prompt", add_generation_prompt),
        ("continue_final_message", continue_final_message),
        ("documents", documents.cloned().unwrap_or(Value::Null)),
    ];
    let mut bad: Vec<&str> = ["chat_template", "tokenize"].into_iter().filter(|k| user.contains_key(*k)).collect();
    if !bad.is_empty() {
        bad.sort();
        let set = bad.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", ");
        return Err(TemplateError(format!("Found unexpected chat template kwargs from request: {{{set}}}")));
    }
    for (k, v) in extra {
        if !v.is_null() && v.as_str() != Some("auto") {
            user.insert(k.to_string(), v);
        }
    }
    user.shift_remove("reasoning_effort");
    if let Some(e) = reasoning_effort {
        user.insert("reasoning_effort".into(), Value::from(e));
    }
    Ok(user)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thinking::{resolve, Defaults};
    use serde_json::json;

    #[test]
    fn assistant_reasoning_content_is_kept() {
        let r = |m: Value| normalize_messages(Some(&json!([m])), false).unwrap()[0].clone();
        let m = r(json!({"role": "assistant", "content": "a", "reasoning_content": "rc"}));
        assert_eq!((&m["reasoning"], &m["reasoning_content"]), (&json!("rc"), &json!("rc")));
        let m = r(json!({"role": "assistant", "content": "a", "reasoning": "r"}));
        assert_eq!(m["reasoning_content"], json!("r"));
        let m = r(json!({"role": "assistant", "content": "a", "reasoning_content": "rc", "reasoning": "r"}));
        assert_eq!(m["reasoning_content"], json!("rc"));
        let m = r(json!({"role": "assistant", "content": "a", "reasoning_content": null, "reasoning": "r"}));
        assert_eq!(m["reasoning_content"], json!("r"));
    }

    /// GLM 5.3's effort lines and generation prompt, with a minimal message loop.
    const GLM_HEAD: &str = r#"[gMASK]<sop>
{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}
{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}
{%- for m in messages -%}{%- if m.role == 'user' -%}<|user|>{{ m.content[0].text }}{%- endif -%}{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}"#;

    /// `{{ value }}` of a mapping is Python's `str()`, which calls `repr()` on the strings inside it, and CPython
    /// escapes an unassigned character: the mark `literal.rs` writes is two of them, so a tool output given as a
    /// mapping holds `\ufdd0\ufdd1` as text, exactly as it does under the release's own tokenizer.
    #[test]
    fn a_mapping_escapes_the_noncharacters_python_escapes() {
        let t = ChatTemplate::from_source(
            "{%- for m in messages -%}{{ m['content'][0]['output'] }}{%- endfor -%}".to_string(),
            Value::Null,
            Value::Null,
        )
        .unwrap();
        let msg = |v: Value| json!([{"role": "tool", "content": [{"tool_call_id": "c1", "output": v}]}]);
        let out = t.render(Some(&msg(json!({"k": "see <\u{fdd0}\u{fdd1}/think>"}))), None, Map::new()).unwrap();
        assert_eq!(out, r"{'k': 'see <\ufdd0\ufdd1/think>'}");
        // a printable character is still printed as itself
        let out = t.render(Some(&msg(json!({"k": "plain \u{4f60}"}))), None, Map::new()).unwrap();
        assert_eq!(out, "{'k': 'plain \u{4f60}'}");
    }

    fn render(t: &ChatTemplate, body: Value) -> String {
        let body = body.as_object().unwrap();
        let th = resolve(body, &t.levels, Defaults::default()).unwrap();
        let kw = build_template_kwargs(
            body.get("chat_template_kwargs"),
            Value::Bool(true),
            Value::Bool(false),
            th.effort,
            None,
        )
        .unwrap();
        t.render(Some(&json!([{"role": "user", "content": "hi"}])), None, kw).unwrap()
    }

    #[test]
    fn thinking_off_renders_low_effort_and_keeps_think_open() {
        let t = ChatTemplate::from_source(GLM_HEAD.into(), Value::Null, Value::Null).unwrap();
        assert_eq!(render(&t, json!({})), "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think>");
        for b in [
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"reasoning_effort": "none"}),
        ] {
            let th = t.resolve_thinking(b.as_object().unwrap(), Defaults::default()).unwrap();
            assert!(th.off, "{b}");
            assert_eq!(render(&t, b), "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>hi<|assistant|><think>");
        }
    }

    fn effort_lines(t: &ChatTemplate) {
        let line = |b: Value| {
            let text = render(t, b);
            let i = text.find("Reasoning Effort: ").expect("an effort line");
            text[i + 18..].split('<').next().unwrap().to_string()
        };
        assert_eq!(line(json!({})), "Max"); // the template's own default, as before
        let want = [
            ("minimal", "Low"),
            ("low", "Low"),
            ("medium", "High"),
            ("high", "High"),
            ("xhigh", "Max"),
            ("max", "Max"),
        ];
        for (e, l) in want {
            assert_eq!(line(json!({ "reasoning_effort": e })), l, "{e}");
            assert_eq!(line(json!({"chat_template_kwargs": { "reasoning_effort": e }})), l, "kwargs {e}");
        }
        // an explicit switch on is accepted and changes nothing
        assert_eq!(line(json!({"chat_template_kwargs": {"enable_thinking": true}})), "Max");
        assert_eq!(render(t, json!({"chat_template_kwargs": {"enable_thinking": true}})), render(t, json!({})));
    }

    #[test]
    fn each_effort_renders_the_nearest_named_level() {
        let t = ChatTemplate::from_source(GLM_HEAD.into(), Value::Null, Value::Null).unwrap();
        assert_eq!(t.levels, vec!["max", "high", "low"]);
        effort_lines(&t);
    }

    /// A template that writes the messages in reverse, with GLM-5.3-Flash's media macros: the image parts come back in
    /// the order of their placeholders in the prompt.
    #[test]
    fn render_images_follows_the_template() {
        let src = r#"{%- macro v(c) -%}{%- for i in c -%}{%- if i.type == 'text' -%}{{ i.text }}{%- elif i.type in ['image', 'image_url'] -%}<|begin_of_image|><|image|><|end_of_image|>{%- elif i.type in ['video', 'video_url'] -%}<|begin_of_video|><|video|><|end_of_video|>{%- endif -%}{%- endfor -%}{%- endmacro -%}{%- for m in messages | reverse -%}<|{{ m.role }}|>{{ v(m.content) }}{%- endfor -%}"#;
        let t = ChatTemplate::from_source(src.into(), Value::Null, Value::Null).unwrap();
        let img = |k: u32| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{k}")}});
        let msgs = json!([
            {"role": "user", "content": [img(0), {"type": "text", "text": "a"}, img(1)]},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": [{"type": "text", "text": "c"}, img(2), {"type": "input_image", "image_url": "data:image/png;base64,3"}]},
        ]);
        let (text, blocks) = t.render_images(Some(&msgs), None, Map::new()).unwrap();
        let im = "<|begin_of_image|><|image|><|end_of_image|>";
        assert_eq!(text, format!("<|user|>c{im}{im}<|assistant|>b<|user|>{im}a{im}"));
        let urls: Vec<String> = blocks.iter().map(|b| crate::vision::block_b64(b).unwrap().to_string()).collect();
        assert_eq!(urls, ["2", "3", "0", "1"]);
        // one image takes the literal probe alone, and no image gives the text render() makes
        let one = json!([{"role": "user", "content": [img(7)]}]);
        assert_eq!(t.render_images(Some(&one), None, Map::new()).unwrap().1.len(), 1);
        let none = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(t.render_images(Some(&none), None, Map::new()).unwrap(), ("<|user|>hi".to_string(), vec![]));
        // a literal placeholder in the text is refused, with or without images
        let lit = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "<|image|>"}]}]);
        assert!(t.render_images(Some(&lit), None, Map::new()).is_err());
        let lit = json!([{"role": "user", "content": "<|image|>"}]);
        assert!(t.render_images(Some(&lit), None, Map::new()).is_err());
    }

    /// The real GLM-5.3-Flash template (GR8_TEST_TOKENIZER_DIR, as below): images in a user message, a system message and
    /// two tool results that the template sorts into its tool calls' order.
    #[test]
    fn render_images_in_the_flash_template() {
        let Some(dir) = gr8knobs::TEST_TOKENIZER_DIR.get() else {
            eprintln!("GR8_TEST_TOKENIZER_DIR not set; skipping");
            return;
        };
        let t = ChatTemplate::load(Path::new(&dir), Value::Null, Value::Null).unwrap();
        let cfg = std::fs::read_to_string(Path::new(&dir).join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok());
        if cfg.as_ref().and_then(|c| c.get("model_type")).and_then(Value::as_str) != Some("glm5_next") {
            eprintln!("GR8_TEST_TOKENIZER_DIR is not GLM-5.3-Flash; skipping");
            return;
        }
        let img = |k: u32| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{k}")}});
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let msgs = json!([
            {"role": "system", "content": [{"type": "text", "text": "s"}, img(0)]},
            {"role": "user", "content": [img(1), {"type": "text", "text": "what is this?"}]},
            {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
            {"role": "tool", "tool_call_id": "b", "content": [img(3)]},
            {"role": "tool", "tool_call_id": "a", "content": [img(2)]},
        ]);
        let (text, blocks) = t.render_images(Some(&msgs), None, Map::new()).unwrap();
        assert_eq!(text.matches("<|begin_of_image|><|image|><|end_of_image|>").count(), 4, "{text}");
        let urls: Vec<String> = blocks.iter().map(|b| crate::vision::block_b64(b).unwrap().to_string()).collect();
        assert_eq!(urls, ["0", "1", "2", "3"], "{text}");
    }

    /// The real template: GR8_TEST_TOKENIZER_DIR=<dir with chat_template.jinja ...> cargo test --release
    #[test]
    fn each_effort_renders_the_nearest_named_level_in_the_model_template() {
        let Some(dir) = gr8knobs::TEST_TOKENIZER_DIR.get() else {
            eprintln!("GR8_TEST_TOKENIZER_DIR not set; skipping");
            return;
        };
        let t = ChatTemplate::load(Path::new(&dir), Value::Null, Value::Null).unwrap();
        assert_eq!(t.levels, vec!["max", "high", "low"]);
        effort_lines(&t);
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("g6front-tpl-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn load_prefers_chat_template_jinja_then_falls_back_to_tokenizer_config() {
        // 1. String chat_template in tokenizer_config.json when chat_template.jinja is absent
        let d_str = temp_dir("str");
        std::fs::write(
            d_str.join("tokenizer_config.json"),
            json!({
                "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content[0].text }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}",
                "eos_token": "<|im_end|>"
            })
            .to_string(),
        )
        .unwrap();
        let t_str = ChatTemplate::load(&d_str, json!("<|im_end|>"), Value::Null).unwrap();
        let msgs = json!([{"role": "user", "content": "hello"}]);
        let mut kw_on = Map::new();
        kw_on.insert("add_generation_prompt".into(), Value::Bool(true));
        assert_eq!(
            t_str.render(Some(&msgs), None, kw_on).unwrap(),
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );
        let mut kw_off = Map::new();
        kw_off.insert("add_generation_prompt".into(), Value::Bool(true));
        kw_off.insert("enable_thinking".into(), Value::Bool(false));
        assert_eq!(
            t_str.render(Some(&msgs), None, kw_off).unwrap(),
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        // 2. chat_template.jinja takes priority over tokenizer_config.json when both exist
        std::fs::write(d_str.join("chat_template.jinja"), "JINJA:{{ messages[0].content[0].text }}").unwrap();
        let t_jinja = ChatTemplate::load(&d_str, json!("<|im_end|>"), Value::Null).unwrap();
        assert_eq!(t_jinja.render(Some(&msgs), None, Map::new()).unwrap(), "JINJA:hello");
        let _ = std::fs::remove_dir_all(&d_str);

        // 3. Array-of-dicts chat_template in tokenizer_config.json picks the "default" entry, and AddedToken objects
        //    for bos_token / eos_token render as token strings
        let d_arr = temp_dir("arr");
        std::fs::write(
            d_arr.join("tokenizer_config.json"),
            json!({
                "bos_token": {"__type": "AddedToken", "content": "<|begin_of_text|>"},
                "eos_token": {"__type": "AddedToken", "content": "<|eot_id|>"},
                "chat_template": [
                    {"name": "rag", "template": "RAG:{{ messages[0].content[0].text }}"},
                    {"name": "default", "template": "{{ bos_token }}[{{ messages[0].content[0].text }}]{{ eos_token }}"}
                ]
            })
            .to_string(),
        )
        .unwrap();
        let eos_obj = json!({"__type": "AddedToken", "content": "<|eot_id|>"});
        let t_arr = ChatTemplate::load(&d_arr, eos_obj, Value::Null).unwrap();
        assert_eq!(t_arr.render(Some(&msgs), None, Map::new()).unwrap(), "<|begin_of_text|>[hello]<|eot_id|>");
        let _ = std::fs::remove_dir_all(&d_arr);

        // 4. Missing both chat_template.jinja and tokenizer_config.json chat_template returns an error
        let d_empty = temp_dir("empty");
        std::fs::write(d_empty.join("tokenizer_config.json"), "{}").unwrap();
        assert!(ChatTemplate::load(&d_empty, Value::Null, Value::Null).is_err());
        let _ = std::fs::remove_dir_all(&d_empty);
    }
    #[test]
    fn hf_templates_receive_text_and_tool_arguments() {
        let t = ChatTemplate::from_source(
            "{% for m in messages %}{{ m.role }}:{{ m.content }}{% if m.tool_calls %}:{{ m.tool_calls[0].function.arguments.x }}{% endif %};{% endfor %}".into(),
            Value::Null, Value::Null).unwrap().hf();
        let messages = json!([
            {"role":"user", "content":[{"type":"text", "text":"Hello"}]},
            {"role":"assistant", "content":null, "tool_calls":[{"function":{"name":"f", "arguments":"{\"x\":2}"}}]},
            {"role":"tool", "content":"result", "tool_call_id":"1"}
        ]);
        assert_eq!(t.render(Some(&messages), None, Map::new()).unwrap(), "user:Hello;assistant::2;tool:result;");
        assert!(extract_chat_template(&json!({"chat_template":[{"name":"special", "template":"no"}]})).is_none());
    }

    /// A template with the structure of Inkling-2's: a system line for the thinking effort (a level name or a number
    /// from 0.0 to 0.99, default 0.9), a compact sorted tool declaration, one tagged block per content part, JSON
    /// tool-call blocks, and an exception on any part it does not know (a video part among them).
    const INK_STYLE: &str = r#"{%- set levels = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set heads = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- macro effort_line() -%}
{%- set e = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- if e is string -%}
{%- if e not in levels -%}{{- raise_exception("Unknown reasoning_effort: " ~ e) -}}{%- endif -%}
{%- set n = levels[e] -%}
{%- else -%}
{%- set n = e | float -%}
{%- endif -%}
{%- if n < 0.0 or n > 0.99 -%}{{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}{%- endif -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " -}}{%- if n == 0.0 -%}0{%- else -%}{{ n }}{%- endif -%}{{- "<|end_message|>" -}}
{%- endmacro -%}
{%- if tools -%}
{%- set acc = namespace(specs=[]) -%}
{%- for tool in tools -%}
{%- set f = tool.function -%}
{%- set acc.specs = acc.specs + [{"description": f.description if f.description else "", "name": f.name, "parameters": f.parameters if f.parameters else {}, "type": "function"}] -%}
{%- endfor -%}
{{- "<|message_system|>tool_declare<|content_xml|>" ~ (acc.specs | tojson(sort_keys=true, separators=(",", ":"))) ~ "<|end_message|>" -}}
{%- endif -%}
{%- set seen = namespace(effort=false) -%}
{%- for m in messages -%}
{%- if not seen.effort and m.role != "system" -%}{{- effort_line() -}}{%- set seen.effort = true -%}{%- endif -%}
{%- set head = heads[m.role] ~ (m.name if m.role in ("tool", "assistant") and m.name else "") -%}
{%- if m.role == "assistant" and m.reasoning_content -%}{{- head ~ "<|content_thinking|>" ~ m.reasoning_content ~ "<|end_message|>" -}}{%- endif -%}
{%- if m.content is string -%}
{%- if m.content or not (m.role == "assistant" and (m.tool_calls or m.reasoning_content)) -%}{{- head ~ "<|content_text|>" ~ m.content ~ "<|end_message|>" -}}{%- endif -%}
{%- elif m.content -%}
{%- for part in m.content -%}
{%- if part.type == "text" -%}{{- head ~ "<|content_text|>" ~ part.text ~ "<|end_message|>" -}}
{%- elif part.type in ("image", "input_image", "image_url") -%}
{%- if m.role not in ("user", "tool") -%}{{- raise_exception("Image content is only supported for user and tool messages") -}}{%- endif -%}
{{- head ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
{%- else -%}{{- raise_exception("Unsupported content part type: " ~ part.type) -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- if m.role == "assistant" and m.tool_calls -%}
{%- for call in m.tool_calls -%}
{{- "<|message_model|>" ~ call.function.name ~ "<|content_invoke_tool_json|>" ~ '{"name":' ~ (call.function.name | tojson) ~ ',"args":' ~ (call.function.arguments | tojson(sort_keys=true, separators=(",", ":"))) ~ "}<|end_message|>" -}}
{%- endfor -%}
{%- endif -%}
{%- if m.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
{%- endfor -%}
{%- if not seen.effort -%}{{- effort_line() -}}{%- endif -%}"#;

    fn ink_style() -> ChatTemplate {
        let mut t = ChatTemplate::from_source(INK_STYLE.into(), Value::Null, Value::Null).unwrap().single_text();
        assert_eq!(t.image_mark, "<|image|>");
        t.image_mark = "<|unused_200054|>".into();
        t
    }

    /// What the chat handler does on `--dialect inkling`: `resolve_inkling`, then the effort into the kwargs.
    fn ink_render(t: &ChatTemplate, body: Value, messages: Value, tools: Option<Value>) -> Result<String, String> {
        let body = body.as_object().unwrap().clone();
        let d = crate::thinking::Defaults { effort: None, budget: crate::sampling::Limit::Tokens(0), allow_off: true };
        let (th, effort) = crate::dialect::resolve_inkling(&body, d, None).map_err(|e| e.message)?;
        let mut kw = build_template_kwargs(
            body.get("chat_template_kwargs"),
            Value::Bool(true),
            Value::Bool(false),
            th.effort,
            None,
        )
        .unwrap();
        if let Some(e) = effort {
            kw.insert("reasoning_effort".into(), e);
        }
        let tools = normalize_tools(tools.as_ref()).unwrap();
        t.render(Some(&messages), tools.as_ref(), kw).map_err(|e| e.0)
    }

    #[test]
    fn an_inkling_style_template_prints_the_effort_the_request_resolves_to() {
        let t = ink_style();
        let hi = || json!([{"role": "user", "content": "hi"}]);
        let line = |body: Value| {
            let text = ink_render(&t, body, hi(), None).unwrap();
            let want_tail = "<|end_message|><|message_user|><|content_text|>hi<|end_message|>";
            let head = "<|message_system|><|content_text|>Thinking effort level: ";
            assert!(text.starts_with(head) && text.ends_with(want_tail), "{text}");
            text[head.len()..text.len() - want_tail.len()].to_string()
        };
        assert_eq!(line(json!({})), "0.9");
        assert_eq!(line(json!({"reasoning_effort": "none"})), "0");
        assert_eq!(line(json!({"reasoning_effort": 0.0})), "0");
        assert_eq!(line(json!({"reasoning_effort": 0})), "0");
        assert_eq!(line(json!({"chat_template_kwargs": {"enable_thinking": false}})), "0");
        assert_eq!(line(json!({"chat_template_kwargs": {"thinking": false}})), "0");
        assert_eq!(line(json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}})), "0");
        assert_eq!(line(json!({"reasoning_effort": "minimal"})), "0.1");
        assert_eq!(line(json!({"reasoning_effort": "medium"})), "0.7");
        assert_eq!(line(json!({"chat_template_kwargs": {"reasoning_effort": "low"}})), "0.2");
        assert_eq!(line(json!({"reasoning_effort": "max"})), "0.99");
        assert_eq!(line(json!({"reasoning_effort": 0.35})), "0.35");
        assert_eq!(line(json!({"chat_template_kwargs": {"reasoning_effort": 0.35}})), "0.35");
        // effort none with the switch on: the template's default
        assert_eq!(line(json!({"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": true}})), "0.9");
        // refused before the template sees it
        for bad in [json!(1.5), json!("bogus"), json!(-1)] {
            let e = ink_render(&t, json!({"reasoning_effort": bad}), hi(), None).unwrap_err();
            assert!(e.starts_with("reasoning_effort must be none, minimal"), "{e}");
        }
        // the effort line goes after the leading system messages, or last when there is nothing else
        let msgs = json!([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]);
        assert_eq!(
            ink_render(&t, json!({"reasoning_effort": "low"}), msgs, None).unwrap(),
            "<|message_system|><|content_text|>be brief<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>hi<|end_message|>"
        );
    }

    #[test]
    fn an_inkling_style_template_declares_tools_and_replays_calls_as_compact_json() {
        let t = ink_style();
        let tools = json!([{"type": "function", "function": {
            "name": "get_weather", "description": "Weather by city",
            "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}]);
        let msgs = json!([
            {"role": "user", "content": "weather in SF?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"unit\": \"C\", \"city\": \"SF\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "18C"},
            {"role": "assistant", "content": "It is 18C."},
            {"role": "user", "content": "thanks"},
        ]);
        let text = ink_render(&t, json!({}), msgs, Some(tools)).unwrap();
        assert_eq!(
            text,
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather by city\",\"name\":\"get_weather\",\
             \"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\
             \"type\":\"function\"}]<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>weather in SF?<|end_message|>\
             <|message_model|><|content_thinking|>look it up<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\",\"unit\":\"C\"}}<|end_message|>\
             <|content_model_end_sampling|>\
             <|message_tool|>get_weather<|content_text|>18C<|end_message|>\
             <|message_model|><|content_text|>It is 18C.<|end_message|><|content_model_end_sampling|>\
             <|message_user|><|content_text|>thanks<|end_message|>"
        );
    }

    #[test]
    fn render_images_orders_the_parts_on_a_template_that_raises_on_video() {
        let t = ink_style();
        let img = |k: u32| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{k}")}});
        let urls = |blocks: &[Value]| -> Vec<String> {
            blocks.iter().map(|b| crate::vision::block_b64(b).unwrap().to_string()).collect()
        };
        let block = "<|content_image|><|unused_200054|><|end_message|>";
        // the template raises on a video part, so the probes cannot use one
        let video = json!([{"role": "user", "content": [{"type": "video", "video": "v"}]}]);
        assert_eq!(t.render(Some(&video), None, Map::new()).unwrap_err().0, "Unsupported content part type: video");
        assert!(t.render_images(Some(&video), None, Map::new()).is_err());

        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
        let msgs = json!([
            {"role": "user", "content": [img(0), {"type": "text", "text": "compare"}, img(1),
                                         {"type": "input_image", "image_url": "data:image/png;base64,2"}]},
            {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
            {"role": "tool", "tool_call_id": "a", "name": "f", "content": [img(3)]},
            {"role": "tool", "tool_call_id": "b", "name": "f", "content": [{"type": "text", "text": "shot"}, img(4)]},
            {"role": "user", "content": [img(5)]},
        ]);
        let (text, blocks) = t.render_images(Some(&msgs), None, Map::new()).unwrap();
        assert_eq!(text.matches(block).count(), 6, "{text}");
        assert_eq!(text.matches(&format!("<|message_tool|>f{block}")).count(), 2, "{text}");
        assert!(!text.contains("g6_img_off"), "{text}");
        assert_eq!(urls(&blocks), ["0", "1", "2", "3", "4", "5"], "{text}");
        assert_eq!(blocks[2]["type"], "image");

        // one image, and none
        let one = json!([{"role": "user", "content": [{"type": "text", "text": "a"}, img(7)]}]);
        let (text, blocks) = t.render_images(Some(&one), None, Map::new()).unwrap();
        assert!(text.ends_with(&format!("<|message_user|><|content_text|>a<|end_message|><|message_user|>{block}")));
        assert_eq!(urls(&blocks), ["7"]);
        let none = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(t.render_images(Some(&none), None, Map::new()).unwrap().1, Vec::<Value>::new());

        // the model's placeholder in the text is refused, with or without images; `<|image|>` is plain text here
        let want = "the prompt text holds an image placeholder (<|unused_200054|>)";
        let lit = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "<|unused_200054|>"}]}]);
        assert_eq!(t.render_images(Some(&lit), None, Map::new()).unwrap_err().0, want);
        let lit = json!([{"role": "user", "content": "see <|unused_200054|>"}]);
        assert_eq!(t.render_images(Some(&lit), None, Map::new()).unwrap_err().0, want);
        let plain = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "<|image|>"}, img(1)]}]);
        assert_eq!(urls(&t.render_images(Some(&plain), None, Map::new()).unwrap().1), ["0", "1"]);
        // a `<|video|>` in the text is still refused
        let vid = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "<|video|>"}]}]);
        assert_eq!(
            t.render_images(Some(&vid), None, Map::new()).unwrap_err().0,
            "the prompt holds a video placeholder; videos are not supported"
        );
        // the probes' sentinel in the text does not confuse them
        let sent = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "[[g6_img_off]]"}, img(1)]}]);
        assert_eq!(urls(&t.render_images(Some(&sent), None, Map::new()).unwrap().1), ["0", "1"]);
        // an image where the template takes none is the template's own error
        let sys = json!([{"role": "system", "content": [img(0)]}]);
        assert_eq!(
            t.render_images(Some(&sys), None, Map::new()).unwrap_err().0,
            "Image content is only supported for user and tool messages"
        );
    }

    #[test]
    fn marks_are_read_in_order() {
        assert_eq!(marks_of("a<|image|>b[[x]]<|image|>", "<|image|>", Some("[[x]]")), [true, false, true]);
        assert_eq!(marks_of("a<|image|>b[[x]]", "<|image|>", None), [true]);
        assert_eq!(marks_of("[[x]][[x]]", "<|image|>", Some("[[x]]")), [false, false]);
        assert_eq!(marks_of("", "<|image|>", Some("[[x]]")), Vec::<bool>::new());
    }

    #[test]
    fn the_image_mark_comes_from_the_processor_config() {
        let dir = temp_dir("image-mark");
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages[0].content }}").unwrap();
        let load = || ChatTemplate::load(&dir, Value::Null, Value::Null).unwrap().image_mark;
        assert_eq!(load(), "<|image|>");
        std::fs::write(dir.join("processor_config.json"), r#"{"image_token": ""}"#).unwrap();
        assert_eq!(load(), "<|image|>");
        std::fs::write(dir.join("processor_config.json"), r#"{"image_token": 7}"#).unwrap();
        assert_eq!(load(), "<|image|>");
        std::fs::write(dir.join("processor_config.json"), r#"{"image_token": "<|unused_200054|>"}"#).unwrap();
        assert_eq!(load(), "<|unused_200054|>");
        // Qwen3.8 ships preprocessor_config.json (no processor_config.json) and emits <|image_pad|> in chat_template.jinja.
        let _ = std::fs::remove_file(dir.join("processor_config.json"));
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for item in m.content %}{% if item.type == 'image' or 'image_url' in item %}<|vision_start|><|image_pad|><|vision_end|>{% elif item.type == 'text' %}{{ item.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        )
        .unwrap();
        let t = ChatTemplate::load(&dir, Value::Null, Value::Null).unwrap();
        assert_eq!(t.image_mark, "<|image_pad|>");
        let msgs = json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,0"}},
            {"type": "text", "text": "describe"},
            {"type": "input_image", "image_url": "data:image/png;base64,1"}
        ]}]);
        let (rendered, blocks) = t.render_images(Some(&msgs), None, Map::new()).unwrap();
        assert_eq!(rendered.matches("<|vision_start|><|image_pad|><|vision_end|>").count(), 2);
        assert_eq!(blocks.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_images_falls_back_on_glm53_text_only_template() {
        // Mirrors kindlingai/glm-5.3-exlr8-k2-k3-k4/chat_template.jinja which emits a text reminder for image parts.
        let src = "{%- for m in messages -%}<|{{ m.role }}|>\n\
            {%- if m.content is string -%}{{ m.content }}\
            {%- else -%}{%- for item in m.content -%}\
            {%- if item.type == 'text' -%}{{ item.text }}\
            {%- elif item.type in ['image', 'image_url'] -%}<reminder>You are unable to process this image.</reminder>\
            {%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}<|assistant|>\n";
        let t = ChatTemplate::from_source(src.to_string(), Value::Null, Value::Null).unwrap();
        let img = |k: u32| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{k}")}});
        let msgs = json!([
            {"role": "user", "content": [img(0), {"type": "text", "text": " and "}, {"type": "input_image", "image_url": "data:image/png;base64,1"}, {"type": "text", "text": "?"}]}
        ]);
        let (rendered, blocks) = t.render_images(Some(&msgs), None, Map::new()).unwrap();
        assert_eq!(
            rendered,
            "<|user|><|begin_of_image|><|image|><|end_of_image|> and <|begin_of_image|><|image|><|end_of_image|>?<|assistant|>"
        );
        assert_eq!(blocks.len(), 2);
        assert_eq!(crate::vision::block_b64(&blocks[0]).unwrap(), "0");
        assert_eq!(crate::vision::block_b64(&blocks[1]).unwrap(), "1");
        // Literal <|image|> in user text is still refused.
        let lit = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "see <|image|>"}]}]);
        assert!(t.render_images(Some(&lit), None, Map::new()).is_err());
        // Literal sentinel text in user text does not confuse fallback ordering.
        let sent = json!([{"role": "user", "content": [img(0), {"type": "text", "text": "[[g6_img_slot_0]]"}, img(1)]}]);
        let (rendered, blocks) = t.render_images(Some(&sent), None, Map::new()).unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(rendered.contains("[[g6_img_slot_0]]"), "{rendered}");
        assert_eq!(rendered.matches("<|begin_of_image|><|image|><|end_of_image|>").count(), 2);
    }
}
