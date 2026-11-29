# gr8 front end

An OpenAI/vLLM-compatible HTTP server in front of the gr8 engine. It talks to the engine's shim over a Unix socket using
the protocol in `../PROTOCOL.md`, and handles tokenization, the chat template, the GLM reasoning and tool parser,
streaming and `/metrics`. It is one static Rust binary, `g6front-rs/`, which `./gr8 glm53 up` runs. The Python code
under `frontend/` is the shim (and its frame codec, `wire.py`), not a second front end.

## Endpoints

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /tokenize`
- `POST /detokenize`
- `GET /v1/models`
- `GET /health`; `GET /health?deep` (localhost only): the cluster's self-checks, below
- `GET /metrics`
- `POST /internal/hold?seconds=N`, `GET /internal/hold` (localhost only; `./gr8 <model> scale` uses it): while a hold
  is set, a new request waits for the engine instead of failing, until the hold is cleared (`seconds=0`) or runs out
  (then 503 with `Retry-After: 5`, as any request gets with no engine). Both answer `{"hold":…,"running":…,"waiting":…}`.

## /health?deep

From the head itself, `curl localhost:8100/health?deep` asks the head's supervisor (`--supervisor HOST:PORT`, set by
`./gr8 glm53 up`) to check every rank, and answers with one JSON object: 200 when every rank passes, else 503. Other
addresses get 403. Each rank's engine sums its weights on the GPU, on a low-priority stream while it serves, and compares
them with the sums it took once it was ready to serve (engine/runtime/weight_check.cuh): it reads every weight byte once,
about 0.3 s at TP=4. Plain `/health` keeps its 200/503 readiness status and returns JSON with `ready` and `steering`.
Current real engines report `"steering": {"enabled": false, "forced": false}`. A synthetic loaded capability
also reports profile name, the first 12 digest characters, scope, active layers, and forced status.

```json
{"t": "check", "ok": true, "time": 1760371200.5,
 "ranks": [{"rank": 0, "ok": true, "state": "serving", "mem_gib": 7.0, "compaction_proactiveness": 0,
            "weights": {"rank": 0, "ok": true, "ms": 310, "images": [{"what": "exlr8 release", "bytes": 78490000000,
                        "chunks": 2340, "changed": 0, "digest": "9c0e..."}]}}, ...]}
```

A rank whose weights changed has `"changed": N` and, for the first chunk that differs, `"first": {"offset": ..., "end":
..., "starts_in": "..."}`: its bytes, and the tensor it starts in (a 32 MB chunk can hold several tensors).

## Build and run (on the head)

`./gr8 glm53 up` starts it. By hand, with the shim already listening on `--engine-sock`:

```bash
scripts/build_front.sh                 # -> bin/g6front-rs (rustup fetches the pinned toolchain on first build)
bin/g6front-rs --model-dir <dir with tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json> \
  --engine-sock $GR8_WORK_DIR/run/engine.sock --port 8100
```

On a GB10 (Grace) rank-0 node, tokenizer encode takes 12 ms at 8K tokens and 71 ms at 32K tokens.

## Flags

| flag | default | meaning |
|---|---|---|
| `--model-dir` | required | Directory holding `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` (or `chat_template` inside `tokenizer_config.json`) and `generation_config.json`. Its `temperature` and `top_p` are the defaults for a request that names none. DeepSeek-V4.1-Flash: with no `top_p` there, a request without one samples at 0.95. DeepSeek's V4.1-Flash README recommends 0.95 or 1.0 and evaluates at 0.95; the 1017 README recommends 1.0 (send `top_p: 1.0` for it). At temperature 1.0 on 4 Sparks, 0.95 decoded 7-13% faster with the same sampled quality. |
| `--engine-sock` | `/run/g6/engine.sock` | Engine Unix socket. |
| `--host` / `--port` | `0.0.0.0` / `8100` | Listen address. |
| `--dialect` | `auto` | `glm`, `ds41`, `hf`, `inkling`, `qwen`, `hy4`, or `auto` (detects `ds41` on `DeepseekV4` / `｜DSML｜`, `inkling` on an `Inkling...` architecture or `"model_type": "inkling2"`, `qwen` on `Qwen4Exp` / `"model_type": "qwen4_exp..."`, `hy4` on `HYV4...` / `"model_type": "hy_v4..."`, `glm` when `config.json` is absent or names a `Glm` / `ChatGLM` architecture, and `hf` on other HuggingFace `architectures[0]` entries such as Qwen, Llama or Mistral). |
| `--served-model-name` | `glm-5.3 glm53` (`glm`), `deepseek-v4.1-flash` (`ds41`), `--model-dir` basename (`hf`), `inkling-2-small ink2` plus the `--model-dir` basename (`inkling`), `qwen3.8-flash-next qw38` (`qwen`), `hy4-flash hy4` (`hy4`) | Accepted `model` values. The first one is reported in responses. |
| `--max-model-len` | 0 (use the engine `hello`) | Overrides the context length. |
| `--reasoning-fields` | `reasoning` | `reasoning`, `reasoning_content` or both. The default matches vLLM 0.30, which sends only `reasoning`. |
| `--enable-prompt-tokens-details` | off | Adds `usage.prompt_tokens_details.cached_tokens`. |
| `--default-max-tokens` | 0 | `max_tokens` for a chat request that names none, capped by the room the context leaves. 0 = see `--share-tokens`. `./gr8 glm53 up` passes `DEFAULT_MAX_TOKENS` when it is set. |
| `--share-tokens` | 0 | With `--default-max-tokens 0`: a chat request that names no `max_tokens` gets what keeps prompt + `max_tokens` within N, but at least 8,192 (past the limit it runs alone anyway). 0 = all the room the context leaves. `./gr8 glm53 up` passes `SHARE_LIMIT` less a 64-token page for the engine's guard rows. |
| `--clamp-max-tokens` | off | A `max_tokens` or `max_completion_tokens` past the room the context leaves after the prompt is cut to that room. Without it the request gets OpenAI's and vLLM's 400. An agent harness that sends a fixed large value on every turn (128,000 from DeepSeek Harness) otherwise fails once its history grows past the context less that value. A prompt that fills the context is refused either way. `./gr8 glm53 up` passes it with `CLAMP_MAX_TOKENS=1`. |
| `--max-connections` | 512 | Connections served at once; more wait in the listen backlog. Request headers must arrive within 30 s and a body within 120 s. |
| `--default-reasoning-effort` | unset | `reasoning_effort` for a chat request that names none: `none` (thinking off by default, Thinking off below), `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, heard as the nearest level the template names. `ds41` also takes an integer from 1 to 100, and `inkling` also takes a number from 0.0 to 0.99. `./gr8 glm53 up` passes `DEFAULT_REASONING_EFFORT` when it is set. |
| `--forced-tool-thinking` | `0` | DS41 forced tools use native non-thinking mode unless the request explicitly enables thinking or its assistant history carries reasoning. `1` restores the old server-default thinking prompt and inserted close. Launcher/config: `FORCED_TOOL_THINKING=1`. Other dialects are unchanged. |
| `--literal-content` | `1` | A release that declares its own tokenizer class keeps a control-token spelling in message content literal (Literal control tokens in message content, below). `0` is the rollback to the stock whole-string encode: the prompt ids of a request whose content holds such a spelling, and the prefix-cache keys for those prompts, go back to what they were before it. A release that declares no tokenizer class is unaffected either way. Launcher/config: `LITERAL_CONTENT=0`. |
| `--default-thinking-budget` | 0 | `thinking_budget` for a chat request that names none, 0 or null (0 = no limit). The value is a token count, a fraction of the request's `max_tokens` written `0.8x`, or both written `32768\|0.8x`, which takes the smaller. It is resolved per request against the effective `max_tokens` (the request's, else the default, else the room the context leaves). A fraction gives at least 1 token, so a tiny `max_tokens` never turns it into no limit. A request with `logprobs` gets none. `./gr8 glm53 up` passes `DEFAULT_THINKING_BUDGET` when it is set. |
| `--default-presence-penalty` / `--default-frequency-penalty` | 0 | The server's `presence_penalty` / `frequency_penalty` spec (OpenAI's penalties: the engine lowers the logit of every token the reply already holds by `presence_penalty` + `frequency_penalty` x its count, before temperature and top-p; the prompt does not count, vLLM's semantics). One part, or a comma list of `base=`, `thinking=`, `greedy=`, `nongreedy=`, `greedy.thinking=`, `nongreedy.thinking=` and `temperature=` parts, each once (`greedy.base=` is `greedy=`). A part is `[+]A[*M]`: an amount added and a multiplier (`base=0.2` adds 0.2 at multiplier 1; `thinking=*1.1` adds nothing and boosts by 10%; `thinking=+0.1*1.1` both; `-0.1*0.5` is fine). The operator's parts resolve first. The whole reply's total: out = (base.A + gn.A) x base.M x gn.M, gn the condition the request's temperature after defaults picks (`greedy` when it is exactly 0, else `nongreedy`; any other temperature, however small, is sampling). The think block (a chat prompt's, until `</think>`; a `thinking_budget` continuation has none) adds (thinking.A + gn.thinking.A) x thinking.M x gn.thinking.M. A `temperature=[[+]A][*B]` part is a last stage over each total at the request's effective temperature T (a guard retry keeps the request's T): total' = (total + A x T) x (B x T), the factor only when `*B` is written, so `temperature=*1` makes the operator's penalty proportional to the temperature and zero under greedy. (A multiplier of B^T, 1 at T = 0, would keep a greedy penalty while scaling with temperature; not implemented.) Then the request's own values: `presence_penalty` replaces `base`'s amount and is added after the stage, unscaled, 0 included (so a client that sends `presence_penalty: 0` by habit still gets the conditions), and `thinking_presence_penalty` replaces `thinking`'s amount the same way (the condition's thinking part stays). No condition multiplier, `*0` included, reaches a value the client set: under `greedy=0.2,greedy.thinking=0.5` a sampling client that sends 1.5 gets 1.5, a greedy one 1.7 outside the block and 2.0 inside. That last number is the clamp: a client's own value in -2..2 is valid as such (OpenAI's rule; outside it is a 400), and when the operator's parts take a total past the engine's -2..2 the total is held to the range, the block's total also to within 2 of the reply's, since the engine takes the difference (in - out). A spec any combination of which resolves outside -2..2 (either total, or their difference) at any T in 0..2 on its own is still refused at boot. The guard's resamples keep the request's resolved values. A nonzero penalty needs an engine whose hello says `penalties` (g6m4 with the `pen` field, the pseudo engine), else 400. The TP=1 Flash recipe, greedy requests only: `greedy=0.2,greedy.thinking=0.5` for presence. `./gr8 glm53 up` passes `DEFAULT_PRESENCE_PENALTY` / `DEFAULT_FREQUENCY_PENALTY` when they are set. |
| `--default-think-end-boost` | off | The think-end boost, a soft thinking budget, below. `./gr8 glm53 up` passes `DEFAULT_THINK_END_BOOST` when it is set. |
| `--default-sequence-penalty` | off | The sequence penalty, below. `./gr8 glm53 up` passes `DEFAULT_SEQUENCE_PENALTY` when it is set. |
| `--tool-repeat-guard` | 0 | 1 = the repeated-tool-call guard, below. `./gr8 glm53 up` passes `TOOL_REPEAT_GUARD` and, when they differ from these defaults, `--tool-repeat-guard-repeats` (2), `--tool-repeat-guard-temperature` (0.7) and `--tool-repeat-guard-retries` (2). |
| `--undeclared-tool-calls` | `emit` | A call to a tool name the request did not declare. `text`: the call's text stays in `content` and the reply finishes `stop` (vLLM's glm47 parser). `emit`: it is a tool call like any other (`tool_calls`, `finish_reason: tool_calls`, streamed or not), so the client can answer it with its own unknown-tool error; the name must be an identifier (1-128 ASCII letters, digits, `_`, `-`, `.` or `:`, starting with a letter or `_`), the call arrives when the reply ends with it rather than as it is written (so prose after it keeps it prose), and the arguments are strings, having no schema. The rules that tell a call from prose about one are unchanged. `./gr8 glm53 up` passes `UNDECLARED_TOOL_CALLS` when it is `text`. |
| `--log-level` | `INFO` | |

## DeepSeek thinking and forced tools

With `--dialect ds41`, `--default-reasoning-effort none` disables thinking by default; named efforts or integers
1..100 enable it. An explicit request switch (`chat_template_kwargs.thinking`, else `enable_thinking`) wins over
`reasoning_effort` (top level, else in the kwargs); null means unset. A request can enable thinking even when the
server default is `none`, using its named/numeric effort or a true switch (then effort defaults to 75).

A forced `tool_choice` (`required` or a named function) normally renders the native chat prompt
`<｜Assistant｜></think>` with no effort header; its insert contains only the DSML call opener, and counts zero
reasoning tokens. Explicit thinking, `continue_final_message`, or prior assistant reasoning preserves the thinking
mode and its prompt prefix. History follows the renderer's alias rule: non-null `reasoning_content` wins over
`reasoning`, including an empty string. `/tokenize` applies the same rule when passed `tool_choice`.
Roll back with `--forced-tool-thinking 1` (launcher/config: `FORCED_TOOL_THINKING=1`). Unforced chat is unchanged.

## Thinking controls (Rust front end)

Read as TensorFold 0.6.1 reads them (`server/request_options.py`). The code is `g6front-rs/src/thinking.rs` and
`gen.rs`.

| field | accepted | effect |
|---|---|---|
| `reasoning_effort`, top level or `chat_template_kwargs.reasoning_effort` (top level wins) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; anything else is a 400 | The template gets the nearest level it names, on the ladder max > xhigh > high > medium > low > minimal, ties going higher. The names come from the template's text (a quoted `minimal`, `low`, `medium`, `high`, `xhigh` or `max`): GLM 5.3's are low, high and max. A template that names none gets the value as sent. `none` turns thinking off (below), unless the switch is `true`, which wins and leaves the effort unset (as in TensorFold). An explicit effort wins over `--default-reasoning-effort none` |
| `chat_template_kwargs.enable_thinking`, else `chat_template_kwargs.thinking` | `true`, `false`, or unset | `false` (or another false value) turns thinking off (below); `true` wins over `reasoning_effort: "none"` and `--default-reasoning-effort none`. The front end adds no `enable_thinking` kwarg of its own |
| `thinking_budget` (top level) | an integer, an integral float, a string holding an integer, or null. Anything else is a 400 | 0, null or unset: `--default-thinking-budget` (TensorFold's `int(budget or default)`). Negative: no limit. N: while the think block is open, the reply's Nth token is replaced by `\n</think>\n\n`, even when it is `</think>` itself, so N-1 reasoning tokens come first (TensorFold's ThinkBudget). `max_tokens` may cut the close short. It applies to a chat prompt that leaves a think block open. The close has no logprobs, so naming both `thinking_budget` and `logprobs` is a 400 |
| `response_format` (chat) | absent, null, `{"type": "text"}`, `{"type": "json_object"}`, `{"type": "json_schema", "json_schema": {"name": str, "schema": object}}` | `json_object`/`json_schema`: the engine constrains decoding to the grammar where it can (`GRAMMAR=1`, no tools), and the front end checks after generation (below): a prompt hint asks for JSON, content is withheld in the stream until the end, the first JSON value in the reply is extracted, and `json_schema` is checked against the schema. No JSON found, or a schema mismatch: the reply is returned unchanged with a `warnings` entry (stream: on the last choice). Anything else is a 400 |
| `response_format` (`/v1/completions`) | absent, null, `{"type": "text"}` | any other type is a 400: the legacy route has no JSON handling |

### Thinking off

The GLM-5.3 and GLM-5.3-Flash chat templates always open a think block and have no thinking-off branch. So
`enable_thinking: false`, `thinking: false`, `reasoning_effort: "none"` and `--default-reasoning-effort none` render
the template's lowest effort (`<|system|>Reasoning Effort: Low`) with the think block left open, and the response
withholds the reasoning: the model still thinks briefly, and `reasoning`, `reasoning_content` and the stream's reasoning
deltas stay empty, while the content holds only the text after `</think>`. A thinking budget still applies.
`--allow-thinking-off` is still accepted and changes nothing: thinking off needs no flag.

`/tokenize` with `messages` applies the same effort and refusals, so its count matches the chat request's prompt.
Chat usage carries `completion_tokens_details.reasoning_tokens`: the reply's tokens through its `</think>`, or all of
them when the reply never closes its think block (TensorFold counts the same way). The response and the last stream
chunk carry the count. The `continuous_usage_stats` chunks leave the count out.

How a budget cuts. When the engine's hello says `"insert": true` (g6m4 since ready.s2 version 3, and g6pseudo), the
front end sends the budget as `generate`'s insert rule (PROTOCOL.md): after N - 1 reply tokens without `</think>`, the
close takes the next token's place. The engine applies it at the token itself, on every rank, and the reply goes on in
the same run (engine/runtime/s2_batch.h). The close's three tokens cost one more main step and its draft.

With an engine that lacks it, the cut ends the engine run (a `cancel`, then its `finish` is awaited) and the reply goes
on in a new `generate` whose prompt is the prompt, the reply so far and the close, with `max_tokens` and `min_tokens`
less the reply's length. The client sees one response or one SSE stream either way. Usage counts every reply token
once: the close counts, and tokens the cut run made past the cut do not. `cached_tokens` is the first run's. The
continuation is a second request to the engine, and S2's prefix reuse keeps only the prompt's whole 4,096-row prefill
cells (decoded rows never count), so it prefills the prompt's last partial cell, the reasoning and the close again. On a
mock engine with S2's reuse rule, TP=4's cold prefill rate (1,374 tokens/s) and no insert rule:

| prompt | budget | rows prefilled again | added time |
|---|---|---|---|
| 1.1K | 5 / 512 / 2,048 | 1,111 / 1,604 / 3,140 (the whole prompt: under one cell) | 0.8 / 1.2 / 2.3 s |
| 7.5K | 5 / 512 / 2,048 | 3,486 / 4,002 / 5,547 | 2.6 / 2.9 / 4.1 s |
| 32K | 5 / 512 / 2,048 | 3,566 / 4,129 / 5,721 | 2.5 / 3.0 / 4.2 s |

The front end logs each continuation's cached tokens (`thinking budget: the continuation took N of its M prompt
tokens from the cache`).

## Soft thinking budget (`--default-think-end-boost`)

A reply that spends its whole `max_tokens` thinking never answers. On the TP=1 Flash recipe the greedy log-report task
failed 5 of 5 that way, re-listing log lines until the cap. A `thinking_budget` cuts mid-thought. The boost instead
raises the `</think>` logit a little more with every thinking token, so the model ends its reasoning where it was
closest to ending anyway. The spec is `start=S,per1k=P,max=M`: inside the think block, at the reply's n-th thinking
token, `</think>` gains min(M, P x (n - S) / 1000) logits once n is past S, before temperature and top-p. S is a token
count, a fraction of the request's `max_tokens` written `0.5x`, or both written `16384|0.5x`, which takes the smaller.
S is resolved per request against the request's `max_tokens`, else the server default, else the room the context
leaves. P is logits per thousand tokens past S; M the cap (0 to 20). P or M 0 = off. A request's `think_end_boost` (the same string, `"off"` or `false`) wins over the server default.
The engine counts the drafts before a verify row, so the boost is exact at any draft length. A drafted `</think>` takes
it off the rows after it, and the committed one ends it. A `thinking_budget` stays the hard backstop. After its close the
continuation has no open block, so no boost. Drafts are not boosted: around the close, where the boost flips the
argmax to `</think>`, the drafter's continuation is rejected and that round commits one token. Elsewhere the ramp (2
logits per thousand tokens) rarely changes the argmax, so the cost is a few short rounds near the close. The first
recipe value: `start=16384|0.5x,per1k=2,max=10`. The two parts cover each other. A chat request with no `max_tokens`
under `--share-tokens` 32704 and a 34,426-token prompt gets 8,192, where a plain 16384 never acts and `0.5x` starts at
4,096. A client that sends `max_tokens` 200000 gets a start of 16,384, where `0.5x` alone would wait for 100,000.

## Sequence penalty (`--default-sequence-penalty`)

On greedy log-report every failed reply read one log file and transcribed it into its thinking line by line. In one
reply 274 of 362 log-format lines were verbatim copies of the tool result, and with a hard `thinking_budget` the
transcription moved into the visible answer after the close. The presence penalty barely touches that (every line has
a new timestamp, and the prompt is not counted). The sequence penalty is DRY's form, prompt-aware: when the reply's
last tokens repeat an earlier run of L >= `min` tokens verbatim, the token that continued that run loses min(`cap`,
`mult` x `base`^(L - `min`)) before temperature and top-p, so a copy gets harder to extend the longer it runs while
short repeats stay free. The spec is `thinking=M:B:N:C,answer=M:B:N:C,guard=M:B:N:C` (mult:base:min:cap), any of the
scopes, each off by default. M or C 0 = off. `thinking` applies inside the think block and `answer` outside it, both
against the whole context (prompt, tool results, reply so far); give `answer` a longer `min`, so a timestamp or an
error code quoted in the report stays free while a run of whole copied lines is penalized. `guard` applies only in the
repeated-tool-call guard's retry run, against the token sequence of the call it took back: a confident loop that
resamples the same call at 0.7 (46 retries and 22 give-ups in one run) is pushed off that sequence from its first
tokens. A request's `sequence_penalty` (the same string, `"off"` or `false`) wins over the server default. The engine
finds the longest earlier occurrence on the host before each step (a bigram index over the request, the drafts before a
verify row included, so it is exact at any draft length; a drafted `</think>` moves the rows after it from the
thinking scope to the answer scope). Drafters are not penalized. A starting value:
`thinking=0.8:1.75:4:6,answer=1:1.75:12:6,guard=1:2:1:8`.

## Repeated tool calls (`--tool-repeat-guard`)

An agent loop can make the model repeat one tool call turn after turn: at temperature 0 the same 35-token reply with
the same call came 26 turns in a row, and at temperature 1.0 `run_tests({})` three times with the identical result. With
the guard on, a chat reply whose tool calls equal the previous assistant turn's (name plus arguments as canonical JSON,
the set of them when a turn has several) is taken back when that same set already ended the conversation
`--tool-repeat-guard-repeats` turns in a row with identical tool results (the `tool` messages' content). A changed
result or another call in between resets the count, so running the tests again after an edit is never blocked.

The reply is cut back to just before the call block's `<tool_call>` and continued in a new engine run, the way a
thinking budget continues after its close: temperature max(the request's, `--tool-repeat-guard-temperature`), top_p
min(the request's, 0.95), a request seed moved by the attempt number. Text the client already received is never
regenerated: while the guard is armed a call whose name is one of the previous turn's never streams live but is held
until the reply ends, where the guard reads it first (other calls stream as always). After
`--tool-repeat-guard-retries` resamples the call goes out as sampled, so the guard cannot loop. A request's
`tool_repeat_guard: true|false` wins over the server default. A forced `tool_choice` is never guarded. GLM only: the
DSML parser ends the reply at a call's closer and streams it, so it has nothing held to take back. One log line per
resample names the call and the attempt; `/metrics` counts `gr8:tool_repeat_retries_total` and
`gr8:tool_repeat_given_up_total`.

## Per-request step counters (`return_step_stats`)

A chat or completions request with `"return_step_stats": true` gets its share of the `/metrics` speculative-decoding
counters and request times in `usage.step_stats`: in the response, or, streaming, in the last chunk (so it needs
`stream_options.include_usage`; without it there is no usage chunk to carry them). A request without the field gets the
same response as before. It is a gr8 extension, opt-in in the manner of `return_token_ids`: vLLM exports these counters
only on `/metrics`; SGLang returns them per request when asked (`return_spec_tokens_details`, as
`sglext.spec_tokens_details`).

```json
"usage": {"prompt_tokens": 30, "total_tokens": 242, "completion_tokens": 212,
          "step_stats": {"steps": 85, "draft_tokens": 255, "accepted_tokens": 126, "accepted_per_pos": [70, 38, 18],
                         "generated_tokens": 212, "prefill_s": 0.081, "decode_s": 2.21}}
```

| field | meaning | `/metrics` series it is the request's share of |
|---|---|---|
| `steps` | verify rounds (decode steps) | `vllm:spec_decode_num_drafts_total` |
| `draft_tokens` / `accepted_tokens` | draft tokens proposed / accepted | `vllm:spec_decode_num_draft_tokens_total` / `_num_accepted_tokens_total` |
| `accepted_per_pos[i]` | rounds whose draft at position i was accepted | `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="i"}` |
| `generated_tokens` | tokens the engine generated | the engine's `completion_tokens` |
| `prefill_s` / `decode_s` | admission to the first token / the first token to the end, on the shim's clock | `vllm:request_prefill_time_seconds_sum` / `vllm:request_decode_time_seconds_sum` |

The numbers are the ones the request added to `/metrics` (the `finish` frame's `spec` and `timing`, PROTOCOL.md), so
the sum over a block of requests equals the `/metrics` delta around it, at any concurrency, and `decode_s / steps` is
the request's step time. `generated_tokens` exceeds `completion_tokens` when a stop string ends the reply before the
engine stops. The front end always cancels and awaits `finish` after a stop string or a closed DeepSeek tool block,
before completing the response or sending SSE `[DONE]`, even without usage or step stats. This reads the engine's
`cached_tokens` and lets it retain/park the prefix before the next turn; a disconnected client still drops immediately. With a thinking budget on an engine without insert rules, the counters are
the sum of both runs. The times are left out when the engine does not report them, and `step_stats` is left out when a
run did not report its counters (g6pseudo reports both when its weights set `draft_k`).

## Metrics mapping

Engine `metrics` frame → Prometheus names (the same names vLLM uses, so the existing scrapers work):

| engine field | metric |
|---|---|
| `requests.running` / `requests.waiting` | `vllm:num_requests_running` / `vllm:num_requests_waiting` |
| `prefix_cache.queries` / `.hits` | `vllm:prefix_cache_queries_total` / `vllm:prefix_cache_hits_total` |
| `tokens.prompt` / `.generation` | `vllm:prompt_tokens_total` / `vllm:generation_tokens_total` |
| `requests.finished{stop,length,abort,error}` | `vllm:request_success_total{finished_reason=...}` |
| `spec.drafts` / `.draft_tokens` / `.accepted` | `vllm:spec_decode_num_drafts_total` / `_num_draft_tokens_total` / `_num_accepted_tokens_total` |
| `spec.accepted_per_pos[i]` | `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="i"}` |
| `kv.size_tokens` / `kv.active_tokens` | `vllm:kv_cache_size_tokens` / `vllm:kv_active_tokens` |
| `kv.reserved_tokens` | `g6:s2_reserved_tokens` (reservation, not KV fill) |
| `kv.size_tokens` + `kv.max_concurrency` | `vllm:cache_config_info{kv_cache_size_tokens=...,kv_cache_max_concurrency=...}` |
| `tokens.cached` (and `tokens.prompt`) | `vllm:prompt_tokens_cached_total`, `vllm:prompt_tokens_by_source_total{source="local_cache_hit"\|"local_compute"}` |
| `latency.ttft_sum` / `.ttft_count` | `vllm:time_to_first_token_seconds_sum` / `_count` |
| `latency.itl_sum` / `.itl_count` | `vllm:inter_token_latency_seconds_sum` / `_count` |
| `latency.prefill_sum` / `.decode_sum` | `vllm:request_prefill_time_seconds_sum` / `vllm:request_decode_time_seconds_sum` |
| `latency.prefill_tokens_sum` | `vllm:request_prefill_kv_computed_tokens_sum` |
| `latency.gen_tokens_sum` / `.gen_tokens_count` | `vllm:request_generation_tokens_sum` / `_count` |

A series whose field the engine does not send is left out, not rendered as 0 (that includes `prefix_cache`). The S2 shim
sends `kv` and `latency` always. It sends `prefix_cache` and `tokens.cached` only if the engine's `a` line ends with the
rows its prefix reuse took; without that field `latency.prefill_tokens_sum` counts the whole prompt, so the prefill rate
it gives counts reused rows as computed.

## Inside it

The notes below are why it is one static Rust binary; the numbers were measured against the Python implementation it
replaced, which has since been removed.

Flags beyond those above:

| flag | default | meaning |
|---|---|---|
| `--workers` | `2` | HTTP/engine I/O threads. About 8 µs of CPU per streamed chunk, so two are plenty; the head also runs rank 0. |
| `--encode-threads` | half the allowed CPUs, at most 8 | Threads for encoding long prompts in parallel. Both pools size from the CPU mask that `taskset` sets in the launch scripts. |

How it differs inside (not in its output):

- **Engine frames are routed without copies.** Each frame is a refcounted slice of the socket read buffer. The reader
  only parses `type`/`id` (borrowed) and hands the slice to its request, which parses the rest in place.
  `prompt_logprobs` is transcoded from the raw frame straight into the response, one position at a time.
- **JSON is written directly.** Responses, SSE events and the `generate` frame are written byte by byte into one
  buffer each, with CPython's float `repr` and escaping. There is no intermediate tree. SSE events go to hyper with
  backpressure.
- **Long prompts are encoded in parallel.** The text is cut only where GLM's pre-tokenizer regex always ends a token:
  after `\n` + ASCII letter, or before a space that follows an ASCII letter. Concatenated ids are identical to one
  encode; `src/tok.rs` gives the argument. A start-up self-check and a fuzz test (`GR8_TEST_TOKENIZER_DIR=<dir> cargo test
  --release`) confirm it. The self-check turns the parallel path off for a tokenizer whose shape the argument does not
  cover.
- **Memory goes back to the OS.** It uses mimalloc. Loading `tokenizer.json` peaks at ~280 MB, and it is collected
  after load and after each long encode, off the request path, instead of staying resident.

Measured in a linux/aarch64 container (12 CPUs, so 6 encode threads; a mock engine with instant prefill), beside the
Python implementation it replaced:

| | Python | this one |
|---|---|---|
| resident memory, idle / after 16 concurrent streams | 211 / 362 MB | 64 / 95 MB |
| TTFT, 7K / 28K / 112K / 225K-token prompt | 8.8 / 31.4 / 151 / 316 ms | 4.7 / 6.5 / 20.7 / 37.7 ms |
| one stream, tokens/s through the front end | 43K | 193K |
| 16 streams, chunks/s / CPU per chunk | 53K / 18.7 µs | 179K / 8.4 µs |

Known rough edges, outside what the clients send:

- The text of two errors differs: invalid request JSON (`invalid JSON body: ...`) and jinja errors
  (`chat template error: ...`). The status and error type are the same.
- An integer in request JSON that does not fit in 64 bits is read as a float. One example is a huge number inside
  past tool-call arguments in `messages`. The template then renders it in float form. Tool-call arguments parsed from
  model output are exact at any size.
- Some odd request values that a Python `json` stack raises `TypeError` on (HTTP 500) get a 400 here, e.g. `stop: 5`.
- Request JSON is parsed strictly: `NaN`/`Infinity` literals, which CPython's `json` accepts, are invalid JSON here.
  So is the same in a JSON-string `arguments` of a past tool call, which then renders as `{}`. A `-0` there renders
  as `-0.0`.
- `top_k` beyond 64 bits is sent to the engine as 0 (off) instead of the exact integer.
- Templates using transformers' `{% generation %}` tag are not supported. GLM's template does not use it.

Tests: `cargo test --release` (unit tests), `python3 -m unittest discover -s frontend/tests -p test_ds41_api.py`
(from the repo root after a release frontend build; optional `GR8_TEST_DS41_TOKENIZER_DIR` for the real tokenizer), and `tests/api.sh TOKENIZER_DIR` (HTTP, streaming, tools, thinking,
`return_step_stats`): `tests/test_api.py` against the front end and the pseudo engine (`pseudo-engine/`), with the
weights in `tests/api_responses.toml`.

## Real engine through files: g6s2shim.py

`g6s2shim.py` is the engine-side shim for `g6m4 --serve DIR`, on the head: it listens on the PROTOCOL.md socket, and up to `--s2-sessions` requests decode in one step. Stdlib only. The engine side of the file protocol is `engine/runtime/s2/{ingress.h,sessions.h,service.h,scheduler.h}`; the shim docstring has the summary:

- The engine writes `DIR/ready.s2` (`G6S2 3 <epoch> <ranks> <pool_rows> <mtp> <guard> <max_rows> <max_lp>`) when every rank has booted. Version 1 (no `<max_lp>`) has no logprobs, version 2 no insert rule: the shim's hello says `"insert": true` from version 3, and refuses `insert` before it. The shim sends `hello` only after that, with `max_model_len = pool_rows / capacity_slots - guard` (lower it with `--max-model-len`). `capacity_slots` is 1 for the shared GLM pool; the DS41 launcher passes its `SESS` because each session has a fixed `CAP` slab. `DIR/status.s2` (queue, free pages, the pages sessions hold and could grow to) goes into the `metrics` frame as an extra `s2` field.
- A request is written as `req.<id>` (two lines: `n_gen .. temp .. seed .. min .. stop .. top_p .. [pen <presence> <frequency> <thinking presence> <thinking frequency> <think_end or -1>] [lp <k>] [plp <k>] [ins <after>:<unless or -1>:<ids>]`, then the prompt ids) to the head's DIR, then `cmd.<k>` = `ADMIT <epoch> <id> <fnv1a64 of the req bytes>`. Ids increase; command numbers have no gap. The head engine sends each request's bytes to the other ranks with its ADMIT, over the control links, so the shim needs no access to them. The engine queues a request FIFO until a session slot and a KV run are free.
- Rank 0 answers in `resp.<id>`: `a` (admitted), `p` (prompt logprobs, before the first `t`), `l` (one per token of the next `t` line, requests with `lp`; both in `engine/runtime/serve.h`), `f <rows>` (prompt rows prefilled so far, after each prefill quantum: life for the stall timeout, no text), `t <ids>` (tokens frame), `m <rounds> <drafts> <accepted> <per-position>` (spec counters, summed into `metrics` and sent with the request's `finish` frame), `end <reason> <stop_id> <n>` (finish frame).
- `cancel` (and a closed front-end connection) is a real `CANCEL <epoch> <id> 0`: a queued request ends `abort` with 0 tokens, a resident one frees its slot and KV run at once. The other sessions do not notice. The same CANCEL goes out when the shim gives up on a request itself (engine silent past `--stall-timeout`, an unreadable or unusable resp file): the client gets its `error` finish at once, and the shim keeps tracking the request until the engine's `end` line (or `--cancel-timeout`), so its slot and pages are known to be free. A CANCEL lands at the second event boundary after the head reads it (`NOTICE_MIN` = 2, `engine/runtime/s2/scheduler.h`): during a long prefill each quantum is a boundary, so the request runs at most about two more quanta. One boundary would race the quantum in flight, whose end no rank can know in advance, so it stays at two.
- The engine ends the whole epoch on a request it cannot parse or fit, so the shim checks prompt, ids (0 to 154879 for GLM-5.3, or 0 to N-1 for the shim's `--vocab-size N`; the launcher passes DeepSeek-V4.1-Flash-1017's 129279: the engine does not bound-check the embedding index; the hello reports `--model-name`, `--vocab-size` and `--eos-ids`, GLM-5.3's by default), `max_tokens`, `top_p` (must be in (0, 1]; 0 is an error, not off), and the length first and answers `error` itself. `logprobs` / `prompt_logprobs` (k = 0..min(`--max-logprobs`, the ready line's `<max_lp>`)) go to the engine as `lp <k>` / `plp <k>`. A `prompt_logprobs` request runs its whole prompt as 8-row decode steps, and every other session waits until that is done: an 813-token prompt held a decoding session for 10.9 s (TP4, about 13.4 ms per prompt token). `--max-plp-prompt` defaults to 1,024 tokens here (about 14 s). `top_k`/`min_p` are ignored with a warning (`top_p` and `min_tokens` go to the engine).
- `DIR/abort.s2` (epoch lost) turns every open request into `error` and every later request too; restart the engine and the shim. SIGTERM writes `DIR/quit`, and the head engine passes it to the other ranks. A restarted shim continues the `req`/`cmd` numbers from the files in DIR. Every rank's DIR must be fresh for a new engine start.

```bash
# engine (every rank; fresh DIR each start): --graph --mtp --prefill, GR8_DEC_SPLIT=3, a G6_CP build
g6m4 ... --serve /run/g6/s2 --s2-port N --s2-sessions 4 --s2-epoch 7
python3 g6s2shim.py --dir /run/g6/s2 --sock /run/g6/engine.sock      # on the head only
bin/g6front-rs --engine-sock /run/g6/engine.sock ...
```

Tests, no GPU (`tests/fake_s2_engine.py` is the file side of `g6m4 --serve`: FIFO admit up to `--sessions`, one round time for any number of sessions, per-request `resp`, the engine's strict parsing; tokens depend on prompt and position only, so streams are checked for cross-talk):

```bash
cd frontend && python3 -m unittest tests.test_s2shim -v
```

It covers 4 concurrent streams (exact tokens, wall clock under 2x one stream, 4 resident), resident and queued cancel, a dropped connection, validation errors that must not kill the engine, stop/`min_tokens`, metrics, two rank dirs, a duplicate id, `abort.s2`, SIGTERM, and a shim restart.

### Round log and cost fit

`GR8_S2_ROUNDLOG=1 g6m4 ... --serve ...` makes rank 0 print one line per decode step on stderr: `# s2_round step N <main|draft|chain> round R active A S <sessions in this step> M <rows> ms <launch+fence> path <solo|reuse|capture>` (a round with more sessions than fit one step of `max_rows` runs in groups: `S` is the group's share, `A` the whole round's session count, `R` the `Batch::round` id; -1 / 0 outside a round), and on main steps `ex_mean`, `ex_sum`, `ex <per-layer distinct experts>` (from the route log; the main model's route copies are allocated only with this flag). Off, it costs nothing. Fit it:

```bash
tools/s2_costfit.py engine_rank0.log [--residuals] [--json]   # also ms per whole round by active sessions; step_ms = base + per_expert * experts(d*rows) + per_token * rows
```

`GR8_S2_TIMELINE=N` (every rank, through `EXTRA_ENV`) splits the time between decode steps into main-stream work and host round trip. Every N main steps each rank prints `# s2_tl rank R mains N: per main step: main-stream gap <ms> (host between steps <ms>), drafting GPU span <ms>`, then per step kind (`main`, `draft`, `chain`, `dfl_ctx`, `dfl_query`) the mean GPU span (CUDA events around the graph launch), host input prep, launch call and fence wait, and per transition (`main>draft`, `draft>dfl_ctx`, ...) the mean main-stream gap from one step's end to the next step's start and the host time from the fence to the next launch. The gap is bounded by events on the main stream only: it is not total GPU idle time — with `GR8_DRAFT_PAR` the drafter's side stream can execute inside it. The `drafting GPU span` figure includes side-stream spans alongside all other non-main spans; `dfl_ctx_par` / `dfl_query_par` report mean side-stream spans per step. Gaps over 20 ms (event fences, an idle engine) count as `breaks`, not transitions. With `GR8_DRAFT_PAR` a solo DFlash2 round's drafter step on its own stream is `dfl_ctx_par` / `dfl_query_par`: span = its GPU start to end on that stream (overlapping the first form and chain), wait = the wait at the end of the round alone (the tail they did not hide); it is in no transition. Off, it costs nothing. It also prints the mean GPU span per step kind and row count (`# s2_tl rank R rows <kind> M <rows> n <steps> span <ms> ms`). `tools/s2_dsel_table.py rank*.log` turns a boot's lines (with `GR8_MTP_LPLOG=1` on rank 0 for the MTP rounds' accept counts) into the drafter choice's cost table, `GR8_S2_DSEL_TABLE`; `--selftest` runs its tests.

## Tests against the pseudo engine

`pseudo-engine/` (g6pseudo) speaks PROTOCOL.md with no model, from a TOML file of rules, so the front end runs end to
end anywhere. `tests/api.sh TOKENIZER_DIR` boots it with `tests/api_responses.toml`, then runs `tests/test_api.py`
against two front ends: one with the defaults, one with `--allow-thinking-off`, `--default-reasoning-effort none` and `--undeclared-tool-calls text`. To run the tests against a front end
you started yourself:

```bash
URL=http://127.0.0.1:8100 SUP_PORT=8198 python3 -m unittest tests.test_api   # front end with --supervisor 127.0.0.1:8198
```

`[engine] draft_k = 3` in those weights makes g6pseudo report speculative-decoding counters, which
`return_step_stats` tests read.

## Literal control tokens in message content

A release that ships its own tokenizer class (`tokenizer_config.json` names it in `auto_map.AutoTokenizer`) keeps the
content spelling of a control token literal. Sage-S2.1-Flash
([kindlingai/sage-s2.1-flash-exlr8-k4](https://huggingface.co/kindlingai/sage-s2.1-flash-exlr8-k4)) is such a
release, and its `tokenization_glm5.Glm5Tokenizer` is the class `literal.rs` keys on: a `</think>` a caller typed is those eight characters, not the control
id, and everything between two controls the template itself wrote is one BPE run. The front end reproduces that for
such a release. Before the chat template renders, every added-token spelling in a caller string -- message content,
the text parts of a content list, tool schemas, tool results, and object keys -- is marked with a reserved character
(`U+FDD0`, which is escaped where it occurs in the text itself). The rendered prompt is then encoded as the ids of the
spellings that are still whole, which are the template's own controls, and the runs between them are encoded with a
copy of the same `tokenizer.json` that has no added tokens, after the marks come out. The template's
inline-reasoning rule is honoured: the `</think>` that rule splits on is the template's, so it stays a control.

Turn checkpoints still land on the turn delimiters, so the prefix cache and the parallel encode behave as before, and
only a prompt that carries a mark takes this path, so `/v1/completions` and every release that declares no tokenizer
class are encoded exactly as before. The declaration decides it, not `--dialect`. `src/literal.rs` holds the marking
and the spelling match; the gate in docs/TESTING.md replays the release's own tokenization of nine chat requests
through /v1/chat/completions.

Roll back with `--literal-content 0` (launcher/config: `LITERAL_CONTENT=0`): the declaration is then ignored and
every prompt takes the stock whole-string encode, which is what the front end did before this. A spelling in
content is a control token again, so the prompt ids of those requests -- and the KV prefix keys they produce --
change back with it. Two more things follow from the release's own rule, not from this flag: a `/nothink` a caller
typed in content is now text rather than the control token, and the encode of a release that declares the class is
keyed on the class name (`literal.rs`, `DECLARED_BY`), not on `--dialect`.

## Deviations from vLLM

- These return 400: `n>1`, batched prompts, `echo`, `suffix`, `repetition_penalty` other than 1 (`presence_penalty` and `frequency_penalty` work, above), a custom `chat_template`, a `response_format` type other than text, `json_object` and `json_schema`, and a schema the grammar compiler cannot take.
- A tool call streams as it is written when it sits in the answer outside a code fence and either starts the answer or
  follows text with no space between (the chat template writes a call straight after the content): its name goes out
  once read, string arguments as they arrive, other arguments once each value ends. Any other call (after a space or a
  newline, in reasoning, in a fence) arrives only when the reply ends with it, because nothing in the text says whether
  the model is making a call or writing about one (`g6front-rs/src/parser.rs`). A streamed call stays a call if prose
  follows it, and a streamed call cut off by `max_tokens` is closed with the arguments it had.
- `response_format` `json_object` / `json_schema` are enforced after generation. With an engine whose hello says
  `"grammar": true` (`GRAMMAR=1`) and no tools in the request, the engine also constrains decoding to the grammar, with
  an object's keys in the schema's order (PROTOCOL.md `grammar`), so the check below finds what it asked for. The reply's JSON object or array is extracted:
  inside a ```` ```json ```` fence if it has one, else the first top-level value. A value cut off by `max_tokens` yields nothing, rather than a complete value nested inside it. For
  `json_schema` the value is checked with the schema's XGrammar grammar, keys in any order. Required and duplicate
  keys are checked on the parsed value, because XGrammar does not check them in any order. Undeclared keys pass unless
  `json_schema.strict` is `true`. A schema whose root type is neither object nor array is a 400. No JSON, or a value
  that fails, returns the reply unchanged with a `warnings` entry (stream: on the last chunk). `warnings` is not an
  OpenAI field: a client that asked for JSON and got prose plus a warning still got no JSON. A JSON-mode stream
  withholds its content until the end, so it has no incremental output. When the reply makes a tool call, the withheld
  text goes out with the call, unextracted, as the whole reply keeps it.
- Tool-call tags are parsed only when the request has `tools` and `tool_choice` is not `none`.
- `tool_choice: "required"` and `tool_choice: {"type": "function", "function": {"name": ...}}` force the reply to be a call: the engine's insert rule puts the thinking close and the tool-call opener in place of the reply's first token, and the name too for a named choice, so the model cannot answer in text. For DS41 the native non-thinking forced-tool default above omits the close. Otherwise the close leads because the template leaves `<think>` open at the end of a chat prompt, so without it the forced call would be reasoning text and the parser would read the reply as prose. It is a strong nudge rather than a grammar (the engine samples, and the front end cannot mask logits): a call to a name the request did not offer comes back as a call the client can refuse (as text with `--undeclared-tool-calls text`), and the arguments are the model's own, coerced by the tool's schema. A forced reply carries no reasoning (the inserted close ends the block before any reasoning is written), its inserted tokens count toward `completion_tokens`, and it needs an engine whose hello says `insert` — the same capability as `thinking_budget`. It is refused with `logprobs` (an inserted token has no logprob) and with an explicit `thinking_budget` (one insert rule per request).
- `--reasoning-fields both` sends both `reasoning` and `reasoning_content` (the original brief). The harness `common.py` concatenates the two, so `text_head` would show the reasoning twice; the default is therefore `reasoning` (exact vLLM 0.30 parity).
- The benchmark client is `../bench/bench.py`.

## Steering request transport (inactive on real engines)

Chat and completion requests recognize `steering_profile` and `steering_scale`. Named profiles require a
matching loaded capability; current real servers return HTTP 400 with `param: "steering_profile"`.
The frontend preserves a selected profile and its exact canonical FP32 scale through budget continuations.
The shim independently validates the fields before writing any request file. Stock frames omit both fields.
[Transport details and testing](../docs/STEERING-TRANSPORT.md) describe the reserved loaded receipt and mock fixtures.


### Generic Hugging Face chat (`--dialect hf`)

Use `hf` for text models with a Jinja chat template and standard JSON tool calls.
The server reads `chat_template.jinja`, falling back to `tokenizer_config.json`'s
`chat_template` string or named `default` entry. Text messages reach the template
as strings; GLM's content-part rendering is unchanged. EOS comes from
`generation_config.json`, then `config.json` (including `text_config`), then the tokenizer.

An optional leading `<think>...</think>` is returned as reasoning. A template may
leave `<think>` open or pre-seed an empty block; both streaming and non-streaming
replies follow that state. `chat_template_kwargs.enable_thinking: false` (or
`thinking: false`) and `reasoning_effort: "none"` turn thinking off without
`--allow-thinking-off`. Budgets require a tokenizer with a single `</think>` token.

With tools offered, `<tool_call>{"name":"f","arguments":{"x":1}}</tool_call>`
becomes an OpenAI tool call. Stringified JSON arguments and multiple calls work;
without tools, or with `tool_choice: "none"`, tool markup stays literal text.
Malformed calls stay text. `auto`, `required` and named-function choices are
supported; forced choices use token insertion, not schema-constrained generation.
This dialect does not parse GLM argument tags, DSML, or `[TOOL_CALLS]` syntax.
A new frontend dialect does not add engine kernels or weight-loader support.

### Inkling (`--dialect inkling`)

Use `inkling` for Inkling-2. The prompt comes from the model's own
`chat_template.jinja`; string content reaches it as a string and a list of parts
as a list. A reply stops on `config.json`'s `eos_token_id`
(`<|content_model_end_sampling|>`) or on the tokenizer's `eos_token`.

The reply is a run of tagged blocks, each closed by `<|end_message|>`:
`<|message_model|><|content_thinking|>` blocks are returned as reasoning,
`<|content_text|>` blocks as content, and, with tools offered,
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`
blocks as OpenAI tool calls (several per turn work). Without tools, with
`tool_choice: "none"`, or when the JSON does not parse, the block's JSON body
stays content. The control tags never reach the client.

`reasoning_effort` (top level or in `chat_template_kwargs`) is `none`, `minimal`,
`low`, `medium`, `high`, `xhigh`, `max`, or a number from 0.0 to 0.99; anything
else is a 400. The template prints it as a `Thinking effort level` system line
and uses 0.9 when a request and `--default-reasoning-effort` name none.
`reasoning_effort: "none"` (or `0`) and `chat_template_kwargs.enable_thinking: false`
(or `thinking: false`) turn thinking off without `--allow-thinking-off`: the
prompt then carries effort level 0.

The model opens its own thinking block, so a thinking budget counts from the
start of the reply (and is at least 3 tokens): when it runs out before the block
has ended, the server closes the block and opens a text block. `required` and
named-function choices open the JSON tool-call block by token insertion;
`required` with one declared tool names that tool.

A model directory's `processor_config.json` `image_token` names the image
placeholder the template writes, and a prompt whose text holds it is refused.
This dialect does not serve image input yet, and adds no engine kernels or
weight-loader support.

### Hy4-flash (`--dialect hy4`)

Use `hy4` for Tencent Hy4-flash. The prompt comes from `chat_template.jinja`,
which expects `reasoning_effort` in `no_think`, `high`, or `max`. OpenAI
`reasoning_effort` values map to the nearest template level (`high` or `max`),
while `reasoning_effort: "none"` (or `"no_think"`) and
`chat_template_kwargs.enable_thinking: false` (or `thinking: false`) pass
`reasoning_effort: "no_think"` so the template closes `<think:opensource></think:opensource>`
natively without `--allow-thinking-off`.

Reasoning inside `<think:opensource>...</think:opensource>` is split into the
reasoning field, and thinking budgets close the block with `</think:opensource>`.
With tools offered, calls wrapped in `<tool_calls:opensource>...</tool_calls:opensource>`
using `<tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource></tool_call:opensource>`
are parsed into OpenAI `tool_calls` (with schema coercion, live streaming, and
multiple calls per turn); without tools or with `tool_choice: "none"`, tool
markup stays literal text. Forced `tool_choice` (`required` or a named function)
inserts `</think:opensource>` (when thinking is open) followed by
`<tool_calls:opensource><tool_call:opensource>[NAME]`.
