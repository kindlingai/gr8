#!/usr/bin/env python3
"""Engine-side S2 shim: speaks PROTOCOL.md v1 on the Unix socket and drives g6m4 --serve DIR (a DEC_S2 build) over the
S2 file protocol, so several requests run at the same time. Stdlib only (plus the frame codec in wire.py).

The engine side is the code, not a document: engine/runtime/s2/{ingress.h,sessions.h,service.h,bootstrap.h,scheduler.h}.
File protocol, in the head rank's DIR (the shim runs on the head), one engine epoch per start of g6m4 --serve (every
rank needs a FRESH DIR). The head passes each request's bytes and the quit to the other ranks over its control links.
  engine rank 0 -> DIR/ready.s2        "G6S2 3 <epoch> <ranks> <pool_rows> <mtp> <guard> <max_rows> <max_lp>" once all ranks
                                       booted (version 1 has no <max_lp>; version 2 has no insert rule). Version 4 appends
                                       the steering receipt: <profile> <digest> <scope> <layers> <forced> <scale_bits>.
                                       Version 5 has several profiles: <scope> <n>, then n x <profile> <digest> <layers>.
  engine rank 0 -> DIR/status.s2       JSON (resident, queued, free_pages, ...), rewritten on queue/lifecycle changes
  shim -> DIR/req.<id>                 written as req.<id>.tmp, then renamed. Two lines:
        n_gen <max_tokens> temp <float> seed <uint32> min <min_tokens> stop <id,id,... or -> top_p <float>
        [pen <presence> <frequency> <thinking presence> <thinking frequency> <think_end or -1>]
        [boost <start> <per1k> <max>] [seqt <mult>:<base>:<min>:<cap>] [seqa <mult>:<base>:<min>:<cap>]
        [seqg <mult>:<base>:<min>:<cap>:<id,id,...>] [lp <k>] [plp <k>]
                                                            (pen: the generate frame's penalties, each in [-2, 2], and the
                                                             think block's close, when one is nonzero, a boost is on,
                                                             or a seq scope is on and the close is known;
                                                             boost: the frame's think_end_boost; seqt / seqa / seqg: the
                                                             frame's sequence_penalty scopes; all only when the head wrote
                                                             DIR/penalty.s2, boost and seq when that file names them)
        [sys <system_tokens>] [ins <after>:<unless or -1>:<id,id,...>]      (version 3: the generate frame's insert rule, never with lp)
        [img <pos>:<vit_h>:<vit_w>:<key>:<rgb base64>] ...    (one per image, last; only when the head wrote DIR/vision.s2,
                                                             which names the model's image geometry: glm5v, ink2, else DS41's)
        <prompt id,id,...>
      <id> is the request ordinal: unique, strictly increasing in submit order (gaps are fine).
  shim -> rank 0 DIR/cmd.<k>           k = 0, 1, 2, ... with no gap, written the same way, one line:
        ADMIT <epoch> <id> <fnv1a64 of the req.<id> bytes>      (req.<id> is already written)
        CANCEL <epoch> <id> 0                                   (a real cancel: queued, prefilling or decoding)
      Requests wait in the engine's FIFO until a session slot and a KV run are free (several decode in one step).
  engine rank 0 -> DIR/resp.<id>       one line per event:
        a <epoch> <slot> <generation> <base_page> <pages> [<reused>]   admitted (the request got a slot and its KV run);
                                                             <reused>: prompt rows its prefix reuse skips, if the engine says
        p <j> <lp> <rank> <n> <id>:<lp> ...                  with plp: prompt token j (1 <= j < prompt length), before the
                                                             first t line; the shim sends one prompt_logprobs frame then
        l <lp> <rank> <n> <id>:<lp> ...                      with lp: one per token of the next t line, before it
        t <id> <id> ...                                      newly committed tokens -> tokens frame (+ logprobs)
        m <rounds> <draft_tokens> <accepted> <acc_pos0> ...  this request's spec counters so far: about once a second
                                                             while it decodes, and once just before end
        end <stop|length|error|abort|busy> <stop_id or -1> <completion_tokens>   -> finish frame (with the request's
                                                             `spec` and `timing`: what it added to the metrics frame)
                                                             busy (the GR8_BUSY_* guard, docs/ENV.md) carries a 4th
                                                             number, the Retry-After seconds: `end busy -1 0 60`
                                                             -> an error finish with status 429 + retry_after
      A request cancelled while still queued gets only "end abort -1 0".
A request the engine cannot parse or fit ends the whole epoch (the engine writes DIR/abort.s2 and exits), so the shim
checks every field before it writes a file. SIGTERM/SIGINT writes DIR/quit (quit an idle engine).
If the shim restarts against a running engine it continues the cmd/req numbering from the files in DIR.

usage: g6s2shim.py --dir /run/g6/s2 [--sock /run/g6/engine.sock] [--max-model-len N]
"""
import argparse
import asyncio
import collections
import json
import logging
import math
import os
import re
import signal
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wire  # noqa: E402

log = logging.getLogger('g6s2shim')

# The served model's identity. The defaults are GLM-5.3's; main() replaces them from --model-name, --vocab-size and --eos-ids
# (the launcher passes DeepSeek-V4.1-Flash-1017's: 129280 ids, eos 1). VOCAB bounds every token id the shim passes on (the
# engine indexes its embedding table with a prompt id and does not bound-check it); the hello reports all three.
MODEL_NAME = 'glm-5.3-g6'
EOS_IDS = [154820, 154827, 154829]
VOCAB = 154880
FLOOR = -9999.0   # logprob sent for -inf / nan (the front end clamps at the same value)
INT32_MAX = 2**31 - 1
READY_FIELDS = {'1': ('epoch', 'ranks', 'pool_rows', 'mtp', 'guard', 'max_rows'),
                '2': ('epoch', 'ranks', 'pool_rows', 'mtp', 'guard', 'max_rows', 'max_lp'),
                '3': ('epoch', 'ranks', 'pool_rows', 'mtp', 'guard', 'max_rows', 'max_lp')}
INSERT_MAX = 64   # tokens one insert rule may hold (engine/runtime/insert_rule.h)
PAGE = 64         # KV rows per page (engine/runtime/s2/scheduler.h); status.s2 counts pages
# images (engine/runtime/image_input.h, PROTOCOL.md `images`). DS41: engine/runtime/ds41_vision_plan.h
IMAGE_TOKEN = 129264
IMAGE_PATCH, IMAGE_DOWN, IMAGE_MAX_SPAN = 14, 3, 1024
# GLM-5.3-Flash (vision.s2 says glm5v): engine/runtime/flash_vision_plan.h
GLM5V_IMAGE_TOKEN, GLM5V_MERGE, GLM5V_MIN_TOKENS, GLM5V_MAX_TOKENS = 154854, 2, 16, 8000
# Inkling-2-Small (vision.s2 says ink2): engine/runtime/ink2_vision_plan.h
INK2_IMAGE_TOKEN, INK2_PATCH, INK2_MERGE, INK2_MIN_TOKENS, INK2_MAX_TOKENS = 200054, 20, 2, 1, 6400
# Qwen3.8-Flash-Next (vision.s2 says qw38): engine/runtime/qw38_vision_plan.h
QW38_IMAGE_TOKEN, QW38_PATCH, QW38_MERGE, QW38_MIN_TOKENS, QW38_MAX_TOKENS = 248056, 16, 2, 1, 16384
# Hy4-flash (vision.s2 says hy4): engine/runtime/hy4_vision_plan.h
HY4_IMAGE_TOKEN, HY4_PATCH, HY4_MERGE, HY4_MAX_PATCHES = 120120, 16, 2, 16384
IMAGES_MAX = 16
IMAGES_B64_MAX = 96 << 20


def payload_hash(data: bytes) -> int:
    """FNV-1a 64, the engine's payload_hash (s2/ingress.h)."""
    h = 14695981039346656037
    for c in data:
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


PROFILE_NAME = r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}'
PROFILES_MAX = 8  # engine/runtime/steering.h


def _ready_base(w):
    if not all(x.isdigit() for x in w[2:9]):
        raise ValueError(f'bad ready.s2: {" ".join(w)!r}')
    base = ('epoch', 'ranks', 'pool_rows', 'mtp', 'guard', 'max_rows', 'max_lp')
    return dict(zip(base, map(int, w[2:9])))


def parse_ready(text: str) -> dict:
    w = text.split()
    if len(w) >= 2 and w[:2] == ['G6S2', '5']:
        if len(w) < 11 or not w[10].isdigit():
            raise ValueError(f'bad ready.s2: {text!r}')
        c = _ready_base(w)
        scope, n = w[9], int(w[10])
        if scope not in ('shared', 'full') or not 2 <= n <= PROFILES_MAX or len(w) != 11 + 3 * n:
            raise ValueError(f'bad ready.s2 steering receipt: {text!r}')
        profiles = []
        for name, digest, layers in zip(w[11::3], w[12::3], w[13::3]):
            if (not re.fullmatch(PROFILE_NAME, name) or not re.fullmatch(r'[0-9a-f]{64}', digest)
                    or not layers.isdigit() or int(layers) < 1 or name in (p['profile'] for p in profiles)):
                raise ValueError(f'bad ready.s2 steering receipt: {text!r}')
            profiles.append({'profile': name, 'digest': digest, 'layers': int(layers)})
        c['steering'] = {**profiles[0], 'scope': scope, 'forced': False, 'forced_scale': 0.0, 'profiles': profiles}
        c['insert'] = True
        return c
    if len(w) >= 2 and w[:2] == ['G6S2', '4']:
        if len(w) != 15:
            raise ValueError(f'bad ready.s2: {text!r}')
        c = _ready_base(w)
        name, digest, scope, layers_s, forced, scale_bits_s = w[9:]
        if (not re.fullmatch(PROFILE_NAME, name) or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or scope not in ('shared', 'full') or not layers_s.isdigit() or forced not in ('0', '1')
                or not scale_bits_s.isdigit()):
            raise ValueError(f'bad ready.s2 steering receipt: {text!r}')
        layers, scale_bits = int(layers_s), int(scale_bits_s)
        if layers < 1 or scale_bits > 0xffffffff:
            raise ValueError(f'bad ready.s2 steering receipt: {text!r}')
        scale = struct.unpack('!f', struct.pack('!I', scale_bits))[0]
        if ((forced == '1' and (not math.isfinite(scale) or not 0 < scale <= 4))
                or (forced == '0' and scale_bits)):
            raise ValueError(f'bad ready.s2 steering forced scale: {text!r}')
        c['steering'] = {'profile': name, 'digest': digest, 'scope': scope, 'layers': layers,
                         'forced': forced == '1', 'forced_scale': scale if forced == '1' else 0.0}
        c['insert'] = True
        return c
    names = READY_FIELDS.get(w[1]) if len(w) > 1 and w[0] == 'G6S2' else None
    if not names or len(w) != 2 + len(names) or not all(x.isdigit() for x in w[2:]):
        raise ValueError(f'bad ready.s2: {text!r}')
    # version 1 has no logprobs; version 3 adds insert rules; only version 4 advertises steering
    return {'max_lp': 0, **dict(zip(names, map(int, w[2:]))),
            'insert': int(w[1]) >= 3, 'steering': None}


def insert_field(rules):
    """The generate frame's `insert` (a list of at most one rule) -> (the request line's ins field or '', error or None)."""
    if rules is None or rules == []:
        return '', None
    if not isinstance(rules, list) or len(rules) != 1 or not isinstance(rules[0], dict):
        return '', 'insert must be a list of one rule'
    r = rules[0]
    def ok(v, lo, hi):
        return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi
    after, unless, tokens = r.get('after_tokens'), r.get('unless_emitted'), r.get('tokens')
    if not ok(after, 0, INT32_MAX):
        return '', 'insert after_tokens must be 0..2^31-1'
    if unless is not None and not ok(unless, 0, VOCAB - 1):
        return '', f'insert unless_emitted must be a token id (0..{VOCAB - 1}) or null'
    # the engine embeds them unchecked, as prompt ids
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= INSERT_MAX or not all(ok(t, 0, VOCAB - 1) for t in tokens):
        return '', f'insert tokens must be 1..{INSERT_MAX} token ids (0..{VOCAB - 1})'
    return f" ins {after}:{-1 if unless is None else unless}:{','.join(map(str, tokens))}", None


def grammar_field(g):
    """The generate frame's `grammar` {kind: json | json_schema, schema, strict, after_token} -> (the request line's gram
    field or '', error or None). The engine compiles it (engine/runtime/grammar.h) and masks the reply's tokens with it
    from the token after `after_token` on (the think close), or from the first token when that is null."""
    if g is None:
        return '', None
    if not isinstance(g, dict) or g.get('kind') not in ('json', 'json_schema'):
        return '', 'grammar must be {"kind": "json" | "json_schema", ...}'
    schema, strict, after = g.get('schema'), g.get('strict', False), g.get('after_token')
    if g['kind'] == 'json_schema' and not isinstance(schema, str):
        return '', 'grammar json_schema needs the schema as a JSON string'
    if not isinstance(strict, bool):
        return '', 'grammar strict must be a boolean'
    if after is not None and (not isinstance(after, int) or isinstance(after, bool) or not 0 <= after < VOCAB):
        return '', f'grammar after_token must be a token id (0..{VOCAB - 1}) or null'
    kind = 1 if g['kind'] == 'json' else 2
    hexed = schema.encode().hex() if kind == 2 else ''
    return f" gram {kind}:{int(strict)}:{-1 if after is None else after}:{hexed}", None


def lp_entry(w):
    """engine logprob fields <lp> <rank> <n> <id>:<lp> ... -> a PROTOCOL.md entry {lp, rank, top}"""
    def num(x):
        x = float(x)
        return x if math.isfinite(x) else FLOOR
    rank, k = int(w[1]), int(w[2])
    top = []
    for tok in w[3:3 + k]:
        i, v = tok.split(':')
        top.append([int(i), num(v)])
    return {'lp': num(w[0]), 'rank': rank if rank > 0 else None, 'top': top}


def _steering_header(f: dict, capability: dict | None):
    """Validate the generate frame against ready.s2 and return its canonical request-file suffix."""
    has_profile = 'steering_profile' in f and f.get('steering_profile') is not None
    has_scale = 'steering_scale' in f and f.get('steering_scale') is not None
    if not has_profile and not has_scale:
        return '', None
    profile = f.get('steering_profile')
    if has_profile and (not isinstance(profile, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', profile)):
        return None, 'steering_profile must be a profile name'
    value = f['steering_scale'] if has_scale else (1.0 if has_profile else 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, 'steering_scale must be a number'
    try:
        raw = float(value)
        if not math.isfinite(raw) or not 0.0 <= raw <= 4.0:
            return None, 'steering_scale must be finite and in [0, 4]'
        bits = struct.unpack('!I', struct.pack('!f', raw))[0]
        scale = struct.unpack('!f', struct.pack('!I', bits))[0]
    except (OverflowError, struct.error):
        return None, 'steering_scale must be finite and in [0, 4]'
    if scale == 0.0:
        bits, scale = 0, 0.0
    if not math.isfinite(scale) or not 0.0 <= scale <= 4.0:
        return None, 'steering_scale must be finite and in [0, 4]'
    if not has_profile:
        if scale != 0.0:
            return None, 'steering_scale requires steering_profile'
        if capability and capability.get('forced'):
            return None, 'request steering conflicts with forced mode'
        return '', None
    if not capability or not capability.get('profile'):
        return None, 'steering is not enabled on this server'
    if profile not in [p['profile'] for p in capability.get('profiles') or [capability]]:
        return None, 'unknown steering_profile'
    if capability.get('forced') and scale != capability.get('forced_scale'):
        return None, 'request steering conflicts with forced mode'
    return f' steer {profile} {bits:08x}', None


def glm5v_span(vit_h: int, vit_w: int) -> int | None:
    """The span of a GLM-5.3-Flash patch grid, None when its processor cannot produce it (glm5v::span_of)."""
    m = GLM5V_MERGE
    if vit_h < m or vit_w < m or vit_h % m or vit_w % m:
        return None
    n = (vit_h // m) * (vit_w // m)
    return n if GLM5V_MIN_TOKENS <= n <= GLM5V_MAX_TOKENS else None


def glm53v_span(vit_h: int, vit_w: int) -> int | None:
    """The spliced span of a GLM-5.3 patch grid: (vit_h/2) * (vit_w/2 + 1) copies of <|image|> (row_break_embed after
    each merged row), None when its processor cannot produce it (glm53v::span_of)."""
    m = GLM5V_MERGE
    if vit_h < m or vit_w < m or vit_h % m or vit_w % m:
        return None
    hp, wp = vit_h // m, vit_w // m
    n = hp * wp
    return hp * (wp + 1) if GLM5V_MIN_TOKENS <= n <= GLM5V_MAX_TOKENS else None


def ink2_span(vit_h: int, vit_w: int) -> int | None:
    """The span of an Inkling-2-Small patch grid, None when its processor cannot produce it (ink2v::span_of)."""
    m = INK2_MERGE
    if vit_h < m or vit_w < m or vit_h % m or vit_w % m:
        return None
    n = (vit_h // m) * (vit_w // m)
    return n if INK2_MIN_TOKENS <= n <= INK2_MAX_TOKENS else None


def qw38_span(vit_h: int, vit_w: int) -> int | None:
    """The span of a Qwen3.8-Flash-Next patch grid, None when its processor cannot produce it (qw38v::span_of)."""
    m = QW38_MERGE
    if vit_h < m or vit_w < m or vit_h % m or vit_w % m:
        return None
    n = (vit_h // m) * (vit_w // m)
    return n if QW38_MIN_TOKENS <= n <= QW38_MAX_TOKENS else None


def hy4_span(vit_h: int, vit_w: int) -> int | None:
    """The span of a Hy4-flash patch grid, None when its processor cannot produce it (hy4v::span_of)."""
    m = HY4_MERGE
    if vit_h < m or vit_w < m or vit_h % m or vit_w % m:
        return None
    patches = vit_h * vit_w
    if not (4 <= patches <= HY4_MAX_PATCHES):
        return None
    return (vit_h // m) * (vit_w // m + 1)


def image_span(vit_h: int, vit_w: int, model: str = 'ds41') -> int | None:
    """The span of a patch grid, None when the model's processor cannot produce it (ds41v::grid_of, glm5v::span_of,
    glm53v::span_of, ink2v::span_of, qw38v::span_of, hy4v::span_of)."""
    if model == 'glm5v':
        return glm5v_span(vit_h, vit_w)
    if model == 'glm53v':
        return glm53v_span(vit_h, vit_w)
    if model == 'ink2':
        return ink2_span(vit_h, vit_w)
    if model == 'qw38':
        return qw38_span(vit_h, vit_w)
    if model == 'hy4':
        return hy4_span(vit_h, vit_w)
    lim = IMAGE_DOWN * IMAGE_MAX_SPAN
    if not (1 <= vit_h <= lim and 1 <= vit_w <= lim):
        return None
    lh, lw = -(-vit_h // IMAGE_DOWN), -(-vit_w // IMAGE_DOWN)
    n = lh * (lw + 1) + 2
    return n if n <= IMAGE_MAX_SPAN else None


def vision_model(path: str) -> str:
    """The image geometry vision.s2 names: glm5v, glm53v, ink2, qw38, hy4, else ds41 (its file holds 1)."""
    try:
        with open(path) as fh:
            words = fh.read().split()
        return words[0] if words in (['glm5v'], ['glm53v'], ['ink2'], ['qw38'], ['hy4']) else 'ds41'
    except OSError:
        return 'ds41'


def images_field(images, prompt, model: str = 'ds41') -> tuple[str, str | None]:
    """The generate frame's `images` -> (the request line's img fields or '', error or None). Checks what
    g6s2::parse_request checks (a request it refuses ends the epoch): the grid, the span inside the prompt and made of the
    image token, ascending spans, the pixel bytes' size. model: the engine's image geometry (vision.s2)."""
    token = {
        'glm5v': GLM5V_IMAGE_TOKEN,
        'glm53v': GLM5V_IMAGE_TOKEN,
        'ink2': INK2_IMAGE_TOKEN,
        'qw38': QW38_IMAGE_TOKEN,
        'hy4': HY4_IMAGE_TOKEN,
    }.get(model, IMAGE_TOKEN)
    patch = {'ink2': INK2_PATCH, 'qw38': QW38_PATCH, 'hy4': HY4_PATCH}.get(model, IMAGE_PATCH)
    if images is None or images == []:
        return '', None
    if not isinstance(images, list) or len(images) > IMAGES_MAX:
        return '', f'images must be a list of at most {IMAGES_MAX}'
    out, end, total = [], 0, 0
    for im in images:
        if not isinstance(im, dict):
            return '', 'bad image'
        pos, vh, vw, key, rgb = (im.get(k) for k in ('pos', 'vit_h', 'vit_w', 'key', 'rgb'))
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (pos, vh, vw)):
            return '', 'image pos/vit_h/vit_w must be integers'
        span = image_span(vh, vw, model)
        if span is None:
            return '', f'bad image grid {vh}x{vw}'
        if pos < end or pos + span > len(prompt):
            return '', 'image spans must ascend, not overlap and lie inside the prompt'
        if any(t != token for t in prompt[pos:pos + span]):
            return '', f'an image span must be {span} image tokens ({token})'
        if not isinstance(key, str) or not re.fullmatch(r'[0-9a-f]{16}', key):
            return '', 'image key must be 16 lowercase hex digits'
        if not isinstance(rgb, str) or len(rgb) % 4 or not re.fullmatch(r'[A-Za-z0-9+/]*={0,2}', rgb):
            return '', 'image rgb must be padded base64'
        n = len(rgb) // 4 * 3 - (len(rgb) - len(rgb.rstrip('=')))
        if n != vh * vw * patch * patch * 3:
            return '', f'image rgb must be {vh * patch}x{vw * patch} RGB bytes'
        total += len(rgb)
        if total > IMAGES_B64_MAX:
            return '', f'images over {IMAGES_B64_MAX} bytes of base64'
        out.append(f' img {pos}:{vh}:{vw}:{key}:{rgb}')
        end = pos + span
    return ''.join(out), None


def build_request(f: dict, ordinal: int, steering: dict | None = None, image_model: str = 'ds41'):
    """-> (req.<id> bytes, error message or None). Validates what g6s2::parse_request / reserve_rows would reject."""
    prompt = f.get('prompt') or []
    mt = f.get('max_tokens')
    if not prompt or not isinstance(mt, int) or isinstance(mt, bool) or mt < 1 or mt > INT32_MAX:
        return None, 'bad prompt/max_tokens'
    # the engine indexes the embedding table with a prompt id and does not bound-check it
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= VOCAB for i in prompt):
        return None, f'bad prompt token id (must be 0..{VOCAB - 1})'
    stops = []
    for i in f.get('stop_ids') or []:
        if not isinstance(i, int) or isinstance(i, bool) or i < 0 or i > INT32_MAX:
            return None, 'bad stop id'
        if i not in stops:
            stops.append(i)
    try:
        temp = 0.0 if f.get('temperature') is None else float(f['temperature'])
        top_p = 1.0 if f.get('top_p') is None else float(f['top_p'])    # 0 is an error, not "off" (as the HTTP front end)
        seed = f.get('seed')
        seed = (1234 + ordinal) if seed is None else int(seed) & 0xFFFFFFFF
        mn = min(int(f.get('min_tokens') or 0), mt)   # the engine refuses min_tokens > n_gen
    except (TypeError, ValueError, OverflowError):
        return None, 'bad temperature/top_p/seed/min_tokens'
    if not (math.isfinite(temp) and temp >= 0):
        return None, 'bad temperature'
    if not (math.isfinite(top_p) and 0 < top_p <= 1):
        return None, 'top_p must be in (0, 1]'
    pen = ''
    try:
        pens = [float(f.get(k) or 0.0) for k in ('presence_penalty', 'frequency_penalty',
                                                 'thinking_presence_penalty', 'thinking_frequency_penalty')]
    except (TypeError, ValueError, OverflowError):
        return None, 'bad presence_penalty/frequency_penalty'
    if not all(math.isfinite(x) and -2 <= x <= 2 for x in pens):
        return None, 'presence_penalty and frequency_penalty must be in [-2, 2]'
    think_end = f.get('think_end')
    if think_end is not None and (not isinstance(think_end, int) or isinstance(think_end, bool) or not 0 <= think_end < VOCAB):
        return None, f'bad think_end (must be 0..{VOCAB - 1})'
    boost = ''
    tb = f.get('think_end_boost')
    if tb is not None:
        try:
            start, per1k, mx = int(tb['start']), float(tb['per1k']), float(tb['max'])
        except (TypeError, ValueError, KeyError, OverflowError):
            return None, 'bad think_end_boost'
        if isinstance(tb['start'], bool) or not 0 <= start <= INT32_MAX or not (math.isfinite(per1k) and per1k >= 0) \
                or not (math.isfinite(mx) and 0 <= mx <= 20):
            return None, 'think_end_boost: start must be 0 or more, per1k 0 or more and max 0..20'
        if per1k > 0 and mx > 0:
            boost = f' boost {start} {per1k!r} {mx!r}'
    seq = ''
    sp = f.get('sequence_penalty')
    if sp is not None:
        if not isinstance(sp, dict):
            return None, 'bad sequence_penalty'
        for scope, word in (('thinking', 'seqt'), ('answer', 'seqa'), ('guard', 'seqg')):
            v = sp.get(scope)
            if v is None:
                continue
            try:
                mult, base, smin, cap = float(v['mult']), float(v['base']), int(v['min']), float(v['cap'])
                avoid = list(v['avoid']) if scope == 'guard' else []
            except (TypeError, ValueError, KeyError, OverflowError):
                return None, f'bad sequence_penalty.{scope}'
            if isinstance(v['min'], bool) or not (math.isfinite(mult) and mult >= 0 and math.isfinite(base) and base >= 1
                                                 and smin >= 1 and math.isfinite(cap) and 0 <= cap <= 20):
                return None, f'sequence_penalty.{scope}: want mult >= 0, base >= 1, min >= 1 and cap 0..20'
            if scope == 'guard' and (not 1 <= len(avoid) <= 4096 or any(
                    not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < VOCAB for i in avoid)):
                return None, 'sequence_penalty.guard.avoid: 1 to 4096 token ids'
            if mult > 0 and cap > 0:
                seq += f' {word} {mult!r}:{base!r}:{smin}:{cap!r}' + (':' + ','.join(map(str, avoid)) if avoid else '')
    # pen carries think_end, which the engine needs to tell thinking from the answer for boost and seqt/seqa
    if any(pens) or boost or (seq and think_end is not None):
        pen = ' pen ' + ' '.join(repr(x) for x in pens) + f" {-1 if think_end is None else think_end}"
    lps = {}
    for key, word in (('logprobs', 'lp'), ('prompt_logprobs', 'plp')):
        v = f.get(key)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 20):
            return None, f'{key} must be 0..20'
        if v is not None:
            lps[word] = v
    sys_tokens = f.get('system_tokens')   # the prompt's system span (PROTOCOL.md), for the engine's KV stores
    if sys_tokens is not None and (not isinstance(sys_tokens, int) or isinstance(sys_tokens, bool)
                                   or not 0 <= sys_tokens <= len(prompt)):
        return None, 'system_tokens must be 0..len(prompt)'
    if sys_tokens is not None:
        lps['sys'] = sys_tokens
    ins, err = insert_field(f.get('insert'))
    if err:
        return None, err
    if ins and 'lp' in lps:
        return None, 'insert cannot be combined with logprobs: an inserted token has none'
    gram, err = grammar_field(f.get('grammar'))
    if err:
        return None, err
    steer, err = _steering_header(f, steering)
    if err:
        return None, err
    img, err = images_field(f.get('images'), prompt, image_model)
    if err:
        return None, err
    if img and ('plp' in lps or steer):
        return None, 'images cannot be combined with prompt_logprobs or steering'

    body = (f"n_gen {mt} temp {temp!r} seed {seed} min {max(mn, 0)} stop {','.join(map(str, stops)) or '-'} top_p {top_p!r}"
            + pen + boost + seq + ''.join(f' {w} {v}' for w, v in lps.items()) + ins + gram + steer + img + '\n' + ','.join(map(str, prompt))
            + '\n').encode()
    return body, None


def scan_numbers(d: str, prefix: str) -> int:
    """Next free number for files named <prefix>.<n> in d (0 for a fresh dir)."""
    top = -1
    try:
        for name in os.listdir(d):
            m = re.fullmatch(re.escape(prefix) + r'\.(\d+)', name)
            if m:
                top = max(top, int(m.group(1)))
    except FileNotFoundError:
        pass
    return top + 1


class Req:
    def __init__(self, f, writer):
        self.f, self.writer = f, writer
        self.rid = f['id']
        self.ordinal = None      # engine request id once the ADMIT command is written
        self.admitted = False    # an "a" line was seen: the engine gave it a slot
        self.cancelled = False   # the front end cancelled it
        self.cancel_at = 0.0     # when CANCEL went to the engine
        self.done = False        # no longer tracked: the engine's end line came, or it never had the request
        self.answered = False    # a finish frame went out (an abandoned request stays tracked until its end line)
        self.emitted = 0
        self.m = None            # this request's last "m" line
        self.spec = None         # its counters as added to the metrics frame's `spec` (the finish frame's `spec`)
        self.timing = None       # its times as added to the metrics frame's `latency` (the finish frame's `timing`)
        self.lps = []            # "l" entries for the next "t" line
        self.plps = {}           # "p" entries by prompt position
        self.plp_sent = False    # the prompt_logprobs frame went out
        self.fh = None
        self.buf = b''
        self.last = self.t_arrive = time.monotonic()
        self.t_admit = None      # the "a" line: the request got a slot
        self.t_first = None      # its first tokens line
        self.t_tok = None        # its latest tokens line
        self.reused = None       # prompt rows the engine took from its prefix reuse: the "a" line's last field, if it has one
        self.prefilled = 0       # the engine's last "f" line: prompt rows prefilled so far


class Shim:
    def __init__(self, a):
        self.a = a
        self.cfg = None                      # ready.s2 fields
        self.ready = asyncio.Event()
        self.dead = None                     # reason string once the engine epoch is lost
        self.live: dict[str, Req] = {}       # every unfinished request, by front-end id
        self.active: dict[int, Req] = {}     # ADMIT written, no "end" yet, by engine ordinal
        self.wlock = asyncio.Lock()          # serializes ordinal + cmd number allocation with the file writes
        self.next_id = scan_numbers(a.dir, 'req')
        self.next_cmd = scan_numbers(a.dir, 'cmd')
        self.wake = asyncio.Event()
        self.c = {'rounds': 0, 'draft_tokens': 0, 'accepted': 0, 'per_pos': [], 'prompt': 0, 'gen': 0,
                  'fin': collections.Counter(), 'max_active': 0,
                  'cached': None, 'pc_queries': 0,    # None until the engine reports reuse (an "a" line with the field)
                  'ttft_sum': 0.0, 'ttft_count': 0, 'itl_sum': 0.0, 'itl_count': 0,
                  'prefill_sum': 0.0, 'decode_sum': 0.0, 'prefill_tokens': 0, 'gen_tokens': 0, 'done_count': 0}

    # ---- frames -------------------------------------------------------------------------------------------------
    def send(self, r: Req, frame: dict):
        if r.writer.is_closing():
            return
        try:
            wire.write_frame(r.writer, frame)
        except Exception as e:  # a dead front end must not kill the engine loop
            log.warning('write to front end failed: %r', e)

    def finish(self, r: Req, reason, ct=0, stop_id=None, message=None, status=None, retry_after=None):
        if r.done:
            return
        r.done = True
        if r.ordinal is not None:
            self.active.pop(r.ordinal, None)
        if r.fh:
            r.fh.close()
            r.fh = None
        self.answer(r, reason, ct, stop_id, message, status=status, retry_after=retry_after)

    def answer(self, r: Req, reason, ct=0, stop_id=None, message=None, status=None, retry_after=None):
        """The finish frame, once per request."""
        if r.answered:
            return
        r.answered = True
        self.live.pop(r.rid, None)
        self.c['fin'][reason] += 1
        self.account(r, reason)
        f = {'type': 'finish', 'id': r.rid, 'reason': reason, 'stop_id': stop_id,
             'prompt_tokens': len(r.f.get('prompt') or []), 'cached_tokens': r.reused or 0, 'completion_tokens': ct}
        if message:
            f['message'] = message
        if status is not None:
            f['status'] = status
        if retry_after is not None:
            f['retry_after'] = retry_after
        # this request's share of the metrics frame's counters, the same numbers, when it added any
        if r.spec is not None:
            f['spec'] = r.spec
        if r.timing is not None:
            f['timing'] = r.timing
        self.send(r, f)

    def abandon(self, r: Req, reason, ct=0, message=None):
        """Answer an admitted request without its end line (the engine went silent on it, its resp could not be read,
        or what it sent is unusable), and CANCEL it, so the engine does not go on prefilling and decoding it. It stays
        tracked until the engine's end line, or cancel_timeout, so its slot and pages are known to be free again."""
        if r.done or r.answered:
            return
        self.answer(r, reason, ct, message=message)
        r.writer = _Closed()            # nobody to tell any more
        if r.ordinal is None:
            r.cancelled = True          # the admit task sees it and never writes the ADMIT
            r.done = True
            return
        if not r.cancel_at:
            r.cancel_at = time.monotonic()
            asyncio.get_running_loop().create_task(self.send_cancel(r))

    def account(self, r: Req, reason):
        """Per-request timing, added once when the request ends (as vLLM's request_*_time histograms): prefill is the
        admission to the first tokens line, decode the first tokens line to the end. A request that never produced a
        token, or that failed, adds nothing."""
        if r.t_first is None or reason == 'error':
            return
        c = self.c
        r.timing = {'prefill_s': r.t_first - (r.t_admit if r.t_admit is not None else r.t_arrive),
                    'decode_s': time.monotonic() - r.t_first}
        c['prefill_sum'] += r.timing['prefill_s']
        c['decode_sum'] += r.timing['decode_s']
        # tokens the prefill computed: the whole prompt, less the rows the engine took from its prefix reuse (when it says)
        c['prefill_tokens'] += max(len(r.f.get('prompt') or []) - (r.reused or 0), 0)
        c['gen_tokens'] += r.emitted
        c['done_count'] += 1

    def status(self):
        try:
            with open(f'{self.a.dir}/status.s2') as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def metrics(self, seq):
        c = self.c
        running = sum(1 for r in self.live.values() if r.admitted)
        m = {'type': 'metrics', 'seq': seq,
             'spec': {'drafts': c['rounds'], 'draft_tokens': c['draft_tokens'], 'accepted': c['accepted'],
                      'accepted_per_pos': list(c['per_pos']) or [0] * (self.cfg['mtp'] if self.cfg else 0)},
             'requests': {'running': running, 'waiting': len(self.live) - running, 'finished': dict(c['fin'])},
             'tokens': {'prompt': c['prompt'], 'generation': c['gen']},
             'latency': {'ttft_sum': c['ttft_sum'], 'ttft_count': c['ttft_count'], 'itl_sum': c['itl_sum'],
                         'itl_count': c['itl_count'],
                         'prefill_sum': c['prefill_sum'], 'decode_sum': c['decode_sum'],
                         'prefill_tokens_sum': c['prefill_tokens'], 'gen_tokens_sum': c['gen_tokens'],
                         'gen_tokens_count': c['done_count']}}
        if c['cached'] is not None:   # only an engine that reports its prefix reuse gives cached tokens
            m['tokens']['cached'] = c['cached']
            m['prefix_cache'] = {'queries': c['pc_queries'], 'hits': c['cached']}
        st = self.status()
        if self.cfg:
            kv = {'size_tokens': self.cfg['pool_rows'], 'max_concurrency': self.a.sessions}
            if st and isinstance(st.get('held_pages'), int):   # pages actually held by live runs, not their reservations
                kv['active_tokens'] = st['held_pages'] * PAGE
            if st and isinstance(st.get('reserved_pages'), int):
                kv['reserved_tokens'] = st['reserved_pages'] * PAGE
            m['kv'] = kv
        if st:
            # the engine's own queue/pool/store status. The front ends read `scheduler` (g6:s2_* and g6:kv_store_*
            # metrics); `s2` is the same, for older readers
            m['s2'] = m['scheduler'] = st
        return m

    # ---- socket side --------------------------------------------------------------------------------------------
    async def serve(self, reader, writer):
        await self.ready.wait()
        hello = {'type': 'hello', 'version': 1, 'model': MODEL_NAME,
                 'max_model_len': self.max_model_len(), 'vocab_size': VOCAB,
                 'eos_ids': EOS_IDS, 'max_logprobs': self.max_logprobs()}
        if self.cfg['insert']:
            hello['insert'] = True
        if self.cfg.get('grammar'):
            hello['grammar'] = True
        if self.cfg.get('vision'):
            hello['vision'] = True
            if self.cfg.get('vision_model'):
                hello['vision_model'] = self.cfg['vision_model']
        if self.cfg.get('penalty'):
            hello['penalties'] = True
        if self.cfg.get('boost'):
            hello['think_end_boost'] = True
        if self.cfg.get('seq'):
            hello['sequence_penalty'] = True
        if self.cfg['steering']:
            hello['steering'] = self.cfg['steering']
        wire.write_frame(writer, hello)
        mine: set[str] = set()
        try:
            while True:
                f = await wire.read_frame(reader)
                if f is None:
                    break
                t = f['type']
                if t == 'generate':
                    self.submit(f, writer, mine)
                elif t == 'cancel':
                    await self.cancel(f.get('id'))
                elif t == 'metrics':
                    wire.write_frame(writer, self.metrics(f.get('seq')))
                await writer.drain()
        except (wire.FrameError, ConnectionError) as e:
            log.warning('front end connection closed: %r', e)
        finally:
            for rid in list(mine):  # connection gone: every request of it is dead
                await self.cancel(rid, notify=False)
            writer.close()

    def max_logprobs(self):
        return min(self.a.max_logprobs, self.cfg['max_lp'])

    def max_model_len(self):
        # DS41 reserves one fixed CAP slab per session; ready.s2 reports their
        # aggregate pool. Other models share one pool, so capacity_slots=1.
        # GR8_CAP_TOTAL: the shared pool holds several sessions, one request still at most cap_rows
        pool = self.cfg['pool_rows'] // self.a.capacity_slots
        room = (min(pool, self.a.cap_rows) if self.a.cap_rows else pool) - self.cfg['guard']
        return min(self.a.max_model_len, room) if self.a.max_model_len else room

    def submit(self, f, writer, mine):
        r = Req(f, writer)
        prompt, mt = f.get('prompt') or [], f.get('max_tokens', 0)
        if r.rid in self.live:
            return self.send(r, {'type': 'finish', 'id': r.rid, 'reason': 'error', 'stop_id': None,
                                 'prompt_tokens': len(prompt), 'cached_tokens': 0, 'completion_tokens': 0,
                                 'message': 'duplicate id'})
        if self.dead:
            return self.finish(r, 'error', message=self.dead)
        for k in ('logprobs', 'prompt_logprobs'):
            v = f.get(k)
            if v is None:
                continue
            if not self.cfg['max_lp']:      # a version-1 engine refuses any lp key and would end the epoch
                return self.finish(r, 'error', message=f'not supported by this engine: {k}')
            if not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= self.max_logprobs()):
                return self.finish(r, 'error', message=f'{k} must be 0..{self.max_logprobs()}')
        if f.get('insert') not in (None, []) and not self.cfg['insert']:   # a version-2 engine would end the epoch
            return self.finish(r, 'error', message='not supported by this engine: insert')
        if f.get('grammar') is not None and not self.cfg.get('grammar'):   # the engine would refuse the gram field
            return self.finish(r, 'error', message='not supported by this engine: grammar')
        if f.get('images') not in (None, []) and not self.cfg.get('vision'):   # the engine would refuse the img field
            return self.finish(r, 'error', message='not supported by this engine: images')
        if any(f.get(k) for k in ('presence_penalty', 'frequency_penalty', 'thinking_presence_penalty',
                                  'thinking_frequency_penalty')) and not self.cfg.get('penalty'):   # the pen field
            return self.finish(r, 'error', message='not supported by this engine: penalties')
        if f.get('think_end_boost') is not None and not self.cfg.get('boost'):   # the boost field
            return self.finish(r, 'error', message='not supported by this engine: think_end_boost')
        if f.get('sequence_penalty') is not None and not self.cfg.get('seq'):   # the seqt / seqg fields
            return self.finish(r, 'error', message='not supported by this engine: sequence_penalty')
        if f.get('prompt_logprobs') is not None and len(prompt) > self.a.max_plp_prompt:
            return self.finish(r, 'error', message=f'prompt too long for prompt_logprobs (max {self.a.max_plp_prompt})')
        if not isinstance(mt, int) or not prompt or mt < 1 or len(prompt) + mt > self.max_model_len():
            return self.finish(r, 'error', message='prompt too long' if prompt and isinstance(mt, int) and mt >= 1
                               else 'bad prompt/max_tokens')
        for k, off in (('top_k', 0), ('min_p', 0.0)):   # top_p goes to the engine
            v = f.get(k)
            if v is not None and v != off and float(f.get('temperature') or 0) > 0:
                log.warning('%s: %s=%s not supported, ignored', r.rid, k, v)
        self.live[r.rid] = r
        mine.add(r.rid)
        asyncio.get_running_loop().create_task(self.admit(r))

    async def cancel(self, rid, notify=True):
        r = self.live.get(rid)
        if r is None:
            return
        r.cancelled = True
        if r.ordinal is None:           # ADMIT not written yet (or being written): the admit task sees the flag
            if not r.done:
                self.finish(r, 'abort', ct=0) if notify else self.drop(r)
            return
        if r.cancel_at:
            return
        r.cancel_at = time.monotonic()
        if not notify:
            r.writer = _Closed()        # nobody to tell; the engine's end line still retires it
        await self.send_cancel(r)

    def drop(self, r):
        r.done = True
        self.live.pop(r.rid, None)

    # ---- engine side: files ---------------------------------------------------------------------------------------
    async def write_all(self, name: str, body: bytes):
        """req.<id> in DIR (atomic). -> list of error strings."""
        try:
            await asyncio.to_thread(write_atomic, f'{self.a.dir}/{name}', body)
        except OSError as e:
            return [f'{self.a.dir}: {e!r}']
        return []

    async def command(self, text: str):
        """Next cmd.<k> on rank 0. Caller holds wlock."""
        k = self.next_cmd
        await asyncio.to_thread(write_atomic, f'{self.a.dir}/cmd.{k}', text.encode())
        self.next_cmd += 1

    async def admit(self, r: Req):
        try:
            async with self.wlock:
                if r.cancelled or r.done:
                    return
                ordinal = self.next_id
                self.next_id += 1
                body, err = build_request(r.f, ordinal, self.cfg['steering'], self.cfg.get('vision_model') or 'ds41')
                if err:
                    return self.finish(r, 'error', message=err)
                errs = await self.write_all(f'req.{ordinal}', body)
                if errs:  # a request missing on one rank would stall the epoch at the fence: do not ADMIT it
                    log.error('req.%d write failed: %s', ordinal, errs)
                    return self.finish(r, 'error', message='req write failed: ' + '; '.join(errs))
                if r.cancelled or r.done:
                    return
                # from here a cancel() sends CANCEL; it queues behind this lock, so it lands after the ADMIT
                r.ordinal = ordinal
                r.last = time.monotonic()
                self.active[ordinal] = r
                await self.command(f"ADMIT {self.cfg['epoch']} {ordinal} {payload_hash(body)}\n")
                self.c['prompt'] += len(r.f['prompt'])
                self.c['max_active'] = max(self.c['max_active'], len(self.active))
                log.info('req.%d %s: %d prompt, n_gen %s admitted to the queue (%d in flight)', ordinal, r.rid,
                         len(r.f['prompt']), r.f['max_tokens'], len(self.active))
            self.wake.set()
        except Exception as e:
            log.exception('request %s failed', r.rid)
            self.fatal(f'shim error: {e!r}')

    async def send_cancel(self, r: Req):
        async with self.wlock:
            await self.command(f"CANCEL {self.cfg['epoch']} {r.ordinal} 0\n")
        log.info('req.%d %s: CANCEL sent', r.ordinal, r.rid)

    def fatal(self, why):
        if self.dead:
            return
        self.dead = why
        log.error('engine epoch lost: %s', why)
        for r in list(self.live.values()):
            self.finish(r, 'error', ct=r.emitted, message=why)

    # ---- engine side: responses ---------------------------------------------------------------------------------
    def line(self, r: Req, w):
        if not w:
            return
        if w[0] == 'a':
            r.admitted = True
            r.t_admit = time.monotonic()
            if len(w) > 6:   # a <epoch> <slot> <generation> <base_page> <pages> [<reused rows>]
                r.reused = int(w[6])
                c = self.c
                c['cached'] = (c['cached'] or 0) + r.reused
                c['pc_queries'] += len(r.f['prompt'])
        elif w[0] == 'f':   # prompt rows prefilled so far: life during a long prefill (pump stamps r.last), no text
            r.prefilled = int(w[1])
        elif w[0] == 'l':
            r.lps.append(lp_entry(w[1:]))
        elif w[0] == 'p':
            r.plps[int(w[1])] = lp_entry(w[2:])
        elif w[0] == 't':
            ids = [int(x) for x in w[1:]]
            r.emitted += len(ids)
            self.c['gen'] += len(ids)
            lps, r.lps = r.lps, []
            if ids and r.f.get('prompt_logprobs') is not None and not r.plp_sent:
                r.plp_sent = True
                n = len(r.f['prompt'])
                if any(j not in r.plps for j in range(1, n)):
                    log.error('req.%s: engine sent %d of %d prompt logprobs', r.ordinal, len(r.plps), n - 1)
                    return self.abandon(r, 'error', ct=r.emitted, message='engine returned incomplete prompt logprobs')
                self.send(r, {'type': 'prompt_logprobs', 'id': r.rid, 'lps': [None] + [r.plps[j] for j in range(1, n)]})
            if ids:
                now = time.monotonic()
                if r.t_first is None:
                    r.t_first = now
                    self.c['ttft_sum'] += now - r.t_arrive
                    self.c['ttft_count'] += 1
                    self.c['itl_count'] += len(ids) - 1   # the tokens after the first one; their gaps are the ITL
                else:
                    self.c['itl_sum'] += now - r.t_tok    # one tokens line can carry several (speculative) tokens
                    self.c['itl_count'] += len(ids)
                r.t_tok = now
                fr = {'type': 'tokens', 'id': r.rid, 'ids': ids}
                if r.f.get('logprobs') is not None:
                    if len(lps) != len(ids):
                        log.error('req.%s: %d tokens with %d logprob entries', r.ordinal, len(ids), len(lps))
                        return self.finish(r, 'error', ct=r.emitted, message='engine returned mismatched logprobs')
                    fr['logprobs'] = lps
                self.send(r, fr)
        elif w[0] == 'm':   # cumulative: the metrics counters take the change since the request's last m line
            v = [int(x) for x in w[1:]]
            old = r.m or []
            d = [v[i] - (old[i] if i < len(old) else 0) for i in range(len(v))]
            self.c['rounds'] += d[0]
            self.c['draft_tokens'] += d[1]
            self.c['accepted'] += d[2]
            cur, pp = self.c['per_pos'], d[3:]
            self.c['per_pos'] = [(cur[i] if i < len(cur) else 0) + (pp[i] if i < len(pp) else 0)
                                 for i in range(max(len(cur), len(pp)))]
            r.m = v
        elif w[0] == 'end':
            reason, sid, ct = w[1], int(w[2]), int(w[3])
            if ct != r.emitted:
                log.warning('req.%s: end says %d tokens, saw %d', r.ordinal, ct, r.emitted)
            if r.m:   # the request's last m line: what it added to the metrics counters
                v = r.m
                r.spec = {'drafts': v[0], 'draft_tokens': v[1], 'accepted': v[2], 'accepted_per_pos': v[3:]}
            if reason == 'busy':
                # the busy guard's refusal (GR8_BUSY_*): `end busy -1 0 <retry_after>` -> an error finish carrying
                # the HTTP status and Retry-After, which the front end answers as 429 + Retry-After
                retry = int(w[4]) if len(w) > 4 else 60
                self.finish(r, 'error', ct=ct, message=f'busy: the server is at capacity; retry after {retry} s',
                            status=429, retry_after=retry)
                log.info('req.%s end busy (retry after %d s)', r.ordinal, retry)
                return
            if reason not in ('stop', 'length', 'error', 'abort'):
                reason = 'error'
            self.finish(r, reason, ct=ct, stop_id=sid if sid >= 0 else None,
                        message='engine error' if reason == 'error' else None)
            log.info('req.%s end %s %d tokens', r.ordinal, reason, ct)
        else:
            log.warning('req.%s: unknown resp line %r', r.ordinal, ' '.join(w))

    def pump(self, r: Req):
        path = f'{self.a.dir}/resp.{r.ordinal}'
        if r.fh is None:
            if not os.path.exists(path):
                return
            r.fh = open(path, 'rb')
        chunk = r.fh.read()
        if chunk:
            r.last = time.monotonic()
            r.buf += chunk
            *lines, r.buf = r.buf.split(b'\n')
            for ln in lines:
                self.line(r, ln.decode().split())
                if r.done:
                    return

    async def run(self):
        """Poll the resp files of every request in flight (one loop for all of them)."""
        next_abort_check = 0.0
        while True:
            if not self.active:
                self.wake.clear()
                await self.wake.wait()
            now = time.monotonic()
            for r in list(self.active.values()):
                if r.done:
                    continue
                try:
                    self.pump(r)
                except Exception as e:
                    log.exception('resp read of %s failed', r.rid)
                    self.abandon(r, 'error', ct=r.emitted, message=repr(e))   # tracked until its end line or cancel_timeout
                    continue
                if r.done:
                    continue
                if r.cancel_at and now - r.cancel_at > self.a.cancel_timeout:
                    log.error('req.%s: no end line %.0fs after CANCEL; %s', r.ordinal, self.a.cancel_timeout,
                              'no longer tracked' if r.answered else 'answering abort')
                    self.finish(r, 'abort', ct=r.emitted)
                elif r.admitted and not r.answered and now - r.last > self.a.stall_timeout:
                    log.error('req.%s: engine silent %.0fs; answering error and cancelling it', r.ordinal, self.a.stall_timeout)
                    self.abandon(r, 'error', ct=r.emitted, message=f'engine silent {self.a.stall_timeout:.0f}s on req.{r.ordinal}')
            if now >= next_abort_check:
                next_abort_check = now + 0.1
                if os.path.exists(f'{self.a.dir}/abort.s2'):
                    self.fatal('engine S2 epoch aborted (abort.s2)')
            await asyncio.sleep(self.a.poll)

    async def wait_ready(self):
        path = f'{self.a.dir}/ready.s2'
        t0 = time.monotonic()
        while True:
            if os.path.exists(path):
                try:
                    with open(path) as fh:
                        text = fh.read()
                    if text.endswith('\n'):
                        self.cfg = parse_ready(text)
                        if self.cfg['pool_rows'] % self.a.capacity_slots:
                            raise ValueError('ready.s2 pool rows not divisible by --capacity-slots')
                        # g6m4 --grammar-dir: the head writes grammar.s2 before ready.s2
                        self.cfg['grammar'] = os.path.exists(f'{self.a.dir}/grammar.s2')
                        # an engine with its vision tower loaded: the head writes vision.s2 before ready.s2, with the
                        # model's image geometry (glm5v, ink2; DS41 writes 1)
                        self.cfg['vision'] = os.path.exists(f'{self.a.dir}/vision.s2')
                        self.cfg['vision_model'] = vision_model(f'{self.a.dir}/vision.s2') if self.cfg['vision'] else None
                        # presence / frequency penalties (engine/runtime/penalty.h): the head writes penalty.s2 before
                        # ready.s2; one that names boost takes the think-end boost too
                        self.cfg['penalty'] = os.path.exists(f'{self.a.dir}/penalty.s2')
                        marker = open(f'{self.a.dir}/penalty.s2').read().split() if self.cfg['penalty'] else []
                        self.cfg['boost'] = 'boost' in marker
                        self.cfg['seq'] = 'seq' in marker
                        break
                except ValueError as e:
                    log.error('%s', e)
                    raise
            if os.path.exists(f'{self.a.dir}/abort.s2'):
                raise RuntimeError('engine aborted before ready')
            if time.monotonic() - t0 > self.a.ready_timeout:
                raise RuntimeError(f'no ready.s2 in {self.a.dir} after {self.a.ready_timeout:.0f}s')
            await asyncio.sleep(0.05)
        c = self.cfg
        log.info('engine ready: epoch %d, %d ranks, pool %d rows, mtp %d, guard %d, max rows %d; next req %d, next cmd %d',
                 c['epoch'], c['ranks'], c['pool_rows'], c['mtp'], c['guard'], c['max_rows'], self.next_id, self.next_cmd)
        self.ready.set()

    def quit(self):
        """DIR/quit: the head engine passes it to the other ranks."""
        try:
            open(f'{self.a.dir}/quit', 'w').close()
            log.info('quit written to %s', self.a.dir)
        except Exception as e:
            log.error('quit to %s failed: %r', self.a.dir, e)


class _Closed:
    """Stands in for the writer of a connection that is gone."""
    def is_closing(self):
        return True


def write_atomic(path: str, body: bytes):
    with open(path + '.tmp', 'wb') as fh:
        fh.write(body)
    os.rename(path + '.tmp', path)


def set_model(name, vocab, eos_ids):
    """-> error message or None. Sets the model identity the hello reports and the token id bound."""
    global MODEL_NAME, VOCAB, EOS_IDS
    if not name or not isinstance(vocab, int) or isinstance(vocab, bool) or vocab < 2:
        return f'bad model identity: name {name!r}, vocab size {vocab!r}'
    if not eos_ids or any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < vocab for i in eos_ids):
        return f'eos ids must be 1 or more token ids in 0..{vocab - 1}: {eos_ids!r}'
    MODEL_NAME, VOCAB, EOS_IDS = name, vocab, list(eos_ids)
    return None


def id_list(text):
    try:
        return [int(x) for x in text.split(',') if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f'want comma-separated token ids: {text!r}')


def model_metadata(name, vocab, eos_ids, directory):
    """CLI overrides release metadata. Only the original no-metadata invocation defaults to GLM."""
    if directory:
        from types import SimpleNamespace
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from tools.launch.models import release_metadata
        meta = release_metadata(SimpleNamespace(vocab=vocab or 0, eos_ids=eos_ids or (), max_positions=0), directory)
        if vocab is None:
            vocab = meta['vocab']
        if eos_ids is None:
            eos_ids = list(meta['eos_ids'])
    elif name == 'glm-5.3-g6' and vocab in (None, 154880):
        vocab = 154880 if vocab is None else vocab
        eos_ids = [154820, 154827, 154829] if eos_ids is None else eos_ids
    if not vocab or eos_ids is None or not eos_ids:
        raise ValueError('model metadata missing: provide --vocab-size and --eos-ids or --model-dir with config.json')
    return vocab, eos_ids


async def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help="the head rank's engine --serve DIR (local)")
    ap.add_argument('--sock', default='/run/g6/engine.sock')
    ap.add_argument('--max-model-len', type=int, default=0,
                    help='cap on prompt + max_tokens (0 = pool_rows / capacity_slots - guard, from ready.s2)')
    ap.add_argument('--cap-rows', type=int, default=0,
                    help='rows one request may reserve, guard included (the engine\'s --cap); 0 = the pool. Below the '
                         'pool when GR8_CAP_TOTAL shares it among sessions: the engine fails its epoch on a longer one')
    ap.add_argument('--capacity-slots', type=int, default=1,
                    help='number of fixed per-session capacity slabs in ready.s2 pool_rows (DS41 only; default 1 shared pool)')
    ap.add_argument('--sessions', type=int, default=8,
                    help='requests the engine decodes at once (its --s2-sessions, SESS; 1..8): metrics report it as the '
                         'concurrency of the KV cache')
    ap.add_argument('--max-logprobs', type=int, default=20, help='largest k of logprobs (also capped by the engine ready line)')
    ap.add_argument('--max-plp-prompt', type=int, default=1024,
                    help='longest prompt of a request with prompt_logprobs: it runs as decode steps (~13 ms per token at '
                         'chunk 8, TP4) and every other session waits until it is done')
    ap.add_argument('--poll', type=float, default=0.002, help='resp poll interval, s')
    ap.add_argument('--ready-timeout', type=float, default=3600.0, help='wait this long for DIR/ready.s2')
    ap.add_argument('--cancel-timeout', type=float, default=60.0, help='answer abort if the engine sends no end line this long after CANCEL')
    ap.add_argument('--stall-timeout', type=float, default=900.0, help='error an admitted request after this long with no resp')
    ap.add_argument('--model-name', default=MODEL_NAME, help="the hello's model (default GLM-5.3's)")
    ap.add_argument('--model-dir', help='release metadata directory (config.json and generation_config.json)')
    ap.add_argument('--vocab-size', type=int,
                    help='token ids the engine takes (0..N-1): the hello vocab_size and the bound on prompt, insert and grammar ids')
    ap.add_argument('--eos-ids', type=id_list, help="the hello's eos_ids, comma-separated")
    a = ap.parse_args(argv)
    if a.capacity_slots < 1:
        ap.error('--capacity-slots must be positive')
    try:
        a.vocab_size, a.eos_ids = model_metadata(a.model_name, a.vocab_size, a.eos_ids, a.model_dir)
    except ValueError as e:
        ap.error(str(e))
    err = set_model(a.model_name, a.vocab_size, a.eos_ids)
    if err:
        ap.error(err)
    logging.basicConfig(level='INFO', format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    if ':' in a.dir:
        ap.error('--dir is the head rank\'s local directory')
    shim = Shim(a)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    if os.path.exists(a.sock):
        os.unlink(a.sock)
    os.makedirs(os.path.dirname(a.sock) or '.', exist_ok=True)
    server = await asyncio.start_unix_server(shim.serve, a.sock, limit=wire.MAX_FRAME)
    log.info('g6s2shim on %s -> %s, waiting for ready.s2', a.sock, a.dir)
    ready = asyncio.create_task(shim.wait_ready())
    worker = asyncio.create_task(shim.run())
    waiter = asyncio.create_task(stop.wait())
    await asyncio.wait([ready, waiter], return_when=asyncio.FIRST_COMPLETED)
    if ready.done() and ready.exception():
        log.error('startup failed: %r', ready.exception())
    else:
        await waiter
    ready.cancel()
    worker.cancel()
    server.close()
    shim.quit()
    return 1 if ready.done() and ready.exception() else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
