#!/usr/bin/env python3
"""Draw a recording of streamed replies as an animated GIF, for a README.

  gif.py REC.json [--out OUT.gif] [--title CAPTION] [--speed X] [--fps N] [--grid CxR] [--cols C --rows R | --size WxH]
  gif.py DIR --concurrency 1,2,4,8 [...]    the concurrency files of one --record DIR, one count after another
  gif.py ... [--engine gr8|tessera] [--intro [kindling|tessera|both]]
  gif.py card kindling.json [--config ID | --all] [--out card.png | card.gif] [--width 800] [--light]

REC.json is one of:
  a concurrency file from bench.py --record (DIR/concurrency-cN.json): one pane per stream, side by side, each
    started at its real offset; --batch picks the batch (default the first);
  an agentic file from bench.py --record (DIR/agentic-TASK.json): one pane, the task's requests one after another;
  a recording from tools/query/query.py --record: one pane.

Each pane has a title row (the stream number, its tok/s as it runs, then its final tok/s) above the tail of its
wrapped text: thinking dim, the answer bright, tool calls tagged. The header line holds the caption and the total
tok/s so far: every stream's tokens over the time since the first token of any stream, which at the end is the
bench's number for the batch. Token counts come from each stream's usage; between deltas a stream's count is
its share of characters so far times its final count. A recording without usage counts deltas, shown with "~".

--concurrency plays DIR/concurrency-cN.json for each count in turn (powers of two, rising). The image is laid out
for the last count; the first fills it, and at each step the panes shrink into their share while the new ones slide
in beside them (to the right when the columns double, below when the rows do). A second header row compares each
count's total tok/s as bars on one scale.

--engine names the engine in the header (Tessera with its mark). --intro opens with the brand: the Kindling mark's
brackets close in, its flame lights from the bottom and KINDLING AI wipes in; Tessera's tiles fly in to build the
tesseract (out of the Kindling lockup's own pixels when both play), its letters close to their tracking and its
tagline types out. The logos are kindling-brand's terminal headers (brand/*-header.ans, copied from its
logo/terminal/).

gif.py card draws one config of a kindling.json (bench.py kindling writes one) as a model card in the same look: a
header, a bar for each decode workload, prefill size and stream count, and a footer with the limits and quality
lines. Each section scales its own bars, and a section the config lacks is left out.

Needs Pillow (pip install pillow). The bench itself does not."""
import argparse
import json
import math
import random
import sys
import unicodedata
from pathlib import Path

def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# kindlingai.dev's colors, from https://kindlingai.dev/assets/brand.css (ink, paper, ember, flame core, ai text) and
# /styles.css (surface, surface-2, line, muted, meter-track), dark and light
THEMES = {
    'dark': {k: _rgb(v) for k, v in {
        'bg': '#16130F', 'surface': '#1E1A15', 'surface2': '#29241D', 'line': '#342E26', 'text': '#F2EDE4',
        'muted': '#A39A8C', 'track': '#2E2820', 'accent': '#FF6B1A', 'accent2': '#FFC24A', 'value': '#FFC24A'}.items()},
    'light': {k: _rgb(v) for k, v in {
        'bg': '#F2EDE4', 'surface': '#FBF8F3', 'surface2': '#EAE3D7', 'line': '#D9D0C2', 'text': '#16130F',
        'muted': '#6B6358', 'track': '#E4DCCF', 'accent': '#E8590C', 'accent2': '#FFB020', 'value': '#C2410C'}.items()},
}
GROUNDS = ('bg', 'surface')   # the fills text sits on: the palette ramps from each to every other color


def text_styles(t):
    """The recording panes' styles in a theme's colors."""
    return {'think': t['muted'], 'answer': t['text'], 'tool': t['value']}


RAMP = 4          # palette steps from a fill to each color, for antialiased edges
PAD = 6
FONTS = ['JetBrainsMono-Regular.ttf', 'JetBrainsMono[wght].ttf',
         '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf', 'DejaVuSansMono.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
         '/usr/share/fonts/TTF/DejaVuSansMono.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono.ttf',
         '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf', '/System/Library/Fonts/Menlo.ttc',
         '/System/Library/Fonts/Monaco.ttf', '/Library/Fonts/Courier New.ttf', 'C:/Windows/Fonts/consola.ttf']
DISPLAY_FONTS = ['SpaceGrotesk-Bold.ttf', 'SpaceGrotesk[wght].ttf', 'SpaceGrotesk-Regular.ttf']   # card titles
DEFAULT_PANE = {1: (80, 24), 2: (60, 20), 4: (52, 14)}   # columns x rows by pane count, 40 x 12 for more panes


def pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        sys.exit('gif.py needs Pillow: pip install pillow')
    return Image, ImageDraw, ImageFont


# ---------------------------------------------------------------- recordings


class Stream:
    """One pane's content: text pieces (time from the start of the recording, style, text) and its token count."""

    def __init__(self, name):
        self.name, self.pieces, self.tokens, self.exact, self.end = name, [], 0, False, 0.0

    def finish(self, usage_tokens, deltas):
        self.exact = bool(usage_tokens)
        self.tokens = usage_tokens or deltas
        self.chars = sum(len(p[2]) for p in self.pieces if p[1] not in ('mark', 'sep'))
        self.first = next((p[0] for p in self.pieces if p[1] not in ('mark', 'sep')), None)
        return self


def events_to(st, events, t0):
    """Append one request's events to a stream; returns (completion tokens from usage, text deltas)."""
    usage, deltas, call = 0, 0, None
    for t, kind, v in events:
        t += t0
        st.end = max(st.end, t)
        if kind in ('think', 'answer') and v:
            st.pieces.append((t, kind, v))
            deltas += 1
        elif kind == 'tool':
            if v.get('name') or v.get('index') != call:
                call = v.get('index')
                st.pieces.append((t, 'mark', f"[tool] {v.get('name', '')} "))
            if v.get('arguments'):
                st.pieces.append((t, 'tool', v['arguments']))
            deltas += 1
        elif kind == 'usage':
            usage += v.get('completion_tokens') or 0
    return usage, deltas


def load(path, batch):
    """-> (streams, meta)"""
    d = json.loads(Path(path).read_text())
    meta = d.get('meta') or {}
    streams = []
    if 'batches' in d:
        b = d['batches'][batch]
        for s in b['streams']:
            st = Stream(f"#{s['i'] + 1}")
            u, n = events_to(st, s['events'], s['t0'])
            streams.append(st.finish(u or s.get('tokens'), n))
    elif 'requests' in d:
        st = Stream(d.get('task', 'agent'))
        u = n = 0
        for r in d['requests']:
            if r['i']:
                st.pieces.append((r['t0'], 'sep', f"-- request {r['i'] + 1} --"))
            du, dn = events_to(st, r['events'], r['t0'])
            u, n = u + du, n + dn
        streams.append(st.finish(u, n))
    elif 'events' in d:
        st = Stream('#1')
        u, n = events_to(st, d['events'], 0.0)
        streams.append(st.finish(u, n))
        meta = {k: d[k] for k in ('prompt', 'effort') if d.get(k)}
    else:
        sys.exit(f'{path}: not a recording (no batches, requests or events)')
    return streams, meta


# ---------------------------------------------------------------- text


def width(c):
    return 2 if unicodedata.east_asian_width(c) in 'WF' else 1


class Wrap:
    """The rows of a pane's text, wrapped as tools/query/query.py --window wraps them, built up a piece at a time.
    A change of style starts a new row, and a row breaks at its last space when a Latin word would cross the edge."""

    def __init__(self, cols):
        self.cols, self.rows, self.row, self.w, self.style = cols, [], [], 0, None

    def add(self, style, text):
        """style: think, answer or tool, or mark (a tool call's tag, followed by its arguments on the same row) or
        sep (a line between requests)"""
        if style in ('mark', 'sep') or (self.style is not None and style != self.style and self.style != 'mark'):
            if self.row or self.rows:
                self.newline()
        self.style = style
        for c in text.replace('**', ''):
            self.put({'mark': 'tool', 'sep': 'think'}.get(style, style), c)

    def newline(self):
        self.rows.append(self.row)
        self.row, self.w = [], 0

    def put(self, style, c):
        if c == '\n':
            return self.newline()
        if c == '\t':
            c = ' '
        elif unicodedata.category(c)[0] == 'C':
            return
        cw = width(c)
        if self.w + cw > self.cols:
            row, cut = self.row, len(self.row)
            if c != ' ' and c.isascii():
                k = next((k for k in range(len(row) - 1, -1, -1) if row[k][1] == ' '), -1)
                if k > 0 and all(ch.isascii() for _, ch in row[k + 1:]):
                    cut = k + 1
            self.rows.append(row[:cut])
            self.row = [x for x in row[cut:] if self.rows[-1] or x[1] != ' ']
            self.w = sum(width(ch) for _, ch in self.row)
            if c == ' ' and not self.row:
                return
        self.row.append((style, c))
        self.w += cw

    def tail(self, n):
        return (self.rows + [self.row])[-n:] if n > 0 else []


# ---------------------------------------------------------------- drawing


class Painter:
    def __init__(self, font, cw):
        self.font, self.cw = font, cw
        self.mono = abs(font.getlength('i') - font.getlength('M')) < 0.01

    def line(self, draw, x, y, cells, colors):
        """cells: [(style, char)] at x, y on the character grid. ASCII runs of one style go in one call when the font
        is monospace; anything else goes a character at a time, at its cell."""
        col, i = 0, 0
        while i < len(cells):
            style, c = cells[i]
            if self.mono and c.isascii():
                j = i
                while j < len(cells) and cells[j][0] == style and cells[j][1].isascii():
                    j += 1
                run = ''.join(ch for _, ch in cells[i:j])
                draw.text((x + col * self.cw, y), run, font=self.font, fill=colors[style])
                col += j - i
                i = j
            else:
                draw.text((x + col * self.cw, y), c, font=self.font, fill=colors[style])
                col += width(c)
                i += 1

    def text(self, draw, x, y, s, color):
        self.line(draw, x, y, [('c', ch) for ch in s], {'c': color})


def palette(Image, theme, extra=()):
    """A fixed palette: each fill in GROUNDS, then RAMP steps from it to every other color of the theme, then the extra
    colors (the logos' pixels), merged to fit 256 if need be. Every frame maps onto it."""
    cols = []
    for g in GROUNDS:
        ground = theme[g]
        cols.append(ground)
        for c in dict.fromkeys(theme.values()):
            if c != ground:
                cols += [tuple(round(b + (v - b) * k / RAMP) for b, v in zip(ground, c)) for k in range(1, RAMP + 1)]
    cols = list(dict.fromkeys(cols))
    extra = [c for c in dict.fromkeys(extra) if c not in cols]
    if len(cols) + len(extra) > 256:
        strip = Image.new('RGB', (len(extra), 1))
        strip.putdata(extra)
        merged = strip.quantize(colors=256 - len(cols), dither=Image.Dither.NONE).convert('RGB')
        extra = list(dict.fromkeys(merged.getdata()))
    cols += extra
    pal = Image.new('P', (1, 1))
    flat = [v for c in cols for v in c]
    pal.putpalette(flat + flat[:3] * (256 - len(cols)))
    return pal, len(cols)


def rate_text(st, t):
    """-> (tokens so far, the title row's right side) at recording time t"""
    if st.first is None or t < st.first:
        return 0, 'waiting' if st.first is not None else 'no tokens'
    shown = sum(len(p[2]) for p in st.pieces if p[0] <= t and p[1] not in ('mark', 'sep'))
    toks = st.tokens * shown / st.chars if st.chars else 0
    approx = '' if st.exact else '~'
    if t >= st.end:
        tps = (st.tokens - 1) / (st.end - st.first) if st.end > st.first and st.tokens > 1 else 0
        return st.tokens, f'done  {approx}{tps:.1f} tok/s  {approx}{st.tokens} tok'
    if t - st.first < 0.5:
        return toks, f'{approx}{toks:.0f} tok'
    return toks, f'{approx}{toks / (t - st.first):.1f} tok/s  {approx}{toks:.0f} tok'


def grid_for(n, given):
    if given:
        c, _, r = given.partition('x')
        return int(c), int(r)
    for c, r in ((1, 1), (2, 1), (2, 2), (4, 2), (4, 4)):
        if n <= c * r:
            return c, r
    c = math.ceil(math.sqrt(n))
    return c, math.ceil(n / c)


def load_font(ImageFont, path, size, names=FONTS, fallback=True):
    """path, else the first of names that loads (Pillow also looks in the system font folders), else Pillow's own
    font, or None without fallback. -> (font, its name)"""
    for p in ([path] if path else names):
        try:
            return ImageFont.truetype(p, size), p
        except OSError:
            if path:
                sys.exit(f'{path}: cannot load this font')
    if not fallback:
        return None, None
    try:
        return ImageFont.load_default(size), "Pillow's default"
    except TypeError:   # Pillow before 10.1: a fixed bitmap font
        return ImageFont.load_default(), "Pillow's default"


def cell(ImageFont, a):
    """-> (font, its name, cell width, line height in pixels)"""
    font, name = load_font(ImageFont, a.font, a.font_size)
    asc, desc = font.getmetrics() if hasattr(font, 'getmetrics') else (a.font_size, 2)
    return font, name, font.getlength('M'), asc + desc + 2


def save(Image, out, frames, durations, **kw):
    """Write the frames (an iterator of palette images) as a GIF, or the first one alone as any other format.
    -> frames stored, file size in bytes"""
    first = next(frames)
    if not out.lower().endswith('.gif'):
        first.save(out)
        return 1, Path(out).stat().st_size
    first.save(out, save_all=True, append_images=frames, duration=durations, disposal=1, optimize=True, **kw)
    with Image.open(out) as im:
        return im.n_frames, Path(out).stat().st_size


# ---------------------------------------------------------------- brand


BRAND = Path(__file__).resolve().parent / 'brand'   # kindling-brand's logo/terminal/*-header.ans
ENGINES = ('gr8', 'tessera')
TAGLINE = {'tessera': 'INFERENCE ENGINE · KINDLING AI'}   # under the logo in the intro, as on Tessera's social card
HALF = {'█': (True, True), '▀': (True, False), '▄': (False, True)}
INTRO_FPS = 25      # the intro and the slides between stream counts, whatever --fps the recording plays at
FLY = 0.7           # seconds a Tessera tile takes to land
SLIDE = 0.8         # seconds the panes take to slide into the next stream count's layout
STAGE_HOLD = 1.2    # seconds on a stream count's last frame before the slide


def clamp(p):
    return min(1.0, max(0.0, p))


def ease_out(p):
    return 1 - (1 - clamp(p)) ** 3


def ease_in_out(p):
    p = clamp(p)
    return 4 * p ** 3 if p < 0.5 else 1 - (2 - 2 * p) ** 3 / 2


class Logo:
    """A kindling-brand terminal header (brand/NAME-header.ans) as square pixels: px maps (x, y) to an RGB color, or
    to None for the terminal's foreground (drawn in the theme's text color). The mark is left of column split, the
    wordmark right of it."""

    def __init__(self, name):
        self.name, self.px = name, {}
        fg = bg = None
        for row, line in enumerate((BRAND / f'{name}-header.ans').read_text(encoding='utf-8').splitlines()):
            x = i = 0
            while i < len(line):
                if line[i] == '\x1b':
                    j = line.index('m', i)
                    codes, k = line[i + 2:j].split(';'), 0
                    while k < len(codes):
                        if codes[k] in ('', '0'):
                            fg = bg = None
                        elif codes[k] == '39':
                            fg = None
                        elif codes[k] == '49':
                            bg = None
                        elif codes[k] in ('38', '48') and codes[k + 1:k + 2] == ['2']:
                            c = tuple(int(v) for v in codes[k + 2:k + 5])
                            fg, bg = (c, bg) if codes[k] == '38' else (fg, c)
                            k += 4
                        k += 1
                    i = j + 1
                    continue
                for y, on in zip((2 * row, 2 * row + 1), HALF.get(line[i], (False, False))):
                    if on:
                        self.px[(x, y)] = fg
                    elif bg is not None:
                        self.px[(x, y)] = bg
                x += 1
                i += 1
        self.w = max(x for x, _ in self.px) + 1
        self.h = max(y for _, y in self.px) + 1
        cols = sorted({x for x, _ in self.px})
        self.split = next((x + 1 for x, nxt in zip(cols, cols[1:]) if nxt - x > 2), self.w)

    def colors(self):
        return {c for c in self.px.values() if c}

    def letters(self):
        """The wordmark's letters, left to right: runs of filled columns, each a list of (x, y, color)."""
        cols = sorted({x for x, _ in self.px if x >= self.split})
        runs = []
        for x in cols:
            if runs and x == runs[-1][-1] + 1:
                runs[-1].append(x)
            else:
                runs.append([x])
        return [[(x, y, c) for (x, y), c in sorted(self.px.items()) if x in run] for run in map(set, runs)]


class Intro:
    """The brand intro, drawn on its own canvas the size of the recording's: each logo centered at one pixel scale,
    then a wipe into the recording's first frame behind an ember line."""

    def __init__(self, Image, ImageDraw, logos, W, H, theme, font, font_size, lh):
        self.logos, self.theme, self.W, self.H, self.font, self.lh = logos, theme, W, H, font, lh
        self.gap = round(0.2 * font_size)
        self.s = s = max(1, int(min(0.84 * W / max(l.w for l in logos), 0.5 * H / max(l.h for l in logos))))
        self.img = Image.new('RGB', (W, H), theme['bg'])
        self.d = ImageDraw.Draw(self.img)
        self.at = {l.name: ((W - l.w * s) // 2, (H - l.h * s - (2 * lh if l.name in TAGLINE else 0)) // 2)
                   for l in logos}

    def color(self, c):
        return self.theme['text'] if c is None else c

    def tile(self, x, y, c, size):
        self.d.rectangle([x, y, x + size - 1, y + size - 1], fill=self.color(c))

    def logo(self, name):
        return next(l for l in self.logos if l.name == name)

    def kindling(self, t):
        """The brackets close in from the corners, the flame lights from the bottom with a hot flickering edge, and
        the wordmark wipes in behind an ember edge."""
        l, s, th = self.logo('kindling'), self.s, self.theme
        ox, oy = self.at['kindling']
        mw = l.split
        flame = [y for (x, y), c in l.px.items() if x < mw and c]
        fy0, fy1 = min(flame), max(flame)
        bracket = ease_out(t / 0.5)
        lit = clamp((t - 0.3) / 0.7)
        wipe = clamp((t - 0.8) / 0.6)
        rng = random.Random(int(t * INTRO_FPS))
        flicker = [rng.random() * 2 for _ in range(mw)]
        level = lit * (fy1 - fy0 + 4)
        edge = mw + wipe * (l.w - mw + 2)
        for (x, y), c in l.px.items():
            X, Y = x, y
            if x < mw and c is None:
                off = (1 - bracket) * mw * 0.45
                X += off * (-1 if x < mw / 2 else 1)
                Y += off * (-1 if y < l.h / 2 else 1)
            elif x < mw:
                depth = fy1 - y + flicker[x]
                if depth > level:
                    continue
                if lit < 1 and level - depth < 1.5:
                    c = th['accent2']
            else:
                if x >= edge:
                    continue
                if wipe < 1 and edge - x < 2:
                    c = th['accent']
            self.tile(ox + round(X * s), oy + round(Y * s), c, s)

    def tessera_tiles(self, src):
        """The tesseract's tiles: (from, to, color in flight, color landed, delay). Without src they fly in from
        outside, the center first; with src (the Kindling lockup's pixels) each starts on one of them, and those left
        over fly out."""
        l, s, W, H = self.logo('tessera'), self.s, self.W, self.H
        ox, oy = self.at['tessera']
        mark = sorted((x, y, c) for (x, y), c in l.px.items() if x < l.split)
        cx, cy = l.split / 2, l.h / 2
        far = max(math.hypot(x - cx, y - cy) for x, y, _ in mark)
        rng = random.Random(7)
        tiles = []
        if src is None:
            for x, y, c in mark:
                ang = math.atan2(y - cy, x - cx) + rng.uniform(-0.5, 0.5)
                r = max(W, H) * rng.uniform(0.55, 0.9)
                tiles.append(((W / 2 + math.cos(ang) * r, H / 2 + math.sin(ang) * r), (ox + x * s, oy + y * s), c, c,
                              0.4 * math.hypot(x - cx, y - cy) / far))
            return tiles
        used = set()
        for i, (x, y, c) in enumerate(mark):
            j = i * len(src) // len(mark)
            used.add(j)
            X, Y, c0 = src[j]
            tiles.append(((X, Y), (ox + x * s, oy + y * s), c0, c, rng.uniform(0, 0.25)))
        for j, (X, Y, c0) in enumerate(src):
            if j not in used:
                ang = math.atan2(Y - H / 2, X - W / 2)
                tiles.append(((X, Y), (X + math.cos(ang) * max(W, H), Y + math.sin(ang) * max(W, H)), c0, c0,
                              rng.uniform(0, 0.25)))
        return tiles

    def tessera(self, t, tiles):
        """The tiles fly in (with grout between them until they land), the letters arrive one after another at a
        wider tracking and close to the wordmark's, and the tagline types out."""
        l, s = self.logo('tessera'), self.s
        ox, oy = self.at['tessera']
        for (x0, y0), (x1, y1), c0, c1, delay in tiles:
            raw = clamp((t - delay) / FLY)
            p = ease_out(raw)
            self.tile(round(x0 + (x1 - x0) * p), round(y0 + (y1 - y0) * p), c0 if p < 0.5 else c1,
                      s if raw >= 1 or s < 3 else s - 1)
        letters = l.letters()
        for i, px in enumerate(letters):
            lt = t - 0.55 - 0.05 * i
            if lt < 0:
                continue
            dx = i * 4 * (1 - ease_out(lt / 0.6))
            for x, y, c in px:
                self.tile(ox + round((x + dx) * s), oy + y * s, c, s)
        tag = TAGLINE.get(l.name)
        shown = int(len(tag) * clamp((t - 1.1) / 0.5)) if tag else 0
        if shown:
            full = sum(self.font.getlength(ch) + self.gap for ch in tag) - self.gap
            spaced(self.d, (self.W - full) // 2, oy + l.h * s + self.lh, tag[:shown], self.font, self.theme['muted'],
                   self.gap)

    def plan(self, content, snap):
        """-> [(draw, ms)]: the intro's frames, then the wipe into content() (an RGB image of the first frame)."""
        ms, out = round(1000 / INTRO_FPS), []
        names = [l.name for l in self.logos]

        def scene(fn, secs, hold):
            n = round(secs * INTRO_FPS)
            out.extend((lambda t=k / INTRO_FPS: self.frame(fn, t, snap), ms) for k in range(n + 1))
            out[-1] = (out[-1][0], round(hold * 1000))

        if 'kindling' in names:
            scene(self.kindling, 1.4, 0.3 if 'tessera' in names else 0.6)
        if 'tessera' in names:
            src = None
            if 'kindling' in names:
                (kx, ky), l = self.at['kindling'], self.logo('kindling')
                src = sorted((kx + x * self.s, ky + y * self.s, c) for (x, y), c in l.px.items())
            tiles = self.tessera_tiles(src)
            scene(lambda t: self.tessera(t, tiles), 1.7, 0.6)
        n = round(0.4 * INTRO_FPS)
        out.extend((lambda e=ease_in_out(k / n): self.wipe(content(), e, snap), ms) for k in range(1, n + 1))
        return out

    def frame(self, fn, t, snap):
        self.d.rectangle([0, 0, self.W - 1, self.H - 1], fill=self.theme['bg'])
        fn(t)
        return snap(self.img)

    def wipe(self, content, e, snap):
        x = round(e * self.W)
        if x:
            self.img.paste(content.crop((0, 0, x, self.H)), (0, 0))
        if x < self.W:
            self.d.rectangle([x, 0, min(self.W - 1, x + max(2, self.s // 3)), self.H - 1], fill=self.theme['accent'])
        return snap(self.img)


# ---------------------------------------------------------------- layout


def pow2_grid(n):
    """Panes across x down for a power-of-two stream count: 1x1, 2x1, 2x2, 4x2, 4x4, 8x4, ..."""
    k = n.bit_length() - 1
    return 2 ** ((k + 1) // 2), 2 ** (k // 2)


def ramp_slots(counts):
    """For each stream count (rising powers of two), each pane's (column, row, columns spanned, rows spanned) on the
    last count's grid. Doubling keeps the old panes in order in the half they shrink into and puts the new ones in
    the other half: to the right when the columns double, below when the rows do."""
    fc, fr = pow2_grid(counts[-1])
    pos, c, r, out = [(0, 0)], 1, 1, []
    for n in counts:
        while len(pos) < n:
            c2, r2 = pow2_grid(2 * len(pos))
            pos += [(x + c, y) if c2 > c else (x, y + r) for x, y in pos]
            c, r = c2, r2
        out.append([(x * (fc // c), y * (fr // r), fc // c, fr // r) for x, y in pos])
    return out


def tail(st, t, cols, n):
    """The last n rows of a stream's text at time t wrapped to cols, wrapping only as much of its end as fills them."""
    pieces = [p for p in st.pieces if p[0] <= t]
    k, rows = len(pieces), 0.0
    while k and rows < n + 2:
        k -= 1
        text = pieces[k][2]
        rows += (len(text) + cols * text.count('\n')) / max(1, cols)
        if k + 1 < len(pieces) and pieces[k + 1][1] != pieces[k][1]:
            rows += 1
    w = Wrap(cols)
    for p in pieces[k:]:
        w.add(p[1], p[2])
    return w.tail(n)


def render(a):
    Image, ImageDraw, ImageFont = pillow()
    theme = THEMES['light' if a.light else 'dark']
    colors, bg = text_styles(theme), theme['bg']
    stages = [load(p, a.batch) for p in a.recordings]   # one (streams, meta) per stream count
    ramp = len(stages) > 1
    if ramp:
        for p, n, (streams, _) in zip(a.recordings, a.counts, stages):
            if len(streams) != n:
                sys.exit(f'{p}: {len(streams)} streams, not {n}')
        layouts = ramp_slots(a.counts)
        gc, gr = pow2_grid(a.counts[-1])
        frames_of = layouts
    else:
        n = len(stages[0][0])
        gc, gr = grid_for(n, a.grid)
        if gc * gr < n:
            sys.exit(f'--grid {a.grid} holds {gc * gr} panes, the recording has {n} streams')
        layouts = [[(k % gc, k // gc, 1, 1) for k in range(n)]]
        frames_of = [[(x, y, 1, 1) for y in range(gr) for x in range(gc)]]   # every cell's outline, empty ones too
    font, font_name, cw, lh = cell(ImageFont, a)
    if a.size:
        w, _, h = a.size.partition('x')
        cols, rows = max(8, int((int(w) - 2 * PAD) // cw)), max(2, int((int(h) - 2 * PAD) // lh))
    else:
        cols, rows = DEFAULT_PANE.get(gc * gr, (40, 12))
        cols, rows = a.cols or cols, a.rows or rows
    pw, ph = math.ceil(cols * cw) + 2 * PAD, rows * lh + 2 * PAD
    hh = (2 if ramp else 1) * lh + 2 * PAD
    W, H = gc * pw + (gc + 1), hh + gr * ph + gr + 1
    paint = Painter(font, cw)
    logos = {name: Logo(name) for name in a.intro + (['tessera'] if a.engine == 'tessera' else [])}
    pal, ncolors = palette(Image, theme, [c for l in logos.values() for c in l.colors()])
    meta = stages[0][1]
    caption = a.title or ' · '.join(x for x in (meta.get('model'), meta.get('label'), None if ramp else
                                                 f'{n} stream' + ('s' if n > 1 else '')) if x)

    badge = None
    if a.engine == 'tessera':   # the mark, scaled down to the header's line
        l = logos['tessera']
        mark = Image.new('RGBA', (l.split, l.h), (0, 0, 0, 0))
        for (x, y), c in l.px.items():
            if x < l.split:
                mark.putpixel((x, y), (*(c or theme['text']), 255))
        badge = mark.resize((max(1, round(l.split * (lh - 2) / l.h)), lh - 2), Image.BOX)

    step = a.speed / a.fps
    ends, firsts = [], []
    for streams, _ in stages:
        t_end = max(s.end for s in streams)
        ends.append(min(t_end, a.max_seconds) if a.max_seconds else t_end)
        firsts.append(min((s.first for s in streams if s.first is not None), default=None))

    def total(si, t, toks=None):
        """The stream count's total tok/s at t, or None before half a second of tokens."""
        if toks is None:
            toks = sum(rate_text(st, t)[0] for st in stages[si][0])
        first = firsts[si]
        return toks / (t - first) if first is not None and t - first >= 0.5 else None

    finals = [total(si, ends[si]) or 0.0 for si in range(len(stages))]
    canvas = Image.new('RGB', (W, H), bg)
    d = ImageDraw.Draw(canvas)

    def snap(img):
        return img.quantize(palette=pal, dither=Image.Dither.NONE)

    def box(slot):
        """A slot's inside in pixels: (x, y, width, height), its outline one pixel around it."""
        x, y, sx, sy = slot
        return x * (pw + 1) + 1, hh + y * (ph + 1) + 1, sx * (pw + 1) - 1, sy * (ph + 1) - 1

    def pane_cols(bw):
        return int((bw - 2 * PAD) // cw)

    def pane_rows(bh):
        return int((bh - 2 * PAD) // lh)

    def draw_title(b, name, right):
        x0, y0, c = b[0] + PAD, b[1] + PAD, pane_cols(b[2])
        d.rectangle([b[0], b[1], b[0] + b[2] - 1, y0 + lh - 1], fill=bg)
        paint.text(d, x0, y0, name, theme['accent'])
        right = right[:max(0, c - len(name) - 1)]
        paint.text(d, x0 + (c - sum(width(ch) for ch in right)) * cw, y0, right,
                   theme['value'] if right.startswith('done') else theme['muted'])

    def draw_body(b, lines):
        d.rectangle([b[0], b[1] + PAD + lh, b[0] + b[2] - 1, b[1] + b[3] - PAD - 1], fill=bg)
        for r, cells in enumerate(lines):
            paint.line(d, b[0] + PAD, b[1] + PAD + (r + 1) * lh, cells, colors)

    def engine_badge(x):
        """The engine's name (Tessera's after its mark) and a separator at x on the header line.
        -> the x the caption starts at"""
        if badge:
            canvas.paste(badge, (x, PAD + (lh - badge.height) // 2), badge)
            x += badge.width + round(cw)
            x += spaced(d, x, PAD, 'TESSERA', font, theme['text'], round(0.3 * a.font_size))
        else:
            paint.text(d, x, PAD, a.engine, theme['accent'])
            x += len(a.engine) * cw
        paint.text(d, x, PAD, ' · ', theme['muted'])
        return x + 3 * cw

    def strip(si, tps):
        """Each stream count's total tok/s as a bar on one scale: the finished ones at their final number, the
        playing one as it climbs, the rest to come."""
        y, x = PAD + lh, PAD
        labels = [f'c{len(s)}' for s, _ in stages]
        lw = max(map(len, labels))
        bar = max(4, min(16, (int((W - 2 * PAD) // cw) - len(stages) * (lw + 15) - 3 * (len(stages) - 1))
                         // len(stages)))
        top = max(finals) or 1.0
        for i, label in enumerate(labels):
            v = finals[i] if i < si else tps if i == si else None
            paint.text(d, x, y, label.rjust(lw), theme['accent'] if i == si else theme['text'] if i < si
                       else theme['muted'])
            x += (lw + 1) * cw
            b0, b1 = y + lh // 3, y + lh - lh // 3
            d.rectangle([x, b0, x + bar * cw, b1], fill=theme['track'])
            if v:
                d.rectangle([x, b0, x + bar * cw * min(1.0, v / top), b1], fill=theme['accent'])
            x += (bar + 1) * cw
            paint.text(d, x, y, f'{v:6.1f} tok/s' if v is not None else '     - tok/s',
                       theme['value'] if v is not None else theme['muted'])
            x += 15 * cw

    def header(si, t, tps):
        d.rectangle([0, 0, W - 1, hh - 1], fill=bg)
        x = engine_badge(PAD) if a.engine else PAD
        paint.text(d, x, PAD, caption, theme['text'])
        clock = f'{t:5.1f} s' + (f' (x{a.speed:g})' if a.speed != 1 else '')
        right = (f'total {tps:6.1f} tok/s   ' if tps else '') + clock
        paint.text(d, W - PAD - sum(width(c) for c in right) * cw, PAD, right, theme['accent'])
        if ramp:
            strip(si, tps)

    live = {'si': None}

    def start(si):
        """A stream count's layout, empty: outlines, and no title or text drawn yet."""
        d.rectangle([0, hh, W - 1, H - 1], fill=bg)
        for slot in frames_of[si]:
            x, y, w, h = box(slot)
            d.rectangle([x - 1, y - 1, x + w, y + h], outline=theme['line'])
        live.update(si=si, wraps=[Wrap(pane_cols(box(s)[2])) for s in layouts[si]], fed=[0] * len(layouts[si]),
                    shown=[None] * len(layouts[si]))

    def play(si, t):
        """Draw stream count si at recording time t, redrawing only the titles and texts that changed."""
        if live['si'] != si:
            start(si)
        toks = 0.0
        for k, (st, slot) in enumerate(zip(stages[si][0], layouts[si])):
            b = box(slot)
            n_toks, right = rate_text(st, t)
            toks += n_toks
            if (st.name, right) != live['shown'][k]:
                live['shown'][k] = (st.name, right)
                draw_title(b, st.name, right)
            n = live['fed'][k]
            while n < len(st.pieces) and st.pieces[n][0] <= t:
                live['wraps'][k].add(st.pieces[n][1], st.pieces[n][2])
                n += 1
            if n != live['fed'][k]:
                live['fed'][k] = n
                draw_body(b, live['wraps'][k].tail(pane_rows(b[3]) - 1))
        header(si, t, total(si, t, toks))
        return canvas

    def slide(si, e):
        """Stream count si-1's last frame moving into si's layout, e of the way (0 to 1): its panes shrink into
        their new slots while si's new panes slide in from the right or from below."""
        live['si'] = None
        d.rectangle([0, hh, W - 1, H - 1], fill=bg)
        old, new = [box(s) for s in layouts[si - 1]], [box(s) for s in layouts[si]]
        prev, t = stages[si - 1][0], ends[si - 1]
        right_edge = max(b[0] + b[2] for b in new[:len(old)])
        side = [b for b in new[len(old):] if b[0] >= right_edge]   # the new panes that come in from the right
        below = [b for b in new[len(old):] if b[0] < right_edge]
        dx = W - min(b[0] for b in side) if side else 0              # each group moves as one block
        dy = H - min(b[1] for b in below) if below else 0
        for k, b1 in enumerate(new):
            if k < len(old):   # move the edges, so a pane's right edge meets the next one's left edge
                b0 = old[k]
                x0, y0 = round(b0[0] + (b1[0] - b0[0]) * e), round(b0[1] + (b1[1] - b0[1]) * e)
                x1 = round(b0[0] + b0[2] + (b1[0] + b1[2] - b0[0] - b0[2]) * e)
                y1 = round(b0[1] + b0[3] + (b1[1] + b1[3] - b0[1] - b0[3]) * e)
                b = (x0, y0, x1 - x0, y1 - y0)
                name, right = prev[k].name, rate_text(prev[k], t)[1]
            else:
                b = ((b1[0] + round(dx * (1 - e)), b1[1], b1[2], b1[3]) if b1 in side else
                     (b1[0], b1[1] + round(dy * (1 - e)), b1[2], b1[3]))
                name, right = stages[si][0][k].name, 'waiting'
            d.rectangle([b[0] - 1, b[1] - 1, b[0] + b[2], b[1] + b[3]], fill=bg, outline=theme['line'])
            draw_title(b, name, right)
            if k < len(old):
                draw_body(b, tail(prev[k], t, pane_cols(b[2]), pane_rows(b[3]) - 1))
        return snap(canvas)

    plan, ms = [], round(1000 / a.fps)   # (draw a frame, its milliseconds)
    if a.intro:
        intro = Intro(Image, ImageDraw, [logos[name] for name in a.intro], W, H, theme, font, a.font_size, lh)
        plan += intro.plan(lambda: play(0, 0.0), snap)
    for si in range(len(stages)):
        if si:
            m = max(2, round(SLIDE * INTRO_FPS))
            plan += [(lambda si=si, e=ease_in_out(k / m): slide(si, e), round(1000 / INTRO_FPS))
                     for k in range(1, m + 1)]
        nframes = max(1, math.ceil(ends[si] / step) + 1)
        plan += [(lambda si=si, t=min(k * step, ends[si]): snap(play(si, t)), ms) for k in range(nframes)]
        last = a.hold if si == len(stages) - 1 else STAGE_HOLD
        plan[-1] = (plan[-1][0], max(ms, round(last * 1000)))

    durations = [dur for _, dur in plan]
    stored, size = save(Image, a.out, (draw() for draw, _ in plan), durations, loop=0)
    n = len(layouts[-1])
    counts = f' over {len(stages)} stream counts ({", ".join(f"c{len(s)}" for s, _ in stages)})' if ramp else ''
    print(f'{a.out}: {W}x{H}, {n} pane{"s" if n > 1 else ""} in {gc}x{gr}{counts}, {len(plan)} frames drawn, '
          f'{stored} stored (unchanged frames merged), {sum(durations) / 1000:.1f} s, {size / 1024:.0f} KiB, '
          f'{ncolors} colors, font {font_name}')


# ---------------------------------------------------------------- model card


def num(v):
    return f'{v:,}' if isinstance(v, int) else f'{v:,.1f}'


def context_label(n):
    return f'{n // 1024}K' if n % 1024 == 0 else f'{n:,}'


def card_rows(doc, c):
    """A config of a kindling.json as rows to draw, in theme color names. A row is ('title', text, right text),
    ('text', color, text), ('section', heading) or
    ('bar', label, value, section maximum, value text, section). Only fields present show. Optional: a concurrency
    entry's ttft_p50_s (median first token, seconds) and the config's decode_prompt_tokens and
    concurrency_prompt_tokens ([min, max] prompt length) add to the bar text and the section headings.
    Optional max_tokens_per_chat ([{"chats": N, "tokens": T, "source": "measured"|"computed"}]) and
    max_tokens_per_chat_note appear under Limits."""
    nodes = c.get('nodes')
    right = ' · '.join(x for x in (c.get('label'), nodes and f"{nodes} node{'s' if nodes != 1 else ''}") if x)
    rows = [('title', ' · '.join(str(doc[k]) for k in ('title', 'variant') if doc.get(k)), right)]
    for k, color in (('model', 'text'), ('hardware', 'muted')):
        if doc.get(k):
            rows.append(('text', color, str(doc[k])))
    if doc.get('stack'):
        rows.append(('text', 'muted', ' · '.join(doc['stack'])))

    def bars(heading, items):
        if items:
            rows.append(('section', heading))
            top = max(v for _, v, _ in items) or 1
            rows.extend(('bar', label, v, top, text, heading) for label, v, text in items)

    def prompts(key):
        r = c.get(key)
        return f', prompts {r[0]}-{r[1]} tokens' if isinstance(r, list) and len(r) == 2 else ''

    dec = c.get('decode') or {}
    bars('Decode · tok/s, one stream' + prompts('decode_prompt_tokens'),
         [(w, v, num(v)) for w, v in dec.items() if isinstance(v, (int, float))])
    bars('Prefill · tok/s, cold prompt', [(context_label(x['context']), x['tps'], num(x['tps']))
                                          for x in c.get('prefill') or [] if 'tps' in x])

    def per_stream(x):
        v = next((x[k] for k in ('per_stream_tps', 'per_stream') if k in x), None)
        each = f'  {num(v)} each' if v is not None else ''
        t = x.get('ttft_p50_s')
        return each + (f'  first token {t:.2f} s' if isinstance(t, (int, float)) else '')
    bars('Concurrency · total tok/s' + prompts('concurrency_prompt_tokens'),
         [(f"{x['streams']} stream{'s' if x['streams'] != 1 else ''}", x['aggregate_tps'],
           num(x['aggregate_tps']) + per_stream(x)) for x in c.get('concurrency') or [] if 'aggregate_tps' in x])
    limits = [f'{name} {num(c[k])}' for k, name in (('max_context', 'max context'), ('kv_pool_tokens', 'KV pool'),
                                                       ('max_concurrent', 'max concurrent')) if k in c]
    per_chat = [f"{x['chats']} {'chat' if x['chats'] == 1 else 'chats'} {num(x['tokens'])}"
                + (f" ({x['source']})" if x.get('source') else '')
                for x in c.get('max_tokens_per_chat') or [] if 'chats' in x and 'tokens' in x]
    if c.get('max_tokens_per_chat_note'):
        per_chat.append(str(c['max_tokens_per_chat_note']))
    quality = [f"{q['name']}: {q['value']}" for q in c.get('quality') or [] if 'name' in q and 'value' in q]
    if limits or per_chat or quality:
        rows.append(('section', 'Limits' if (limits or per_chat) else 'Quality'))
        if limits:
            rows.append(('text', 'muted', ' · '.join(limits)))
        if per_chat:
            rows.append(('text', 'text', 'Max tokens per active chat: ' + ' · '.join(per_chat)))
        rows.extend(('text', 'text', q) for q in quality)
    return rows


def fit(rows, cols):
    """Text rows longer than cols split at their ' · ' separators into several rows."""
    out = []
    for row in rows:
        if row[0] != 'text' or len(row[2]) <= cols:
            out.append(row)
            continue
        line = ''
        for part in row[2].split(' · '):
            if line and len(line) + 3 + len(part) > cols:
                out.append(('text', row[1], line))
                line = part
            else:
                line = f'{line} · {part}' if line else part
        out.append(('text', row[1], line))
    return out


def spaced(d, x, y, text, font, fill, gap):
    """text a character at a time, gap pixels apart: the site's letter-spaced capitals. -> the width drawn"""
    x0 = x
    for ch in text:
        d.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + gap
    return x - x0 - gap


def card(a):
    Image, ImageDraw, ImageFont = pillow()
    theme = THEMES['light' if a.light else 'dark']
    doc = json.loads(Path(a.kindling).read_text())
    configs = doc.get('configs') or []
    if a.all:
        chosen = configs
    else:
        want = a.config or doc.get('default_config') or (configs[0]['id'] if configs else None)
        chosen = [c for c in configs if c.get('id') == want]
        if not chosen:
            sys.exit(f"{a.kindling}: no config {want!r}; configs: {', '.join(c.get('id', '?') for c in configs)}")
    if not chosen:
        sys.exit(f'{a.kindling}: no configs')
    font, font_name, cw, lh = cell(ImageFont, a)
    head, head_name = load_font(ImageFont, a.display_font, a.font_size + 2, DISPLAY_FONTS, fallback=False)
    head = head or font
    paint = Painter(font, cw)
    pal, ncolors = palette(Image, theme)
    across = max(1, min(a.across, len(chosen)))
    gap = 2 * PAD
    cardw = (a.width - gap * (across - 1)) // across
    cols = int((cardw - 2 * PAD) // cw) - 4          # a border cell and a space on each side
    if cols < 30:
        sys.exit(f'--width {a.width} leaves {cols} characters a card: too narrow')
    layouts = [fit(card_rows(doc, c), cols) for c in chosen]
    # with several cards a section scales to its largest value on any of them, so the cards compare
    top = {}
    for row in (r for rows in layouts for r in rows if r[0] == 'bar'):
        top[row[5]] = max(top.get(row[5], 0), row[2])
    layouts = [[r[:3] + (top[r[5]] or 1,) + r[4:] if r[0] == 'bar' else r for r in rows] for rows in layouts]
    heights = [(len(rows) + 2) * lh + 2 * PAD for rows in layouts]
    lines = [max(heights[i:i + across]) for i in range(0, len(chosen), across)]
    W, H = a.width, sum(lines) + gap * (len(lines) - 1)
    bar_rows = [r for rows in layouts for r in rows if r[0] == 'bar']
    lw = max([len(r[1]) for r in bar_rows] + [0]) + 2      # the label column, the same on every card
    vw = max([len(r[4]) for r in bar_rows] + [0]) + 2      # the value column
    canvas = Image.new('RGB', (W, H), theme['bg'])
    d = ImageDraw.Draw(canvas)
    surface = theme['surface']

    def draw(p):
        """Every card with its bars p (0 to 1) of the way to full."""
        for k, rows in enumerate(layouts):
            x, y = (k % across) * (cardw + gap), sum(lines[:k // across]) + gap * (k // across)
            box = [x + PAD, y + PAD + lh // 2, x + cardw - PAD - 1, y + heights[k] - PAD - lh // 2]
            d.rectangle(box, fill=surface, outline=theme['line'])
            x0 = x + PAD + 2 * cw
            for r, row in enumerate(rows):
                y0 = y + PAD + (r + 1) * lh
                if row[0] == 'title':
                    spaced(d, x0, y0 - (head.size - font.size) // 2, row[1].upper(), head, theme['text'],
                           round(0.08 * head.size))
                    paint.text(d, x0 + (cols - len(row[2])) * cw, y0, row[2], theme['value'])
                elif row[0] == 'text':
                    paint.text(d, x0, y0, row[2][:cols], theme[row[1]])
                elif row[0] == 'section':
                    mid = y0 + lh // 2
                    d.line([(box[0], mid), (box[2], mid)], fill=theme['line'])
                    label = f' {row[1]} '
                    d.rectangle([x0, y0, x0 + len(label) * cw, y0 + lh - 1], fill=surface)
                    paint.text(d, x0, y0, label, theme['muted'])
                else:
                    _, label, v, peak, text, _ = row
                    paint.text(d, x0, y0, label, theme['muted'])
                    bx0, bx1 = x0 + lw * cw, x0 + (cols - vw) * cw
                    b0, b1 = y0 + lh // 3, y0 + lh - lh // 3
                    d.rectangle([bx0, b0, bx1, b1], fill=theme['track'])
                    end = bx0 + (bx1 - bx0) * v / peak * p
                    if end > bx0:
                        d.rectangle([bx0, b0, end, b1], fill=theme['accent'])
                    paint.text(d, x0 + (cols - len(text)) * cw, y0, text, theme['value'])
        return canvas.quantize(palette=pal, dither=Image.Dither.NONE)

    gif = a.out.lower().endswith('.gif')
    n = max(2, round(a.fill * a.fps)) if gif else 1
    # ease out: quick at first, settling at full
    frames = (draw(1 - (1 - k / (n - 1)) ** 3 if n > 1 else 1.0) for k in range(n))
    durations = [round(1000 / a.fps)] * (n - 1) + [max(round(1000 / a.fps), round(a.hold * 1000))]
    stored, size = save(Image, a.out, frames, durations)   # no loop count: the bars fill once
    print(f"{a.out}: {W}x{H}, {len(chosen)} config{'s' if len(chosen) > 1 else ''} "
          f"({', '.join(c.get('id', '?') for c in chosen)}), {stored} frame{'s' if stored > 1 else ''}, "
          f"{size / 1024:.0f} KiB, font {font_name}, title font {head_name or font_name}")


def card_main(argv):
    ap = argparse.ArgumentParser(prog='gif.py card', description='Draw a config of a kindling.json as a model card: '
                                 'a PNG, or with --out NAME.gif the same card with its bars filling once.')
    ap.add_argument('kindling')
    ap.add_argument('--config', help='a config id (default: default_config, else the first)')
    ap.add_argument('--all', action='store_true', help='every config, stacked (see --across)')
    ap.add_argument('--across', type=int, default=1, help='with --all: cards side by side in each row')
    ap.add_argument('--out', default='card.png')
    ap.add_argument('--width', type=int, default=800, help='image width in pixels')
    ap.add_argument('--light', action='store_true', help='the light theme (default dark)')
    ap.add_argument('--font', help='a monospace TrueType file (default JetBrains Mono if installed, else as gif.py)')
    ap.add_argument('--display-font',
                    help="the title's TrueType file (default Space Grotesk if installed, else the --font one)")
    ap.add_argument('--font-size', type=int, default=14)
    ap.add_argument('--fps', type=float, default=25.0, help='GIF only')
    ap.add_argument('--fill', type=float, default=1.2, help='GIF only: seconds the bars take to fill')
    ap.add_argument('--hold', type=float, default=4.0, help='GIF only: seconds to show the full card')
    a = ap.parse_args(argv)
    if a.fps <= 0:
        ap.error('--fps must be above 0')
    card(a)


def main():
    if sys.argv[1:2] == ['card']:
        return card_main(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], epilog='\n'.join(__doc__.split('\n')[2:]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', help='a recording, or with --concurrency the bench.py --record directory')
    ap.add_argument('--out', help="default: the recording's name with .gif (with --concurrency, "
                                  'DIR/concurrency-c1-2-4-8.gif and so on)')
    ap.add_argument('--title', default='', help='the header caption (default: model, label and stream count)')
    ap.add_argument('--concurrency', metavar='N,N,...',
                    help="play DIR/concurrency-cN.json for each count in turn (two or more rising powers of two, "
                         "e.g. 1,2,4,8): each count's new panes slide in beside the last count's")
    ap.add_argument('--engine', choices=ENGINES, help='name the engine in the header (tessera with its mark)')
    ap.add_argument('--intro', nargs='?', const='auto', choices=('auto', 'kindling', 'tessera', 'both'),
                    help='open with an animated brand intro: kindling, tessera or both (the Kindling lockup '
                         'rebuilding itself as Tessera); bare --intro is kindling, or both with --engine tessera')
    ap.add_argument('--batch', type=int, default=0, help='concurrency files: which batch to draw')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed-up: 2 plays a 60 s run in 30 s')
    ap.add_argument('--fps', type=float, default=10.0, help='frames a second of the recording (the intro and the '
                                                            f'slides run at {INTRO_FPS})')
    ap.add_argument('--grid', metavar='CxR', help='panes across x down (default from the stream count)')
    ap.add_argument('--cols', type=int, help='characters across a pane (with --concurrency, at the largest count)')
    ap.add_argument('--rows', type=int, help='rows in a pane, the title row included')
    ap.add_argument('--size', metavar='WxH', help='pane size in pixels, instead of --cols and --rows')
    ap.add_argument('--font', help='a TrueType font file (default: the first monospace font found, else Pillow\'s)')
    ap.add_argument('--font-size', type=int, default=14)
    ap.add_argument('--max-seconds', type=float, help='stop after this many seconds of the recording (with '
                                                      '--concurrency, of each one)')
    ap.add_argument('--hold', type=float, default=3.0, help='seconds to show the last frame')
    ap.add_argument('--light', action='store_true', help='the light theme (default dark)')
    a = ap.parse_args()
    if a.speed <= 0 or a.fps <= 0:
        ap.error('--speed and --fps must be above 0')
    if a.concurrency:
        try:
            a.counts = [int(x) for x in a.concurrency.split(',')]
        except ValueError:
            a.counts = []
        if len(a.counts) < 2 or any(n < 1 or n & (n - 1) for n in a.counts) or a.counts != sorted(set(a.counts)):
            ap.error(f'--concurrency {a.concurrency}: give two or more rising powers of two, e.g. 1,2,4,8')
        if a.grid:
            ap.error('--grid sets one layout; --concurrency lays out each stream count itself')
        rec = Path(a.recording)
        a.recordings = [rec / f'concurrency-c{n}.json' for n in a.counts]
        missing = [str(p) for p in a.recordings if not p.is_file()]
        if missing:
            ap.error(f'--concurrency: no {", ".join(missing)}')
        a.out = a.out or str(rec / f'concurrency-c{"-".join(map(str, a.counts))}.gif')
    else:
        a.recordings = [Path(a.recording)]
        a.out = a.out or str(Path(a.recording).with_suffix('.gif'))
    a.intro = {None: [], 'both': ['kindling', 'tessera'], 'kindling': ['kindling'], 'tessera': ['tessera'],
               'auto': ['kindling', 'tessera'] if a.engine == 'tessera' else ['kindling']}[a.intro]
    if a.intro and not a.out.lower().endswith('.gif'):
        ap.error('--intro needs a GIF (--out NAME.gif)')
    render(a)


if __name__ == '__main__':
    main()
