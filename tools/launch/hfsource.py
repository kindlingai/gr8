"""The Hugging Face model source: ./gr8 glm53 up --model https://huggingface.co/<org>/<repo>[@rev | /tree/<rev>].

Each box fetches only its part of the exlr8 release into --model-cache, and nothing else:

    <cache>/hf/<org>--<repo>/refs/<rev>        the commit a revision resolved to (prepare resolves it again)
    <cache>/hf/<org>--<repo>/<commit>/
        manifests/                             the width manifests (bit200 ... bit400)
        tokenizer/                             config, generation config, tokenizer and chat template
        experts/                               this rank's expert halves at their file offsets (sparse files), and
                                               every layer's index file (fetch_ranks.py)
        index-slices/tp<N>/k<K>/rank<r>.safetensors   this rank's, or under --layout every rank's
        dense/                                 the dense and vocab files
        complete/tp<N>.rank<r>.<variant>[.layout-<sha256>].json   written last, once everything above is verified

Under --layout (a layout file, bin/g6layout) a rank fetches the halves the layout gives it. The expert files are
shared by every TP and layout, so the halves an earlier one fetched are not fetched again.

Every whole file is checked before it is renamed into place: against the release's hashes/<path>.sha256 (for an
experts/ file, hashes/<name>.sha256), else the tree's LFS sha256 or git blob id. Every expert half is checked against its xxhash64 in the index file. A
whole file resumes from its .part, and the expert halves resume from fetch_ranks.py's journal. HF_TOKEN is sent only
when it is set. GR8_HF_ENDPOINT points the fetches at another hub (the tests' fake one).

The tokenizer and config files come from the release too, so a boot touches one repo.

Local index slices (a TP the release does not publish, such as TP=8): when the hub tree has no
index-slices/tp<N>/ for this rank, the rank takes operator-placed slices from its commit directory,
index-slices/tp<N>/k<K>/rank<r>.safetensors, or from $GR8_LOCAL_SLICES/tp<N>/ (copied in), with a SHA256SUMS in tp<N>/
or beside it. tools/convert/v2slices.py --tp N --set-id cuts them from the release's index files. They are used only
when every file's sha256 is in SHA256SUMS, its metadata names this TP, rank and width, its set_id and index_sha256 equal
those of the release's own published slices at that width, and every index_sha256 entry is the sha256 the release
gives that layer's index file (its LFS sha256, or hashes/). Anything else refuses the boot. They are not fetched, and
the COMPLETE marker lists them under local_slices.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import modelset
import models

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The DFlash2 drafter for GLM 5.3. The drafter's licence (CC BY-NC-ND 4.0) forbids sharing a converted copy, so each box
# fetches the drafter from its own repo and converts its rank with bin/g6load dflash2
# (engine/loader-rs/src/dflash2.rs).
DRAFTER_URL = models.GLM53.drafter_url
FLASH_DRAFTER_URL = models.GLM53F.drafter_url
META_FILES = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
CHUNK = 64 << 20
LOCAL_SLICES = 'GR8_LOCAL_SLICES'   # a directory holding tp<N>/k<K>/rank<r>.safetensors and SHA256SUMS (local slices)
SLICE_FORMAT = 'exlr8-v2-index-slice'


def endpoint():
    return os.environ.get('GR8_HF_ENDPOINT', 'https://huggingface.co').rstrip('/')


def parse_url(model):
    """(repo, revision) for an https:// model source, else None (a local path)."""
    if not (model or '').startswith('https://'):
        return None
    m = re.fullmatch(r'https://huggingface\.co/([\w.-]+/[\w.-]+?)(?:@([\w.-]+)|/tree/([\w.-]+))?/?', model)
    if not m:
        raise modelset.ModelError(f'--model {model}: want https://huggingface.co/<org>/<repo>, optionally with @<rev> '
                                  'or /tree/<rev>')
    return m.group(1), m.group(2) or m.group(3) or 'main'


def converter():
    """The drafter converter's command: bin/g6load dflash2."""
    try:
        return [fetch_ranks().g6load(), 'dflash2']
    except RuntimeError as e:
        raise modelset.ModelError(f'converting the DFlash2 drafter: {e}') from None


def fetch_ranks():
    """fetch_ranks.py: the range GETs, with bin/g6load planning and checking them."""
    import fetch_ranks as fr
    return fr


def st_metadata(head):
    """The __metadata__ of a safetensors file from its first bytes (at least 8 + the header length)."""
    n = int.from_bytes(head[:8], 'little')
    if n <= 0 or n > 64 << 20 or len(head) < 8 + n:
        raise ValueError('not a safetensors header')
    return json.loads(head[8:8 + n]).get('__metadata__') or {}


def st_metadata_file(path):
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        if n <= 0 or n > 64 << 20:
            raise ValueError('not a safetensors header')
        return st_metadata(n.to_bytes(8, 'little') + f.read(n))


def read_sums(d, tp):
    """{k<K>/rank<r>.safetensors: sha256} from SHA256SUMS in d (paths relative to d), else in its parent (paths
    relative to the parent: tp<N>/k<K>/...). None when neither exists."""
    for path, prefix in ((os.path.join(d, 'SHA256SUMS'), ''), (os.path.join(os.path.dirname(d), 'SHA256SUMS'), f'tp{tp}/')):
        if not os.path.isfile(path):
            continue
        out = {}
        with open(path) as f:
            for line in f:
                m = re.fullmatch(r'([0-9a-f]{64}) [ *](?:\./)?(\S+)\s*', line)
                if m and m.group(2).startswith(prefix):
                    out[m.group(2)[len(prefix):]] = m.group(1)
        return out
    return None


def git_blob_id(path):
    h = hashlib.sha1(f'blob {os.path.getsize(path)}\0'.encode())
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


TREE = '.tree.json'        # in a commit's cache directory: {path: [hash, size]} of the commit's files, for reuse()


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_json(path, obj):
    with open(path + '.tmp', 'w') as f:
        json.dump(obj, f)
    os.replace(path + '.tmp', path)


class Meter:
    """GB done of the total and the rate, one line every 30 s."""

    def __init__(self, total, log, what):
        self.total, self.log, self.what = total, log, what
        self.done, self.t0, self.said, self.lock = 0, time.monotonic(), time.monotonic(), threading.Lock()

    def add(self, n):
        with self.lock:
            self.done += n
            now = time.monotonic()
            if now - self.said >= 30:
                self.said = now
                self.line()

    def line(self):
        rate = self.done / max(time.monotonic() - self.t0, 1e-9) / 1e6
        self.log(f'{self.what}: {self.done / 1e9:.1f} of {self.total / 1e9:.1f} GB ({rate:.0f} MB/s)')


class Repo:
    """One repo at one commit on the hub."""

    def __init__(self, cache, repo, rev, refresh, log):
        self.repo, self.rev, self.log = repo, rev, log
        self.root = os.path.join(cache, 'hf', repo.replace('/', '--'))
        self.commit = self.resolve(refresh)
        self.hub = fetch_ranks().Hub(repo, self.commit, base=endpoint())
        self._tree = None

    def resolve(self, refresh):
        """The commit rev names: a full commit as it is; otherwise the one recorded at the last resolve, which
        prepare (refresh) asks the hub for again."""
        if re.fullmatch(r'[0-9a-f]{40}', self.rev):
            return self.rev
        ref = os.path.join(self.root, 'refs', self.rev)
        if os.path.isfile(ref) and not refresh:
            with open(ref) as f:
                return f.read().strip()
        tok = os.environ.get('HF_TOKEN')
        req = urllib.request.Request(f'{endpoint()}/api/models/{self.repo}/revision/{self.rev}',
                                     headers={'Authorization': f'Bearer {tok}'} if tok else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                commit = json.load(r)['sha']
        except (OSError, ValueError, KeyError) as e:
            if os.path.isfile(ref):
                with open(ref) as f:
                    commit = f.read().strip()
                self.log(f'{self.repo}@{self.rev}: the hub did not answer ({e}); using the recorded commit {commit[:12]}')
                return commit
            raise modelset.ModelError(f'cannot resolve {self.repo}@{self.rev} on {endpoint()}: {e}')
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        with open(ref + '.tmp', 'w') as f:
            f.write(commit + '\n')
        os.replace(ref + '.tmp', ref)
        self.log(f'{self.repo}@{self.rev} is commit {commit[:12]}')
        return commit

    def tree(self):
        if self._tree is None:
            self._tree = self.hub.tree()
        return self._tree

    def ids(self):
        """{path: [hash, size]} of this commit's files, as the hub lists them: the LFS sha256, else the git blob id."""
        t = self.tree()
        return {p: [(e.get('lfs') or {}).get('oid') or e['oid'], e['size']] for p, e in self.hub.entries.items() if p in t}

    def expected(self, path):
        """(kind, value, size) a file must match: the release's hashes/<path>.sha256, else the LFS sha256, else the
        git blob id."""
        t = self.tree()
        for hp in (f'hashes/{path}.sha256', f'hashes/{os.path.basename(path)}.sha256'):   # experts/ files: by name
            if hp in t:
                sha, size = self.hub.get(hp, 0, t[hp]).decode().split()[:2]
                return 'sha256', sha, int(size)
        e = self.hub.entries[path]
        if e.get('lfs'):
            return 'sha256', e['lfs']['oid'], e['lfs']['size']
        return 'git', e['oid'], e['size']

    def matches(self, path, local):
        kind, want, size = self.expected(path)
        if os.path.getsize(local) != size:
            return False
        return (modelset.sha256_file(local) if kind == 'sha256' else git_blob_id(local)) == want

    def fetch(self, path, dest, meter=None):
        """A whole file into dest, through dest.part (resumed from its size), checked before the rename."""
        if os.path.isfile(dest):
            return
        size = self.tree()[path]
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + '.part'
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.unlink(part)
            have = 0
        with open(part, 'ab') as f:
            while have < size:
                n = min(CHUNK, size - have)
                f.write(self.hub.get(path, have, n))
                have += n
                if meter:
                    meter.add(n)
        if not self.matches(path, part):
            os.unlink(part)
            raise modelset.ModelError(f'{self.repo}@{self.commit[:12]} {path}: the fetched file does not match its hash')
        os.replace(part, dest)


class Release:
    """The exlr8 release at one commit, in this box's cache."""

    def __init__(self, cache, repo, rev, refresh=False, log=print, layout=None):
        self.repo = Repo(cache, repo, rev, refresh, log)
        self.log = log
        self.layout = layout
        self.layout_sha256 = modelset.sha256_file(layout) if layout else None
        self.dir = os.path.join(self.repo.root, self.repo.commit)
        self.v2 = os.path.join(self.dir, 'experts')
        self.slices = os.path.join(self.dir, 'index-slices')
        self.tokenizer = os.path.join(self.dir, 'tokenizer')
        self.manifests = os.path.join(self.dir, 'manifests')
        self.steering_profile = None
        self.local = {}            # (tp, rank) -> {index-slices/... path: sha256} once local_slices checked them

    @property
    def commit(self):
        return self.repo.commit

    @property
    def label(self):
        return self.repo.repo

    def __str__(self):
        return f'{self.repo.repo}@{self.commit[:12]}'

    @property
    def id(self):
        return f'{self.repo.repo}@{self.commit}'

    def fetch_meta(self, steering=None):
        """Fetch model metadata, then an optional explicitly selected steering artifact."""
        self._fetch_meta()
        self.steering_profile = None
        if steering:
            import steering_hf
            self.steering_profile = steering_hf.fetch(self, steering)

    def _fetch_meta(self):
        """The manifests and the tokenizer and config files. Once there, a boot needs no network for them."""
        done = os.path.join(self.dir, 'meta.json')
        if os.path.isfile(done):
            return
        t = self.repo.tree()
        for p in sorted(t):
            if p.startswith('manifests/'):
                self.repo.fetch(p, os.path.join(self.dir, p))
        missing = [n for n in META_FILES if n not in t]
        if missing:
            raise modelset.ModelError(f'{self} lacks {", ".join(missing)} at its root')
        for name in META_FILES:
            self.repo.fetch(name, os.path.join(self.tokenizer, name))
        with open(done + '.tmp', 'w') as f:
            json.dump({'release': f'{self.repo.repo}@{self.commit}', 'files': list(META_FILES)}, f, indent=1)
        os.replace(done + '.tmp', done)

    # GLM-5.3-Flash image input (GR8_GLM53F_VISION=1, supervisor.resolve_model): the rank also fetches the vision tower
    vision = False

    def vision_files(self):
        """The release's vision tower files (dense/vision-*)."""
        return sorted(p for p in self.repo.tree() if p.startswith('dense/vision-') and p.endswith('.safetensors'))

    def whole_files(self, tp, rank):
        """The release files this rank loads whole: its index slices (a layout's halves are listed in every rank's), and
        the dense and vocab files. The vision tower (dense/vision-*) stays on the hub unless image input is on."""
        t = self.repo.tree()
        r = r'\d+' if self.layout else rank
        slices = sorted(p for p in t if re.fullmatch(rf'index-slices/tp{tp}/k\d/rank{r}\.safetensors', p))
        if not slices:   # a TP the release does not publish: the operator's own, checked against the release
            slices = sorted(self.local_slices(tp, rank))
        # TODO: every rank fetches every dense and vocab file (about 11 GB). Once the dense loader says which
        # sharding units a rank reads, fetch only those byte ranges here.
        dense = sorted(p for p in t if p.startswith('dense/') and p.endswith('.safetensors')
                       and not p.startswith('dense/vision-'))
        root_dense = sorted(p for p in t if os.path.dirname(p) == '' and (
            p == 'exlr8-vocab.safetensors' or (p.startswith('exlr8-dense-') and p.endswith('.safetensors'))
        ))
        codec = sorted(p for p in t if p.startswith('codec/') and p.endswith('.safetensors'))
        ple = sorted(p for p in t if p.startswith('ple/'))
        drafter = sorted(p for p in t if p.startswith('drafter/') and p.endswith('.pack'))
        return slices + dense + root_dense + codec + ple + drafter + (self.vision_files() if self.vision else [])

    def local_slices(self, tp, rank):
        """{index-slices/tp<N>/k<K>/rank<r>.safetensors: sha256} of operator-placed slices for a TP the hub tree does
        not publish, each checked (the module docstring has the rules) and in place under this commit's
        index-slices/. Refuses the boot with ModelError on anything missing or not matching."""
        if (tp, rank) in self.local:
            return self.local[(tp, rank)]
        t = self.repo.tree()
        published = sorted({int(m.group(1)) for p in t
                            for m in [re.fullmatch(r'index-slices/tp(\d+)/k\d/rank\d+\.safetensors', p)] if m})
        widths = sorted({int(m.group(1)) for p in t for m in [re.fullmatch(r'index-slices/tp\d+/k(\d)/rank0\.safetensors', p)] if m})
        root = os.environ.get(LOCAL_SLICES) or self.slices
        d = os.path.join(root, f'tp{tp}')
        has = ', '.join(f'TP={n}' for n in published) or 'none'
        if not widths:
            raise modelset.ModelError(f'{self} has no index slices for TP={tp} (it publishes none to check local ones '
                                      'against)')
        if not os.path.isdir(d):
            raise modelset.ModelError(f'{self} has no index slices for TP={tp} (it publishes {has}), and there are no '
                                      f'local ones in {d}: cut them with tools/convert/v2slices.py --tp {tp} --set-id '
                                      f'and place them there with a SHA256SUMS ({LOCAL_SLICES} names another directory)')

        def refuse(why):
            raise modelset.ModelError(f'{self}: the local TP={tp} index slices in {d}: {why}')
        sums = read_sums(d, tp)
        if sums is None:
            refuse(f'no SHA256SUMS in {d} or {os.path.dirname(d)}')
        ranks = range(tp) if self.layout else [rank]
        index_want = {}               # layer index file name -> the sha256 the release gives it
        out = {}
        for k in widths:
            ref_path = min((p for p in t if re.fullmatch(rf'index-slices/tp\d+/k{k}/rank0\.safetensors', p)),
                           key=lambda p: int(p.split('/')[1][2:]))
            head = self.repo.hub.get(ref_path, 0, 8)
            try:
                ref = st_metadata(head + self.repo.hub.get(ref_path, 8, int.from_bytes(head, 'little')))
                ref_index = json.loads(ref.get('index_sha256') or 'null')
            except ValueError as e:
                refuse(f'cannot read the release\'s {ref_path} metadata: {e}')
            if not ref.get('set_id') or not isinstance(ref_index, dict):
                refuse(f'the release\'s {ref_path} carries no set_id / index_sha256 to check them against')
            for r in ranks:
                rel = f'k{k}/rank{r}.safetensors'
                f = os.path.join(d, rel)
                if not os.path.isfile(f):
                    refuse(f'{rel} is missing (every width the release publishes, {",".join(map(str, widths))}, is needed)')
                if rel not in sums:
                    refuse(f'{rel} is not in SHA256SUMS')
                got = modelset.sha256_file(f)
                if got != sums[rel]:
                    refuse(f'{rel}: sha256 {got[:16]}, SHA256SUMS says {sums[rel][:16]}')
                try:
                    m = st_metadata_file(f)
                    index = json.loads(m.get('index_sha256') or 'null')
                except ValueError as e:
                    refuse(f'{rel}: not an index slice ({e})')
                if (m.get('format'), m.get('tp'), m.get('rank'), m.get('k')) != (SLICE_FORMAT, str(tp), str(r), str(k)):
                    refuse(f'{rel}: its metadata says format {m.get("format")}, tp {m.get("tp")}, rank {m.get("rank")}, '
                           f'k {m.get("k")}')
                if m.get('set_id') != ref['set_id']:
                    refuse(f'{rel}: set_id {str(m.get("set_id"))[:16]}, the release\'s is {ref["set_id"][:16]} '
                           f'({ref_path})')
                if index != ref_index:
                    refuse(f'{rel}: its index_sha256 differs from the release\'s ({ref_path})')
                for layer, sha in index.items():
                    index_want[f'exlr8-layer-{int(layer):03d}.index.safetensors'] = sha
                out[f'index-slices/tp{tp}/{rel}'] = got
        where = {os.path.basename(p): p for p in t}
        for name, sha in sorted(index_want.items()):     # the index files the slices were cut from are the release's
            p = where.get(name)
            lfs = (self.repo.hub.entries.get(p) or {}).get('lfs') if p else None
            if lfs:
                want = lfs['oid']
            elif f'hashes/{name}.sha256' in t:
                want = self.repo.hub.get(f'hashes/{name}.sha256', 0, t[f'hashes/{name}.sha256']).decode().split()[0]
            else:
                refuse(f'the release gives no sha256 for {name} to check index_sha256 against')
            if want != sha:
                refuse(f'index_sha256 of {name} is {sha[:16]}, the release\'s file is {want[:16]}')
        if os.path.abspath(root) != os.path.abspath(self.slices):    # GR8_LOCAL_SLICES: into the commit's index-slices/
            for p, sha in out.items():
                dst = os.path.join(self.dir, p)
                if os.path.isfile(dst) and modelset.sha256_file(dst) == sha:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(root, p[len('index-slices/'):]), dst + '.tmp')
                if modelset.sha256_file(dst + '.tmp') != sha:
                    os.unlink(dst + '.tmp')
                    refuse(f'{p}: the copy into {self.dir} does not match')
                os.replace(dst + '.tmp', dst)
        self.log(f'{self}: TP={tp} index slices are local ({d}; the release publishes {has}): {len(out)} files, checked '
                 'against SHA256SUMS, the release\'s set_id and its index file hashes; not fetched')
        self.local[(tp, rank)] = out
        return out

    def reuse(self):
        """Hard-link the files an older commit of this release left in the cache, where the hub gives the file the same
        hash and size at both commits, so a new commit (a manifest added, say) does not fetch the rest again. An
        expert file takes its fetch journal along, and its halves are still checked against the index file. A cache
        directory written before this records no file list: it is asked from the hub once."""
        mine = self.repo.ids()
        os.makedirs(self.dir, exist_ok=True)
        save_json(os.path.join(self.dir, TREE), mine)
        n = 0
        for c in sorted(os.listdir(self.repo.root)):
            old_dir = os.path.join(self.repo.root, c)
            if c == self.commit or not re.fullmatch(r'[0-9a-f]{40}', c) or not os.path.isdir(old_dir):
                continue
            old = load_json(os.path.join(old_dir, TREE))
            if old is None:
                try:
                    hub = fetch_ranks().Hub(self.repo.repo, c, base=endpoint())
                    files = hub.tree()
                except (OSError, ValueError) as e:
                    self.log(f'{self}: cannot list commit {c[:12]} on the hub ({e}): none of its files reused')
                    continue
                old = {p: [(e.get('lfs') or {}).get('oid') or e['oid'], e['size']] for p, e in hub.entries.items()
                       if p in files}
                save_json(os.path.join(old_dir, TREE), old)
            for p, ident in mine.items():
                src, dst = os.path.join(old_dir, p), os.path.join(self.dir, p)
                if old.get(p) != ident or not os.path.isfile(src) or os.path.exists(dst):
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    os.link(src, dst)
                except OSError:
                    continue
                if p.startswith('experts/'):
                    j = os.path.join('.fetch', os.path.basename(p) + '.json')
                    if os.path.isfile(os.path.join(old_dir, 'experts', j)):
                        os.makedirs(os.path.join(self.v2, '.fetch'), exist_ok=True)
                        shutil.copyfile(os.path.join(old_dir, 'experts', j), os.path.join(self.v2, j))
                n += 1
        if n:
            self.log(f'{self}: {n} files unchanged since an earlier commit, linked from the cache')

    def marker(self, tp, rank, variant):
        lay = f'.layout-{self.layout_sha256[:12]}' if self.layout else ''
        return os.path.join(self.dir, 'complete', f'tp{tp}.rank{rank}.{variant.name}-{variant.sha256[:12]}{lay}.json')

    def check(self, tp, rank, variant):
        """Problems with this rank's part for this variant, cheapest checks only. [] = ready."""
        try:
            with open(self.marker(tp, rank, variant)) as f:
                c = json.load(f)
        except (OSError, ValueError):
            lay = f', layout {self.layout_sha256[:12]}' if self.layout else ''
            return [f'{self} rank {rank} of TP={tp}, variant {variant.name}{lay}, is not in the cache yet']
        bad = [f'{p}: missing or not {n} bytes' for p, n in sorted(c['files'].items())
               if not os.path.isfile(os.path.join(self.dir, p)) or os.path.getsize(os.path.join(self.dir, p)) != n]
        if self.vision:   # a rank fetched before image input was turned on lacks the tower
            bad += [f'{p}: not fetched yet (GR8_GLM53F_VISION=1)' for p in self.vision_files() if p not in c['files']]
        return bad

    def fetch_rank(self, tp, rank, variant, workers=None):
        """Fetch and check this rank's part, then write its COMPLETE marker. A rank's expert halves are small ranges
        (0.3-0.8 MB) a few apart, so the fetch is bound by requests in flight: 16 held a box near 10 MB/s from the hub.
        GR8_FETCH_WORKERS overrides the default 64."""
        workers = workers or int(os.environ.get('GR8_FETCH_WORKERS', '64'))
        fr = fetch_ranks()
        with open(variant.path) as f:
            layers = sorted(int(x) for x in json.load(f)['layers'])
        t = self.repo.tree()
        self.reuse()
        whole = self.whole_files(tp, rank)
        slices = [p for p in whole if p.startswith('index-slices/')]
        for p in slices:                    # first: bin/g6load plans this rank's halves from them
            if p in t:                      # local slices (a TP the release does not publish) are in place already
                self.repo.fetch(p, os.path.join(self.dir, p))
        os.makedirs(self.v2, exist_ok=True)
        try:
            experts_left = fr.fetch_layers(self.repo.hub, self.v2, tp, {rank}, self.slices, man=variant.path,
                                           layers=layers, plan_only=True, layout=self.layout)
        except RuntimeError as e:
            raise modelset.ModelError(f'{self}: {e}')
        rest = [p for p in whole if p not in slices]
        whole_left = sum(t[p] - (os.path.getsize(os.path.join(self.dir, p) + '.part')
                                 if os.path.exists(os.path.join(self.dir, p) + '.part') else 0)
                         for p in rest if not os.path.isfile(os.path.join(self.dir, p)))
        meter = Meter(experts_left + whole_left, self.log, f'fetching rank {rank} of {self}')
        lay = f', layout {self.layout_sha256[:12]}' if self.layout else ''
        self.log(f'{self}: rank {rank} of TP={tp}, variant {variant.name}{lay}: {meter.total / 1e9:.1f} GB to fetch')
        with ThreadPoolExecutor(4) as ex:
            for f in [ex.submit(self.repo.fetch, p, os.path.join(self.dir, p), meter) for p in rest]:
                f.result()
        try:
            fr.fetch_layers(self.repo.hub, self.v2, tp, {rank}, self.slices, man=variant.path, layers=layers,
                            workers=workers, verify=True, on_bytes=meter.add, log=self.log, layout=self.layout)
        except RuntimeError as e:
            raise modelset.ModelError(f'{self}: {e}')
        meter.line()
        local = self.local.get((tp, rank), {})
        files = {p: t[p] if p in t else os.path.getsize(os.path.join(self.dir, p)) for p in whole}
        files.update({os.path.relpath(os.path.join(self.v2, n), self.dir): os.path.getsize(os.path.join(self.v2, n))
                      for n in os.listdir(self.v2) if n.endswith('.safetensors')})
        m = self.marker(tp, rank, variant)
        os.makedirs(os.path.dirname(m), exist_ok=True)
        with open(m + '.tmp', 'w') as f:
            json.dump({'release': f'{self.repo.repo}@{self.commit}', 'tp': tp, 'rank': rank, 'variant': variant.name,
                       'variant_sha256': variant.sha256, 'files': files,
                       **({'local_slices': {p: local[p] for p in sorted(local) if p in files}} if local else {}),
                       **({'layout_sha256': self.layout_sha256} if self.layout else {})}, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(m + '.tmp', m)
        self.log(f'{self}: rank {rank} of TP={tp}, variant {variant.name}, is complete in {self.dir}')


EMBED_META_FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
EMBED_OPT_FILES = ('added_tokens.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json',
                   'preprocessor_config.json', 'video_preprocessor_config.json', 'generation_config.json',
                   'config_sentence_transformers.json', 'modules.json', 'sentence_bert_config.json')
TTS_META_FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')
TTS_OPT_FILES = ('special_tokens_map.json', 'added_tokens.json', 'LICENSE', 'Notice')


class TtsRelease(Release):
    """A Drama 3 exlr8 TTS release (experts + multi-group dense + vocab + codec/exlr8-codec.safetensors) on HF."""

    def __init__(self, cache, repo, rev, refresh=False, log=print, layout=None):
        super().__init__(cache, repo, rev, refresh=refresh, log=log, layout=layout)
        self.tokenizer = self.dir

    def _fetch_meta(self):
        done = os.path.join(self.dir, 'meta.json')
        if os.path.isfile(done):
            return
        t = self.repo.tree()
        fetched = []
        for p in sorted(t):
            if p.startswith('manifests/') or (os.path.dirname(p) == '' and p.startswith('exlr8-manifest-') and p.endswith('.json')):
                self.repo.fetch(p, os.path.join(self.dir, p))
                fetched.append(p)
        missing = [n for n in TTS_META_FILES if n not in t]
        if missing:
            raise modelset.ModelError(f'{self} lacks {", ".join(missing)} at its root')
        for name in TTS_META_FILES:
            self.repo.fetch(name, os.path.join(self.dir, name))
            fetched.append(name)
        for name in TTS_OPT_FILES:
            if name in t:
                self.repo.fetch(name, os.path.join(self.dir, name))
                fetched.append(name)
        for p in sorted(t):
            if p.startswith('hashes/') and p.endswith('.sha256'):
                self.repo.fetch(p, os.path.join(self.dir, p))
                fetched.append(p)
        with open(done + '.tmp', 'w') as f:
            json.dump({'release': f'{self.repo.repo}@{self.commit}', 'files': fetched}, f, indent=1)
        os.replace(done + '.tmp', done)


class DenseRelease:
    """A multi-group exlr8-v2 dense embedding release (e.g. Qwen3-VL-Embedding-2B/8B) at one commit on Hugging Face.

    Layout in the cache (<cache>/hf/<org>--<repo>/<commit>/):
        config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, ...
        hashes/*.sha256                        (when present in the release)
        exlr8-dense-*.safetensors, exlr8-vocab.safetensors   (at root or under dense/, matching the repo)
        complete/dense.json                    written last, once every file is hash-verified
    """

    def __init__(self, cache, repo, rev, refresh=False, log=print):
        self.repo = Repo(cache, repo, rev, refresh, log)
        self.log = log
        self.dir = os.path.join(self.repo.root, self.repo.commit)
        self.tokenizer = self.dir

    @property
    def commit(self):
        return self.repo.commit

    @property
    def label(self):
        return self.repo.repo

    def __str__(self):
        return f'{self.repo.repo}@{self.commit[:12]}'

    @property
    def id(self):
        return f'{self.repo.repo}@{self.commit}'

    def fetch_meta(self):
        """Fetch config, tokenizer, chat template, optional assets, and hashes/*.sha256 into self.dir."""
        done = os.path.join(self.dir, 'meta.json')
        if os.path.isfile(done):
            return
        t = self.repo.tree()
        missing = [n for n in EMBED_META_FILES if n not in t]
        if missing:
            raise modelset.ModelError(f'{self} lacks {", ".join(missing)} at its root')
        fetched = []
        for name in EMBED_META_FILES:
            self.repo.fetch(name, os.path.join(self.dir, name))
            fetched.append(name)
        for name in EMBED_OPT_FILES:
            if name in t:
                self.repo.fetch(name, os.path.join(self.dir, name))
                fetched.append(name)
        for p in sorted(t):
            if p.startswith('hashes/') and p.endswith('.sha256'):
                self.repo.fetch(p, os.path.join(self.dir, p))
                fetched.append(p)
        with open(done + '.tmp', 'w') as f:
            json.dump({'release': f'{self.repo.repo}@{self.commit}', 'files': fetched}, f, indent=1)
        os.replace(done + '.tmp', done)

    def weight_files(self):
        """All exlr8 dense & vocab safetensors files in the release (at root or under dense/)."""
        t = self.repo.tree()
        files = []
        for p in sorted(t):
            base = os.path.basename(p)
            parent = os.path.dirname(p)
            if parent in ('', 'dense') and (
                base == 'exlr8-vocab.safetensors'
                or (base.startswith('exlr8-dense-') and base.endswith('.safetensors'))
            ):
                files.append(p)
        if not files:
            raise modelset.ModelError(f'{self} has no exlr8-dense-*.safetensors / exlr8-vocab.safetensors files')
        return files

    def reuse(self):
        """Hard-link unchanged files from an earlier cached commit of the same repo."""
        mine = self.repo.ids()
        os.makedirs(self.dir, exist_ok=True)
        save_json(os.path.join(self.dir, TREE), mine)
        n = 0
        for c in sorted(os.listdir(self.repo.root)):
            old_dir = os.path.join(self.repo.root, c)
            if c == self.commit or not re.fullmatch(r'[0-9a-f]{40}', c) or not os.path.isdir(old_dir):
                continue
            old = load_json(os.path.join(old_dir, TREE))
            if old is None:
                continue
            for p, ident in mine.items():
                src, dst = os.path.join(old_dir, p), os.path.join(self.dir, p)
                if old.get(p) != ident or not os.path.isfile(src) or os.path.exists(dst):
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                try:
                    os.link(src, dst)
                    n += 1
                except OSError:
                    continue
        if n:
            self.log(f'{self}: {n} files unchanged since an earlier commit, linked from the cache')

    def marker(self):
        return os.path.join(self.dir, 'complete', 'dense.json')

    def check(self, tp=1, rank=0, variant=None):
        """Problems with this dense release in the cache. [] = ready."""
        try:
            with open(self.marker()) as f:
                c = json.load(f)
        except (OSError, ValueError):
            return [f'{self} dense weights are not in the cache yet']
        return [f'{p}: missing or not {n} bytes' for p, n in sorted(c['files'].items())
                if not os.path.isfile(os.path.join(self.dir, p)) or os.path.getsize(os.path.join(self.dir, p)) != n]

    def fetch_rank(self, tp=1, rank=0, variant=None, workers=None):
        """Fetch and hash-verify every exlr8 dense & vocab safetensors file, then write complete/dense.json."""
        t = self.repo.tree()
        self.reuse()
        weights = self.weight_files()
        left = sum(t[p] - (os.path.getsize(os.path.join(self.dir, p) + '.part')
                           if os.path.exists(os.path.join(self.dir, p) + '.part') else 0)
                   for p in weights if not os.path.isfile(os.path.join(self.dir, p)))
        meter = Meter(left, self.log, f'fetching {self}')
        self.log(f'{self}: {len(weights)} weight files, {meter.total / 1e9:.2f} GB to fetch')
        with ThreadPoolExecutor(4) as ex:
            for f in [ex.submit(self.repo.fetch, p, os.path.join(self.dir, p), meter) for p in weights]:
                f.result()
        meter.line()
        files = {p: t[p] for p in weights}
        m = self.marker()
        os.makedirs(os.path.dirname(m), exist_ok=True)
        with open(m + '.tmp', 'w') as f:
            json.dump({'release': f'{self.repo.repo}@{self.commit}', 'files': files}, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(m + '.tmp', m)
        self.log(f'{self}: complete in {self.dir}')


class Drafter:
    """The DFlash2 drafter at one commit, and this box's converted rank at TP=4, TP=2, TP=1 or TP=6 (the replicated
    layout: every rank's pack holds the whole drafter, tools/convert/dflash2.py):

        <cache>/hf/<org>--<repo>/<commit>/config.json, model.safetensors
        <cache>/hf/<org>--<repo>/<commit>/tp<TP>[-int4]/dflash.r<r>.{manifest.json,pack}, rank<r>.COMPLETE (written last)
    """

    def __init__(self, cache, repo, rev, refresh=False, log=print, tp=4, int4=False):
        self.repo = Repo(cache, repo, rev, refresh, log)
        self.log = log
        self.tp = tp
        self.int4 = bool(int4)
        self.dir = os.path.join(self.repo.root, self.repo.commit)
        self.out = os.path.join(self.dir, f'tp{tp}-int4' if self.int4 else f'tp{tp}')

    @property
    def commit(self):
        return self.repo.commit

    @property
    def id(self):
        return f'{self.repo.repo}@{self.commit}'

    @property
    def label(self):
        return self.repo.repo

    def __str__(self):
        return f'{self.repo.repo}@{self.commit[:12]}'

    def check(self, rank):
        """Problems with this rank's converted drafter. [] = ready."""
        try:
            with open(os.path.join(self.out, f'rank{rank}.COMPLETE')) as f:
                c = json.load(f)
        except (OSError, ValueError):
            return [f'the drafter {self} is not converted for rank {rank} yet']
        if bool(c.get('int4', False)) != self.int4:
            return [f'the drafter {self} for rank {rank} was converted with a different quantization mode']
        return [f'{p}: missing or not {n} bytes' for p, n in sorted(c['files'].items())
                if not os.path.isfile(os.path.join(self.out, p)) or os.path.getsize(os.path.join(self.out, p)) != n]

    def fetch_rank(self, rank):
        """Fetch the drafter (checked against its hashes), convert this rank, check the pack, then write COMPLETE."""
        convert = converter()                 # before the 4.9 GB download: is there a converter at all
        t = self.repo.tree()
        left = sum(t[n] for n in ('config.json', 'model.safetensors') if not os.path.isfile(os.path.join(self.dir, n)))
        meter = Meter(left, self.log, f'fetching the drafter {self}')
        for n in ('config.json', 'model.safetensors'):
            if n not in t:
                raise modelset.ModelError(f'the drafter {self} has no {n}')
            self.repo.fetch(n, os.path.join(self.dir, n), meter)
        convert_drafter(convert, self.dir, self.out, self.tp, rank, self.id, self.log, str(self), scratch=self.dir,
                        int4=self.int4)


def convert_drafter(convert, src, out, tp, rank, ident, log, label, scratch, int4=False):
    """Convert one rank of the drafter in src (config.json, model.safetensors) into out, through a temporary directory
    in scratch (on out's filesystem), check the pack's size, then write rank<r>.COMPLETE. src is only read (it may be
    read-only), and out is made only once the conversion succeeded."""
    tmp = os.path.join(scratch, f'tmp.rank{rank}.{os.getpid()}')
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    extra = ['--int4', 'body', '--int4-codebooks', '1'] if int4 else []
    mode = ' (native INT4)' if int4 else ''
    log(f'converting the drafter {label} for rank {rank} of TP={tp}{mode}')
    r = subprocess.run(convert + ['--src', src, '--out', tmp, '--nr', str(tp), '--ranks', str(rank), *extra], cwd=REPO,
                       capture_output=True, text=True)
    names = [f'dflash.r{rank}.manifest.json', f'dflash.r{rank}.pack']
    if r.returncode or not all(os.path.isfile(os.path.join(tmp, n)) for n in names):
        shutil.rmtree(tmp, ignore_errors=True)
        raise modelset.ModelError(f'converting the drafter {label} for rank {rank} failed: '
                                  + (r.stderr or r.stdout).strip()[-500:])
    with open(os.path.join(tmp, names[0])) as f:
        want = int(json.load(f)['pack_bytes'])
    if os.path.getsize(os.path.join(tmp, names[1])) != want:
        shutil.rmtree(tmp, ignore_errors=True)
        raise modelset.ModelError(f'the converted drafter pack for rank {rank} is not the {want} bytes its manifest says')
    os.makedirs(out, exist_ok=True)
    files = {}
    for n in names:
        files[n] = os.path.getsize(os.path.join(tmp, n))
        os.replace(os.path.join(tmp, n), os.path.join(out, n))
    shutil.rmtree(tmp, ignore_errors=True)
    m = os.path.join(out, f'rank{rank}.COMPLETE')
    meta = {'drafter': ident, 'rank': rank, 'files': files}
    if int4:
        meta['int4'] = True
    with open(m + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    os.replace(m + '.tmp', m)
    log(f'the drafter {label} is converted for rank {rank} in {out}')
