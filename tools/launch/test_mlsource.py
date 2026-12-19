#!/usr/bin/env python3
"""--fetch model-loader against a fake model-loader (fake_model_loader.py) holding the synthetic exlr8 release of
test_hf.py, and, when MODEL_LOADER_BIN names a model-loader binary, against the real one with a fake hub as its
origin. Needs numpy (to write the release) and bin/g6load, as test_hf.py does.
    python3 -m unittest discover -s tools/launch"""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_model_loader  # noqa: E402
import mlsource  # noqa: E402
import modelset  # noqa: E402
import options as opt  # noqa: E402
import supervisor as S  # noqa: E402
import test_hf as T  # noqa: E402

PEERS = '10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4'
NAME = T.RELEASE.split('/')[1]          # the catalog name the launcher takes by default
URL = f'https://huggingface.co/{T.RELEASE}'


@unittest.skipUnless(T.HAVE, 'needs numpy to write the synthetic release')
class ModelLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.mkdtemp(prefix='gr8ml-')
        cls.rel = os.path.join(cls.t, 'release')
        T.make_release(cls.rel)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.t, ignore_errors=True)

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='gr8mls-', dir=self.t)
        self.store, self.home = os.path.join(self.d, 'store'), os.path.join(self.d, 'home')
        self.ml = fake_model_loader.FakeModelLoader(self.store, {NAME: {'main': (self.rel, T.C1)}})
        self.addCleanup(self.ml.close)
        self.logs = []
        # no hub at all: any HF fetch would fail
        self.env = mock.patch.dict(os.environ, {'GR8_HF_ENDPOINT': 'http://127.0.0.1:9'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def opts(self, *extra, tp=4):
        o = opt.parse(['--no-config', '--peers', ','.join(PEERS.split(',')[:tp]), '--model', URL, '--model-cache',
                       self.store, '--fetch', 'model-loader', '--work-dir', self.home, '--dflash', '0', *extra], T.GLM)
        opt.validate(o)
        return o

    def resolve(self, *extra, tp=4):
        o = self.opts(*extra, tp=tp)
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertEqual(err, '')
        return o, ms, v

    def test_options(self):
        self.assertEqual(opt.parse(['--no-config'], T.GLM).get('FETCH'), 'legacy')
        with self.assertRaises(opt.OptionError):
            opt.validate(opt.parse(['--no-config', '--peers', PEERS, '--fetch', 'nas'], T.GLM))
        for ok in (['--drafter', 'https://huggingface.co/incoai/GLM-5.3-DFlash2'], ['--steering-profile', 'hf:default']):
            self.opts(*ok)                                            # #179: both go through model-loader too

    def test_one_rank_through_model_loader(self):
        o, ms, v = self.resolve()
        rel = ms.release
        self.assertIsInstance(rel, mlsource.Release)
        self.assertEqual((rel.commit, rel.id), (T.C1, f'{T.RELEASE}@{T.C1}'))
        self.assertEqual(rel.dir, os.path.join(self.store, 'models', NAME, 'main'))
        self.assertEqual((o.get('V2_DENSE'), o.get('V2'), o.get('V2_SLICES')), (rel.dir, rel.v2, rel.slices))
        self.assertEqual(ms.tokenizer, rel.dir)
        self.assertEqual(v.path, os.path.join(rel.dir, 'manifests', 'exlr8-manifest-bit325.json'))
        self.assertTrue(rel.check(4, 1, v))
        rel.fetch_rank(4, 1, v)
        self.assertEqual(rel.check(4, 1, v), [])
        name, body = self.ml.puts[-1]
        self.assertEqual((name, body['model']), ('gr8-glm53', NAME))
        self.assertNotIn('revision', self.ml.puts[0][1])          # the URL names none: the catalog's only one
        self.assertEqual(body['revision'], 'main')                # then the one model-loader resolved it to
        inc = set(body['include'])
        self.assertIn('index-slices/tp4/k3/rank1.safetensors', inc)
        self.assertNotIn('index-slices/tp4/k3/rank0.safetensors', inc)
        self.assertIn('dense/exlr8-vocab.safetensors', inc)
        self.assertEqual({r['path'] for r in body['ranges']},
                         {f'experts/exlr8-layer-00{l}.k3.safetensors' for l in T.LAYERS})   # bit325 (fixture widths): K3 only
        T.same_halves(self.rel, rel.v2, 3, 4, 1, lambda p: 3)
        self.assertFalse(os.path.exists(os.path.join(rel.v2, 'exlr8-layer-003.k2.safetensors')))
        self.assertTrue(any('verified the' in m for m in self.logs), self.logs)
        # the store is model-loader's: gr8 wrote nothing in it but what the fake wrote
        self.assertFalse([p for p in self.ml.files(self.store) if '.fetch' in p or 'complete' in p])

    def test_a_second_boot_reads_the_store_and_fetches_nothing(self):
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 2, v)
        n = self.ml.copied
        o, ms, v = self.resolve()
        puts, said = len(self.ml.puts), len(self.logs)
        ms.release.fetch_rank(4, 2, v)
        self.assertEqual(self.ml.copied, n)                       # nothing new
        self.assertGreater(len(self.ml.puts), puts)               # the request is put again: it pins the pieces
        self.assertFalse(any('verified the' in m for m in self.logs[said:]))   # the receipt stands

    def test_a_restart_keeps_the_last_pieces_pinned(self):
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 0, v)
        last = self.ml.puts[-1][1]
        self.resolve()
        first = self.ml.puts[-1][1]                               # the meta request of the next boot
        self.assertEqual({r['path'] for r in first['ranges']}, {r['path'] for r in last['ranges']})
        self.assertTrue(set(last['include']) <= set(first['include']))

    def test_a_state_from_an_older_model_loader(self):
        """segments_done, without held: the state a model-loader from before small segments writes."""
        self.ml.legacy_state = True
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 1, v)
        with open(os.path.join(self.store, 'state', NAME, 'main.json')) as f:
            self.assertTrue(all('held' not in x for x in json.load(f)['files']))
        self.assertEqual(ms.release.check(4, 1, v), [])
        self.ml.drop(NAME, 'main', 'experts/exlr8-layer-003.k3.safetensors')
        self.assertTrue(ms.release.check(4, 1, v))

    def test_held_runs(self):
        fm = {'size': 10 * 64, 'segment_size': 64}
        def V(fm, st, a, n):
            return mlsource.Store.verified(fm, st, [(a, n)])

        st = {'complete': False, 'held': [[0, 2], [2, 4], [7, 9]]}
        self.assertTrue(V(fm, st, 0, 256))                        # runs that touch join
        self.assertTrue(V(fm, st, 7 * 64 + 3, 100))
        self.assertFalse(V(fm, st, 3 * 64, 65))                   # crosses into segment 4
        self.assertFalse(V(fm, st, 9 * 64, 1))
        self.assertFalse(V(fm, st, 0, 0))
        self.assertFalse(V(fm, {'complete': False, 'held': [[0, 10]]}, 0, 64))   # all held: whole check pending
        self.assertTrue(V(fm, {'complete': True, 'held': [[0, 10]]}, 0, 64))
        self.assertFalse(V(fm, {'complete': True, 'whole_failed': True, 'held': [[0, 10]]}, 0, 64))
        self.assertTrue(V(fm, {'complete': False, 'segments_done': [True, True] + [False] * 8}, 64, 64))
        self.assertTrue(mlsource.Store.verified(fm, st, [(0, 256), (7 * 64, 128)]))
        self.assertFalse(mlsource.Store.verified(fm, st, [(0, 256), (4 * 64, 1)]))

    def test_the_store_losing_a_piece_fails_the_check(self):
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 3, v)
        self.ml.drop(NAME, 'main', 'experts/exlr8-layer-004.k3.safetensors')
        bad = ms.release.check(4, 3, v)
        self.assertEqual(len(bad), 1)
        self.assertIn('exlr8-layer-004.k3', bad[0])

    def test_a_bad_half_fails_the_boot(self):
        o, ms, v = self.resolve()
        rel = ms.release
        rel.fetch_rank(4, 1, v)
        halves, _ = rel.plan(4, 1, v)
        path, rs = sorted(halves.items())[0]
        os.unlink(rel.receipt(4, 1, v))
        self.ml.corrupt(NAME, 'main', path, rs[0][0] + 5)
        with self.assertRaises(modelset.ModelError) as e:
            rel.fetch_rank(4, 1, v)
        self.assertIn('fail their xxhash64', str(e.exception))
        self.assertTrue(rel.check(4, 1, v))

    def test_a_revision_and_a_catalog_name(self):
        self.ml.catalog['glm-x'] = {'v0.4': (self.rel, T.C2), 'main': (self.rel, T.C1)}
        o = opt.parse(['--no-config', '--peers', PEERS, '--model', URL + '@v0.4', '--model-cache', self.store,
                       '--fetch', 'model-loader', '--model-loader-model', 'glm-x', '--work-dir', self.home,
                       '--dflash', '0'], T.GLM)
        opt.validate(o)
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertEqual(err, '')
        self.assertEqual((ms.release.revision, ms.release.commit), ('v0.4', T.C2))
        self.assertEqual(self.ml.puts[-1][1]['revision'], 'v0.4')
        o.values['MODEL'] = URL + '/tree/' + T.C1                   # a commit model-loader's revision is not
        self.ml.catalog['glm-x'][T.C1] = (self.rel, T.C2)
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertIn(f'is commit {T.C2}', err)

    def test_model_loader_down_is_named(self):
        self.ml.close()
        os.unlink(self.ml.sock)
        o = self.opts()
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertIn('model-loader at unix:', err)
        self.assertIn('is it running?', err)

    def test_the_local_api_token(self):
        self.ml.token = 's3cret'
        ms, v, err = S.resolve_model(self.opts(), log=self.logs.append)
        self.assertIn('MODEL_LOADER_LOCAL_TOKEN is unset', err)
        with mock.patch.dict(os.environ, {'MODEL_LOADER_LOCAL_TOKEN': 'wrong'}):
            ms, v, err = S.resolve_model(self.opts(), log=self.logs.append)
        self.assertIn('MODEL_LOADER_LOCAL_TOKEN is wrong', err)
        with mock.patch.dict(os.environ, {'MODEL_LOADER_LOCAL_TOKEN': 's3cret'}):
            self.resolve()
        # TCP only with a token: model-loader serves no TCP local API without one
        ms, v, err = S.resolve_model(self.opts('--model-loader', '127.0.0.1:9'), log=self.logs.append)
        self.assertIn('a TCP local API needs MODEL_LOADER_LOCAL_TOKEN', err)
        with mock.patch.dict(os.environ, {'MODEL_LOADER_LOCAL_TOKEN': 's3cret'}):
            ms, v, err = S.resolve_model(self.opts('--model-loader', '127.0.0.1:9'), log=self.logs.append)
        self.assertIn('model-loader at 127.0.0.1:9', err)                  # it tried: nothing listens there

    def test_a_revision_outside_the_store_is_refused(self):
        for bad in ('../../etc', '/abs', 'a//b', ''):
            with mock.patch.object(mlsource.Client, 'put', return_value={'state': 'ready', 'revision': bad}):
                ms, v, err = S.resolve_model(self.opts(), log=self.logs.append)
            self.assertIn(f'revision {bad!r}', err)
        ms, v, err = S.resolve_model(self.opts('--model-loader-model', '..'), log=self.logs.append)
        self.assertIn("MODEL_LOADER_MODEL '..'", err)

    def test_the_catalog_name_comes_from_the_catalog(self):
        """The catalog names the release anything; gr8 finds it by the repo, so nobody sets MODEL_LOADER_MODEL."""
        self.ml.catalog = {'glm-5.3-exlr8': {'main': (self.rel, T.C1)}, 'other': {'main': (self.rel, T.C2)}}
        self.ml.repos = {'glm-5.3-exlr8': T.RELEASE.upper(), 'other': 'fakeorg/other'}   # HF repo ids: any case
        o, ms, v = self.resolve()
        self.assertEqual(ms.release.model, 'glm-5.3-exlr8')
        self.assertEqual(ms.release.dir, os.path.join(self.store, 'models', 'glm-5.3-exlr8', 'main'))
        self.assertEqual(ms.release.id, f'{T.RELEASE}@{T.C1}')

    def test_two_entries_for_the_repo(self):
        self.ml.catalog = {'a': {'v0.4': (self.rel, T.C2)}, 'b': {'main': (self.rel, T.C1)}}
        self.ml.repos = {'a': T.RELEASE, 'b': T.RELEASE}
        o = self.opts()
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertIn('names https://huggingface.co/fakeorg/glm-exlr8 as a, b', err)
        o.values['MODEL'] = URL + '@v0.4'                                # the revision tells them apart
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertEqual((err, ms.release.model, ms.release.revision), ('', 'a', 'v0.4'))

    def test_a_repo_the_catalog_lacks(self):
        self.ml.repos = {NAME: 'fakeorg/something-else'}
        ms, v, err = S.resolve_model(self.opts(), log=self.logs.append)
        self.assertIn("catalog has no entry for https://huggingface.co/fakeorg/glm-exlr8", err)
        self.assertIn('MODEL_LOADER_MODEL', err)
        o, ms, v = self.resolve('--model-loader-model', NAME)             # the name, given, still works
        self.assertEqual(ms.release.model, NAME)

    def test_a_model_loader_without_the_catalog_endpoint(self):
        self.ml.no_catalog = True
        o, ms, v = self.resolve()
        self.assertEqual(ms.release.model, NAME)                          # the repo's name, as before
        self.assertTrue(any('lists no catalog' in m for m in self.logs), self.logs)

    def test_an_unknown_catalog_name_is_named(self):
        o = self.opts('--model-loader-model', 'nope')
        ms, v, err = S.resolve_model(o, log=self.logs.append)
        self.assertIn('no catalog model nope', err)

    def test_it_waits_for_downloading(self):
        self.ml.slow = True
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 1, v)
        self.assertEqual(ms.release.check(4, 1, v), [])
        self.assertTrue(any('downloading' in m for m in self.logs), self.logs)

    def test_the_vision_tower_only_with_image_input(self):
        o, ms, v = self.resolve()
        ms.release.fetch_rank(4, 1, v)
        self.assertNotIn('dense/vision-bf16.safetensors', self.ml.puts[-1][1]['include'])
        o, ms, v = self.resolve('--extra-env', 'GR8_GLM53F_VISION=1')
        self.assertFalse(ms.release.vision)                       # GLM-5.3 has no tower: GLM-5.3-Flash only
        ms.release.vision = True
        ms.release.fetch_rank(4, 1, v)
        self.assertIn('dense/vision-bf16.safetensors', self.ml.puts[-1][1]['include'])
        self.assertEqual(ms.release.check(4, 1, v), [])

    def test_ple_files_included_and_pinned(self):
        ple_dir = os.path.join(self.rel, 'ple')
        os.makedirs(ple_dir, exist_ok=True)
        with open(os.path.join(ple_dir, 'exlr8-ple-L001.bin'), 'wb') as f:
            f.write(b'ple-row-store-bytes')
        o, ms, v = self.resolve()
        self.assertIn('ple/exlr8-ple-L001.bin', ms.release.whole_files(4, 1))
        ms.release.fetch_rank(4, 1, v)
        self.assertIn('ple/exlr8-ple-L001.bin', self.ml.puts[-1][1]['include'])

    def test_drafter_pack_included_and_pinned(self):
        dfl_dir = os.path.join(self.rel, 'drafter')
        os.makedirs(dfl_dir, exist_ok=True)
        with open(os.path.join(dfl_dir, 'dflash.q4_0.pack'), 'wb') as f:
            f.write(b'dflash-pack-bytes')
        o, ms, v = self.resolve()
        self.assertIn('drafter/dflash.q4_0.pack', ms.release.whole_files(4, 1))
        ms.release.fetch_rank(4, 1, v)
        self.assertIn('drafter/dflash.q4_0.pack', self.ml.puts[-1][1]['include'])

    def test_a_layout_requests_its_halves(self):
        o, ms, v = self.resolve()
        g6layout = os.path.join(os.path.dirname(T.hfsource.fetch_ranks().g6load()), 'g6layout')
        t4, p3 = os.path.join(self.d, 't4.json'), os.path.join(self.d, 'p3.json')
        for argv in (['formula', '--members', 'a,b,c,d', '--out', t4],
                     ['plan', '--from', t4, '--members', 'a,b,d', '--out', p3]):
            subprocess.run([g6layout] + argv + ['--widths', v.path], check=True, capture_output=True)
        o, ms, v = self.resolve('--layout', p3, '--variant', 'bit325', tp=3)
        ms.release.fetch_rank(3, 1, v)
        self.assertEqual(ms.release.check(3, 1, v), [])
        inc = set(self.ml.puts[-1][1]['include'])
        self.assertTrue({f'index-slices/tp3/k3/rank{r}.safetensors' for r in range(3)} <= inc)
        for l in T.LAYERS:
            want = T.half_spans(l, lambda p: 3, T.layout_halves(p3, 1, l))
            for name, off, nb in want:
                with open(os.path.join(self.rel, 'experts', name), 'rb') as a, \
                        open(os.path.join(ms.release.v2, name), 'rb') as b:
                    a.seek(off)
                    b.seek(off)
                    self.assertEqual(a.read(nb), b.read(nb), (name, off))

    def test_prepare(self):
        import launch
        argv = ['--no-config', '--peers', PEERS, '--model', URL, '--model-cache', self.store, '--fetch',
                'model-loader', '--work-dir', self.home, '--dflash', '0', '--rank', '2']
        out = subprocess.run([sys.executable, launch.__file__, 'prepare', *argv], capture_output=True, text=True,
                             env={**os.environ, **T.GLM, 'G6LOAD': T.hfsource.fetch_ranks().g6load()})
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn('rank 2 of model', out.stdout)


def free_port():
    import socket
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


@unittest.skipUnless(T.HAVE and os.access(os.environ.get('MODEL_LOADER_BIN', ''), os.X_OK),
                     'set MODEL_LOADER_BIN to a model-loader binary (github.com/kindlingai/model-loader)')
class RealModelLoaderTests(unittest.TestCase):
    """The real model-loader, -mode=both, its catalog's origin a plain HTTP source on localhost serving the release (a
    Hugging Face source always goes to huggingface.co)."""

    def test_boot_from_a_real_model_loader(self):
        t = tempfile.mkdtemp(prefix='gr8mlr-')
        self.addCleanup(shutil.rmtree, t, True)
        rel = os.path.join(t, 'release')
        T.make_release(rel)
        files = []
        for d, _, names in os.walk(rel):
            for n in names:
                p = os.path.join(d, n)
                files.append({'path': os.path.relpath(p, rel), 'size': os.path.getsize(p),
                              'sha256': modelset.sha256_file(p)})
        with open(os.path.join(rel, 'manifest.json'), 'w') as f:
            json.dump({'files': files}, f)
        import http.server
        import functools
        import threading
        log = []

        class H(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a):
                log.append(self.path)

            def send_head(self):
                rng = self.headers.get('Range')
                if not rng:
                    return super().send_head()
                p = self.translate_path(self.path)
                a, b = (int(x) if x else None for x in rng.split('=')[1].split('-'))
                size = os.path.getsize(p)
                b = size - 1 if b is None else min(b, size - 1)
                f = open(p, 'rb')
                f.seek(a)
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {a}-{b}/{size}')
                self.send_header('Content-Length', str(b - a + 1))
                self.end_headers()
                data = f.read(b - a + 1)
                f.close()
                self.wfile.write(data)
                return None

        class _Srv(http.server.ThreadingHTTPServer):
            def server_bind(self):
                http.server.socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]
        srv = _Srv(('127.0.0.1', 0), functools.partial(H, directory=rel))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()) if srv.socket.fileno() >= 0 else None)
        store = os.path.join(t, 'store')
        with open(os.path.join(t, 'catalog.yaml'), 'w') as f:
            f.write(f'models:\n  - name: {NAME}\n    source:\n      type: http\n      url: '
                    f'http://127.0.0.1:{srv.server_address[1]}/\n    revision: main\n'
                    '    segment_sizes:\n      - {path: "experts/*.k?.safetensors", size: 65536}\n')
        sel = os.path.join(t, 'selection.yaml')
        p = subprocess.Popen([os.environ['MODEL_LOADER_BIN'], '-mode=both', f'-catalog={t}/catalog.yaml',
                              f'-selection={sel}', f'-store={store}', f'-listen=127.0.0.1:{free_port()}',
                              '-reconcile-interval=1s'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.terminate)
        sock = os.path.join(store, 'model-loader.sock')
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.1)
        home = os.path.join(t, 'home')
        o = opt.parse(['--no-config', '--peers', PEERS, '--model', URL, '--model-cache', store, '--fetch',
                       'model-loader', '--work-dir', home, '--dflash', '0'], T.GLM)
        opt.validate(o)
        logs = []
        # GET /catalog lists the entry (an http source here, so the name is looked up from the repo only for
        # huggingface ones: the repo's name, NAME, is the catalog's)
        cat = mlsource.Client(f'unix:{sock}').catalog()
        self.assertEqual([(m['name'], m['source']['type']) for m in cat or []], [(NAME, 'http')], cat)
        ms, v, err = S.resolve_model(o, log=logs.append)
        self.assertNotEqual(err, '')                                    # no huggingface entry for the repo
        self.assertIn('catalog has no entry for', err)
        o.values['MODEL_LOADER_MODEL'] = NAME
        ms, v, err = S.resolve_model(o, log=logs.append)
        self.assertEqual(err, '', logs)
        ms.release.fetch_rank(4, 1, v)
        self.assertEqual(ms.release.check(4, 1, v), [])
        T.same_halves(rel, ms.release.v2, 3, 4, 1, lambda p: 3)
        self.assertFalse([x for x in log if 'k2.safetensors' in x])       # bit325 (fixture widths): no K2 bytes from the origin
        # 64 KiB segments: the store holds about the rank's quarter of each width file, not all of it
        k3 = os.path.join(ms.release.v2, 'exlr8-layer-003.k3.safetensors')
        held = os.stat(k3).st_blocks * 512
        self.assertLess(held, 0.6 * os.path.getsize(k3), (held, os.path.getsize(k3)))
        # a second boot with the origin gone reads the store alone
        srv.shutdown()
        srv.server_close()
        ms, v, err = S.resolve_model(o, log=logs.append)
        self.assertEqual(err, '', logs)
        ms.release.fetch_rank(4, 1, v)
        self.assertEqual(ms.release.check(4, 1, v), [])


class P2pCatalogAndErrorsTests(unittest.TestCase):
    """Peer-to-peer catalog lookup (optional source.type, dual repo+magnet, magnet URI / info-hash matching) and
    clear invalid-request error surfacing when peer-to-peer downloads are disabled. Runs without numpy or g6load."""

    V2_A = 'a' * 64
    V2_B = 'b' * 64
    V1_HEX = '0123456789abcdef0123456789abcdef01234567'
    V1_B32 = base64.b32encode(bytes.fromhex(V1_HEX)).decode()

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='gr8p2p-')
        self.addCleanup(shutil.rmtree, self.d, True)
        self.rel = os.path.join(self.d, 'release')
        os.makedirs(self.rel)
        for name, content in (('config.json', '{}'), ('model.safetensors', 'weights')):
            with open(os.path.join(self.rel, name), 'w') as f:
                f.write(content)
        self.store = os.path.join(self.d, 'store')
        self.work = os.path.join(self.d, 'work')

    def _loader(self, catalog, **kwargs):
        ml = fake_model_loader.FakeModelLoader(self.store, catalog, **kwargs)
        self.addCleanup(ml.close)
        return ml

    def test_optional_source_type_and_dual_repo_magnet_lookup(self):
        mag = f'magnet:?xt=urn:btmh:1220{self.V2_A}'
        ml = self._loader(
            {
                'omitted-type': {'main': (self.rel, 'c' * 40)},
                'empty-type': {'main': (self.rel, 'c' * 40)},
                'dual-with-type': {'main': (self.rel, 'c' * 40)},
                'dual-no-type': {'main': (self.rel, 'c' * 40)},
                'http-only': {'main': (self.rel, 'c' * 40)},
            },
            sources={
                'omitted-type': {'repo': 'org/omitted'},
                'empty-type': {'type': '', 'repo': 'org/empty'},
                'dual-with-type': {'type': 'huggingface', 'repo': 'org/dual-typed', 'magnet': mag},
                'dual-no-type': {'repo': 'org/dual-untyped', 'magnet': mag},
                'http-only': {'type': 'http', 'url': 'https://files.example/m'},
            },
        )
        client = mlsource.Client(ml.addr)
        self.assertEqual(mlsource.catalog_name(client, 'ORG/OMITTED', '', 'MODEL_LOADER_MODEL'), 'omitted-type')
        self.assertEqual(mlsource.catalog_name(client, 'org/empty', '', 'MODEL_LOADER_MODEL'), 'empty-type')
        self.assertEqual(mlsource.catalog_name(client, 'org/dual-typed', '', 'MODEL_LOADER_MODEL'), 'dual-with-type')
        self.assertEqual(mlsource.catalog_name(client, 'org/dual-untyped', '', 'MODEL_LOADER_MODEL'), 'dual-no-type')

    def test_magnet_lookup_exact_and_by_pinned_info_hash(self):
        hybrid = f'magnet:?xt=urn:btmh:1220{self.V2_A}&xt.1=urn:btih:{self.V1_HEX}&dn=model-a'
        v2_only = f'magnet:?xt=urn:btmh:1220{self.V2_B}'
        ml = self._loader(
            {
                'p2p-hybrid': {'v1': (self.rel, 'a' * 40)},
                'p2p-v2-a': {'r1': (self.rel, 'b' * 40)},
                'p2p-v2-b': {'r2': (self.rel, 'c' * 40)},
            },
            sources={
                'p2p-hybrid': {'type': 'p2p', 'magnet': hybrid},
                'p2p-v2-a': {'magnet': v2_only},
                'p2p-v2-b': {'type': 'p2p', 'magnet': v2_only},
            },
        )
        client = mlsource.Client(ml.addr)
        # Exact URI match.
        self.assertEqual(mlsource.catalog_name(client, hybrid, '', 'MODEL_LOADER_MODEL'), 'p2p-hybrid')
        # Match by v2 SHA-256 hash with different query params, percent encoding, and uppercase hex.
        alt_v2 = f'magnet:?dn=other&xt=urn%3Abtmh%3A1220{self.V2_A.upper()}&tr=https://tracker.example/announce'
        self.assertEqual(mlsource.catalog_name(client, alt_v2, '', 'MODEL_LOADER_MODEL'), 'p2p-hybrid')
        # Match by v1 SHA-1 hash in base32 against hex in catalog.
        b32_v1 = f'magnet:?xt=urn:btih:{self.V1_B32}'
        self.assertEqual(mlsource.catalog_name(client, b32_v1, '', 'MODEL_LOADER_MODEL'), 'p2p-hybrid')
        # Conflicting hybrid hash does not match.
        conflict = f'magnet:?xt=urn:btmh:1220{self.V2_A}&xt=urn:btih:{"f" * 40}'
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.catalog_name(client, conflict, '', 'MODEL_LOADER_MODEL')
        self.assertIn('catalog has no entry for peer-to-peer source', str(ctx.exception))
        # Multiple entries for the same magnet are disambiguated by revision.
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.catalog_name(client, v2_only, '', 'MODEL_LOADER_MODEL')
        self.assertIn('p2p-v2-a, p2p-v2-b', str(ctx.exception))
        self.assertEqual(mlsource.catalog_name(client, v2_only, 'r2', 'MODEL_LOADER_MODEL'), 'p2p-v2-b')
        # Without GET /catalog, a magnet URI asks the user to set MODEL_LOADER_MODEL.
        ml.no_catalog = True
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.catalog_name(client, hybrid, '', 'MODEL_LOADER_MODEL')
        self.assertIn('MODEL_LOADER_MODEL', str(ctx.exception))

    def test_p2p_disabled_invalid_state_surfaces_clear_error(self):
        mag = f'magnet:?xt=urn:btmh:1220{self.V2_A}'
        ml = self._loader(
            {
                'p2p-only': {'v1': (self.rel, 'a' * 40)},
                'dual-model': {'v1': (self.rel, 'a' * 40)},
            },
            sources={
                'p2p-only': {'type': 'p2p', 'magnet': mag},
                'dual-model': {'type': 'huggingface', 'repo': 'org/dual', 'magnet': mag},
            },
            p2p_disabled=True,
        )
        # Immediate invalid response from PUT /requests/{name}.
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.Release(self.store, ml.addr, 'p2p-only', mag, 'v1', self.work, 'gr8-p2p', log=lambda _: None)
        msg = str(ctx.exception)
        self.assertIn('peer-to-peer downloads are disabled', msg)
        self.assertIn('--no-p2p', msg)
        self.assertNotIn('is invalid:', msg)

        # Deferred invalid response via GET /requests/{name}?wait= (HTTP 422).
        ml.slow = True
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.Release(self.store, ml.addr, 'p2p-only', mag, 'v1', self.work, 'gr8-p2p-wait', log=lambda _: None)
        msg = str(ctx.exception)
        self.assertIn('peer-to-peer downloads are disabled', msg)
        self.assertIn('--no-p2p', msg)

        # Drafter surfaces the same actionable peer-to-peer disabled error.
        ml.slow = False
        with self.assertRaises(modelset.ModelError) as ctx:
            mlsource.Drafter(self.store, ml.addr, 'p2p-only', mag, 'v1', self.work, 'gr8-p2p-drafter',
                             log=lambda _: None)
        self.assertIn('peer-to-peer downloads are disabled', str(ctx.exception))

        # Dual-source model (repo + magnet) still works when peer-to-peer is disabled.
        rel = mlsource.Release(self.store, ml.addr, 'dual-model', 'org/dual', 'v1', self.work, 'gr8-dual',
                               log=lambda _: None)
        self.assertEqual(rel.model, 'dual-model')

        # Missing or empty st['error'] never crashes.
        err = mlsource._invalid_request_error('model-loader x', 'gr8-x', {'state': 'invalid'})
        self.assertIn('unknown error', str(err))


if __name__ == '__main__':
    unittest.main()
