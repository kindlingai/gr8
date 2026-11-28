#!/usr/bin/env python3
"""The supervisor's control port, a head that fails before its checks finish, the engine's environment and build id.
    python3 -m unittest discover -s tools/launch"""
import fcntl
import http.server
import io
import json
import os
import shutil
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handshake as H  # noqa: E402
import models  # noqa: E402
import options as opt  # noqa: E402
import supervisor as S  # noqa: E402
from test_handshake import hello  # noqa: E402
from test_mentat import FakeDaemon, flipped, ring, solved  # noqa: E402
import mentat as M  # noqa: E402

MEMBERS = ['192.0.2.1', '192.0.2.2', '192.0.2.3', '192.0.2.4']    # TEST-NET: never this box's address
GLM = {'GR8_MODEL': 'glm53'}   # the model: a boot names it (no default)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def supervisor(*argv, rank=0, members=MEMBERS):
    home = tempfile.mkdtemp()
    o = opt.parse(['--no-config', '--peers', ','.join(members), '--work-dir', home, '--control-port', str(free_port()),
                   *argv], GLM)
    opt.validate(o)
    s = S.Supervisor(o)
    s.rank, s.members, s.lan, s.rails = rank, members, members[rank], ('192.0.2.101', '192.0.2.201')
    os.makedirs(s.out)
    return s


class RingTests(unittest.TestCase):
    @mock.patch.object(S, 'log')
    def test_a_ring_uses_the_lan_for_its_rails(self, _):
        s = supervisor('--shape', 'ring', '--node-ip', MEMBERS[2])
        with mock.patch.object(S.fabric, 'rails', side_effect=AssertionError('no fabric discovery on a ring')):
            s.rendezvous(4)
        self.assertEqual((s.rank, s.rails), (2, (MEMBERS[2], MEMBERS[2])))


class Tp8Tests(unittest.TestCase):
    """TP=8 on the mesh: the shim and front end pinned off the proxy CPUs as at TP=6, the shim's TP=6 stall timeout, and
    the drafter only with --dflash 1 (PR #139)."""
    M8 = [f'192.0.2.{i}' for i in range(1, 9)]

    def test_tp8_pins_off_the_proxy_cpus(self):
        s = supervisor(members=self.M8)
        with mock.patch.object(S.shutil, 'which', return_value='/usr/bin/taskset'):
            self.assertEqual(s.pin(), ['taskset', '-c', '0-11'])
            self.assertEqual(supervisor().pin(), [])                 # TP=4 unchanged
        with mock.patch.object(S.shutil, 'which', return_value=None):
            self.assertEqual(s.pin(), [])                            # no taskset: unpinned, as at TP=6

    def test_tp8_shim_stall_timeout(self):
        s = supervisor(members=self.M8)
        with mock.patch.object(s, 'spawn', side_effect=ShimTests.Spawned) as spawn:
            with self.assertRaises(ShimTests.Spawned):
                s.start_shim('/work')
        a = spawn.call_args[0][1]
        self.assertEqual(a[a.index('--stall-timeout') + 1], '2400')
        self.assertNotIn('--max-plp-prompt', a)

    def test_max_plp_prompt_reaches_the_shim(self):
        s = supervisor('--max-plp-prompt', '2048')
        with mock.patch.object(s, 'spawn', side_effect=ShimTests.Spawned) as spawn:
            with self.assertRaises(ShimTests.Spawned):
                s.start_shim('/work')
        a = spawn.call_args[0][1]
        self.assertEqual(a[a.index('--max-plp-prompt') + 1], '2048')

    def test_tp8_drafter_needs_dflash_1(self):
        logs = []
        o = opt.parse(['--no-config', '--peers', ','.join(self.M8), '--drafter', 'https://huggingface.co/a/b',
                       '--model-cache', '/c'], GLM)
        opt.validate(o)
        self.assertIsNone(S.drafter_of(o, None, False, logs.append))
        self.assertEqual(logs, ['--drafter at TP=8 is used with --dflash 1 only: MTP only'])


class MentatRingTests(unittest.TestCase):
    """--shape ring with mentat: every box claims the ring, gets the one view the head solved, and derives the same
    ring and its own --ring-devs from it, whatever the cabling."""

    def boot(self, n, cables, broken=(), extra=()):
        view, ids, roots, addr = solved(n, cables, broken=broken)
        agents, lock, holders = {}, threading.Lock(), {}

        def group(_):
            with lock:
                return {'node_id': 'n1', 'peers': {}, 'groups': {'gr8-glm53': {'agents': {
                    k: {f: x for f, x in v.items() if f != 'link'} for k, v in agents.items()}}}}

        def on_link(h, alive, link):
            with lock:
                if alive:
                    agents[h['agent_id']] = {'node_ip': h['node_ip'], 'node_id': f'n{h["node_ip"].rsplit(".", 1)[1]}',
                                             'alive': True, 'machine': h['machine'], 'meta': h['meta'], 'link': link}
                elif agents[h['agent_id']]['link'] is link:
                    agents[h['agent_id']]['alive'] = False

        def claim(h, link):
            # the head: a claim solves once, and every later holder gets that view
            with lock:
                if h['shape']['sets'][0]['layout'] == 'any':
                    return {'t': 'claim_ok', 'view': {'sets': {'ring': []}, 'links': view['links']}}
                if broken:
                    return {'t': 'err', 'code': 'unsolvable_claim', 'error': 'set "ring" wants a ring of 3 nodes'}
                holders.setdefault(h['name'], []).append(link)
                return {'t': 'claim_ok', 'name': h['name'], 'generation': 1, 'head_node_id': 'n1', 'view': view}
        daemons = [FakeDaemon(group=group, local=lambda i=i: {'node_ip': f'10.0.0.{i + 1}', 'addr_tags': {}},
                              on_link=on_link, claim=claim) for i in range(n)]
        # the devices: port p of box i at root k is f{p}r{k}
        devs = [{a: (f'f{k[1]}r{k[2]}', k[2]) for k, a in addr.items() if k[0] == i} for i in range(n)]
        sups, res = [], [None] * n
        elect = M.elect
        try:
            with mock.patch.object(S, 'log'), \
                    mock.patch.object(S.fabric, 'ring_ports', lambda: devs[int(threading.current_thread().name)]), \
                    mock.patch.object(S.mentat, 'elect', lambda *a, **k: elect(*a, **{**k, 'hold_s': 0.2,
                                                                                    'ring_settle': 1.0})):
                for i in range(n):
                    o = opt.parse(['--no-config', '--mentat', f'127.0.0.1:{daemons[i].port}', '--tp', str(n),
                                   '--shape', 'ring', '--work-dir', tempfile.mkdtemp(), '--join-timeout', '30',
                                   *extra], GLM)
                    opt.validate(o)
                    s = S.Supervisor(o)
                    sups.append(s)

                def run(i):
                    try:
                        sups[i].rendezvous(n)
                        res[i] = 'ok'
                    except S.Stop as e:
                        res[i] = e
                ts = [threading.Thread(target=run, args=(i,), name=str(i)) for i in range(n)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(60)
                self.holding = [s.claim_link.sock is not None for s in sups]
                for s in sups:
                    s.release_claim()
                self.released = [s.claim_link.sock is None for s in sups]
        finally:
            for s in sups:
                if s.agent:
                    s.agent.stop()
            for d in daemons:
                d.close()
        return sups, res

    def test_three_and_four_boxes_on_any_cabling(self):
        for n, order in ((3, [0, 2, 1]), (4, [0, 2, 1, 3])):
            for cables in (ring(order), flipped(order)):
                with self.subTest(n=n, cables=cables):
                    sups, res = self.boot(n, cables)
                    self.assertEqual(res, ['ok'] * n)
                    self.assertEqual(self.holding, [True] * n)      # each box holds the claim until the handshake
                    self.assertEqual(self.released, [True] * n)
                    self.assertEqual(len({tuple(s.members) for s in sups}), 1)
                    self.assertEqual(len({s.ring for s in sups}), 1)     # the handshake compares it
                    self.assertIn(f' claim=gr8-glm53-ring{n}@n1:1', sups[0].ring)
                    self.assertEqual(sups[0].members[0], '10.0.0.1')
                    by_rank = sorted(sups, key=lambda s: s.rank)
                    for s in by_rank:
                        mine = s.ring_devs.split(',')
                        self.assertEqual(s.rails, (s.lan, s.lan))
                        # direct-next and direct-prev are root 1 of two different ports; the relay (TP=4) root 0 of
                        # the same ports, and at TP=3, which opens no relay, the direct devices again
                        self.assertEqual((mine[1][-2:], mine[3][-2:]), ('r1', 'r1'))
                        self.assertNotEqual(mine[1][:2], mine[3][:2])
                        relay = ('r0', 'r0') if n == 4 else ('r1', 'r1')
                        self.assertEqual((mine[0][-2:], mine[2][-2:]), relay)
                        self.assertEqual((mine[0][:2], mine[2][:2]), (mine[1][:2], mine[3][:2]))
                        c, _, _ = opt.canonical(s.o, opt.engine_plan(s.o), None, ring=s.ring)
                        self.assertEqual(c['ring'], by_rank[0].ring)

    def test_the_engine_gets_the_found_devices_and_an_explicit_list_wins(self):
        sups, res = self.boot(3, flipped([0, 1, 2]))
        self.assertEqual(res, ['ok'] * 3)
        s = sups[0]
        self.assertEqual(s.ring_devs, 'f1r1,f1r1,f0r1,f0r1')       # its next box is on its f1 cable; TP=3: no relay
        self.assertEqual(s.ring_args(), ['--ring', '--ring-devs', 'f1r1,f1r1,f0r1,f0r1'])
        sups, res = self.boot(4, flipped([0, 1, 2, 3]))
        self.assertEqual(res, ['ok'] * 4)
        self.assertEqual(sups[0].ring_devs, 'f1r0,f1r1,f0r0,f0r1')
        sups, res = self.boot(3, flipped([0, 1, 2]), extra=('--ring-devs', 'a,b,c,d'))
        self.assertEqual(res, ['ok'] * 3)
        self.assertIsNone(sups[0].ring_devs)
        self.assertEqual(sups[0].ring_args(), ['--ring', '--ring-devs', 'a,b,c,d'])
        # --peers: the engine's default devices, as before
        self.assertEqual(supervisor('--shape', 'ring').ring_args(), ['--ring'])
        self.assertEqual(supervisor().ring_args(), [])

    def test_the_handshake_lets_the_claim_go_whatever_its_verdict(self):
        for verdict in ({'t': 'ok'}, RuntimeError('head gone')):
            for rank in (0, 1):
                with self.subTest(verdict=verdict, rank=rank):
                    s = supervisor('--shape', 'ring', rank=rank)
                    s.claim_link = mock.Mock()
                    which = 'handshake_head' if rank == 0 else 'handshake_worker'
                    effect = {'side_effect': verdict} if isinstance(verdict, Exception) else {'return_value': verdict}
                    with mock.patch.object(s, which, **effect):
                        if isinstance(verdict, Exception):
                            with self.assertRaises(RuntimeError):
                                s.handshake({})
                        else:
                            self.assertEqual(s.handshake({}), verdict)
                    s.claim_link.close.assert_called_once_with()

    def test_a_broken_cable_stops_every_box(self):
        sups, res = self.boot(3, ring([0, 1, 2]), broken={2})
        for e in res:
            self.assertIsInstance(e, S.Stop)
            self.assertEqual(e.code, 4)
            self.assertIn('no cable works between 10.0.0.1 and 10.0.0.3', str(e))


class ControlPortTests(unittest.TestCase):
    @mock.patch.object(S, 'log')
    def test_early_serving_is_applied_when_the_worker_starts_loading(self, logged):
        s = supervisor(rank=1)
        self.addCleanup(shutil.rmtree, s.home)
        s.locked = True
        s.set_state('handshake')
        msg = {'t': 'serving', 'url': '<api>', 'epoch': 8}
        self.assertEqual(s.on_rpc(msg, MEMBERS[0]), {'t': 'ok'})
        self.assertEqual(s.state, 'handshake')
        logged.assert_not_called()
        s.hs = {'epoch': 8}
        s.set_state('loading')
        self.assertEqual(s.state, 'serving')
        with open(os.path.join(s.out, 'gr8.state')) as f:
            self.assertEqual(json.load(f)['state'], 'serving')
        logged.assert_called_once_with('the head serves <api>')
        s.on_rpc(msg, MEMBERS[0])
        logged.assert_called_once_with('the head serves <api>')

    @mock.patch.object(S, 'log')
    def test_serving_received_while_loading_still_applies_immediately(self, logged):
        s = supervisor(rank=1)
        self.addCleanup(shutil.rmtree, s.home)
        s.hs = {'epoch': 8}
        s.set_state('loading')
        self.assertEqual(s.on_rpc({'t': 'serving', 'url': '<api>', 'epoch': 8}, MEMBERS[0]), {'t': 'ok'})
        self.assertEqual(s.state, 'serving')
        logged.assert_called_once_with('the head serves <api>')

    @mock.patch.object(S, 'log')
    def test_old_serving_cannot_publish_readiness_for_a_new_boot(self, logged):
        s = supervisor(rank=1)
        self.addCleanup(shutil.rmtree, s.home)
        s.locked = True
        s.set_state('preparing')
        old = {'t': 'serving', 'url': '<old-api>', 'epoch': 7}
        s.on_rpc(old, MEMBERS[0])
        s.on_rpc({'t': 'down', 'epoch': 7}, MEMBERS[0])
        self.assertFalse(s.stop_ev.is_set())
        s.hs = {'epoch': 8}
        s.set_state('loading')
        self.assertEqual(s.state, 'loading')
        s.on_rpc(old, MEMBERS[0])
        s.on_rpc({'t': 'serving', 'url': '<unscoped-api>'}, MEMBERS[0])
        self.assertEqual(s.state, 'loading')
        with open(os.path.join(s.out, 'gr8.state')) as f:
            self.assertEqual(json.load(f)['state'], 'loading')
        logged.assert_not_called()
        s.on_rpc({'t': 'serving', 'url': '<new-api>', 'epoch': 8}, MEMBERS[0])
        self.assertEqual(s.state, 'serving')
        logged.assert_called_once_with('the head serves <new-api>')

    @mock.patch.object(S, 'log')
    def test_matching_early_serving_survives_an_old_retry_before_verdict(self, logged):
        s = supervisor(rank=1)
        self.addCleanup(shutil.rmtree, s.home)
        s.set_state('handshake')
        s.on_rpc({'t': 'serving', 'url': '<new-api>', 'epoch': 8}, MEMBERS[0])
        s.on_rpc({'t': 'serving', 'url': '<old-api>', 'epoch': 7}, MEMBERS[0])
        s.hs = {'epoch': 8}
        s.set_state('loading')
        self.assertEqual(s.state, 'serving')
        logged.assert_called_once_with('the head serves <new-api>')

    @mock.patch.object(S, 'log')
    def test_requests_from_non_members_are_ignored(self, logged):
        s = supervisor(rank=1)
        for t in ('down', 'abort', 'serving', 'hello', 'verdict', 'status', 'logs'):
            r = s.on_rpc({'t': t}, '192.0.2.99')
            self.assertEqual(r['t'], 'error', t)
            self.assertIn('not a member', r['error'])
        self.assertFalse(s.stop_ev.is_set())
        self.assertIn("ignored 'down' from 192.0.2.99", logged.call_args_list[0][0][0])
        self.assertEqual(s.on_rpc({'t': 'ping'}, '192.0.2.99')['t'], 'pong')      # the head's rail check
        self.assertEqual(s.on_rpc({'t': 'down'}, '192.0.2.4'), {'t': 'ok'})
        self.assertTrue(s.stop_ev.is_set())

    def test_a_stopping_head_asks_a_new_hello_to_wait(self):
        s = supervisor()
        s.head = H.Head(hello(0, members=MEMBERS, lan=MEMBERS[0]))
        s.head.decide({'t': 'ok', 'epoch': 7})
        s.head_ready.set()
        h = hello(2, members=MEMBERS, lan=MEMBERS[2])
        self.assertEqual(s.on_rpc(h, MEMBERS[2])['field'], 'booted')      # serving: refused
        s.request_stop('rank 1 failed', all_boxes=True)
        self.assertEqual(s.on_rpc(h, MEMBERS[2])['t'], 'retry')           # stopping: wait for the next boot

    def test_a_down_for_another_boot_is_ignored(self):
        s = supervisor(rank=1)
        s.hs = {'epoch': 8}
        self.assertEqual(s.on_rpc({'t': 'down', 'epoch': 7, 'failed': True}, MEMBERS[0])['detail'], 'not this boot')
        self.assertFalse(s.stop_ev.is_set())
        s.on_rpc({'t': 'down', 'epoch': 8, 'failed': True}, MEMBERS[0])
        self.assertTrue(s.stop_ev.is_set() and s.stop_failed)

    def test_a_workers_and_a_heads_own_rails_count(self):
        s = supervisor()
        s.head = H.Head(hello(0, members=MEMBERS, lan=MEMBERS[0]))
        s.head.have[2] = hello(2, rails=['192.0.2.103', '192.0.2.203'])
        self.assertTrue(s.allowed('192.0.2.203'))
        self.assertTrue(s.allowed('127.0.0.1'))       # this box: the command line on the same box
        self.assertFalse(s.allowed('192.0.2.77'))

    def test_the_heads_election_decides_every_ranks_rails(self):
        s = supervisor()
        s.elected = [(f'10.1.0.{r}', f'10.2.0.{r}') for r in range(1, 5)]
        s.rails, s.tmpl, s.digest, s.model_id, s.variant = s.elected[0], {'knobs': {}}, 'd', 'm', mock.Mock()
        head = mock.Mock(verdict=None)
        # rank 3's own table was half-probed during its boot, and it proposes the direct cable
        head.have = {r: hello(r, lan=MEMBERS[r], rails=list(s.elected[r])) for r in range(4)}
        head.have[3]['rails'] = ['10.110.0.1', '10.111.0.1']
        head.wait_all.return_value = True
        head.decide.side_effect = lambda v: setattr(head, 'verdict', v)
        with mock.patch.object(S.handshake, 'Head', return_value=head), \
                mock.patch.object(s, 'rail_check', return_value='') as checked, mock.patch.object(S, 'log') as logged:
            v = s.handshake_head(hello(0, lan=MEMBERS[0]))
        self.assertEqual((v['ips'], v['ips2']), ([r[0] for r in s.elected], [r[1] for r in s.elected]))
        checked.assert_called_once_with(s.elected)
        self.assertIn('head: rank 3 proposed rails 10.110.0.1 10.111.0.1; using 10.1.0.4 10.2.0.4',
                      [c[0][0] for c in logged.call_args_list])
        # a failed rail check names the rails the head chose, as its detail does
        head.verdict = None
        with mock.patch.object(S.handshake, 'Head', return_value=head), \
                mock.patch.object(s, 'rail_check', return_value='rank 3 does not answer'), \
                mock.patch.object(S, 'log'), mock.patch.object(s, 'linger'):
            v = s.handshake_head(hello(0, lan=MEMBERS[0]))
        self.assertEqual(v['field'], 'fabric')
        self.assertIn('10.1.0.4,10.2.0.4', v['values'].values())
        self.assertNotIn('10.110.0.1,10.111.0.1', v['values'].values())

    def test_a_refused_head_says_why_before_the_extra_wait(self):
        s = supervisor()
        s.rails, s.tmpl, s.digest, s.model_id, s.variant = ('10.1.0.1', '10.2.0.1'), {'knobs': {}}, 'd', 'm', mock.Mock()
        head = mock.Mock(verdict=None, gave_up=False)
        head.have = {r: hello(r, lan=MEMBERS[r]) for r in range(4)}
        head.wait_all.return_value = True
        head.decide.side_effect = lambda v: setattr(head, 'verdict', v)
        head.untold.return_value = [2, 3]
        lines = []
        with mock.patch.object(S.handshake, 'Head', return_value=head), \
                mock.patch.object(s, 'rail_check', return_value='rank 3 does not answer'), \
                mock.patch.object(S, 'log', side_effect=lines.append), \
                mock.patch.object(s, 'linger', side_effect=lambda: lines.append('LINGER')), \
                mock.patch.dict(os.environ, {'GR8_REFUSAL_LINGER': '15'}), \
                mock.patch.object(S, 'opt_timeout', return_value=600.0):
            v = s.handshake_head(hello(0, lan=MEMBERS[0]))
        self.assertEqual(v['field'], 'fabric')
        i = lines.index('LINGER')
        self.assertTrue(lines[i - 2].startswith('handshake refused: fabric'), lines)
        self.assertEqual(lines[i - 1], 'head: answering late hellos with the refusal for 15 s, then up to 600 s more '
                                       'until ranks 2, 3 have it')
        self.assertTrue(s.refusal_logged)
        # no extra wait to announce: every rank has it, the head gave up on one, or JOIN_TIMEOUT is 0
        for untold, gave_up, more in (([], False, 600.0), ([3], True, 600.0), ([3], False, 0.0)):
            head.untold.return_value, head.gave_up = untold, gave_up
            with mock.patch.object(S, 'opt_timeout', return_value=more):
                self.assertEqual(s.linger_plan(), 'head: answering late hellos with the refusal for 15 s')
        # a head stopped while it waits for hellos (down, Ctrl-C) says so and announces no wait: linger() returns at once
        head.verdict, head.wait_all.return_value, head.untold.return_value, head.gave_up = None, False, [1, 2, 3], False
        s.stop_ev.set()
        s.stop_why, s.refusal_logged, lines[:] = 'SIGTERM', False, []
        with mock.patch.object(S.handshake, 'Head', return_value=head), mock.patch.object(S, 'log', side_effect=lines.append), \
                mock.patch.object(s, 'linger', side_effect=lambda: lines.append('LINGER')):
            v = s.handshake_head(hello(0, lan=MEMBERS[0]))
        self.assertEqual(v['field'], 'stopped')
        self.assertTrue(any(x.startswith('handshake refused: stopped: SIGTERM') for x in lines), lines)
        self.assertFalse([x for x in lines if x.startswith('head: answering')], lines)

    def test_hello_before_the_head_is_ready(self):
        s = supervisor()
        s.state = 'preparing'
        self.assertEqual(s.on_rpc({'t': 'hello'}, MEMBERS[2]),
                         {'t': 'retry', 'detail': 'the head has not finished its checks'})
        w = supervisor(rank=2)
        r = w.on_rpc({'t': 'hello'}, MEMBERS[1])
        self.assertEqual((r['t'], r['detail']), ('refused', '192.0.2.3 is rank 2, not the head'))

    def test_a_head_that_fails_before_its_checks_finish_tells_waiting_workers(self):
        s = supervisor(members=['127.0.0.1', '127.0.0.2', '127.0.0.3', '127.0.0.4'])
        s.locked = True
        s.state = 'preparing'
        s.serve(['127.0.0.1'])
        got = {}
        h = hello(3, lan='127.0.0.1')
        t = threading.Thread(target=lambda: got.update(v=H.send_hello('127.0.0.1', s.port, h, None, 20,
                                                                        lambda m: None, poll_s=0.05)))
        t.start()
        time.sleep(0.5)                       # the worker hears `retry` meanwhile
        self.assertNotIn('v', got)
        with mock.patch.dict(os.environ, {'GR8_REFUSAL_LINGER': '3'}):
            threading.Thread(target=s.shutdown, args=(1, 'model: /m: no such directory')).start()
            t.join(20)
        self.assertEqual(got['v']['field'], 'head')
        self.assertEqual(got['v']['detail'], 'the head stopped: model: /m: no such directory')


class ShimTests(unittest.TestCase):
    class Spawned(Exception):
        pass

    def shim_argv(self, *argv):
        s = supervisor(*argv)
        with mock.patch.object(s, 'spawn', side_effect=self.Spawned) as spawn:
            with self.assertRaises(self.Spawned):         # the argv is all this tests: stop before the shim's socket wait
                s.start_shim('/work')
        return spawn.call_args[0][1]

    def test_ds41_starts_the_shim_with_its_own_identity(self):
        a = self.shim_argv('--gr8-model', 'ds41')
        self.assertEqual((a[a.index('--model-name') + 1], a[a.index('--vocab-size') + 1], a[a.index('--eos-ids') + 1]),
                         ('deepseek-v4.1-flash', '129280', '1'))
        self.assertEqual(a[a.index('--capacity-slots') + 1], a[a.index('--sessions') + 1])

    def test_the_shim_divides_the_ds41_pool_by_the_engines_sessions(self):
        # the engine's default is 5 sessions (scripts/engine_args.sh); a shim told 8 capped a request at 5 x 262144 // 8 - 10
        for argv, want in ((('--gr8-model', 'ds41'), '5'), (('--gr8-model', 'ds41', '--sess', '3'), '3')):
            a = self.shim_argv(*argv)
            self.assertEqual((a[a.index('--sessions') + 1], a[a.index('--capacity-slots') + 1]), (want, want))

    def test_the_glm_shim_reports_the_engines_sessions(self):
        s = supervisor()
        with mock.patch.object(s, 'spawn', side_effect=self.Spawned) as spawn:
            with self.assertRaises(self.Spawned):
                s.start_shim('/work')
        a = spawn.call_args[0][1]
        self.assertEqual(a[a.index('--sessions') + 1], opt.engine_plan(s.o)['knobs']['SESS'])

    def test_the_flash_shim_reports_its_sessions_by_tp(self):
        # GLM-5.3-Flash runs 8, 4 or 1 sessions at TP 4, 3 or 2 (scripts/engine_args.sh); its pool is shared, so no slots
        for tp, want in ((4, '8'), (3, '4'), (2, '1')):
            s = supervisor('--gr8-model', 'glm53f', '--tp', str(tp), members=MEMBERS[:tp])
            with mock.patch.object(s, 'spawn', side_effect=self.Spawned) as spawn:
                with self.assertRaises(self.Spawned):
                    s.start_shim('/work')
            a = spawn.call_args[0][1]
            self.assertEqual(a[a.index('--sessions') + 1], want)
            self.assertNotIn('--capacity-slots', a)

    def test_the_shim_takes_max_model_len(self):
        # #339: MAX_MODEL_LEN caps a request apart from CAP; unset, the model's max positions (the shim then takes the
        # smaller of that and the pool's room)
        a = self.shim_argv('--gr8-model', 'glm53f')
        self.assertEqual(a[a.index('--max-model-len') + 1], '1048576')
        a = self.shim_argv('--gr8-model', 'glm53f', '--cap', '1048640', '--max-model-len', '262144')
        self.assertEqual(a[a.index('--max-model-len') + 1], '262144')

    def test_the_shim_holds_one_request_to_cap(self):
        # GR8_CAP_TOTAL may make the pool larger than --cap; the engine fails its epoch on a longer request
        a = self.shim_argv('--gr8-model', 'glm53f', '--cap', '131100')
        self.assertEqual(a[a.index('--cap-rows') + 1], '131072')
        self.assertNotIn('--cap-rows', self.shim_argv('--gr8-model', 'glm53f'))
        self.assertNotIn('--cap-rows', self.shim_argv('--gr8-model', 'ds41', '--cap', '262144'))

    def test_the_ds41_identity_is_the_engines_own(self):
        geom = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'engine', 'model_geom_ds41.h')).read()
        vocab = int(re.search(r'constexpr int VOCAB = (\d+);', geom).group(1))
        eos = int(re.search(r'TOK_EOS = (\d+)', geom).group(1))
        self.assertEqual((models.DS41.vocab, models.DS41.eos_ids), (vocab, (eos,)))

    def test_glm_starts_the_shim_on_its_own_defaults(self):
        a = self.shim_argv()
        for k in ('--model-name', '--vocab-size', '--eos-ids'):
            self.assertNotIn(k, a)
        self.assertNotIn('--capacity-slots', a)


class FrontTests(unittest.TestCase):
    def front_argv(self, *argv):
        s = supervisor(*argv)
        s.ms = mock.Mock(tokenizer='/t')
        with mock.patch.object(s, 'spawn') as spawn, mock.patch.object(S.os, 'access', return_value=True):
            s.start_front({'knobs': {'SHARE_LIMIT': '65536'}})
        return spawn.call_args[0][1]

    def test_the_front_end_gets_the_default_max_tokens_or_else_the_share_limit(self):
        a = self.front_argv()
        self.assertNotIn('--default-max-tokens', a)
        self.assertEqual(a[a.index('--share-tokens') + 1], '65472')     # a page short of the limit, for the guard rows
        a = self.front_argv('--default-max-tokens', '16384')
        self.assertEqual(a[a.index('--default-max-tokens') + 1], '16384')
        self.assertNotIn('--share-tokens', a)

    def test_the_penalty_defaults_reach_the_front_end_only_when_set(self):
        a = self.front_argv()
        self.assertNotIn('--default-presence-penalty', a)
        self.assertNotIn('--default-frequency-penalty', a)
        a = self.front_argv('--default-presence-penalty', 'thinking=0.5,greedy=0.2,nongreedy=0',
                            '--default-frequency-penalty', '-0.5')
        self.assertEqual(a[a.index('--default-presence-penalty') + 1], 'thinking=0.5,greedy=0.2,nongreedy=0')
        self.assertEqual(a[a.index('--default-frequency-penalty') + 1], '-0.5')

    def test_the_think_end_boost_reaches_the_front_end_when_set(self):
        self.assertNotIn('--default-think-end-boost', self.front_argv())
        a = self.front_argv('--default-think-end-boost', 'start=0.5x,per1k=2,max=10')
        self.assertEqual(a[a.index('--default-think-end-boost') + 1], 'start=0.5x,per1k=2,max=10')

    def test_the_sequence_penalty_reaches_the_front_end_when_set(self):
        self.assertNotIn('--default-sequence-penalty', self.front_argv())
        a = self.front_argv('--default-sequence-penalty', 'thinking=0.8:1.75:4:6,guard=1:2:1:8')
        self.assertEqual(a[a.index('--default-sequence-penalty') + 1], 'thinking=0.8:1.75:4:6,guard=1:2:1:8')

    def test_forced_tool_thinking_rollback_reaches_the_front_end(self):
        for value in (None, '0', '1'):
            args = [] if value is None else ['--forced-tool-thinking', value]
            a = self.front_argv('--gr8-model', 'ds41', *args)
            if value == '1':
                self.assertEqual(a[a.index('--forced-tool-thinking') + 1], '1')
            else:
                self.assertNotIn('--forced-tool-thinking', a)
        a = self.front_argv('--gr8-model', 'ds41', '--default-reasoning-effort', 'none')
        self.assertEqual(a[a.index('--default-reasoning-effort') + 1], 'none')

    def test_the_tool_repeat_guard_reaches_the_front_end_when_on(self):
        a = self.front_argv()
        self.assertNotIn('--tool-repeat-guard', a)
        a = self.front_argv('--tool-repeat-guard', '1')
        self.assertEqual(a[a.index('--tool-repeat-guard') + 1], '1')
        self.assertNotIn('--tool-repeat-guard-repeats', a)   # the defaults stay the front end's own
        a = self.front_argv('--tool-repeat-guard', '1', '--tool-repeat-guard-repeats', '3',
                            '--tool-repeat-guard-temperature', '1', '--tool-repeat-guard-retries', '1')
        self.assertEqual(a[a.index('--tool-repeat-guard-repeats') + 1], '3')
        self.assertEqual(a[a.index('--tool-repeat-guard-temperature') + 1], '1')
        self.assertEqual(a[a.index('--tool-repeat-guard-retries') + 1], '1')

    def test_the_thinking_defaults_reach_the_front_end_only_when_set(self):
        a = self.front_argv()
        self.assertNotIn('--default-reasoning-effort', a)
        self.assertNotIn('--default-thinking-budget', a)
        a = self.front_argv('--default-reasoning-effort', 'low', '--default-thinking-budget', '2048')
        self.assertEqual(a[a.index('--default-reasoning-effort') + 1], 'low')
        self.assertEqual(a[a.index('--default-thinking-budget') + 1], '2048')

    def test_undeclared_tool_calls_reach_the_front_end_only_when_text(self):
        # emit is the front end's default as well as the launcher's
        self.assertNotIn('--undeclared-tool-calls', self.front_argv())
        self.assertNotIn('--undeclared-tool-calls', self.front_argv('--undeclared-tool-calls', 'emit'))
        a = self.front_argv('--undeclared-tool-calls', 'text')
        self.assertEqual(a[a.index('--undeclared-tool-calls') + 1], 'text')

    def test_ds41_runs_the_front_end_in_its_dialect(self):
        a = self.front_argv('--gr8-model', 'ds41', '--allow-thinking-off', '1')
        self.assertEqual(a[a.index('--dialect') + 1], 'ds41')
        self.assertEqual(a[a.index('--served-model-name') + 1], 'deepseek-v4.1-flash')
        self.assertEqual(a[a.index('--default-max-tokens') + 1], '32768')
        self.assertEqual(a[a.index('--default-reasoning-effort') + 1], 'low')
        self.assertNotIn('--allow-thinking-off', a)                  # thinking off is native in the ds41 dialect
        a = self.front_argv('--gr8-model', 'ds41', '--default-reasoning-effort', '100', '--default-max-tokens', '0')
        self.assertEqual(a[a.index('--default-reasoning-effort') + 1], '100')
        self.assertIn('--share-tokens', a)
        a = self.front_argv('--allow-thinking-off', '1')              # GLM: no dialect or name flags, the switch passes
        self.assertNotIn('--dialect', a)
        self.assertNotIn('--served-model-name', a)
        self.assertIn('--allow-thinking-off', a)

    def test_flash_serves_under_its_own_names(self):
        a = self.front_argv('--gr8-model', 'glm53f')
        i = a.index('--served-model-name')
        self.assertEqual(a[i + 1:i + 3], ['glm-5.3-flash', 'glm53f'])
        self.assertNotIn('--dialect', a)

    def test_the_front_end_finds_the_supervisor_for_deep_health(self):
        a = self.front_argv()
        host, port = a[a.index('--supervisor') + 1].rsplit(':', 1)
        self.assertEqual(host, MEMBERS[0])                      # the head's LAN address, where its supervisor listens
        self.assertTrue(port.isdigit())


class MemoryCheckTests(unittest.TestCase):
    def checks(self, mem, *argv):
        s = supervisor(*argv)
        s.model_error = s.fabric_error = None
        s.build = 'x'
        with mock.patch.object(S, 'mem_available_gib', return_value=mem), mock.patch.object(S, 'log'), \
                mock.patch.object(S, 'running_engines', return_value=[]), mock.patch.object(S.os, 'access', return_value=True), \
                mock.patch.object(S.os.path, 'isdir', return_value=True):
            return s.checks()

    def test_ds41_refuses_a_box_under_the_engines_memory_floor(self):
        fails = self.checks(5.0, '--gr8-model', 'ds41')
        self.assertTrue(any('MemAvailable is 5.0 GiB' in f and 'GR8_MEM_MIN' in f for f in fails), fails)
        self.assertEqual([f for f in self.checks(40.0, '--gr8-model', 'ds41') if 'MemAvailable' in f], [])
        self.assertEqual([f for f in self.checks(5.0) if 'MemAvailable' in f], [])    # GLM: a warning only


class StageRelayTests(unittest.TestCase):
    def test_boot_stage_lines_are_picked_out_of_the_engine_stderr_as_they_arrive(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, 'g6m4.r2.err')
        r = S.StageRelay(path)
        self.assertEqual(r.new(), [])                               # no file yet
        with open(path, 'w') as f:
            f.write('# rank 2: host before the weights: MemAvailable 100.0 GiB\n'
                    '# rank 2: boot 3.2 s fabric up\n'
                    '# rank 2: pack 72.10 GB loaded + sha256-checked in 190.2 s (0.38 GB/s)\n'
                    'noise\n# rank 2: boot 200')
        self.assertEqual(r.new(), ['rank 2: boot 3.2 s fabric up',
                                   'rank 2: pack 72.10 GB loaded + sha256-checked in 190.2 s (0.38 GB/s)'])
        with open(path, 'a') as f:
            f.write('.5 s graphs captured\n# rank 2: 1.00 GB -> device image (Rust loader, 8 threads)\n')
        self.assertEqual(r.new(), ['rank 2: boot 200.5 s graphs captured',
                                   'rank 2: 1.00 GB -> device image (Rust loader, 8 threads)'])
        self.assertEqual(r.new(), [])


class EngineTests(unittest.TestCase):
    def test_the_engine_gets_the_plan_and_an_allowlist(self):
        s = supervisor()
        plan = {'env': ['GR8_PF_TILE=64', 'G6_X=a=b'], 'args': []}
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0', 'NVIDIA_TF32_OVERRIDE': '0', 'SECRET_TOKEN': 'x',
                                          'PYTHONPATH': '/p', 'LD_LIBRARY_PATH': '/usr/lib'}):
            env = s.engine_env(plan)
        self.assertEqual((env['GR8_PF_TILE'], env['G6_X'], env['CUDA_VISIBLE_DEVICES']), ('64', 'a=b', '0'))
        self.assertEqual(env['LD_LIBRARY_PATH'], '/usr/lib')                               # no bin/lib: the box's own
        self.assertNotIn('SECRET_TOKEN', env)
        self.assertNotIn('PYTHONPATH', env)

    def test_a_bundled_cublas_is_used_at_every_tp(self):
        for tp in (3, 4):
            s = supervisor('--tp', str(tp), members=MEMBERS[:tp])
            os.makedirs(os.path.join(s.home, 'bin', 'lib'))
            with mock.patch.dict(os.environ, {'LD_LIBRARY_PATH': '/usr/lib'}):
                self.assertEqual(s.engine_env({'env': [], 'args': []})['LD_LIBRARY_PATH'], os.path.join(s.home, 'bin', 'lib'))

    def test_g6_variables_in_the_environment_are_refused_by_name(self):
        o = opt.parse(['--no-config', '--peers', ','.join(MEMBERS)], {**GLM, 'G6_S2_TIMEOUT': '300', 'G6_HOME': '/h',
                                                                      'G6_CLUSTER': '/c', 'G6_NR': '4'})
        with self.assertRaises(opt.OptionError) as e:
            opt.validate(o)
        self.assertIn('G6_S2_TIMEOUT set in the environment', str(e.exception))
        self.assertNotIn('G6_HOME', str(e.exception))   # the old name of GR8_WORK_DIR, an option

    def test_the_build_id_covers_bin_lib(self):
        home = tempfile.mkdtemp()
        self.assertEqual(S.engine_build(home), 'missing')
        os.makedirs(os.path.join(home, 'bin', 'lib'))
        with open(os.path.join(home, 'bin', 'g6m4'), 'w') as f:
            f.write('engine')
        a = S.engine_build(home)
        with open(os.path.join(home, 'bin', 'lib', 'libcublas.so.13'), 'w') as f:
            f.write('one')
        b = S.engine_build(home)
        with open(os.path.join(home, 'bin', 'lib', 'libcublas.so.13'), 'w') as f:
            f.write('two')
        self.assertEqual(len({a, b, S.engine_build(home)}), 3)

    def test_the_kv_format_picks_the_engine(self):
        home = tempfile.mkdtemp()
        os.makedirs(os.path.join(home, 'bin'))
        with open(os.path.join(home, 'bin', 'g6m4'), 'w') as f:
            f.write('fp8')
        o8 = opt.parse(['--no-config', '--peers', '10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4', '--kv-format', 'fp8'], GLM)
        o4 = opt.parse(['--no-config', '--peers', '10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4'], GLM)
        o3 = opt.parse(['--no-config', '--peers', '10.0.0.1,10.0.0.2,10.0.0.3'], GLM)
        self.assertEqual(S.engine_bin(o3), 'g6m4')
        self.assertEqual((S.engine_bin(o8), S.engine_bin(o4)), ('g6m4', 'g6m4-int4'))
        self.assertEqual(S.engine_build(home, S.engine_bin(o4)), 'missing', 'an fp8-only bin/ cannot run int4')
        with open(os.path.join(home, 'bin', 'g6m4-int4'), 'w') as f:
            f.write('int4')
        self.assertNotEqual(S.engine_build(home, 'g6m4-int4'), S.engine_build(home, 'g6m4'))


STUB_KV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stubs', 'kvman-remote')
ENGINE_ARGS = os.path.join(opt.REPO, 'scripts', 'engine_args.sh')
GIB_KIB = 1 << 20


def donor_budget(kib, **env):
    r = subprocess.run(['bash', '-c', '. "$0"; flash_donor_budget "$1"', ENGINE_ARGS, str(kib)],
                       env={'PATH': os.environ['PATH'], **env}, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else 'error: ' + r.stderr.strip()


class DonorTests(unittest.TestCase):
    """A Flash box lends what its serve leaves to a KV node beside it."""

    def test_the_budget_is_memavailable_less_growth_and_reserve_capped_by_the_ask(self):
        w = {'FLASH_KV_GROWTH_GIB': '8', 'KV_MIN_FREE_GB': '10'}
        self.assertEqual(donor_budget(60 * GIB_KIB, FLASH_KV_DONATE_GIB='30', **w), '30')
        self.assertEqual(donor_budget(60 * GIB_KIB, FLASH_KV_DONATE_GIB='50', **w), '42')
        self.assertEqual(donor_budget(int(40.9 * GIB_KIB), FLASH_KV_DONATE_GIB='50', **w), '22')   # whole GiB, down
        self.assertEqual(donor_budget(15 * GIB_KIB, FLASH_KV_DONATE_GIB='50', **w), '0')
        self.assertEqual(donor_budget(60 * GIB_KIB, FLASH_KV_DONATE_GIB='0', **w), '0')
        # the node's floor, 10, when KV_MIN_FREE_GB is not set
        self.assertEqual(donor_budget(51 * GIB_KIB, FLASH_KV_DONATE_GIB='40', FLASH_KV_GROWTH_GIB='8'), '33')
        self.assertTrue(donor_budget('lots', FLASH_KV_DONATE_GIB='30', **w).startswith('error'))

    def flash_plan(self, *argv):
        o = opt.parse(['--no-config', '--gr8-model', 'glm53f', '--tp', '2', *argv], {})
        return opt.engine_plan(o)['knobs']

    def test_the_knobs_are_checked_at_boot(self):
        k = self.flash_plan()
        self.assertEqual((k['FLASH_KV_DONATE_GIB'], k['FLASH_CAP_POLICY']), ('0', 'protected'))
        with self.assertRaisesRegex(opt.OptionError, 'FLASH_KV_GROWTH_GIB'):
            self.flash_plan('--flash-kv-donate-gib', '20', '--flash-kv-group', 'gr8-glm53')
        # the group is the borrowing cluster's, never this serve's by default
        with self.assertRaisesRegex(opt.OptionError, 'FLASH_KV_GROUP'):
            self.flash_plan('--flash-kv-donate-gib', '20', '--flash-kv-growth-gib', '6')
        with self.assertRaisesRegex(opt.OptionError, 'borrow-idle needs FLASH_KV_DONATE_GIB'):
            self.flash_plan('--flash-cap-policy', 'borrow-idle')
        with self.assertRaisesRegex(opt.OptionError, 'want protected'):
            self.flash_plan('--flash-cap-policy', 'lend')
        k = self.flash_plan('--flash-kv-donate-gib', '20', '--flash-kv-growth-gib', '6',
                            '--flash-kv-group', 'gr8-glm53')
        self.assertEqual((k['FLASH_KV_DONATE_GIB'], k['FLASH_KV_GROWTH_GIB'], k['FLASH_KV_GROUP']),
                         ('20', '6', 'gr8-glm53'))

    def test_borrow_idle_puts_the_pool_in_chunks_and_lends_after_the_idle_time(self):
        give = ('--flash-kv-donate-gib', '20', '--flash-kv-growth-gib', '6', '--flash-kv-group', 'gr8-glm53')
        o = opt.parse(['--no-config', '--gr8-model', 'glm53f', '--tp', '2', *give], {})
        self.assertNotIn('GR8_GLM53F_KV_CHUNKS=1', opt.engine_plan(o)['env'])   # protected: the pool as before
        for idle, ms in ((None, '60000'), ('5', '5000')):
            argv = ['--flash-cap-policy', 'borrow-idle'] + (['--flash-kv-idle-s', idle] if idle else [])
            o = opt.parse(['--no-config', '--gr8-model', 'glm53f', '--tp', '2', *give, *argv], {})
            env = opt.engine_plan(o)['env']
            self.assertIn('GR8_GLM53F_KV_CHUNKS=1', env)
            self.assertIn('GR8_GLM53F_KV_LEND_MS=' + ms, env)
        with self.assertRaisesRegex(opt.OptionError, 'FLASH_KV_IDLE_S=0'):
            self.flash_plan(*give, '--flash-cap-policy', 'borrow-idle', '--flash-kv-idle-s', '0')
        # the engine gets this box's ledger
        s = supervisor('--gr8-model', 'glm53f', '--tp', '2', members=MEMBERS[:2])
        env = s.engine_env({'env': [], 'knobs': {'FLASH_CAP_POLICY': 'borrow-idle'}})
        self.assertEqual(env['GR8_GLM53F_KV_LEDGER'], os.path.join(s.home, 'out', 'kv', 'ledger'))
        self.assertNotIn('GR8_GLM53F_KV_LEDGER', s.engine_env({'env': [], 'knobs': {'FLASH_CAP_POLICY': 'protected'}}))

    def donor(self, knobs, model='glm53f', gpu=None):
        flash = model == 'glm53f'
        s = supervisor('--gr8-model', model, '--tp', '2' if flash else '4', members=MEMBERS[:2] if flash else MEMBERS)
        cfg = os.path.join(s.home, 'empty.env')
        open(cfg, 'w').close()
        # no MENTAT here: a PEERS serve's donor must not need a mentat daemon
        env = {'GR8_CLUSTER': cfg, 'KV_BIN': STUB_KV, 'KV_PORT': str(free_port()),
               'KV_BIND': '127.0.0.1', 'KV_MIN_FREE_GB': '0'}
        s.kv_port = int(env['KV_PORT'])
        if gpu is not None:   # what the engine wrote at boot under borrow-idle
            os.makedirs(os.path.join(s.home, 'out', 'kv'), exist_ok=True)
            with open(os.path.join(s.home, 'out', 'kv', 'ledger.gpu'), 'w') as f:
                f.write(f'{gpu}\n')
        with mock.patch.dict(os.environ, env), mock.patch.object(S, 'log') as logged:
            os.environ.pop('MENTAT', None)
            s.donate(knobs)
        return s, ' '.join(str(c.args[0]) for c in logged.call_args_list)

    @unittest.skipUnless(S.ledger_bin(opt.REPO) and sys.platform.startswith('linux'),
                         'needs Linux (/proc/meminfo) and kvman-ledger (cargo build --release in engine)')
    def test_a_flash_box_starts_a_lazy_node_with_a_ledger_and_stops_it(self):
        s, said = self.donor({'FLASH_KV_DONATE_GIB': '1', 'FLASH_KV_GROWTH_GIB': '0', 'FLASH_KV_GROUP': 'gr8-full'})
        try:
            self.assertTrue(s.donor, said)
            st = S.kvnode.read_json(os.path.join(s.home, 'out', 'kv', 'state.json'))
            self.assertEqual(st.get('state'), 'serving', st)
            ledger = os.path.join(s.home, 'out', 'kv', 'ledger')
            argv = S.kvnode.stats('127.0.0.1', s.kv_port)['argv']
            self.assertEqual(argv[argv.index('--gb') + 1], '1')
            self.assertEqual(argv[argv.index('--ledger') + 1], ledger)
            self.assertIn('--lazy-lock', argv)
            # the node joins the borrowing cluster's group, whatever this serve's config says
            with open(f'/proc/{st["pid"]}/cmdline', 'rb') as f:
                sup = f.read().decode().split('\0')
            self.assertEqual(sup[sup.index('--group') + 1], 'gr8-full')
            # this serve finds its boxes by PEERS: the node announces nowhere
            self.assertEqual(sup[sup.index('--mentat') + 1], 'none')
            book = subprocess.run([S.ledger_bin(opt.REPO), ledger, 'show'], capture_output=True, text=True).stdout
            self.assertIn(f'"total":{1 << 30},"gpu":0,"node":{1 << 30}', book)
        finally:
            s.locked = True
            s.shutdown(0, '')
        self.assertFalse(s.donor)
        self.assertFalse(S.kvnode.running(os.path.join(s.home, 'out', 'kv')))

    @unittest.skipUnless(S.ledger_bin(opt.REPO) and sys.platform.startswith('linux'),
                         'needs Linux (/proc/meminfo) and kvman-ledger (cargo build --release in engine)')
    def test_borrow_idle_books_the_gpu_chunks_in_the_ledger(self):
        g = 5 * (1 << 30) + 12345
        s, said = self.donor({'FLASH_KV_DONATE_GIB': '1', 'FLASH_KV_GROWTH_GIB': '0', 'FLASH_KV_GROUP': 'gr8-full',
                              'FLASH_CAP_POLICY': 'borrow-idle'}, gpu=g)
        try:
            self.assertTrue(s.donor, said)
            ledger = os.path.join(s.home, 'out', 'kv', 'ledger')
            book = subprocess.run([S.ledger_bin(opt.REPO), ledger, 'show'], capture_output=True, text=True).stdout
            self.assertIn(f'"total":{(1 << 30) + g},"gpu":{g},"node":{1 << 30}', book)
            argv = S.kvnode.stats('127.0.0.1', s.kv_port)['argv']
            self.assertEqual(argv[argv.index('--gb') + 1], '6')   # the node may grow into the lent chunks
            self.assertIn(f'{g} bytes of GPU KV chunks', said)
        finally:
            s.locked = True
            s.shutdown(0, '')

    def test_no_budget_or_another_model_starts_nothing(self):
        s, said = self.donor({'FLASH_KV_DONATE_GIB': '1', 'FLASH_KV_GROWTH_GIB': '100000'})
        self.assertFalse(s.donor)
        self.assertIn('KV donation: none', said)
        s, said = self.donor({'FLASH_KV_DONATE_GIB': '1', 'FLASH_KV_GROWTH_GIB': '0'}, model='glm53')
        self.assertFalse(s.donor)
        self.assertEqual(said, '')


class PidFileTests(unittest.TestCase):
    """out/g6m4.pid, shim.pid and front.pid outlive their processes; a number taken later is not ours."""
    def pid_file(self, pid, age=0):
        d = tempfile.mkdtemp()
        p = os.path.join(d, 'g6m4.pid')
        with open(p, 'w') as f:
            f.write(f'{pid}\n')
        t = time.time() - age
        os.utime(p, (t, t))
        return p

    def fake_proc(self, pid, started):
        """A /proc where pid started at `started` (seconds since the epoch): btime 1000, 100 ticks a second."""
        proc = tempfile.mkdtemp()
        os.makedirs(os.path.join(proc, str(pid)))
        with open(os.path.join(proc, 'stat'), 'w') as f:
            f.write('cpu  1 2 3\nbtime 1000\nprocesses 5\n')
        ticks = int((started - 1000) * os.sysconf('SC_CLK_TCK'))
        with open(os.path.join(proc, str(pid), 'stat'), 'w') as f:    # a comm with spaces and a ')' in it
            f.write(f'{pid} (a b) c) S ' + ' '.join(['0'] * 18) + f' {ticks} 0 0\n')
        return proc

    def test_started_at_reads_field_22(self):
        proc = self.fake_proc(4242, 5000.5)
        self.assertAlmostEqual(S.started_at(4242, proc), 5000.5, places=1)
        self.assertIsNone(S.started_at(4243, proc))
        self.assertIsNone(S.started_at(4242, os.path.join(proc, 'none')))

    def test_a_process_that_started_after_its_pid_file_is_not_ours(self):
        me = os.getpid()                                      # alive, so only the start time decides
        p = self.pid_file(me, age=3600)
        self.assertIsNone(S.recorded(p, self.fake_proc(me, time.time() - 60)))     # started an hour after the file
        self.assertEqual(S.recorded(p, self.fake_proc(me, time.time() - 7200)), me)  # started before it
        self.assertEqual(S.recorded(p, os.path.join(tempfile.mkdtemp(), 'none')), me)  # no /proc: as before

    def test_a_dead_pid_is_not_recorded(self):
        p = subprocess.Popen([sys.executable, '-c', 'pass'])
        p.wait()
        self.assertIsNone(S.recorded(self.pid_file(p.pid)))

    @unittest.skipUnless(os.path.isfile('/proc/self/stat'), 'needs /proc')
    def test_down_leaves_a_process_that_took_a_stale_number_alone(self):
        home = tempfile.mkdtemp()
        os.makedirs(os.path.join(home, 'out'))
        other = subprocess.Popen(['sleep', '60'])               # not ours: it started after the files below
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        for name in ('g6m4', 'shim', 'front'):
            p = os.path.join(home, 'out', f'{name}.pid')
            with open(p, 'w') as f:
                f.write(f'{other.pid}\n')
            os.utime(p, (time.time() - 3600,) * 2)          # written by a boot before a reboot
        self.assertEqual(S.recorded(os.path.join(home, 'out', 'g6m4.pid')), None)
        self.assertFalse(S.stop_local(home, log=lambda s: None))
        time.sleep(0.2)
        self.assertIsNone(other.poll(), 'stop_local signalled a process that was not ours')

    @unittest.skipUnless(os.path.isfile('/proc/self/stat'), 'needs /proc')
    def test_down_still_stops_our_own_processes(self):
        home = tempfile.mkdtemp()
        os.makedirs(os.path.join(home, 'out'))
        front = subprocess.Popen(['sleep', '60'])
        self.addCleanup(front.kill)
        time.sleep(0.05)
        with open(os.path.join(home, 'out', 'front.pid'), 'w') as f:    # written after it started, as spawn() does
            f.write(f'{front.pid}\n')
        S.stop_local(home, log=lambda s: None)
        self.assertEqual(front.wait(timeout=5), -15)

    def test_another_accounts_process_is_reported_not_raised(self):
        said = []
        with mock.patch.object(S.os, 'kill', side_effect=PermissionError):
            S.signal_pid(4242, 15, 'front', said.append)
        self.assertEqual(said, ['front (pid 4242) belongs to another account: not stopped'])


class EngineLogTests(unittest.TestCase):
    """A restart keeps the earlier boots' engine logs, and an exit names the line that says why."""
    def write(self, d, name, text):
        with open(os.path.join(d, name), 'w') as f:
            f.write(text)

    def test_each_boot_shifts_the_last_three(self):
        out = tempfile.mkdtemp()
        names = ['g6m4.r0.txt', 'g6m4.r0.err']
        S.rotate_logs(out, names)
        self.assertFalse(os.path.exists(os.path.join(out, 'prev1')))    # nothing to keep on a first boot
        for boot in range(5):
            self.write(out, 'g6m4.r0.err', f'boot {boot}\n')
            S.rotate_logs(out, names)
        kept = {}
        for d in sorted(os.listdir(out)):
            with open(os.path.join(out, d, 'g6m4.r0.err')) as f:
                kept[d] = f.read().strip()
        self.assertEqual(kept, {'prev1': 'boot 4', 'prev2': 'boot 3', 'prev3': 'boot 2'})

    def test_the_reason_is_found_behind_later_lines(self):
        d = tempfile.mkdtemp()
        self.write(d, 'e', '# rank 1: exlr8 release 78.49 GB -> device image\n'
                   'g6: GR8_PF_OWN needs the reduce-scatter form (GR8_PF_RS=1)\n' + '# loader thread done\n' * 30)
        reason = S.exit_reason([os.path.join(d, 'e')])
        self.assertEqual(reason, 'g6: GR8_PF_OWN needs the reduce-scatter form (GR8_PF_RS=1)')
        self.assertNotIn(reason, S.tail(os.path.join(d, 'e'), 20))

    def test_stdout_is_read_when_stderr_has_no_reason(self):
        d = tempfile.mkdtemp()
        self.write(d, 'e', '# loading\n')
        self.write(d, 't', "thread 'main' panicked at src/lib.rs:9:5:\nshort read\n")
        self.assertEqual(S.exit_reason([os.path.join(d, 'e'), os.path.join(d, 't'), os.path.join(d, 'none')]),
                         "thread 'main' panicked at src/lib.rs:9:5:")
        self.assertEqual(S.exit_reason([os.path.join(d, 'e')]), '')

    def test_a_failed_weight_check_stops_with_exit_3(self):
        s = supervisor()
        s.engine = mock.Mock(poll=mock.Mock(return_value=3), returncode=3)
        with open(os.path.join(s.out, 'g6m4.r0.err'), 'w') as f:
            f.write('g6: weight check: rank 0: 1 of 2400 chunks of the exlr8 release image differ from the bytes read\n')
        with self.assertRaises(S.Stop) as e:
            s.watch()
        self.assertEqual(e.exception.code, 3)
        with open(os.path.join(s.out, 'g6m4.r0.err'), 'w') as f:
            f.write('g6: GR8_PF_OWN needs the reduce-scatter form (GR8_PF_RS=1)\n')
        with self.assertRaises(S.Stop) as e:
            s.watch()
        self.assertEqual(e.exception.code, 1)

    def test_a_signal_is_named(self):
        self.assertEqual(S.exit_status(2), '2')
        self.assertEqual(S.exit_status(-6), '-6, SIGABRT')
        self.assertEqual(S.exit_status(-9), '-9, SIGKILL: the OOM killer? see dmesg')


class SelfCheckTests(unittest.TestCase):
    """/health?deep: each rank asks its engine for check.<n>.json; the head gathers every rank."""
    def serving(self, rank=0):
        s = supervisor(rank=rank)
        os.makedirs(os.path.join(s.home, 's2'))
        s.state, s.engine = 'serving', mock.Mock(poll=mock.Mock(return_value=None))
        return s

    def answer(self, s, n, body):
        """The engine's side: wait for DIR/check.<n>, then answer it."""
        def run():
            req = os.path.join(s.home, 's2', f'check.{n}')
            while not os.path.exists(req):
                time.sleep(0.01)
            with open(req + '.json', 'w') as f:
                f.write(body)
        threading.Thread(target=run, daemon=True).start()

    def test_a_rank_passes_its_engines_answer_on_in_order(self):
        s = self.serving()
        self.answer(s, 0, '{"rank": 0, "ok": true, "images": []}')
        r = s.local_check(timeout=5)
        self.assertTrue(r['ok'])
        self.assertEqual(r['weights']['images'], [])
        self.answer(s, 1, '{"rank": 0, "ok": false, "images": [{"changed": 3}]}')
        r = s.local_check(timeout=5)
        self.assertFalse(r['ok'])
        self.assertEqual(r['weights']['images'][0]['changed'], 3)

    def test_an_engine_that_is_not_serving_or_silent_fails(self):
        s = supervisor()
        self.assertIn('not serving', s.local_check(timeout=1)['error'])
        s = self.serving()
        self.assertIn('did not answer check.0', s.local_check(timeout=0.3)['error'])

    def test_the_head_gathers_every_rank(self):
        s = self.serving()
        self.answer(s, 0, '{"rank": 0, "ok": true}')
        answers = {1: {'t': 'check', 'rank': 1, 'ok': True}, 2: None, 3: {'t': 'check', 'rank': 3, 'ok': True}}
        with mock.patch.object(s, 'tell', side_effect=lambda r, m, timeout: answers[r]):
            a = s.check_all()
        self.assertFalse(a['ok'])                               # rank 2 did not answer
        self.assertEqual([x.get('ok') for x in a['ranks']], [True, True, False, True])
        self.assertIn('error', supervisor(rank=1).check_all())  # only the head gathers


class HealthTests(unittest.TestCase):
    """./gr8 <model> health: this box alone, exit 0 only while its own supervisor reports serving (and on the head,
    while the API's /health answers 200), so compose and a Kubernetes exec probe can run it on every rank."""
    def setUp(self):
        import launch
        self.L = launch
        self.home = tempfile.mkdtemp()
        self.out = os.path.join(self.home, 'out')
        os.makedirs(self.out)
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def fake_supervisor(self):
        """A process whose command line is a supervisor's (`launch.py supervise`), as health() checks in /proc."""
        # Wait for the child to reach Python before returning: on Linux posix_spawn() (CLONE_VFORK) returns once
        # exec_mmap() releases the old mm, before create_elf_tables() populates /proc/<pid>/cmdline.
        p = subprocess.Popen([sys.executable, '-c', 'import time; print(flush=True); time.sleep(60)',
                              os.path.join(self.home, 'launch.py'), 'supervise'], stdout=subprocess.PIPE)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        try:
            p.stdout.readline()
        finally:
            p.stdout.close()
        return p.pid

    def write(self, state, rank, pid=None, supervisor=True):
        """gr8.state as set_state writes it, and supervisor.pid as run() does."""
        if pid is None:
            pid = self.sup = getattr(self, 'sup', None) or self.fake_supervisor()
        with open(os.path.join(self.out, 'gr8.state'), 'w') as f:
            json.dump({'state': state, 'rank': rank, 'pid': pid, 'time': time.time()}, f)
        if supervisor:
            with open(os.path.join(self.out, 'supervisor.pid'), 'w') as f:
                f.write(f'{pid}\n')

    def api(self, code):
        """A front end whose /health answers `code`; returns its port."""
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if code is None:                       # an answer that is not HTTP
                    self.wfile.write(b'garbage\r\n\r\n')
                    return
                self.send_response(code if self.path == '/health' else 404)
                self.end_headers()

            def log_message(self, *_):
                pass
        class _Srv(http.server.ThreadingHTTPServer):
            def server_bind(self):
                http.server.socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]
        srv = _Srv(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def run_health(self, *argv):
        """cmd_health through launch.main, as ./gr8 runs it: (exit status, the one line it printed)."""
        with mock.patch('sys.stdout', new_callable=io.StringIO) as so:
            rc = self.L.main(['health', '--no-config', '--work-dir', self.home, *argv])
        return rc, so.getvalue()

    def test_every_state_before_serving_is_not_ready(self):
        for state in ('starting', 'preparing', 'handshake', 'joining', 'loading', 'stopping'):
            self.write(state, 1 if state != 'starting' else None)
            rc, line = self.run_health()
            self.assertEqual(rc, 1, (state, line))
            self.assertIn(state, line)
            self.assertEqual(line.count('\n'), 1, line)

    def test_a_worker_that_serves_is_ready(self):
        self.write('serving', 2)
        rc, line = self.run_health('--port', str(free_port()))     # a worker does not ask any API
        self.assertEqual((rc, line), (0, f'rank 2: serving, supervisor pid {self.sup}\n'))

    def test_the_head_serves_only_while_its_api_answers(self):
        self.write('serving', 0)
        rc, line = self.run_health('--port', str(self.api(200)))
        self.assertEqual(rc, 0, line)
        self.assertIn('API /health 200', line)
        rc, line = self.run_health('--port', str(self.api(503)))
        self.assertEqual(rc, 1, line)
        self.assertIn('answers 503', line)
        port = free_port()
        rc, line = self.run_health('--port', str(port))
        self.assertEqual(rc, 1, line)
        self.assertIn(f'on port {port} answers nothing', line)

    def test_the_head_asks_the_port_the_boot_agreed(self):
        self.write('serving', 0)
        with open(os.path.join(self.out, 'handshake.json'), 'w') as f:
            json.dump({'t': 'ok', 'port': str(self.api(200)), 'rank': 0}, f)
        self.assertEqual(self.run_health('--port', str(free_port()))[0], 0)

    def test_a_failed_or_stopped_boot_is_not_ready(self):
        for state in ('failed: engine exited (-9)', 'stopped'):
            self.write(state, 1)
            rc, line = self.run_health()
            self.assertEqual(rc, 1, line)
            self.assertIn(state, line)

    def test_serving_written_by_a_supervisor_that_is_gone_is_not_ready(self):
        p = subprocess.Popen([sys.executable, '-c', 'pass'])
        p.wait()
        self.write('serving', 1, pid=p.pid)                           # kill -9: no shutdown() rewrote the state
        rc, line = self.run_health()
        self.assertEqual(rc, 1, line)
        self.assertIn('no supervisor runs (last state serving)', line)
        other = self.fake_supervisor()
        self.write('serving', 1, pid=other, supervisor=False)
        with open(os.path.join(self.out, 'supervisor.pid'), 'w') as f:
            f.write(f'{self.fake_supervisor()}\n')                 # another supervisor than the one that wrote it
        self.assertEqual(self.run_health()[0], 1)

    def test_a_live_pid_that_is_not_a_supervisor_is_not_ready(self):
        self.write('serving', 1, pid=os.getpid())                     # pid reuse: the number now runs something else
        rc, line = self.run_health()
        self.assertEqual(rc, 1, line)
        self.assertIn('no supervisor runs', line)

    def test_without_proc_ps_tells_a_supervisor_from_another_process(self):
        """macOS has no /proc: the command line comes from ps."""
        no_proc = os.path.join(self.home, 'no-proc')
        self.assertTrue(self.L.is_supervisor(self.fake_supervisor(), no_proc))
        self.assertFalse(self.L.is_supervisor(os.getpid(), no_proc))

    def test_a_clock_step_after_the_boot_does_not_make_it_unready(self):
        self.write('serving', 1)
        p = os.path.join(self.out, 'supervisor.pid')
        os.utime(p, (time.time() - 3600,) * 2)    # NTP stepped back an hour: the file looks older than the process
        rc, line = self.run_health()
        self.assertEqual(rc, 0, line)

    def test_an_http_proxy_in_the_environment_is_not_used(self):
        """As docker runs it: a new process, with an HTTP_PROXY (docker's daemon proxies) that answers nothing."""
        self.write('serving', 0)
        env = {**os.environ, 'http_proxy': 'http://127.0.0.1:9', 'HTTP_PROXY': 'http://127.0.0.1:9', 'no_proxy': '',
               'NO_PROXY': ''}
        r = subprocess.run([sys.executable, self.L.HERE, 'health', '--no-config', '--work-dir', self.home, '--port',
                            str(self.api(200))], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_an_answer_that_is_not_http_or_a_bad_port_is_one_line_not_a_traceback(self):
        self.write('serving', 0)
        rc, line = self.run_health('--port', str(self.api(None)))
        self.assertEqual((rc, line.count('\n')), (1, 1), line)
        self.assertIn('failed: ', line)
        rc, line = self.run_health('--port', 'eighty')
        self.assertEqual((rc, line.count('\n')), (1, 1), line)

    def test_no_state_is_not_ready(self):
        rc, line = self.run_health()
        self.assertEqual((rc, line), (1, 'this box: not serving, no supervisor runs (last state none)\n'))

    def test_bad_options_exit_1_not_docker_reserved_2(self):
        rc, line = self.run_health('--no-such-option', 'x')
        self.assertEqual(rc, 1)
        self.assertIn('unknown option --no-such-option', line)

    def test_it_takes_no_supervisor_lock(self):
        self.write('serving', 1)
        with open(os.path.join(self.out, 'supervisor.lock'), 'w') as lk:   # the supervisor holds it while it runs
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(fcntl, 'flock', side_effect=AssertionError('took the lock')):
                self.assertEqual(self.run_health()[0], 0)
        os.unlink(os.path.join(self.out, 'supervisor.lock'))
        self.assertEqual(self.run_health()[0], 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, 'supervisor.lock')), 'health created the lock file')


class QuitWait(unittest.TestCase):
    """quit_wait: an ssd store with persist=on that keeps sessions gives the engine's quit 120 s (it stores the pool)."""

    def wait(self, **env):
        return S.quit_wait(opt.parse([], environ={'GR8_WORK_DIR': '/tmp/gr8-qw', **env}))

    def test_only_a_persisted_ssd_store_that_keeps_sessions_waits_long(self):
        self.assertEqual(self.wait(), 10)
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G'), 10)
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G,persist=on'), 10)   # keep system: prefixes only
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G,persist=on,keep=sessions'), 120)
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G,persist=on', KV_KEEP='all'), 120)
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G,persist=on,keep=system', KV_KEEP='all'), 10)
        self.assertEqual(self.wait(KV_STORE='ssd:/nvme/kv,size=64G,keep=sessions'), 10)   # not kept across a boot

    def test_down_takes_the_wait_the_supervisor_recorded(self):
        import tempfile
        o = opt.parse([], environ={'GR8_WORK_DIR': '/tmp/gr8-qw'})   # down's own parse sees no store
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(S.recorded_quit_wait(out, o), 10)
            with open(os.path.join(out, 'quit_wait'), 'w') as f:
                f.write('120\n')   # the store was given on the up command line only
            self.assertEqual(S.recorded_quit_wait(out, o), 120)

class DispramTests(unittest.TestCase):
    def test_probe_fail_open_and_opt_out(self):
        s_def = supervisor()
        self.assertEqual(S.probe_dispram(s_def.o, {'DISPRAM_SOCKET': '/tmp/nonexistent-dispram.sock'}), 0)
        s = supervisor('--dispram', '1')
        self.assertEqual(S.probe_dispram(s.o, {'DISPRAM_SOCKET': '/tmp/nonexistent-dispram.sock'}), 0)
        self.assertEqual(S.probe_dispram(supervisor('--dispram', '0').o), 0)
        self.assertEqual(S.probe_dispram(s.o, {'DISPRAM_DISABLE': '1'}), 0)
        with mock.patch.object(S.socket, 'SOCK_SEQPACKET', None, create=True):
            self.assertEqual(S.probe_dispram(s.o, {}), 0)

    @unittest.skipUnless(hasattr(socket, 'SOCK_SEQPACKET'), 'no Unix seqpacket')
    def test_probe_protocol_and_alignment(self):
        s = supervisor('--dispram', '1')
        for free in (2145386496, 2146000000, True, -1, '2048'):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, 's')
                try:
                    listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                except OSError:
                    self.skipTest('Unix seqpacket unsupported')
                with listener:
                    listener.bind(path)
                    listener.listen()
                    requests = []
                    def server():
                        with listener.accept()[0] as c:
                            requests.append(json.loads(c.recv(4096)))
                            c.sendall(json.dumps({'free': free, 'size': 2145386496}).encode())
                    t = threading.Thread(target=server)
                    t.start()
                    self.assertEqual(S.probe_dispram(supervisor().o, {'DISPRAM_SOCKET': path}), 0)
                    self.assertEqual(requests, [])
                    got = S.probe_dispram(s.o, {'DISPRAM_SOCKET': path})
                    t.join(2)
                    self.assertFalse(t.is_alive())
                    self.assertEqual(requests, [{'key': 'kindlingai_1', 'op': 'info'}])
                    self.assertEqual(got, 2145386496 if type(free) is int and free > 0 else 0)

    def test_probe_key_file(self):
        s = supervisor('--dispram', '1')
        with tempfile.TemporaryDirectory() as d:
            key = os.path.join(d, 'key')
            for text, want in [(b'attic_0123456789abcdef01234567\n', 'attic_0123456789abcdef01234567'), (b'', None),
                               (b'two words', None), (b'q"uote', None), (b'x' * 128, None), (b'k' + b' ' * 4096, None)]:
                with open(key, 'wb') as f:
                    f.write(text)
                self.assertEqual(S.dispram_key({'DISPRAM_KEY_FILE': key}), want)
            self.assertEqual(S.dispram_key({}), 'kindlingai_1')
            self.assertIsNone(S.dispram_key({'DISPRAM_KEY_FILE': os.path.join(d, 'missing')}))
            with open(key, 'w') as f:
                f.write(' attic_k \n')
            path = os.path.join(d, 's')
            try:
                listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            except OSError:
                self.skipTest('Unix seqpacket unsupported')
            with listener:
                listener.bind(path)
                listener.listen()
                requests = []
                def server():
                    with listener.accept()[0] as c:
                        requests.append(json.loads(c.recv(4096)))
                        c.sendall(json.dumps({'ok': True, 'size': 2145386496, 'free': 2145386496,
                                              'largest': 2145386496}).encode())
                t = threading.Thread(target=server)
                t.start()
                got = S.probe_dispram(s.o, {'DISPRAM_SOCKET': path, 'DISPRAM_KEY_FILE': key})
                t.join(2)
                self.assertFalse(t.is_alive())
                self.assertEqual(requests, [{'key': 'attic_k', 'op': 'info'}])
                self.assertEqual(got, 2145386496)
            self.assertEqual(S.probe_dispram(s.o, {'DISPRAM_SOCKET': path, 'DISPRAM_KEY_FILE': d + '/missing'}), 0)

    def test_cluster_minimum(self):
        for values, expected in [([2145386496]*4, 2145386496), ([2145386496,2145386496,0,2145386496], 0)]:
            s = supervisor()
            s.tmpl, s.digest, s.model_id, s.variant = {'knobs': {}}, 'd', 'm', mock.Mock()
            head = mock.Mock(verdict=None)
            head.have = {r: hello(r, lan=MEMBERS[r], dispram_bytes=values[r]) for r in range(4)}
            self.assertEqual(len({h['opts_digest'] for h in head.have.values()}), 1)
            head.wait_all.return_value = True
            head.decide.side_effect = lambda v: setattr(head, 'verdict', v)
            with mock.patch.object(S.handshake, 'Head', return_value=head), mock.patch.object(s, 'rail_check', return_value=''):
                self.assertEqual(s.handshake_head(hello(0))['dispram_bytes'], expected)

    def test_engine_opt_out_and_attempt_guard(self):
        s = supervisor()
        with mock.patch.dict(os.environ, {'DISPRAM_DISABLE': '1', 'DISPRAM_SOCKET': '/tmp/test.sock'}):
            env = s.engine_env({'env': [], 'knobs': {}})
            self.assertEqual(env['DISPRAM_DISABLE'], '1')
            self.assertEqual(env['DISPRAM_SOCKET'], '/tmp/test.sock')
        s.dispram_off = True
        env = s.engine_env({'env': ['GR8_DISPRAM_MIN_BYTES=2097152', 'GR8_DISPRAM=1'], 'knobs': {}})
        self.assertEqual(env['GR8_DISPRAM'], '0')
        self.assertNotIn('GR8_DISPRAM_MIN_BYTES', env)
        self.assertEqual(s.on_rpc({'t': 'verdict', 'attempt': 1}, MEMBERS[1])['t'], 'retry')
        s.boot_attempt = 1
        self.assertEqual(s.on_rpc({'t': 'hello', 'attempt': 0}, MEMBERS[1])['field'], 'attempt')
        self.assertEqual(s.on_rpc({'t': 'verdict', 'attempt': 0}, MEMBERS[1])['t'], 'dispram_fallback')
        s.hs = {'epoch': 22}
        self.assertEqual(s.on_rpc({'t': 'dispram_fallback', 'epoch': 21}, MEMBERS[1])['detail'], 'ignored')

    def test_cluster_retry_after_worker_exits_75(self):
        self.cluster_retry_after_worker_exits_75(False)

    def test_slow_worker_verdict_poll_joins_fallback_attempt(self):
        self.cluster_retry_after_worker_exits_75(True)

    def cluster_retry_after_worker_exits_75(self, slow_poll):
        # Real run(), handshakes, RPC attempt checks and watch(); mock only model/GPU boot prerequisites.
        from contextlib import ExitStack
        from types import SimpleNamespace
        ranks = [supervisor('--tp', '4', '--join-timeout', '10', '--kv-format', 'int4', '--dispram', '1', rank=r) for r in range(4)]
        for s in ranks:
            s.o.values['CONTROL_PORT'] = str(ranks[0].port)
            s.port = ranks[0].port
        early_fallback = threading.Event()
        early_receipts = []
        slow_replies = []
        final = threading.Barrier(4, timeout=10)
        plans, errors, fallbacks = {}, [], []
        ms = SimpleNamespace(id='a'*64, source='test', dir='/test-model')
        variant = SimpleNamespace(path='', name='test', sha256='c'*64)
        def tell(s, r, m, timeout=5):
            reply = ranks[r].on_rpc(m, s.lan)
            if r == 3 and m.get('t') == 'dispram_fallback' and not early_fallback.is_set():
                early_receipts.append((dict(ranks[r].hs), m['epoch'] in ranks[r].fallback_by_epoch))
                early_fallback.set()
            return reply
        def worker_handshake(s, h):
            ask = h
            end = time.monotonic() + 10
            while time.monotonic() < end:
                if slow_poll and s.rank == 2 and h['attempt'] == 0 and ask['t'] == 'verdict':
                    if ranks[0].boot_attempt == 0:
                        time.sleep(.005)
                        continue
                v = tell(s, 0, ask)
                if slow_poll and s.rank == 2 and h['attempt'] == 0 and ask['t'] == 'hello' and v['t'] == 'ok':
                    v = {'t': 'wait'}  # Exercise a delayed verdict poll even if the hello completed the quorum.
                if slow_poll and s.rank == 2 and h['attempt'] == 0 and ask['t'] == 'verdict':
                    slow_replies.append(v['t'])
                if v['t'] == 'wait':
                    ask = {'t': 'verdict', 'rank': s.rank, 'attempt': h['attempt']}
                elif v['t'] == 'retry':
                    ask = h
                else:
                    if s.rank == 3 and h['attempt'] == 0 and v['t'] == 'ok':
                        # Hold the verdict before run() assigns hs: the notice must survive this ordering.
                        if not early_fallback.wait(10):
                            raise AssertionError('no fallback before slow worker installs verdict')
                    return v
                time.sleep(.005)
            raise AssertionError('handshake timeout')
        def fake_boot(s):
            p = opt.engine_plan(s.o, dispram_bytes=0 if s.dispram_off else s.hs['dispram_bytes'])
            env = s.engine_env(p)
            plans[s.rank, s.boot_attempt] = (p, env, dict(s.hs))
            s.set_state('loading')
            if s.boot_attempt == 0:
                s.started = True
                if s.rank == 1:
                    path = os.path.join(s.out, 'g6m4.r1.err')
                    with open(path, 'w') as f:
                        f.write('g6: dispram shortfall: live mapped 0 bytes < required 1983905792 bytes\n')
                    s.engine = subprocess.Popen([sys.executable, '-c', 'raise SystemExit(75)'])
                    s.engine.wait(timeout=5)
                end = time.monotonic()+10
                while time.monotonic() < end:
                    try:
                        s.watch()
                    except S.DispramFallback:
                        fallbacks.append(s.rank)
                        raise
                    time.sleep(.005)
                raise AssertionError('fallback not propagated')
            final.wait()
            s.set_state('serving')
        def run(s):
            try:
                s.run()
            except Exception as e:
                errors.append(e)
        with ExitStack() as stack:
            for name, value in [('resolve_model', (ms, variant, '')), ('engine_build', 'b'*64),
                                ('version', 'test'), ('probe_dispram', 2145386496)]:
                stack.enter_context(mock.patch.object(S, name, return_value=value))
            stack.enter_context(mock.patch.object(S.modelset, 'model_id', return_value='a'*64))
            stack.enter_context(mock.patch.object(S, 'stop_local'))
            for s in ranks:
                stack.enter_context(mock.patch.object(s, 'rendezvous'))
                stack.enter_context(mock.patch.object(s, 'serve'))
                stack.enter_context(mock.patch.object(s, 'checks', return_value=[]))
                stack.enter_context(mock.patch.object(s, 'rail_check', return_value=''))
                stack.enter_context(mock.patch.object(s, 'tell', side_effect=lambda r,m,timeout=5,s=s: tell(s,r,m,timeout)))
                stack.enter_context(mock.patch.object(s, 'tell_head', side_effect=lambda m,s=s: tell(s,0,m)))
                if s.rank:
                    stack.enter_context(mock.patch.object(s, 'handshake_worker', side_effect=lambda h,s=s: worker_handshake(s,h)))
                stack.enter_context(mock.patch.object(s, 'boot', side_effect=lambda s=s: fake_boot(s)))
            ts = [threading.Thread(target=run, args=(s,), daemon=True) for s in ranks]
            for t in ts:
                t.start()
            for t in ts:
                t.join(20)
            self.assertFalse(any(t.is_alive() for t in ts))
        self.assertEqual(errors, [])
        self.assertEqual(sorted(fallbacks), [0, 1, 3] if slow_poll else list(range(4)))
        self.assertEqual(slow_replies, ['dispram_fallback'] if slow_poll else [])
        self.assertEqual(early_receipts, [({}, True)])
        for s in ranks:
            second, env1, hs1 = plans[s.rank, 1]
            if slow_poll and s.rank == 2:
                self.assertNotIn((s.rank, 0), plans)
            else:
                first, env0, hs0 = plans[s.rank, 0]
                self.assertEqual(first['knobs']['CAP'], '611328')
                self.assertEqual(env0['GR8_DISPRAM'], '1')
                self.assertEqual(env0['GR8_DISPRAM_MIN_BYTES'], '1983905792')
                self.assertGreater(hs1['epoch'], hs0['epoch'])
            self.assertEqual(second['knobs']['CAP'], '513536')
            self.assertEqual(env1['GR8_DISPRAM'], '0')
            self.assertNotIn('GR8_DISPRAM_MIN_BYTES', env1)
            self.assertEqual(hs1['dispram_bytes'], 0)
            self.assertEqual(s.boot_attempt, 1)
            self.assertEqual(s.state, 'serving')
            s.lock.close()


class Ds41EngramCmapTests(unittest.TestCase):
    """First-boot generation and SHA-256 verification of ds41.engram.cmap in Supervisor."""

    def _make_sup(self, t, extra_env='', front_bin=None, rank=0):
        o = opt.parse(['--no-config', '--work-dir', t, '--peers', '10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4',
                       '--model', t, '--extra-env', extra_env], {'GR8_MODEL': 'ds41'})
        if front_bin is not None:
            o.values['FRONT_BIN'] = front_bin
        s = S.Supervisor(o)
        s.rank = rank
        tok_dir = os.path.join(t, 'release')
        os.makedirs(tok_dir, exist_ok=True)
        with open(os.path.join(tok_dir, 'tokenizer.json'), 'w') as f:
            f.write('{}')
        from types import SimpleNamespace
        s.ms = SimpleNamespace(dir=tok_dir, tokenizer=tok_dir, release=None, drafter=None)
        return s

    def test_engram_cmap_sha256_matches_engine_header(self):
        with open(os.path.join(S.REPO, 'engine', 'engram', 'hash_consts.h')) as f:
            hdr = f.read()
        self.assertIn(f'kCmapSha256 = "{S.engram_cmap_sha256()}"', hdr)
        self.assertEqual(S.engram_cmap_sha256(), S.DS41_ENGRAM_CMAP_SHA256)

    def test_noop_when_engram_off(self):
        with tempfile.TemporaryDirectory() as t:
            s = self._make_sup(t, front_bin='/nonexistent/g6front-rs')
            prefix = os.path.join(t, 'engram', 'ds41')
            s.ensure_engram_cmap({'GR8_DS_ENGRAM': '0', 'GR8_DS_ENGRAM_PREFIX': prefix})
            self.assertFalse(os.path.exists(prefix + '.engram.cmap'))

    def test_existing_valid_cmap_is_reused_without_invoking_front(self):
        with tempfile.TemporaryDirectory() as t:
            s = self._make_sup(t, front_bin='/nonexistent/g6front-rs')
            prefix = os.path.join(t, 'engram', 'ds41')
            os.makedirs(os.path.dirname(prefix), exist_ok=True)
            cmap = prefix + '.engram.cmap'
            data = b'G6ECMAP1valid-test-bytes'
            with open(cmap, 'wb') as f:
                f.write(data)
            want = S.hashlib.sha256(data).hexdigest()
            with mock.patch.object(S, 'engram_cmap_sha256', return_value=want), \
                    mock.patch.object(S.subprocess, 'run') as run_mock:
                s.ensure_engram_cmap({'GR8_DS_ENGRAM': '1', 'GR8_DS_ENGRAM_PREFIX': prefix})
            run_mock.assert_not_called()

    def test_existing_corrupt_cmap_fails_closed_without_overwriting(self):
        with tempfile.TemporaryDirectory() as t:
            s = self._make_sup(t, front_bin='/nonexistent/g6front-rs')
            prefix = os.path.join(t, 'engram', 'ds41')
            os.makedirs(os.path.dirname(prefix), exist_ok=True)
            cmap = prefix + '.engram.cmap'
            with open(cmap, 'wb') as f:
                f.write(b'corrupt')
            with self.assertRaises(S.Stop) as ctx:
                s.ensure_engram_cmap({'GR8_DS_ENGRAM': '1', 'GR8_DS_ENGRAM_PREFIX': prefix})
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn('sha256', str(ctx.exception))
            with open(cmap, 'rb') as f:
                self.assertEqual(f.read(), b'corrupt')

    def test_missing_cmap_is_generated_and_verified(self):
        with tempfile.TemporaryDirectory() as t:
            fake_bytes = b'G6ECMAP1generated-bytes'
            want = S.hashlib.sha256(fake_bytes).hexdigest()
            front = os.path.join(t, 'fake-front')
            with open(front, 'w') as f:
                f.write(f'#!/usr/bin/env python3\n'
                        f'import sys\n'
                        f'assert sys.argv[1] == "engram-cmap", sys.argv\n'
                        f'open(sys.argv[3], "wb").write({fake_bytes!r})\n')
            os.chmod(front, 0o755)
            s = self._make_sup(t, front_bin=front)
            prefix = os.path.join(t, 'nested', 'engram', 'ds41')
            with mock.patch.object(S, 'engram_cmap_sha256', return_value=want):
                s.ensure_engram_cmap({'GR8_DS_ENGRAM': '1', 'GR8_DS_ENGRAM_PREFIX': prefix})
            cmap = prefix + '.engram.cmap'
            self.assertTrue(os.path.isfile(cmap))
            with open(cmap, 'rb') as f:
                self.assertEqual(f.read(), fake_bytes)

    def test_generator_failure_and_bad_digest_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            bad_front = os.path.join(t, 'bad-front')
            with open(bad_front, 'w') as f:
                f.write('#!/bin/sh\necho "bad tokenizer" >&2\nexit 1\n')
            os.chmod(bad_front, 0o755)
            s = self._make_sup(t, front_bin=bad_front)
            prefix = os.path.join(t, 'engram', 'ds41')
            with self.assertRaises(S.Stop) as ctx:
                s.ensure_engram_cmap({'GR8_DS_ENGRAM': '1', 'GR8_DS_ENGRAM_PREFIX': prefix})
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn('bad tokenizer', str(ctx.exception))

            wrong_front = os.path.join(t, 'wrong-front')
            with open(wrong_front, 'w') as f:
                f.write('#!/usr/bin/env python3\nimport sys\nopen(sys.argv[3], "wb").write(b"wrong")\n')
            os.chmod(wrong_front, 0o755)
            s2 = self._make_sup(t, front_bin=wrong_front)
            prefix2 = os.path.join(t, 'engram2', 'ds41')
            with self.assertRaises(S.Stop) as ctx2:
                s2.ensure_engram_cmap({'GR8_DS_ENGRAM': '1', 'GR8_DS_ENGRAM_PREFIX': prefix2})
            self.assertEqual(ctx2.exception.code, 1)
            self.assertIn('sha256', str(ctx2.exception))

    def test_worker_checks_require_front_bin_only_when_cmap_missing(self):
        with tempfile.TemporaryDirectory() as t:
            prefix = os.path.join(t, 'engram', 'ds41')
            extra = f'GR8_DS_ENGRAM=1 GR8_DS_ENGRAM_PREFIX={prefix}'
            s = self._make_sup(t, extra_env=extra, front_bin=os.path.join(t, 'missing-front'), rank=1)
            s.build = 'ok'
            with mock.patch.object(S, 'mem_available_gib', return_value=40.0), \
                    mock.patch.object(S, 'running_engines', return_value=[]), \
                    mock.patch.object(S.os.path, 'isdir', return_value=True), \
                    mock.patch.object(S.modelset, 'check_tokenizer', return_value=[]):
                fails_missing = s.checks(copy=False)
            self.assertTrue(any('engram.cmap' in f for f in fails_missing), fails_missing)

            os.makedirs(os.path.dirname(prefix), exist_ok=True)
            with open(prefix + '.engram.cmap', 'wb') as f:
                f.write(b'present')
            with mock.patch.object(S, 'mem_available_gib', return_value=40.0), \
                    mock.patch.object(S, 'running_engines', return_value=[]), \
                    mock.patch.object(S.os.path, 'isdir', return_value=True), \
                    mock.patch.object(S.modelset, 'check_tokenizer', return_value=[]):
                fails_present = s.checks(copy=False)
            self.assertFalse(any('engram.cmap' in f for f in fails_present), fails_present)


if __name__ == '__main__':
    unittest.main()
