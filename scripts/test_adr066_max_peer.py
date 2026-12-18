import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import adr066_max_peer as peer


class MaxPeerTests(unittest.TestCase):
    def test_mixed_checkpoint_shard_is_not_an_inventory_match(self):
        lock = json.loads(peer.DEFAULT_LOCK.read_bytes())
        files = lock['hub']['unsloth']['files']
        last = max(peer.pinned_pack()['files'])
        files[last.replace('1214', '1017')] = files.pop(last)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'lock.json'
            path.write_text(json.dumps(lock))
            with patch.object(peer, 'DEFAULT_LOCK', path):
                with self.assertRaisesRegex(ValueError, 'mixed B2'):
                    peer.pinned_pack()

    def test_disallow_studio_and_insufficient_recommended_working_set(self):
        pack = peer.pinned_pack()
        host = dict(memory_bytes=128 * 2**30, device='Apple M5 Max', missing_or_wrong_size=[],
                    recommended_working_set=124 * 2**30, max_buffer_length=64 * 2**30)
        # A smaller body isolates every other check from the actual Max refusal.
        with self.assertRaisesRegex(ValueError, 'physical budget'):
            peer.admit(host, pack, 8192, 1)
        pack = dict(files={name: dict(spec, size=spec['size'] * 3 // 4) for name, spec in pack['files'].items()})
        peer.admit(host, pack, 8192, 1)
        for change in (dict(device='Apple M5 Ultra'), dict(memory_bytes=64 * 2**30),
                       dict(missing_or_wrong_size=['shard']), dict(max_buffer_length=32 * 2**30),
                       dict(recommended_working_set=80 * 2**30)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                peer.admit(host | change, pack, 8192, 1)

    def test_max_capacity_refuses_both_controls_and_larger_contexts(self):
        pack = peer.pinned_pack()
        host = dict(device='Apple M5 Max', memory_bytes=128 << 30, max_buffer_length=86586540032,
                    recommended_working_set=115448725504, missing_or_wrong_size=[])
        plan = peer.plan(host, pack)
        self.assertEqual(plan['capacity']['body_headroom_bytes'], -6935596829)
        self.assertEqual(plan['capacity']['physical_headroom_before_cache_bytes'], -14580643204)
        self.assertEqual(peer.kv_payload(8192, 1), 57700352)
        self.assertEqual(peer.kv_payload(32768, 4), 545374208)
        for c in (8192, 32768, 1048576):
            for s in (1, 4):
                with self.subTest(c=c, s=s), self.assertRaisesRegex(ValueError, 'before scratch'):
                    peer.admit(host, pack, c, s)
        # One client fits this synthetic Metal envelope; four must not.
        host['recommended_working_set'] = plan['capacity']['body_file_bytes'] + 200_000_000
        with self.assertRaisesRegex(ValueError, 'physical budget'):
            peer.admit(host, pack, 32768, 1)
        with self.assertRaisesRegex(ValueError, 'recommended working set'):
            peer.admit(host, pack, 32768, 4)

    def test_socket_overlap_is_not_four_active_decoders(self):
        wires = [dict(started_ns=i, send_finished_ns=i+1, finished_ns=100+i) for i in range(4)]

        def snapshot(t, counts):
            rows = [dict(id=i, is_processing=True, n_ctx=8192, speculative=False, n_prompt_tokens_cache=0,
                         id_task=i+4, next_token=[dict(n_decoded=n)]) for i, n in enumerate(counts)]
            return rows, dict(started_ns=t, finished_ns=t+1)

        a = snapshot(10, [1, 2, 3, 4])
        b = snapshot(30, [5, 6, 7, 8])
        self.assertEqual(peer.cohort_wall(wires, [a, b], 8192), 103e-9)
        for bad in [[], [a], [a, snapshot(20, [2, 3, 4, 4])], [a, snapshot(100, [5]*4)]]:
            with self.assertRaisesRegex(ValueError, 'progression'):
                peer.cohort_wall(wires, bad, 8192)
        for update in [dict(n_ctx=4096), dict(id_task=15), dict(speculative=True), dict(n_prompt_tokens_cache=7)]:
            changed = snapshot(50, [7]*4)
            changed[0][1].update(update)
            with self.assertRaises(ValueError):
                peer.cohort_wall(wires, [a, changed], 8192)

    def test_expired_or_foreign_claim(self):
        state = dict(resource=peer.WINDOW, mine=True, state='held', acquisition='winner',
                     owner_session='max', owner_fp='owner', since_millis=15, expires_millis=1015, ttl_secs=1)
        claim = dict(status='posted', schema='vox.room.op/1', type='claim', ok=True, outcome='applied', unagreed=[],
                     room=peer.ROOM, resource=peer.WINDOW, state=state, session='max', entry_hash='winner')
        peer.reserve(claim, 'max', 15)
        for change in [dict(room='other'), dict(state=state | {'owner_fp': ''}),
                       dict(state=state | {'expires_millis': 1115})]:
            with self.assertRaises(ValueError):
                peer.reserve(claim | change, 'max', 15)
        for session, now in [('max', 14), ('max', 1015), ('studio', 21)]:
            with self.assertRaises(ValueError):
                peer.reserve(claim, session, now)
        with self.assertRaises(ValueError):
            peer.reserve(claim | {'unagreed': ['laptop']}, 'max', 21)

    def test_context_fence_and_approval_bind_the_actual_cell(self):
        receipt = dict(identity=dict(binary_sha256='first'), plan=dict(clients=[1, 4]), revision=peer.REVISION)
        claim = dict(entry_hash='owner')
        key = peer.approval_key(receipt, claim, 1, 8192)
        for context in peer.CONTEXTS:
            self.assertLess(peer.prompt_count(context) + peer.OUTPUT, context)
            self.assertEqual(peer.prompt_count(context) + peer.OUTPUT + 1, context)
        self.assertNotEqual(key, peer.approval_key(receipt, claim, 4, 8192))
        self.assertNotEqual(key, peer.approval_key(receipt, claim, 1, 32768))
        self.assertNotEqual(key, peer.approval_key(receipt, dict(entry_hash='new'), 1, 8192))
        receipt['identity']['binary_sha256'] = 'second'
        self.assertNotEqual(key, peer.approval_key(receipt, claim, 1, 8192))

    def test_peer_first_token_is_prefill_not_a_decode_step(self):
        timings = dict(prompt_n=7935, predicted_n=256, cache_n=0, prompt_ms=16000,
                       prompt_per_second=495.9375, predicted_ms=7500, predicted_per_second=34)
        reply = dict(generation_settings=peer.SETTINGS, id_slot=1, truncated=False, stop_type='limit', tokens_evaluated=7935,
                     tokens_predicted=256, tokens=list(range(256)), timings=timings)
        self.assertEqual(peer.observe(reply, 1, 7935)['timings']['predicted_per_second'], 34)
        for change in (dict(id_slot=0), dict(generation_settings=peer.SETTINGS | {'seed': 1}), dict(truncated=True), dict(stop_type='eos'), dict(tokens=[]),
                       dict(timings=timings | {'cache_n': 5}), dict(tokens_evaluated=7936),
                       dict(timings=timings | {'predicted_per_second': 256 / 7.5}),
                       dict(timings=timings | {'prompt_ms': float('nan')})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                peer.observe(reply | change, 1, 7935)

    def test_no_warmup_or_cross_client_pooling(self):
        runs = [[dict(slot=i, timings=dict(prompt_per_second=n+i, predicted_per_second=n-i))
                 for i in range(4)] for n in (10, 120, 105, 90, 115, 100)]
        medians = peer.summarize(runs, 4)
        self.assertEqual([m['prefill_tps'] for m in medians], [105, 106, 107, 108])
        self.assertEqual(medians[3]['decode_tps'], 102)
        with self.assertRaises(ValueError):
            peer.summarize(runs[:-1], 4)
        runs[-1].pop()
        with self.assertRaises(ValueError):
            peer.summarize(runs, 4)


if __name__ == '__main__':
    unittest.main()
