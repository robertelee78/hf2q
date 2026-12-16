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
        peer.admit(host, pack)
        for change in (dict(device='Apple M5 Ultra'), dict(memory_bytes=64 * 2**30),
                       dict(missing_or_wrong_size=['shard']), dict(max_buffer_length=32 * 2**30),
                       dict(recommended_working_set=96 * 2**30)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                peer.admit(host | change, pack)

    def test_expired_or_foreign_claim(self):
        state = dict(resource=peer.WINDOW, mine=True, state='held', acquisition='winner',
                     owner_session='max', since_millis=15, expires_millis=22)
        claim = dict(schema='vox.room.op/1', type='claim', ok=True, outcome='applied', unagreed=[],
                     room='room', resource=peer.WINDOW, state=state, session='max', entry_hash='winner')
        peer.reserve(claim, 'max', 15)
        for session, now in [('max', 14), ('max', 22), ('studio', 21)]:
            with self.assertRaises(ValueError):
                peer.reserve(claim, session, now)
        with self.assertRaises(ValueError):
            peer.reserve(claim | {'unagreed': ['laptop']}, 'max', 21)

    def test_peer_first_token_is_prefill_not_a_decode_step(self):
        timings = dict(prompt_n=7936, predicted_n=256, cache_n=0, prompt_ms=16000,
                       prompt_per_second=496, predicted_ms=7500, predicted_per_second=34)
        reply = dict(id_slot=1, truncated=False, stop_type='limit', tokens_evaluated=7936,
                     tokens_predicted=256, tokens=list(range(256)), timings=timings)
        self.assertEqual(peer.observe(reply, 1, 7936)['timings']['predicted_per_second'], 34)
        for change in (dict(id_slot=0), dict(truncated=True), dict(stop_type='eos'), dict(tokens=[]),
                       dict(timings=timings | {'cache_n': 5}), dict(tokens_evaluated=7935),
                       dict(timings=timings | {'predicted_per_second': 256 / 7.5}),
                       dict(timings=timings | {'prompt_ms': float('nan')})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                peer.observe(reply | change, 1, 7936)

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
