"""Regression cases for speculative position tracking and distribution checks."""
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from adr066_replay.served_ledger import HEADER, VOCAB, primer, reconstruct, semantic, unpack
from adr066_replay.served_quality import score


class ServedReplay(unittest.TestCase):
    def test_slice_requires_the_bound_donor_and_full_rebuild_window(self):
        def block(kind, at, ids, tail=0):
            n = len(ids)
            scores = int(kind == 0)
            return (HEADER.pack(0x31433747, kind, at, n, tail, scores, VOCAB)
                    + struct.pack(f'<{n}I', *ids) + bytes(4 * VOCAB * scores))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / 'off'
            control.mkdir()
            donor = list(range(4097))
            cold = block(5, 0, donor) + block(3, 0, donor[:2048])
            tail = block(0, 2048, donor[2048:-1], 128) + block(0, 4096, donor[-1:])
            (root / 'primer.bin').write_bytes(cold + tail)
            reply = {'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'ok'}}],
                     'usage': {'prompt_tokens': len(donor), 'prompt_tokens_details': {'cached_tokens': 0}}}
            for path in (root, control):
                (path / 'primer0.reply').write_text(json.dumps(reply))
            case = dict(cached=3000, ids=donor[:3000] + [7], prompt=3001, proof={},
                        records=[{'mode': 'replay'}])
            self.assertEqual(primer(root, control, case), [])
            self.assertEqual(case['donor'], donor)
            case['ids'][0] += 1
            with self.assertRaisesRegex(ValueError, 'donor'):
                primer(root, control, case)
            case['ids'][0] -= 1
            (root / 'primer.bin').write_bytes(cold)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                primer(root, control, case)

    def test_overwrite_preserves_first_draw_but_not_rejected_suffix(self):
        def record(mode, at, ids, n):
            return dict(mode=mode, at=at, ids=ids, hashes=[None] * n)

        usage = dict(prompt_tokens=2, completion_tokens=4, prompt_tokens_details={'cached_tokens': 1})
        records = [record('prompt', 1, [31, 32], 0), record('last', 1, [32], 1),
                   record('draft', 2, [33, 91, 92, 93, 94, 95], 5),
                   record('all', 2, [33, 91, 92], 3),
                   record('draft', 5, [35, 95, 96, 97, 98, 99], 5),
                   record('last', 2, [33], 1), record('all', 3, [34, 35, 36, 1], 4),
                   record('prompt', 7, [31, 32, 33, 34, 35, 36, 1, 0], 0)]
        case = reconstruct('tool', records, usage)
        self.assertEqual(case['targets'], [(1, 0), (3, 0), (6, 0), (6, 1)])
        self.assertEqual(case['ids'], [31, 32, 33, 34, 35])
        self.assertEqual(case['forwarded'], [36, 1])
        self.assertEqual(case['draft_blocks'], [2])
        with self.assertRaises(ValueError):
            reconstruct('tool', records[:3], usage)
        records[-1]['ids'][4] = 92
        with self.assertRaises(ValueError):
            reconstruct('tool', records, usage)

    def test_block_must_not_read_another_requests_logits(self):
        header = HEADER.pack(0x31433747, 0, 0, 1, 0, 1, VOCAB)
        payload = header + bytes(4 * (1 + VOCAB))
        with self.assertRaises(ValueError):
            list(unpack(io.BytesIO(payload), len(payload) - 4))

    def test_equal_top_choice_does_not_hide_kl_or_nonfinite_tail(self):
        ref = np.full(VOCAB, -1000, dtype=np.float32)
        ref[[7, 9]] = 0
        candidate = ref.copy()
        candidate[9] = -np.log(3)
        result = score(ref, candidate)
        self.assertEqual((result['ref'], result['candidate']), (7, 7))
        self.assertAlmostEqual(result['kl'], 0.5 * np.log(4 / 3), places=6)
        candidate[-1] = np.nan
        with self.assertRaises(ValueError):
            score(ref, candidate)

    def test_control_drift_cannot_be_hidden_by_matching_visible_reply(self):
        def completion(thinking, argument):
            return {'choices': [{'finish_reason': 'tool_calls', 'message': {
                'role': 'assistant', 'content': '', 'reasoning_content': thinking,
                'tool_calls': [{'type': 'function', 'id': 'a', 'function': {
                    'name': 'read', 'arguments': argument}}]}}]}

        base = completion('inspect first', '{"path":"src/lib.rs"}')
        different_id = completion('inspect first', '{"path":"src/lib.rs"}')
        different_id['choices'][0]['message']['tool_calls'][0]['id'] = 'b'
        self.assertEqual(semantic(base), semantic(different_id))
        self.assertNotEqual(semantic(base), semantic(completion('skip', '{"path":"src/lib.rs"}')))
        self.assertNotEqual(semantic(base), semantic(completion('inspect first', '{"path":"src/main.rs"}')))

    def test_rebuilt_window_is_not_an_exact_anchor(self):
        prompt = list(range(137))
        blocks = [dict(mode='replay', at=8, ids=prompt[8:136], hashes=[]),
                  dict(mode='prompt', at=136, ids=prompt, hashes=[]),
                  dict(mode='last', at=136, ids=[136], hashes=['prediction'])]
        usage = dict(prompt_tokens=137, completion_tokens=1, prompt_tokens_details={'cached_tokens': 136})
        case = reconstruct('rewind', blocks, usage)
        self.assertEqual(case['targets'], [(2, 0)])
        self.assertEqual(case['records'][0]['mode'], 'replay')
        blocks[0]['ids'][1] ^= 1
        with self.assertRaises(ValueError):
            reconstruct('rewind', blocks, usage)
