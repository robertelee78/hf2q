"""ADR-070 D2a: wrong feature, provenance, and selector controls. No network."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

import adr070_draft_authority as d2a
from adr070_oracle import target
from adr070_oracle.external import captures, selector


class Authority(unittest.TestCase):
    def setUp(self):
        self.proof, self.hub, self.b2 = d2a.records()
        self.receipt = d2a.decode((d2a.RESEARCH / 'adr070-target-payload-receipt.json').read_bytes())
        self.gates = d2a.decode((d2a.FIXTURES / 'adr070-gates.json').read_bytes())

    def check(self):
        d2a.check_contract(self.proof, self.hub, self.receipt, self.b2, self.gates)

    def test_wrong_revision_even_when_weight_and_tokenizer_digests_match(self):
        self.hub['target']['revision'] = self.proof['lineage']['redhat.target.json'][0].split('@')[1]
        with self.assertRaisesRegex(ValueError, 'target revision'):
            self.check()

    def test_mirror_is_not_the_export(self):
        self.hub['inco']['revision'] = self.proof['history'][1]['id']
        with self.assertRaisesRegex(ValueError, 'inco revision'):
            self.check()

    def test_tokenizer_mismatch_despite_matching_shape(self):
        self.receipt['files']['tokenizer.json']['sha256'] = self.proof['target']['tokenizer'][
            'tiktoken/tokenizer.model']
        with self.assertRaisesRegex(ValueError, 'tokenizer.json'):
            self.check()

    def test_wrong_head_checkpoint(self):
        self.receipt['files'][d2a.WEIGHTS['target']]['sha256'] = self.proof['draft']['weight_lfs']
        with self.assertRaisesRegex(ValueError, 'head checkpoint'):
            self.check()

    def test_bad_pass_despite_correct_physical_layer(self):
        self.proof['runtime_hypothesis']['ordered_sites'][1] = [23, 11, 1, 11]
        with self.assertRaisesRegex(ValueError, 'pass/slot'):
            self.check()

    def test_wrong_order_despite_same_fc_width(self):
        for desc in (self.hub['inco'], self.proof['draft']):
            desc['descriptor']['dflash_config']['target_layer_ids'] = [5, 41, 23, 48]
        with self.assertRaisesRegex(ValueError, 'tap order'):
            self.check()

    def test_softcap_before_correction_is_not_the_published_descriptor(self):
        self.proof['draft']['descriptor']['dflash_config']['selector_softcap_mode'] = 'before_correction'
        with self.assertRaisesRegex(ValueError, 'descriptor'):
            self.check()

    def test_runtime_capture_cannot_fill_training_authority(self):
        self.proof['draft']['authority']['paired_captures'] = self.proof['diagnostic']['digests']['capture']
        with self.assertRaisesRegex(ValueError, 'training authority'):
            self.check()

    def test_empirical_acceptance_cannot_promote_candidate(self):
        self.proof['candidates'][self.proof['draft']['pin']]['verdict'] = 'compatible'
        with self.assertRaisesRegex(ValueError, 'compatibility'):
            self.check()

    def test_omitted_derivative(self):
        pages = d2a.decode((d2a.FIXTURES / 'adr070-draft-discovery.json').read_bytes())
        alt = next(k for k, row in self.proof['candidates'].items() if row['reason'] == 'altered-D-architecture')
        del self.proof['candidates'][alt]
        with self.assertRaisesRegex(ValueError, 'undisposed discovery hit'):
            d2a.check_discovery(self.proof, pages)


class FeatureBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tape = {}
        cls.control, _ = target.target(cls.tape)

    def test_distinguish_same_width_capture_substitutions(self):
        expected = captures(self.tape, self.control)
        for index, substitute in [(0, expected['output/5/4']), (1, expected['depth/23/4'][0]),
                                  (1, expected['prior_pass/23/4']), (2, expected['prior_pass/41/4']),
                                  (2, expected['attention_inputs/41/4'][1]),
                                  (3, expected['terminal/4/raw']), (3, expected['terminal/4/depth'])]:
            features = self.tape['target4/captures'].copy()
            features[index] = substitute
            with self.subTest(tap=index), self.assertRaisesRegex(ValueError, 'capture/4'):
                captures({**self.tape, 'target4/captures': features}, self.control)


@unittest.skipUnless(os.getenv('D2A_RAW'), 'requires retained D2a evidence')
class OriginalRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = d2a.Evidence(Path(os.environ['D2A_RAW']), False)

    def test_offline_replay(self):
        result = d2a.replay(self.raw)
        self.assertEqual(result['verdicts'], {'incompatible': 5, 'inconclusive-unadmitted': 99})
        self.assertEqual(result['admitted'], [])

    def test_same_shape_embedding_cannot_replace_output_head(self):
        proof, hub, _ = d2a.records()
        head = proof['target']['head']
        head['model.llm.unembed.weight'] = head['model.llm.embed.weight']
        with self.assertRaisesRegex(ValueError, 'wrong head identity'):
            d2a.read_samples(self.raw, proof, hub)

    def test_independent_greedy_walk_and_codebook_direction(self):
        proof, hub, b2 = d2a.records()
        weights = d2a.read_samples(self.raw, proof, hub)
        tape = d2a.probes(b2, weights)
        # Independent F64 per-row path, not a gather from the F32 lattice.
        pred, succ = 'candidate_selector.predecessor_codebook', 'candidate_selector.successor_codebook'
        w = {key: value.numpy().astype('d') for key, value in weights.items()}
        result = []
        previous = 4
        for hidden in tape['selector/hidden']:
            logits = w['model.llm.unembed.weight'] @ hidden
            ids = np.argsort(-logits, kind='stable')[:16]
            latent = w['candidate_selector.hidden_projection.weight'] @ hidden
            scores = logits[ids] + w[succ][ids] @ (w[pred][previous] * latent)
            previous = ids[np.argmax(30 * np.tanh(scores / 30))]
            result.append(int(previous))
        self.assertEqual(result, tape['selector/proposals'].tolist())
        weights[pred], weights[succ] = weights[succ], weights[pred]
        wrong = selector(torch.from_numpy(tape['selector/hidden']), weights, anchor=4)
        self.assertNotEqual(result, wrong['proposals'])


if __name__ == '__main__':
    unittest.main()
