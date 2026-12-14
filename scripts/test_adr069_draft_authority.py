"""Negative controls for the ADR-069 D3 evidence reader (no weights or network)."""

import os
from pathlib import Path
import unittest

import adr069_draft_authority as d3


class DraftAuthority(unittest.TestCase):
    def setUp(self):
        self.hub = d3.decode(d3.HUB.read_bytes())
        self.proof = d3.decode(d3.PROOF.read_bytes())

    def test_same_config_is_not_same_export(self):
        # The two payloads really do have the same descriptor and tensor layout.
        self.hub['inco']['files']['model.safetensors'] = self.hub['radix']['files']['model.safetensors']
        with self.assertRaisesRegex(ValueError, 'payload'):
            d3.check_payload(self.hub, 'inco')

    def test_reject_evaluation_encoder_in_payload(self):
        self.hub['target']['files']['encoding_qwen4.py']['sha256'] = self.proof['sources'][
            'evaluation.encoding_qwen4.py']['sha256']
        with self.assertRaisesRegex(ValueError, 'payload'):
            d3.check_payload(self.hub, 'target')

    def test_evaluation_tokenizer_is_not_the_updated_encoder(self):
        provider = self.hub['target']['files']
        with self.assertRaisesRegex(ValueError, 'evaluation tokenizer provenance'):
            d3.check_evaluation_tokenizer(provider, provider, self.proof['target']['tokenizer'])

    def test_reject_saturated_first_page_as_complete(self):
        pages = d3.decode(d3.DISCOVERY.read_bytes())
        pages['qwen4-35b-a3b-dflash'].pop()
        with self.assertRaisesRegex(ValueError, 'unread discovery page'):
            d3.check_discovery(self.proof, pages)

    def test_second_page_requires_disposition(self):
        pages = d3.decode(d3.DISCOVERY.read_bytes())
        hit = pages['qwen4-35b-a3b-dflash'][1]['body'][0]
        del self.proof['candidates'][hit['id'] + '@' + hit['sha']]
        with self.assertRaisesRegex(ValueError, 'undisposed discovery hit'):
            d3.check_discovery(self.proof, pages)

    @unittest.skipUnless(os.getenv('D3_RAW') and os.getenv('D3_ORACLE'), 'requires retained D3/B2 evidence')
    def test_retained_evidence_replay(self):
        raw = d3.Evidence(Path(os.environ['D3_RAW']), False)
        result = d3.replay(raw, Path(os.environ['D3_ORACLE']))
        self.assertEqual(result['admitted'], [])
        self.assertEqual(result['verdicts'], {'incompatible': 5, 'inconclusive-unadmitted': 116})

    def test_reject_relabelled_or_omitted_candidate(self):
        for key in ('radix', 'inco', 'excluded'):
            row = self.hub[key] if key != 'excluded' else self.hub[key][-1]
            pin = d3.pin(row)
            with self.subTest(pin=pin):
                entry = self.proof['candidates'].pop(pin)
                with self.assertRaisesRegex(ValueError, 'candidate set'):
                    d3.check_scope(self.hub, self.proof)
                self.proof['candidates'][pin] = dict(entry, verdict='compatible')
                with self.assertRaisesRegex(ValueError, 'disposition'):
                    d3.check_scope(self.hub, self.proof)
                self.proof['candidates'][pin] = entry

    def test_supplemental_revision_cannot_disappear(self):
        del self.proof['candidates'][next(p for p in self.proof['candidates'] if p.startswith('amd/'))]
        with self.assertRaisesRegex(ValueError, 'candidate set'):
            d3.check_scope(self.hub, self.proof)

    def test_wrong_tap_or_native_handoff_is_not_a_draft_witness(self):
        taps = self.proof['oracle']['bf16.prefill.safetensors']
        d3.check_taps(taps)
        for wrong in ('tap.mean', 'tap.final', 'mtp.capture'):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'tap'):
                d3.check_taps(dict(taps, **{'tap.next': taps[wrong]}))

    def test_exact_shape_does_not_authorize_different_catalog(self):
        catalog = self.proof['catalog']
        first, second = 'candidate_selector.predecessor_codebook', 'candidate_selector.successor_codebook'
        catalog[first], catalog[second] = catalog[second], catalog[first]
        with self.assertRaisesRegex(ValueError, 'catalog'):
            d3.check_catalog(catalog)


if __name__ == '__main__':
    unittest.main()
