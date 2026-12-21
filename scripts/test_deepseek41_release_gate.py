"""Model-free adverse controls for the served Flash-1214 release panel."""
import tempfile
from pathlib import Path
import unittest

from adr066_reference_task_validate import loads
from adr066_reference_wire import digest
from deepseek41_release_gate import golden, identity, mode_evidence


class Qualification(unittest.TestCase):
    def test_candidate_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary, crate = Path(tmp) / 'binary', Path(tmp) / 'crate'
            binary.write_bytes(b'executable')
            crate.write_bytes(b'archive')
            env = dict(EXPECTED_SHA='a' * 40, EXPECTED_VERSION='0.1.37', CRATE_SHA256=digest(crate),
                       EXPECTED_BINARY_SHA256=digest(binary), DEEPSEEK41_MODEL_SHA256='b' * 64,
                       HF2Q_BIN=str(binary), STANDALONE_CANDIDATE_CRATE=str(crate))
            identity(env)
            for member in (binary, crate):
                original = member.read_bytes()
                member.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'candidate changed'):
                    identity(env)
                member.write_bytes(original)

    def test_must_observe_draft_use_not_just_load(self):
        panel = loads(golden.GOLDEN.read_bytes())
        served = 'CED, served attention and affine Head8 ready\n'
        cards = [f'joint DSpark target-draw matching slot=0 prompt={p} delivered={n} predicted=2 proposed=4 accepted=2\n'
                 for p, n in [(302, 39), (364, 2), (244, 2)] + [(115, 80)] * 8]
        log = served + ''.join(cards)
        self.assertEqual(mode_evidence(served, 'off', panel), [])
        self.assertEqual(mode_evidence(log, 'dspark', panel)[1], (364, 2, 4, 2))
        for mode, bad in [('off', log), ('off', ''), ('dspark', served), ('dspark', log + cards[0]),
                          ('dspark', log.replace('proposed=4', 'proposed=0', 1)),
                          ('dspark', log.replace('accepted=2', 'accepted=0', 1)),
                          ('dspark', log.replace('prompt=364', 'prompt=365'))]:
            with self.subTest(mode=mode, bad=bad), self.assertRaises(ValueError):
                mode_evidence(bad, mode, panel)


if __name__ == '__main__':
    unittest.main()
