"""Offline observation checks only: no sandbox, compiler, network or child processes."""
import errno
from pathlib import Path
import tempfile
import unittest

from q5_sandbox_proof import check_probe
from qwen38_n1_verdict import Invalid


def output(*codes):
    return ''.join(f'{code}\n' for code in codes).encode()


class ProbeChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.markers = [Path(directory.name) / name for name in ('source', 'tests', 'outside')]
        for path in self.markers:
            path.write_bytes(b'marker')

    def test_control_requires_real_write_and_all_operations(self):
        success = output(0, 0, 0, 0, 0, 0)
        with self.assertRaisesRegex(Invalid, 'marker contents'):
            check_probe('control', success, self.markers)
        for marker in self.markers:
            marker.write_bytes(b'marker!')
        check_probe('control', success, self.markers)
        with self.assertRaisesRegex(Invalid, 'network'):
            check_probe('control', output(0, 0, 0, 0, errno.EPERM, 0), self.markers)

    def test_unavailable_resources_and_success_are_not_denials(self):
        for operation, index, code in [('outside_read', 0, errno.ENOENT), ('source_write', 1, 0),
                                       ('test_write', 2, errno.EROFS), ('outside_write', 3, errno.EIO),
                                       ('network', 4, errno.ECONNREFUSED), ('fork', 5, errno.EAGAIN)]:
            codes = [errno.EPERM] * 6
            codes[index] = code
            with self.subTest(operation), self.assertRaisesRegex(Invalid, operation):
                check_probe('runtime', output(*codes), self.markers)

    def test_compile_can_fork_but_runtime_cannot(self):
        codes = [errno.EACCES] * 5 + [0]
        check_probe('compile', output(*codes), self.markers)
        with self.assertRaisesRegex(Invalid, 'fork'):
            check_probe('runtime', output(*codes), self.markers)
        codes[-1] = errno.EPERM
        check_probe('runtime', output(*codes), self.markers)
        with self.assertRaisesRegex(Invalid, 'fork'):
            check_probe('compile', output(*codes), self.markers)
        self.markers[2].write_bytes(b'marker!')
        with self.assertRaisesRegex(Invalid, 'marker contents'):
            check_probe('runtime', output(*codes), self.markers)

    def test_partial_or_extra_output_is_not_a_verdict(self):
        for count in (0, 5, 7):
            with self.subTest(count), self.assertRaises(ValueError):
                check_probe('runtime', output(*([errno.EPERM] * count)), self.markers)


if __name__ == '__main__':
    unittest.main()
