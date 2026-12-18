"""Edge cases for B6 context contrasts. No performance evidence."""
from concurrent.futures import ThreadPoolExecutor
import json
import select
import socket
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adr066_context_pairs import compare_contexts
from deepseek_omp_cache import direct_stream


SOLO = {'id': 'near1M-1-automatic', 'clients': 1}
FOUR = {'id': 'near1M-4-automatic', 'clients': 4}


def rows(cell, reference):
    for n in range(6):
        first = reference if n == 0 or n % 2 else not reference
        for phase in ('cold', 'warm'):
            start = (4 * n + 2 * (not first) + (phase == 'warm')) * 1000000000
            for rank in range(cell['clients']):
                yield dict(cell=cell['id'], client=rank, phase=phase, repeat=n, warmup=n == 0,
                           prompt_sha256=f'{n}/{rank}/{phase}', started_ns=start + rank,
                           finished_ns=start + 500000000 + rank, max_semantic_gap_ms=5,
                           semantic_ttft_ms=100, client_e2e_ms=500, prefill_tokens_per_sec=4000,
                           decode_tokens_per_sec=100)


def move_block(block, repeat, shift):
    for row in block:
        if row['repeat'] == repeat:
            row['started_ns'] += shift
            row['finished_ns'] += shift


class ContextPairs(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.freeze = Path(directory.name) / 'limits.json'

    def test_connected_clients_start_together_and_require_close_after_last_chunk(self):
        # Exercise the transport boundary only, not a simulated model response.
        gate = threading.Barrier(3, timeout=3)
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=2) as pool:
            listener.settimeout(3)
            listener.bind(('127.0.0.1', 0))
            listener.listen(2)
            port = listener.getsockname()[1]
            pending = [pool.submit(direct_stream, port, {}, self.freeze.with_name(str(i)),
                                   timeout=3, barrier=gate) for i in range(2)]
            with listener.accept()[0] as first, listener.accept()[0] as second:
                # Both sockets are connected. Neither request may start before release.
                self.assertEqual(select.select([first, second], [], [], 0)[0], [])
                gate.wait()
                for sock, tail in ((first, b''), (second, b'x')):
                    sock.settimeout(3)
                    request = bytearray()
                    while not request.endswith(b'\r\n\r\n{}'):
                        part = sock.recv(4096)
                        self.assertTrue(part)
                        request.extend(part)
                    sock.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n'
                                 b'Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n')
                    if tail:
                        sock.sendall(tail)
                    sock.shutdown(socket.SHUT_WR)
            errors = [f.exception() for f in pending if f.exception()]
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], ValueError)
            records = [json.loads((self.freeze.with_name(str(i)) / 'transport.json').read_bytes()) for i in range(2)]
            self.assertEqual(sorted(row['complete'] for row in records), [False, True])

    def test_no_pooling_and_no_rate_discount(self):
        def reference(cell):
            for row in rows(cell, True):
                if cell == SOLO and row['phase'] == 'warm':
                    row['semantic_ttft_ms'] = [4, 85, 95, 100, 109, 120][row['repeat']]
                yield row

        def candidate(cell):
            sealed = json.loads(self.freeze.read_bytes())['reference_before_unblinding']
            self.assertEqual(set(sealed), {SOLO['id'], FOUR['id']})
            self.assertEqual(sealed[SOLO['id']]['warm/0']['semantic_ttft_ms']['F'], 1.025)
            for row in rows(cell, False):
                if cell == SOLO and row['phase'] == 'warm':
                    row['semantic_ttft_ms'] = 103
                if row['phase'] == 'cold' and row['client'] == 3:
                    row['decode_tokens_per_sec'] = 99
                yield row

        solo, four = compare_contexts([SOLO, FOUR], reference, candidate, self.freeze)
        self.assertFalse(solo['medians']['warm/0']['semantic_ttft_ms']['meets'])
        self.assertFalse(four['medians']['cold/3']['decode_tokens_per_sec']['meets'])
        self.assertTrue(four['medians']['warm/3']['decode_tokens_per_sec']['meets'])
        self.assertTrue(four['medians']['cold/0']['decode_tokens_per_sec']['meets'])

    def test_mismatched_order_identity_coverage_and_tails(self):
        for name, change in [
            ('wrong order', lambda b: move_block(b, 2, 3800000000)),
            ('overlap', lambda b: move_block(b, 2, 2000000000)),
            ('duplicate', lambda b: b.__setitem__(9, b[8])),
            ('missing', lambda b: b.pop()),
            ('prompt drift', lambda b: b[-1].update(prompt_sha256='other')),
            ('warmup relabel', lambda b: b[0].update(warmup=False)),
            ('safety cap', lambda b: b[-1].update(max_semantic_gap_ms=8)),
            ('invalid counter', lambda b: b[-1].update(prefill_tokens_per_sec=float('nan'))),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                values = list(rows(FOUR, False))
                change(values)
                compare_contexts([FOUR], lambda c: rows(c, True), lambda c: values,
                                 self.freeze.with_name(name))


if __name__ == '__main__':
    unittest.main()
