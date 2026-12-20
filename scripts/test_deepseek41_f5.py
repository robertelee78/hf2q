"""Exercise the F5 consumer with sealed raw HTTP, E6 and launch receipts."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from adr066_reference_task_validate import loads
from adr066_reference_wire import encode
from deepseek41_f5 import MODEL, ROUTE, SCHEMA, digest, replay
from deepseek_omp_cache import token_hash


class Activation(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inventory = self.root / 'inventory.json'
        self.plan = dict(schema=SCHEMA, pid=73, port=8081, context=4096, route='joint', speculation='dspark',
                         glp=dict(hook='ffn_out_pre_residual', alpha=1, cache_identity='a' * 64),
                         graft_sha256='b' * 64, clients=[])
        self.log = ('bound Flash-1017 GLP hook="ffn_out_pre_residual" mode=Add alpha=1.0 layers=[26] '
                    'cache_identity=' + 'a' * 64 + '\nbound Flash-1214 graft sha256=' + 'b' * 64
                    + ' owners=4 rows=15 context=4096\n')
        self.snapshot = dict(schema_version='hf2q.measurement-snapshot.v1', process_pid=73, engine_generation=1,
                             model_id=MODEL, architecture='deepseek41', engine_config=dict(requested_context_tokens=4096),
                             active_controls=dict(glp=dict(active=True, alpha_override_bits=1065353216)),
                             template_sha256='1' * 64, tokenizer_sha256='2' * 64,
                             model_locator_sha256='3' * 64, sampling_defaults={})
        self.serve = dict(scheduler_mode='slot_aware', max_slots=4, port=8081)
        self.rows = []
        self.client(0)

    def save(self, name, data):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)

    def client(self, rank):
        turns = []
        self.plan['clients'].append(turns)
        for i in range(2):
            wire = f'{rank}-{i}'
            prompt = [100 + rank, 2, 3] + ([4, 5, 9] if i else [])
            cached = 5 if i else 0
            ids = [7, 8] if i else [4, 5, 6]
            grammar = 'none' if i else 'tools'
            turns.append(dict(wire=wire, grammar=grammar, mask=not i, proposal=True))
            stats = dict(speculation='dspark', route='joint', glp_sha256='a' * 64, graft_sha256='b' * 64,
                         grammar=grammar, masked_draws=0 if i else 3, predicted=2 if i else 1, proposed=2,
                         accepted=0 if i else 1, copied=0, copy_hits=0, plain=0, generated_token_ids=ids,
                         eos=bool(i), finish_reason='stop' if i else 'tool_calls')
            self.rows.extend([dict(event='prefill', response_id=wire, prompt_tokens=len(prompt), cached_tokens=cached,
                                   processed_tokens=len(prompt)),
                              dict(event='complete', response_id=wire, prompt_token_ids=prompt,
                                   committed_token_ids=prompt + ids[:2], cached_tokens=cached,
                                   restored_sha256=token_hash(prompt[:cached]), fingerprint='d' * 64,
                                   cache_action='live' if i else 'reset', f5=stats)])
            self.wire(wire, i, len(ids))

    def wire(self, wire, index, n, *, done=True, response_id=None):
        p, c = (6, 5) if index else (3, 0)
        body = dict(model=MODEL, max_tokens=8, stream=bool(index), messages=[dict(role='user', content=wire)])
        if not index:
            body['tools'] = [dict(type='function', function=dict(name='read_file', parameters={'type': 'object'}))]
        raw = encode(body)
        request = (f'POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1:8081\r\nContent-Type: application/json\r\n'
                   f'Content-Length: {len(raw)}\r\n\r\n').encode() + raw
        base = dict(id=response_id or wire, created=1, model=MODEL, system_fingerprint='run')
        final = dict(usage=dict(prompt_tokens=p, prompt_tokens_details=dict(cached_tokens=c), completion_tokens=n,
                                total_tokens=p+n), x_hf2q_timing=dict(time_to_first_token_ms=7,
                                prefill_time_secs=0.007, decode_time_secs=0.05))
        start = index * 100_000_000
        head = b'HTTP/1.1 200 OK\r\nContent-Type: '
        if index:
            def chunk(delta, finish=None):
                choice = dict(index=0, delta=delta, finish_reason=finish)
                event = dict(base, object='chat.completion.chunk', choices=[choice], **(final if finish else {}))
                return b'data: ' + encode(event) + b'\n\n'
            first = chunk(dict(role='assistant'))
            tail = (chunk(dict(content='42')) if n else b'') + chunk({}, 'stop')
            if done:
                tail += b'data: [DONE]\n\n'
            header = head + b'text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n' + f'{len(first + tail):x}\r\n'.encode()
            response = header + first + tail + b'\r\n0\r\n\r\n'
            split = len(header + first)
            record = dict(request_sha256=digest(request), response_sha256=digest(response),
                          reads=[[split, start+2_000_000], [len(response)-split, start+9_000_000]])
        else:
            call = dict(id='call', type='function', function=dict(name='read_file', arguments='{}'))
            message = dict(role='assistant', content=None, tool_calls=[call])
            choice = dict(index=0, message=message, finish_reason='tool_calls')
            value = encode(dict(base, object='chat.completion', choices=[choice], **final))
            response = head + f'application/json\r\nContent-Length: {len(value)}\r\n\r\n'.encode() + value
            record = dict(http_status=200, reads=[[len(response), start+10_000_000]])
        record.update(complete=True, started_ns=start, send_finished_ns=start+1, finished_ns=start+12_000_000, route=ROUTE)
        self.save(wire+'/request.http', request)
        self.save(wire+'/response.http', response)
        self.save(wire+'/transport.json', encode(record))

    def seal(self, *, after=None):
        for name, value in [('readiness.json', self.snapshot), ('after/readiness.json', after or self.snapshot)]:
            runtime = dict(backend='mlx-native', serve=self.serve, measurement_snapshot=value)
            self.save(name, encode(dict(readyz=dict(ready=True), health=dict(model=MODEL), runtime=runtime)))
        self.save('server.log', self.log.encode())
        self.save('trace.jsonl', b''.join(encode(row) + b'\n' for row in self.rows))
        self.plan['files'] = {str(p.relative_to(self.root)): digest(p.read_bytes())
                              for p in self.root.rglob('*') if p.is_file() and p != self.inventory}
        raw = encode(self.plan)
        self.inventory.write_bytes(raw)
        return digest(raw)

    def result(self):
        return replay(self.inventory, self.seal(), self.root)['clients']

    def test_cli_interleaving_and_real_semantic_boundary(self):
        for rank in range(1, 4):
            self.client(rank)
        self.rows = [row for i in range(4) for row in reversed(self.rows[i::4])]
        output = subprocess.check_output([sys.executable, '-B', str(Path(__file__).with_name('deepseek41_f5.py')),
                                          self.inventory, self.seal(), self.root])
        clients = loads(output)['clients']
        self.assertEqual([c[0]['response_id'] for c in clients], ['0-0', '1-0', '2-0', '3-0'])
        self.assertNotIn(b'generated_token_ids', output)
        for first, second in clients:
            self.assertIsNone(first['semantic_ttft_ms'])
            self.assertEqual(second['semantic_ttft_ms'], 9)
            self.assertEqual(second['prefix']['cached_tokens'], 5)
            self.assertEqual(second['activation']['accepted'], 0)
            self.assertEqual(second['activation']['generated_sha256'], token_hash([7, 8]))

    def test_explicit_off_and_terminal_edges(self):
        self.plan.update(route='serial', speculation='off', glp=None, graft_sha256=None)
        self.serve.update(scheduler_mode='serial_fifo', max_slots=None)
        self.snapshot['active_controls']['glp'] = dict(active=False, alpha_override_bits=None)
        self.log = 'served\n'
        for turn, row in zip(self.plan['clients'][0], self.rows[1::2]):
            turn['proposal'] = False
            row['f5'].update(route='serial', speculation='off', predicted=0, proposed=0, accepted=0, plain=2,
                             glp_sha256=None, graft_sha256=None)
        self.assertEqual(self.result()[0][0]['activation']['plain'], 2)
        last = self.rows[-1]
        last['committed_token_ids'] = last['prompt_token_ids']
        for ids in ([], [42]):
            last['f5'].update(eos=not ids, generated_token_ids=ids, plain=0)
            self.wire('0-1', 1, len(ids))
            self.assertEqual(self.result()[0][1]['activation']['generated_sha256'], token_hash(ids))
        last['f5'].update(predicted=1, proposed=1)
        with self.assertRaisesRegex(ValueError, 'off policy'):
            self.result()

    def test_policy_and_ledger_substitutions_even_if_resealed(self):
        row = self.rows[1]
        original = row['f5']
        for change in (dict(route='serial'), dict(speculation='off'), dict(masked_draws=0), dict(grammar='none'),
                       dict(glp_sha256=None), dict(graft_sha256='c'*64), dict(finish_reason='stop'),
                       dict(predicted=0, proposed=0, accepted=0, copied=1, copy_hits=1), dict(proposed=6),
                       dict(accepted=3), dict(plain=2), dict(predicted=True), dict(generated_token_ids=[4, 6, 5]),
                       dict(generated_token_ids=[4, 5]), dict(generated_token_ids=[4, 5, -1]), dict(eos=True)):
            row['f5'] = dict(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.result()
        row['f5'] = dict(original, accepted=2)
        self.assertEqual(self.result()[0][0]['activation']['accepted'], 2)  # terminal match
        for key, bad in [('restored_sha256', 'c'*64), ('fingerprint', 'a'*64), ('cached_tokens', 6),
                         ('committed_token_ids', [100, 2, 3, 4, 5, 9, 8, 7])]:
            old = self.rows[-1][key]
            self.rows[-1][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.result()
            self.rows[-1][key] = old

    def test_resealed_cold_only_client(self):
        # Remove the entire continuation, including all its receipts. No
        # orphan wire or trace can reveal the missing coverage on its own.
        removed = self.plan['clients'][0].pop()
        del self.rows[2:]
        for path in (self.root / removed['wire']).iterdir():
            path.unlink()
        with self.assertRaisesRegex(ValueError, 'each client needs a cold and cached turn'):
            self.result()
        for rank in range(1, 4):
            self.client(rank)
        with self.assertRaisesRegex(ValueError, 'each client needs a cold and cached turn'):
            self.result()

    def test_incomplete_duplicate_and_reordered_evidence(self):
        a, b, c, d = self.rows
        for rows in ([a, b, c], [a, b, c, d, d], [a, b, d], [a, c, b, d], [c, d, a, b],
                     [a, b, c, {k: v for k, v in d.items() if k != 'f5'}],
                     [a, b, c, dict(d, event='cancelled')], [a, b, c, dict(d, response_id='alien')],
                     [dict(a, processed_tokens=1), b, c, d]):
            self.rows = rows
            with self.subTest(events=[r['event'] for r in rows]), self.assertRaises(ValueError):
                self.result()
        self.rows = [a, b, c, d]
        self.wire('0-1', 1, 2, response_id='0-0')
        with self.assertRaisesRegex(ValueError, 'duplicate response'):
            self.result()
        self.wire('0-1', 1, 2, done=False)
        with self.assertRaisesRegex(ValueError, 'incomplete SSE'):
            self.result()

    def test_launch_and_receipt_substitution(self):
        original = self.log
        for log in (original*2, original.replace('[26]', '[25]'), original.replace('alpha=1', 'alpha=0'),
                    original.replace('a'*64, 'c'*64), original.replace('b'*64, 'c'*64)):
            self.log = log
            with self.subTest(log=log), self.assertRaises(ValueError):
                self.result()
        self.log = original
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            replay(self.inventory, self.seal(after=dict(self.snapshot, engine_generation=2)), self.root)
        pin = self.seal()
        self.save('0-0/request.http', b'other')
        with self.assertRaisesRegex(ValueError, 'changed evidence'):
            replay(self.inventory, pin, self.root)
        with self.assertRaisesRegex(ValueError, 'inventory hash'):
            replay(self.inventory, 'e'*64, self.root)
