"""Replay independent B6 HTTP tapes. Synthetic clocks are not performance evidence."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adr066_context_wire import candidate_body, context_head, replay_cohort
from adr066_reference_wire import encode
from capture_adr066_reference_baseline import CONTEXT, SERVER_PROFILE, render, request_body, sentinel_for
from deepseek_omp_wire import ROUTE


CELL = {'id': '8K-4-spec-off', 'label': '8K', 'clients': 4, 'arm': 'spec-off',
        'cold_prompt_tokens': 8, 'warm_prompt_tokens': 10}
PLAN = {'corpus': 'data', 'output_tokens': 16}


def tape(path, route, body, payload, *, chunked=False, start=10):
    path.mkdir()
    data = b'' if body is None else encode(body)
    method = 'GET' if body is None else 'POST'
    request = f'{method} {route} HTTP/1.1\r\nContent-Length: {len(data)}\r\n\r\n'.encode() + data
    mime = 'text/event-stream' if route == ROUTE else 'application/json'
    header = f'HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\n'.encode()
    if chunked:
        response = (header + b'Transfer-Encoding: chunked\r\n\r\n' + f'{len(payload):x}\r\n'.encode()
                    + payload + b'\r\n0\r\n\r\n')
    else:
        response = header + f'Content-Length: {len(payload)}\r\n\r\n'.encode() + payload
    (path / 'request.http').write_bytes(request)
    (path / 'response.http').write_bytes(response)
    (path / 'transport.json').write_bytes(encode({
        'complete': True, 'route': route, 'http_status': 200, 'started_ns': start, 'send_finished_ns': start + 1,
        'reads': [[len(response), start + 2]], 'finished_ns': start + 3, 'request_sha256': sha256(request).hexdigest(),
        'response_sha256': sha256(response).hexdigest()}))


def stream(rid, text, prompt, cached, *, candidate=False, final_id=None):
    usage = {'prompt_tokens': prompt, 'prompt_tokens_details': {'cached_tokens': cached},
             'completion_tokens': 2, 'total_tokens': prompt + 2}
    chunk = {'id': rid, 'model': 'flash', 'object': 'chat.completion.chunk'}
    events = [{**chunk, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': text}}]},
              {**chunk, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}]
    if candidate:
        events[-1].update(usage=usage, x_hf2q_timing={'prefill_time_secs': .01, 'decode_time_secs': .02,
                                                     'time_to_first_token_ms': 10})
    else:
        timings = {'prompt_n': prompt, 'cached_n': cached, 'predicted_n': 2, 'prompt_ms': 10,
                   'predicted_ms': 20, 'tokenize_ms': 1, 'prompt_per_second': (prompt - cached) * 100,
                   'predicted_per_second': 100}
        events.append({**chunk, 'choices': [], 'usage': usage, 'timings': timings})
    if final_id is not None:
        events[-1]['id'] = final_id
    return b''.join(b'data: ' + encode(event) + b'\n\n' for event in events) + b'data: [DONE]\n\n'


class ContextWire(unittest.TestCase):
    def replay(self, *, candidate=False, wrong_key=False, swapped=False, mixed=False, change_id=False, empty=False,
               drift=None, late=False, miss=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            if not candidate:
                for phase in ('cold', 'warm'):
                    for point, start in [('before', 1), ('after', 20)]:
                        label = f'props-{phase}-{point}'
                        cache = dict(SERVER_PROFILE['prefix_cache'])
                        if label == 'props-warm-after' and drift:
                            cache.update(drift)
                        if late and label == 'props-cold-before':
                            start = 9
                        props = {'settings': {**SERVER_PROFILE, 'prefix_cache': cache},
                                 'default_generation_settings': {'n_ctx': CONTEXT}}
                        tape(root / label, '/props', None, encode(props), start=start)
            for i in range(4):
                own = sentinel_for(CELL, 1, i)
                content = context_head(own)
                for phase in ('cold', 'warm'):
                    content += '\ndata'
                    cold = phase == 'cold'
                    tokens = [i, 1, 2, 3, 4, 5] + ([6, 7] if cold else [8, 9, 10, 11])
                    tape(root / f'{phase}-{i}', '/tokenize', {'model': 'flash', 'content': render(content)},
                         encode({'tokens': tokens}))
                    key = f'8K-4-r1-c{0 if wrong_key and not cold else i}'
                    body = (candidate_body(content, 'flash', PLAN) if candidate else
                            request_body(content, 'flash', 'spec-off', key, PLAN))
                    # Four simultaneous starts, then two same-millisecond pairs.
                    rid = 'chatcmpl-1' if cold else f'chatcmpl-{2 + i // 2}'
                    text = sentinel_for(CELL, 1, i ^ 1) if swapped else own
                    if mixed and i == 2:
                        text += ' ' + sentinel_for(CELL, 1, 3)
                    payload = stream('' if empty else rid, text, len(tokens), 0 if cold or (miss and i == 3) else 6,
                                     candidate=candidate, final_id='other' if change_id else None)
                    tape(root / f'wire-{phase}-{i}', ROUTE, body, payload, chunked=candidate)
            return replay_cohort(root, root, PLAN, CELL, 1, 'flash', 'flash', candidate=candidate)

    def test_timestamp_collisions_preserve_each_cold_and_warm_reply(self):
        rows = self.replay()
        self.assertEqual([(r['phase'], r['client'], r['cached'], r['answer_sha256']) for r in rows],
                         [(phase, i, cached, sha256(sentinel_for(CELL, 1, i).encode()).hexdigest())
                          for phase, cached in [('cold', 0), ('warm', 6)] for i in range(4)])
        self.assertEqual(len({r['prompt_sha256'] for r in rows}), 8)

    def test_reference_settings_bracket_each_wave_and_warm_requires_every_client(self):
        for change in [{'mem_bytes': 32 << 30}, {'disk_bytes': 1024}, {'ram_enabled': False}]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'wrong paired reference profile'):
                self.replay(drift=change)
        with self.assertRaisesRegex(ValueError, 'bracket every client'):
            self.replay(late=True)
        with self.assertRaisesRegex(ValueError, 'wrong phase or usage'):
            self.replay(miss=True)

    def test_colliding_streams_are_not_interchangeable(self):
        for fault, message in [('wrong_key', 'request differs'), ('swapped', 'missing sentinel'),
                               ('mixed', 'foreign session'), ('change_id', 'stream identity changed'),
                               ('empty', 'missing reference stream ID')]:
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                self.replay(**{fault: True})

    def test_duplicate_candidate_ids_rejected_before_ledger_join(self):
        with self.assertRaisesRegex(ValueError, 'duplicate response ID in wave'):
            self.replay(candidate=True)
