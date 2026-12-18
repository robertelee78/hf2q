"""E6 opt-in server token witnesses and isolated real mid-suffix disconnects."""
from hashlib import sha256
from http.client import HTTPConnection
import re
import select
import socket
import struct
import time

from adr066_reference_task_validate import loads
from adr066_reference_wire import encode, usage_counts
from deepseek_omp_wire import MAX_BYTES, ROUTE, TIMEOUT, StreamFraming, TaskStream, read_stream
from verify_adr066_reference_lock import require


def token_hash(tokens):
    require(all(type(t) is int and 0 <= t <= 0xffffffff for t in tokens), 'invalid token ledger')
    return sha256(struct.pack(f'<{len(tokens)}I', *tokens)).hexdigest()


def check_prefix(family, usage, row, previous, foreign, *, after_cancel=False):
    p, c, n = usage_counts(usage)
    prompt = row['prompt_token_ids']
    committed = row['committed_token_ids']
    require(row['event'] == 'complete' and type(row['cached_tokens']) is int and row['cached_tokens'] == c,
            'reported hit disagrees with effective restore')
    require(len(prompt) == p and p <= len(committed) <= p + n and committed[:p] == prompt,
            'rendered/committed ledger disagrees with usage')
    require(row['restored_sha256'] == token_hash(prompt[:c]), 'restored state is not the rendered prefix')
    action = row['cache_action']
    fingerprint = row['fingerprint']
    require(isinstance(fingerprint, str) and re.fullmatch('[0-9a-f]+', fingerprint), 'missing cache fingerprint')
    prior_p = lcp = 0
    if previous is None:
        require(c == 0 and action == 'reset', 'bootstrap was not KV cold')
        policy = 'cold'
    else:
        require(fingerprint == previous['fingerprint'], 'incompatible cache/effort fingerprint')
        prior_p = len(previous['prompt_token_ids'])
        ledger = previous['committed_token_ids']
        for a, b in zip(prompt, ledger):
            if a != b:
                break
            lcp += 1
        require(action in ('live', 'recovery-anchor') and 0 < c <= lcp, 'cold or overclaimed prefix')
        require(all(other['committed_token_ids'][:c] != prompt[:c] for other in foreign),
                'hit cannot be distinguished from another conversation')
        if family == '0731' and (action == 'recovery-anchor' or after_cancel):
            # On cancellation the worker restores the checkpoint immediately.
            # The next request therefore sees it as live, eight tokens before
            # the prior prompt end, not as a second recovery-anchor restore.
            require(c == prior_p - 8, 'lost 0731 native checkpoint')
            policy = '0731-native-anchor'
        elif lcp >= prior_p:
            require(c >= prior_p, 'append lost previous prompt tokens')
            policy = 'B6-append'
        else:
            require(lcp - c <= 1, 'rewritten tail replayed more than one compatible token')
            policy = 'B6-rewrite'
    return {'prompt_sha256': token_hash(prompt), 'committed_sha256': token_hash(committed),
            'restored_sha256': row['restored_sha256'], 'fingerprint': fingerprint, 'action': action,
            'policy': policy, 'previous_prompt_tokens': prior_p, 'lcp': lcp, 'cached_tokens': c}


class Trace:
    """Read only the new private JSONL interval. Reject rotation, crossing or extra streams."""
    def __init__(self, path, output):
        self.path = path
        self.output = output
        self.offset = path.stat().st_size if path.exists() else 0
        self.identity = path.stat() if path.exists() else None
        self.ids = set()

    def rows(self):
        if not self.path.exists() and self.identity is None:
            return []
        info = self.path.stat()
        if self.identity is not None:
            require((info.st_dev, info.st_ino) == (self.identity.st_dev, self.identity.st_ino), 'trace replaced')
        self.identity = info
        require(info.st_size >= self.offset and self.path.is_file() and not self.path.is_symlink(), 'invalid trace file')
        with self.path.open('rb') as f:
            f.seek(self.offset)
            data = f.read(64 * 1024 * 1024 + 1)
        require(len(data) <= 64 * 1024 * 1024, 'unbounded trace interval')
        lines = data.splitlines(keepends=True)
        if lines and not lines[-1].endswith(b'\n'):
            lines.pop()
        rows = [loads(line) for line in lines]
        if lines:
            with self.output.open('ab') as f:
                f.writelines(lines)
            self.offset += sum(map(len, lines))
        return rows

    def completed(self, ids):
        require(not self.ids.intersection(ids), 'reused stream ID')
        self.ids.update(ids)
        results, transactions = {}, {k: [] for k in ids}
        deadline = time.monotonic() + 5
        while True:
            for row in self.rows():
                record_witness(row, results, transactions)
            if results.keys() == ids:
                return results, transactions
            require(time.monotonic() < deadline, 'missing committed token ledger; check HF2Q_DEEPSEEK_OMP_TRACE')
            time.sleep(.005)


def record_witness(row, results, transactions):
    key = row['response_id']
    require(key in transactions and key not in results, 'unassociated or duplicate stream witness')
    if row['event'] == 'complete':
        results[key] = row
    else:
        check_transaction(transactions[key], row)


def check_transaction(events, row):
    c, n, p = (row[key] for key in ('cached_tokens', 'processed_tokens', 'prompt_tokens'))
    require(row['event'] == 'prefill' and all(type(i) is int for i in (c, n, p)) and 0 <= c < n <= p,
            'invalid prefill transaction')
    if events:
        previous = events[-1]
        require(previous['processed_tokens'] < n and all(previous[key] == row[key]
                for key in ('response_id', 'cached_tokens', 'prompt_tokens')), 'discontinuous prefill transactions')
    events.append(row)


def get(port, route):
    connection = HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        connection.request('GET', route)
        response = connection.getresponse()
        data = response.read(MAX_BYTES + 1)
        require(response.status == 200 and len(data) <= MAX_BYTES, 'failed endpoint check: ' + route)
        return data.decode() if route == '/metrics' else loads(data)
    finally:
        connection.close()


def cancellations(port):
    count, = re.findall(r'^hf2q_sse_cancellations (\d+)$', get(port, '/metrics'), re.M)
    return int(count)


def direct_stream(port, body, directory, trace=None, *, timeout=TIMEOUT, barrier=None):
    """A cancellation must drop the *upstream* connection; no draining intermediary."""
    directory.mkdir()
    payload = encode(body)
    wire = (f'POST {ROUTE} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
            f'Content-Length: {len(payload)}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n').encode() + payload
    (directory / 'request.http').write_bytes(wire)
    record = {'complete': False, 'reads': [], 'route': ROUTE, 'request_sha256': sha256(wire).hexdigest()}
    events, stream = [], TaskStream()
    framing = StreamFraming(stream)
    response_hash = sha256()
    total = 0
    try:
        with (directory / 'response.http').open('xb') as out, socket.create_connection(('127.0.0.1', port), 10) as sock:
            if barrier is not None:
                barrier.wait(timeout=timeout)
                sock.settimeout(timeout)
            deadline = time.monotonic() + timeout
            record['started_ns'] = time.monotonic_ns()
            sock.sendall(wire)
            record['send_finished_ns'] = time.monotonic_ns()
            while not framing.framed:
                remaining = deadline - time.monotonic()
                require(remaining > 0, 'no progress before stream deadline')
                if trace is not None:
                    for row in trace.rows():
                        check_transaction(events, row)
                    if len(events) >= 3:
                        require(len(events) == 3 and events[-1]['processed_tokens'] < events[-1]['prompt_tokens'],
                                'missed mid-prefill cancellation boundary')
                        require(not stream.done and not stream.semantic and not stream.finish, 'prefill already ended')
                        record['disconnect_after'] = len(events)
                        sock.shutdown(socket.SHUT_RDWR)
                        return events, stream.identity
                    if not select.select([sock], [], [], .002)[0]:
                        continue
                sock.settimeout(remaining)
                block = sock.recv(65536)
                now = time.monotonic_ns()
                require(block, 'truncated stream')
                out.write(block)
                response_hash.update(block)
                total += len(block)
                require(total <= MAX_BYTES, 'stream response too large')
                record['reads'].append([len(block), now])
                framing.feed(block, now)
            require(trace is None, 'cancel stream completed before disconnect')
            framing.finish()
            if barrier is not None:
                # The B6 reference includes connection-close EOF, not just
                # the final SSE event. Use the same endpoint here.
                remaining = deadline - time.monotonic()
                require(remaining > 0, 'stream deadline before EOF')
                sock.settimeout(remaining)
                require(not sock.recv(1), 'unexpected bytes after final chunk')
            record['complete'] = True
    finally:
        record.update(finished_ns=time.monotonic_ns(), response_sha256=response_hash.hexdigest())
        (directory / 'transport.json').write_bytes(encode(record))


def cancel_recover(port, directory, trace, family, body, final, previous, foreign, sentinel):
    """After OMP completes, branch from its *actual* last tool-result continuation."""
    assistant = {'role': 'assistant', 'content': final['content']}
    if final['reasoning']:
        assistant['reasoning_content'] = final['reasoning']
    marker = 'RECOVERED_' + sentinel
    prompt = ('This is a cache isolation check. Ignore the following repeated padding words:\n' + ' amber' * 16384
              + '\nEnd of padding. Use no tools. Answer exactly: ' + marker)
    continuation = {**body, 'messages': [*body['messages'], assistant, {'role': 'user', 'content': prompt}]}
    before = cancellations(port)
    events, identity = direct_stream(port, continuation, directory / 'cancel', trace)
    key = events[0]['response_id']
    require(key not in trace.ids and (identity is None or identity == (key, body['model'])), 'wrong cancellation ID')
    trace.ids.add(key)
    require(events[0]['cached_tokens'] > 0, 'cancellation was not a cached suffix')
    deadline = time.monotonic() + 30
    cancelled = False
    while not cancelled or cancellations(port) == before:
        require(time.monotonic() < deadline, 'cancellation rollback or counter missing')
        for row in trace.rows():
            require(not cancelled and row['response_id'] == key, 'unexpected request during cancellation')
            if row['event'] == 'cancelled':
                cancelled = True
            else:
                check_transaction(events, row)
                require(len(events) <= 4, 'continued more than one transaction past disconnect')
        time.sleep(.005)
    after = cancellations(port)
    require(after == before + 1 and get(port, '/readyz')['ready'] is True, 'cancellation counter or readiness')
    direct_stream(port, continuation, directory / 'recovery')
    _, reply, _ = read_stream(directory / 'recovery')
    require(reply['content'] == marker and not reply['calls'], 'recovery answer incorrect')
    rid = reply['response_id']
    rows, transactions = trace.completed({rid})
    prefix = check_prefix(family, reply['usage'], rows[rid], previous, foreign, after_cancel=True)
    progress = transactions[rid]
    # Rollback may return a shorter committed anchor than the original live
    # cursor. Neither the cancelled suffix nor another client can count as a hit.
    require(prefix['cached_tokens'] <= events[0]['cached_tokens'] <= prefix['lcp'],
            'cancelled/recovered suffix cache accounting inconsistent')
    require(len(progress) >= 3 and progress[0]['cached_tokens'] == prefix['cached_tokens']
            and progress[0]['prompt_tokens'] == events[0]['prompt_tokens'] == reply['usage']['prompt_tokens'],
            'recovery did not complete a verified three-transaction cached suffix')
    require(cancellations(port) == after, 'cancellation counted twice')
    return {'cancelled_id': key, 'counter_before': before, 'counter_after': after,
            'transactions_at_disconnect': 3, 'transactions_after_rollback': len(events),
            'recovery_transactions': len(progress), 'recovery_prefix': prefix,
            **{k: reply[k] for k in ('response_id', 'usage', 'rates', 'semantic_ttft_ms', 'client_e2e_ms')}}
