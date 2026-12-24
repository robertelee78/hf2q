#!/usr/bin/env python3
"""Run only against the isolated optional-proof binary; stdlib, no polling/sleeps.

optional: one target-only control plus four fresh fault arms and a healthy arm.
guard: ordered guard/no-guard pairs, fixed output budget, exact-text receipts.
The driver starts/stops its own server, never touches an existing server/model.
Receipts/logs remain under --out; temporary HOME/state roots are removed by default.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import uuid


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def user(text):
    return {"role": "user", "content": text}


class Server:
    def __init__(self, args, label, *, off=False, no_guard=False, fault=None, detail=True):
        self.args, self.label = args, label
        self.root = args.out / label
        self.root.mkdir()
        self.state = self.root / "state"
        self.state.mkdir()
        self.command = self.root / "fault.command"
        self.command.write_text(f"{uuid.uuid4().hex} {fault} {3 if fault == 'shared_encode' else 1}" if fault else "")
        self.events, self.cv, self.eof, self.ready = [], threading.Condition(), False, False
        self.log = (self.root / "server.log").open("w")
        # The child must acquire this now-free port; readiness plus /models
        # succeed only after its own listener announcement. Bind conflicts fail.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = dict(os.environ, HOME=str(self.state), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF2Q_UNSAFE_EXPERIMENTS="1",
                   INK_OPTIONAL_PROOF=str(self.command), INK_OPTIONAL_PROOF_DETAIL="1" if detail else "0",
                   INK_DRAFT_PROOF_NO_GUARD="1" if no_guard else "0")
        # Auto is represented by absence, not the unrecognized literal "auto".
        env.pop('HF2Q_DFLASH2', None)
        if off:
            env['HF2Q_DFLASH2'] = 'off'
        if args.drafter:
            env['HF2Q_DFLASH2_WEIGHTS'] = str(args.drafter)
        cmd = [str(args.binary), "serve", "--state-root", str(self.state), "--model", str(args.model),
               "--max-slots", "4", "--host", "127.0.0.1", "--port", str(self.port),
               "--log-level", "info", *args.server_arg]
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, env=env)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            with self.cv:
                ok = self.cv.wait_for(lambda: self.ready or self.eof, timeout=args.timeout)
                require(ok and self.ready, f"{label}: listener not ready; see {self.root / 'server.log'}")
            conn = self.connection()
            try:
                conn.request("GET", "/v1/models")
                response = conn.getresponse()
                require(response.status == 200, f"models HTTP {response.status}")
                self.model = json.loads(response.read())["data"][0]["id"]
            finally:
                conn.close()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.log.write(line)
                self.log.flush()
                with self.cv:
                    if "listening" in line:
                        self.ready = True
                    at = line.find("INK_PROOF ")
                    if at >= 0:
                        self.events.append(json.loads(line[at + len("INK_PROOF "):]))
                    self.cv.notify_all()
        finally:
            with self.cv:
                self.eof = True
                self.cv.notify_all()

    def connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.args.timeout)

    def await_event(self, predicate):
        with self.cv:
            found = lambda: next((e for e in self.events if predicate(e)), None)
            require(self.cv.wait_for(lambda: found() or self.eof, timeout=self.args.timeout),
                    f"{self.label}: event deadline")
            event = found()
            require(event is not None, f"{self.label}: server exited before event")
            return event

    def ask(self, messages, *, tokens=None, session=None, cut=None, barrier=None):
        body = dict(model=self.model, messages=messages, max_tokens=tokens or self.args.tokens,
                    temperature=self.args.temperature, reasoning_effort="none", stream=True,
                    stream_options=dict(include_usage=True))
        if self.args.seed is not None:
            body['seed'] = self.args.seed
        conn = self.connection()
        out = dict(text="", finish=None, id=None, usage=None, timing=None, first_semantic_seconds=None)
        pieces = 0
        if barrier:
            barrier.wait(timeout=self.args.timeout)
        start = time.monotonic()
        wire = self.root / f"wire-{uuid.uuid4().hex}"
        wire.with_suffix(".request.json").write_text(json.dumps(body, indent=2))
        raw_wire = wire.with_suffix(".sse").open("wb")
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json", "x-hf2q-session-id": session or "proof"})
            response = conn.getresponse()
            if response.status != 200:
                raise AssertionError(f"HTTP {response.status}: {response.read()[:500]!r}")
            wire.with_suffix(".headers.json").write_text(json.dumps(response.getheaders()))
            for raw in response:
                raw_wire.write(raw)
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                value = line[5:].lstrip()
                if value == "[DONE]":
                    continue
                data = json.loads(value)
                require(not data.get("error"), f"SSE error: {data}")
                out['id'] = data.get('id') or out['id']
                out['usage'] = data.get('usage') or out['usage']
                out['timing'] = data.get('x_hf2q_timing') or out['timing']
                for choice in data.get('choices', []):
                    delta = choice.get('delta', {})
                    require(not delta.get('tool_calls'), "text proof unexpectedly emitted a tool call")
                    text = delta.get('content') or ''
                    if text:
                        if out['first_semantic_seconds'] is None:
                            out['first_semantic_seconds'] = time.monotonic() - start
                        pieces += 1
                    out['text'] += text
                    out['finish'] = choice.get('finish_reason') or out['finish']
                if cut and pieces >= cut:
                    # Shutdown the real transport, not merely stop consuming SSE.
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    response.close()
                    out['finish'] = 'cancelled_by_driver'
                    break
            require(out['id'] is not None, "missing SSE id")
            if cut:
                receipt = self.await_event(lambda e: e.get('event') == 'retire' and e.get('id') == out['id'])
                require(receipt['cancelled'], "cut request was not observed cancelled")
            else:
                require(out['finish'] not in (None, 'error'), f"target failed: {out}")
                require(out['usage'] is not None and out['timing'] is not None, "missing usage/timing")
            self.await_event(lambda e: e.get('event') == 'release' and e.get('id') == out['id'])
            out['wall_seconds'] = time.monotonic() - start
            return out
        finally:
            raw_wire.close()
            conn.close()

    def many(self, requests):
        barrier = threading.Barrier(len(requests))
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            futures = [pool.submit(self.ask, messages, session=session, tokens=tokens, barrier=barrier)
                       for messages, session, tokens in requests]
            return [f.result(timeout=self.args.timeout) for f in futures]

    def close(self):
        forced_kill = False
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                forced_kill = True
                self.process.kill()
                self.process.wait(timeout=30)
        self.reader.join(timeout=30)
        self.process.stdout.close()
        self.log.close()
        (self.root / 'events.json').write_text(json.dumps(self.events, indent=2))
        if not self.args.keep_state:
            shutil.rmtree(self.state)
        (self.root / 'cleanup.json').write_text(json.dumps(dict(
            returncode=self.process.returncode, forced_kill=forced_kill,
            log_reader_finished=not self.reader.is_alive(),
            state_removed=not self.state.exists()), indent=2))


def messages(tag):
    return [user(f"Conversation {tag}. Explain in detailed numbered paragraphs how a database transaction "
                 "preserves consistency when two clients concurrently edit different documents. Include "
                 "concrete examples, rollback, crash recovery, and several tradeoffs. Continue until the output limit.")]


def guard_messages(args):
    if args.guard_prompt_file:
        text = args.guard_prompt_file.read_text()
    elif args.guard_prompt == 'seeded-identifiers':
        identifiers = [
            hashlib.sha256(f'{args.guard_seed}:{index}'.encode()).hexdigest()[:24]
            for index in range(args.guard_identifiers)
        ]
        text = (
            "Copy the following random identifiers exactly, in their original order, one identifier "
            "per line. Do not explain, summarize, correct, number, or add Markdown fences. Start "
            "with the first identifier and keep copying until the output limit interrupts you."
            + chr(10) * 2 + chr(10).join(identifiers)
        )
    else:
        return messages('database-fixed-text')
    return [user(text)]


def workload(server):
    initial = [messages('writer-A'), messages('writer-B')]
    pair = server.many([(initial[0], 'writer-A', server.args.tokens),
                        (initial[1], 'writer-B', server.args.tokens + 64)])
    results = {'writer-A': pair[0], 'writer-B': pair[1]}
    continuation = initial[0] + [dict(role='assistant', content=pair[0]['text']),
                               user('Continue with a specific example of rollback, without repeating the introduction.')]
    results['later-solo'] = server.ask(continuation, session='writer-A')
    # Four distinct arrivals force real allocation reassignment, including every
    # disabled allocation. No resets or private-state API manipulation.
    churn = [(messages(f'unrelated-{i}'), f'unrelated-{i}', server.args.tokens) for i in range(4)]
    for i, result in enumerate(server.many(churn)):
        results[f'unrelated-{i}'] = result
    cut = server.ask(messages('cancel'), session='cancel', tokens=max(512, server.args.tokens), cut=8)
    results['after-cancel'] = server.ask(messages('after-cancel'), session='after-cancel')
    results['unchanged-main'] = server.ask(initial[0], session='writer-A')
    return results, cut


def equal(a, b):
    return a['text'] == b['text'] and a['finish'] == b['finish'] and a['usage']['completion_tokens'] == b['usage']['completion_tokens']


def validate_events(events, stage):
    admits = [e for e in events if e['event'] == 'admit']
    retires = [e for e in events if e['event'] == 'retire']
    releases = [e for e in events if e['event'] == 'release']
    key = lambda e: (e['slot'], e['generation'], e['id'])
    require(Counter(map(key, admits)) == Counter(map(key, retires)) == Counter(map(key, releases)),
            'normal admit/retire/release balance differs')
    require(any(e['cancelled'] for e in retires), 'no observed cancellation')
    require(not any(e['failed'] for e in retires), 'a main target request failed')
    faults = [(i, e) for i, e in enumerate(events) if e['event'] == 'fault']
    disables = [(i, e) for i, e in enumerate(events) if e['event'] == 'disable']
    if stage:
        require(len(faults) == 1 and faults[0][1]['stage'] == stage, f'{stage}: fault did not fire exactly once')
        require(disables, f'{stage}: no disable observed')
    else:
        require(not faults and not disables, 'healthy arm unexpectedly disabled optional history')
    disabled = {e['memory'] for _, e in disables}
    reassigned = set()
    affected_ids = {
        event['id'] for event in admits
        if event.get('state') and event['state']['memory'] in disabled
    }
    for at, disable in disables:
        require(disable['disable_count'] == 1, 'allocation disabled more than once')
        memory = disable['memory']
        for event in events[at + 1:]:
            participants = event.get('participants', [event])
            for part in participants:
                state = part.get('state')
                if not state or state['memory'] != memory:
                    continue
                require(not state['active'] and state['disable_count'] == 1, 'disabled history re-enabled after reset/reassignment')
                if event['event'] == 'draft_end':
                    require(part['tokens'] == 0 and part['count'] == 0, 'proposal survived disabled history')
                    affected_ids.add(part['id'])
                if event['event'] == 'admit':
                    reassigned.add(memory)
    require(disabled <= reassigned, f'disabled allocations not reassigned: {disabled - reassigned}')
    healthy_multi = False
    healthy_multi_before_fault = False
    first_fault_at = faults[0][0] if faults else len(events)
    for i, event in enumerate(events):
        if event['event'] != 'draft_begin' or event['writing'] < 2:
            continue
        require(all(p['count'] == 0 for p in event['participants']), 'multiwriter speculation policy changed')
        end = next((j for j in range(i + 1, len(events)) if events[j]['event'] == 'draft_end'), len(events))
        absorbs = [e for e in events[i + 1:end] if e['event'] == 'absorb']
        healthy = [p for p in event['participants'] if p['state'] and p['state']['active']]
        if len(healthy) >= 2 and not any(e['event'] == 'fault' for e in events[i + 1:end]):
            seen = {e['memory'] for e in absorbs if e['count'] == 0 and e['after'] > e['before']}
            absorbed = all(p['state']['memory'] in seen for p in healthy)
            healthy_multi |= absorbed
            healthy_multi_before_fault |= absorbed and end < first_fault_at
    if stage is None:
        require(healthy_multi, 'healthy arm has no healthy zero-count multiwriter absorption')
    if stage == 'shared_encode':
        require(healthy_multi_before_fault, 'no healthy zero-count multiwriter absorption before shared fault')
        at = faults[0][0]
        before = next(e for e in reversed(events[:at]) if e['event'] == 'draft_begin')
        after = next(e for e in events[at + 1:] if e['event'] == 'draft_end')
        participants = {p['state']['memory'] for p in before['participants']}
        require(len(participants) >= 2 and participants <= disabled, 'shared fault did not invalidate all participants')
        require(all(not p['state']['active'] and p['tokens'] == 0 for p in after['participants']), 'partial shared proposal survived')
        last_absorb = events[at - 1]
        require(last_absorb['event'] == 'absorb' and last_absorb['after'] > last_absorb['before'],
                'shared fault was not after a private history advanced')
    solo = [e for e in events if e['event'] == 'draft_begin' and e['writing'] == 1]
    require(solo, 'no observed later solo drafting/conditioning window')
    return dict(disabled_memories=sorted(disabled), affected_request_ids=sorted(affected_ids),
                reassigned_disabled_memories=sorted(reassigned), balanced_requests=len(admits),
                cancellation_retirements=sum(e['cancelled'] for e in retires),
                healthy_zero_count_multiwriter_absorb=healthy_multi,
                healthy_zero_count_multiwriter_absorb_before_fault=healthy_multi_before_fault,
                solo_windows=len(solo))


def optional(args):
    control = Server(args, 'target-control', off=True)
    try:
        baseline, _ = workload(control)
    finally:
        control.close()
    (args.out / 'target-control' / 'responses.json').write_text(json.dumps(baseline, indent=2))
    receipts = []
    for stage in (None, 'prompt_record', 'prompt_absorb', 'shared_encode', 'readback'):
        label = stage or 'healthy'
        server = Server(args, label, fault=stage)
        try:
            responses, cut = workload(server)
            require(responses.keys() == baseline.keys(), 'control workload differs')
            comparisons = {name: equal(baseline[name], response) for name, response in responses.items()}
            (server.root / 'responses.json').write_text(json.dumps(dict(responses=responses, cancelled=cut, equal_control=comparisons), indent=2))
            require(all(comparisons.values()), f'{label}: target control differs: {comparisons}')
            receipt = validate_events(server.events, stage)
            receipt.update(arm=label, alltexts_equal=True)
            receipts.append(receipt)
        finally:
            server.close()
        (args.out / 'receipts.json').write_text(json.dumps(receipts, indent=2))
    return receipts


def guard(args):
    require(args.tokens >= 64, 'fixed-length comparison needs at least 64 tokens')
    receipts, reference = [], None
    prompt = guard_messages(args)
    prompt_text = json.dumps(prompt, sort_keys=True, ensure_ascii=False)
    prompt_receipt = dict(
        kind='file' if args.guard_prompt_file else args.guard_prompt,
        seed=args.guard_seed if args.guard_prompt == 'seeded-identifiers' and not args.guard_prompt_file else None,
        identifiers=args.guard_identifiers if args.guard_prompt == 'seeded-identifiers' and not args.guard_prompt_file else None,
        sha256=hashlib.sha256(prompt_text.encode()).hexdigest(),
        weak_acceptance_max=args.weak_acceptance_max,
        target_sampler=dict(temperature=args.temperature, seed=args.seed),
    )
    (args.out / 'prompt.json').write_text(json.dumps(dict(messages=prompt, receipt=prompt_receipt), indent=2))
    for repeat in range(args.repeats):
        # Reverse pair order every repetition to expose thermal/order effects.
        for arm in (('guard', 'no-guard') if repeat % 2 == 0 else ('no-guard', 'guard')):
            label = f'{repeat:02d}-{arm}'
            server = Server(args, label, no_guard=arm == 'no-guard', detail=False)
            try:
                server.ask(prompt, session='warmup')
                response = server.ask(prompt, session='measure')
                require(response['finish'] == 'length', f'{label}: not fixed length')
                receipt = server.await_event(lambda e: e.get('event') == 'retire' and e.get('id') == response['id'])
                require(receipt.get('guard_present', True), 'guard is absent from this binary; use the retained guarded baseline')
                require(receipt['emitted_tokens'] == args.tokens, f'{label}: emitted budget differs')
                require(receipt['offered'] > 0, f'{label}: no actual draft offers; guard comparison is unqualified')
                if reference is None:
                    reference = response
                texts_equal = equal(reference, response)
                item = dict(arm=arm, repeat=repeat, alltexts_equal=texts_equal,
                            emitted_tokens=receipt['emitted_tokens'], decode_seconds=response['timing']['decode_time_secs'],
                            accepted=receipt['accepted'], offered=receipt['offered'],
                            acceptance_fraction=receipt['accepted'] / receipt['offered'],
                            measured_weak_acceptance=receipt['accepted'] / receipt['offered'] <= args.weak_acceptance_max,
                            first_semantic_seconds=response['first_semantic_seconds'],
                            server_first_semantic_ms=receipt['first_semantic_ms'])
                receipts.append(item)
                (server.root / 'response.json').write_text(json.dumps(response, indent=2))
                (args.out / 'receipts.json').write_text(json.dumps(receipts, indent=2))
                require(texts_equal, f'{label}: text differs; comparison is not qualified')
            finally:
                server.close()
    # Observation only: no acceptance or guard-removal decision is made here.
    seconds = {arm: sum(r['decode_seconds'] for r in receipts if r['arm'] == arm) for arm in ('guard', 'no-guard')}
    acceptance = {
        arm: dict(accepted=sum(r['accepted'] for r in receipts if r['arm'] == arm),
                  offered=sum(r['offered'] for r in receipts if r['arm'] == arm))
        for arm in ('guard', 'no-guard')
    }
    for totals in acceptance.values():
        totals['fraction'] = totals['accepted'] / totals['offered']
        totals['measured_weak_acceptance'] = totals['fraction'] <= args.weak_acceptance_max
    weak = all(r['measured_weak_acceptance'] for r in receipts if r['arm'] == 'no-guard')
    summary = dict(alltexts_equal=all(r['alltexts_equal'] for r in receipts), ordered_runs=receipts,
                   prompt=prompt_receipt, aggregate_acceptance=acceptance,
                   measured_weak_acceptance=weak,
                   qualification='measured low acceptance at configured threshold' if weak else
                                 'NOT a qualified weak-acceptance comparison: measured acceptance exceeds configured threshold',
                   aggregate_decode_seconds=seconds,
                   no_guard_time_loss_fraction=seconds['no-guard'] / seconds['guard'] - 1,
                   decision='not made; parent must assess measured acceptance and the approximately 3% boundary')
    (args.out / 'comparison.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['optional', 'guard'])
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('/opt/hf2q-worktrees/.evidence/inkling-public-own-20261223/inkling-mixed.gguf'))
    parser.add_argument('--drafter', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='must not already exist')
    parser.add_argument('--tokens', type=int, default=192)
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--guard-prompt', choices=['seeded-identifiers', 'database'], default='seeded-identifiers')
    parser.add_argument('--guard-prompt-file', type=Path, help='exact UTF-8 prompt; overrides --guard-prompt')
    parser.add_argument('--guard-seed', default='inkling-optional-proof-v1')
    parser.add_argument('--guard-identifiers', type=int, default=256)
    parser.add_argument('--weak-acceptance-max', type=float, default=0.25,
                        help='receipt classification only, not a guard-removal verdict')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--server-arg', action='append', default=[], help='repeat; use --server-arg=--glp --server-arg=/path')
    parser.add_argument('--keep-state', action='store_true')
    args = parser.parse_args()
    args.binary, args.model, args.out = args.binary.resolve(), args.model.absolute(), args.out.resolve()
    require(args.tokens > 8 and args.repeats > 0 and args.guard_identifiers > 0, 'invalid token/repetition/prompt budget')
    require(0 <= args.weak_acceptance_max <= 1, 'weak acceptance threshold must be between zero and one')
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        result = optional(args) if args.suite == 'optional' else guard(args)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        (args.out / 'failure.json').write_text(json.dumps(dict(error=repr(error)), indent=2))
        raise


if __name__ == '__main__':
    main()
