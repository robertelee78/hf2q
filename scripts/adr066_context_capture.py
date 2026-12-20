"""B6 capture primitives for one parent-owned, exclusive 1214 comparison.

No model lifecycle or retry. The supervisor supplies the locked plan, checks
hardware/ownership/engine identities on each launch, and stops the owned
process on failure. Capture never reads candidate timing counters back.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from adr066_reference_wire import exchange
from capture_adr066_reference_baseline import Capture, launch_command, request_body, sentinel_for, validate_plan
from adr066_context_wire import candidate_body, check_settings, context_head, prompt_input, reference_settings
from deepseek_omp_cache import Trace, direct_stream
from deepseek_omp_wire import ROUTE
from verify_adr066_reference_lock import require


def reference_command(args, plan, cells):
    """One owned runtime per arm and cache budget. Never rewrite the frozen base plan."""
    validate_plan(plan)
    require(cells and all(c in plan['cells'] for c in cells), 'missing or undeclared context cell')
    settings = reference_settings(cells[0])
    require(all(c['arm'] == cells[0]['arm'] and reference_settings(c) == settings for c in cells),
            'separate reference launches required for different arms or cache budgets')
    command = launch_command(args, plan)
    if settings != plan['server_profile']:
        command.extend(['--prefix-cache-mem', str(settings['prefix_cache']['mem_bytes'])])
    return command


def capture_settings(directory, plan, cell, phase, point):
    path = directory / f'props-{phase}-{point}'
    props, record = exchange(plan['port'], '/props', None, path, plan['request_timeout_s'], plan['max_response_bytes'])
    check_settings(cell, props, record)


def prepare(inputs, plan, peer_model, cell, n):
    """Once per repeat, on the first reference launch. No completions here."""
    inputs.mkdir(mode=0o700)
    capture = Capture(plan, inputs)
    capture.prepare_tokenizer(peer_model)
    for i in range(cell['clients']):
        sentinel = sentinel_for(cell, n, i)
        prefix = context_head(sentinel)
        for phase in ('cold', 'warm'):
            label = f'{phase}-{i}'
            prefix, _, probe = capture.exact_content(prefix, cell[phase + '_prompt_tokens'], peer_model, label,
                                                     cell['cold_prompt_tokens'] if phase == 'warm' else 0)
            (inputs / probe).rename(inputs / label)


def send(plan, body, wire, gate, candidate):
    if candidate:
        direct_stream(plan['port'], body, wire, timeout=plan['request_timeout_s'], barrier=gate)
    else:
        exchange(plan['port'], ROUTE, body, wire, plan['request_timeout_s'], plan['max_response_bytes'], True, gate)


def cohort(directory, inputs, plan, cell, n, model, peer_model, abort, snapshot, *, trace_path=None):
    """Capture both phases. snapshot() retains and checks the effective settings."""
    directory.mkdir(mode=0o700)
    candidate = trace_path is not None
    require(candidate or model == peer_model, 'reference model changed')
    pending = {'cold': [], 'warm': []}
    for i in range(cell['clients']):
        key = f"{cell['label']}-{cell['clients']}-r{n}-c{i}"
        prefix = None
        for phase in pending:
            prefix, _ = prompt_input(inputs, peer_model, plan, cell, n, i, phase, prefix)
            body = (candidate_body(prefix, model, plan) if candidate else
                    request_body(prefix, model, cell['arm'], key, plan))
            pending[phase].append(body)
    for phase, bodies in pending.items():
        snapshot(directory, phase + '-before')
        if candidate:
            trace = Trace(trace_path, directory / f'{phase}.jsonl')
        else:
            capture_settings(directory, plan, cell, phase, 'before')
        gate = threading.Barrier(len(bodies))
        with ThreadPoolExecutor(max_workers=len(bodies)) as pool:
            futures = [pool.submit(send, plan, body, directory / f'wire-{phase}-{i}', gate, candidate)
                       for i, body in enumerate(bodies)]
            try:
                for outcome in as_completed(futures):
                    outcome.result()
            except BaseException:
                gate.abort()
                abort()
                raise
        if candidate:
            rows = trace.rows()
            require(sum(row['event'] == 'complete' for row in rows) == len(bodies),
                    'missing candidate transcript; replay required before comparison')
        else:
            capture_settings(directory, plan, cell, phase, 'after')
        snapshot(directory, phase + '-after')
