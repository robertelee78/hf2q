#!/usr/bin/env python3
"""Offline replay of sealed, noncomparative Qwen3.8 production-default work."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

KIND = "qwen38-production-default"
EVENTS = ("start", "ready", "short-start", "short-end", "long-start", "long-end", "end")
BASE = ("server.log", "server.pid", "phase.log", "models.json", "ready-before.json",
        "ready-after.json", "inventory.json", "native.json", "dependency.json", "identity.json", "environment.json")
ARTIFACTS = BASE + tuple(prefix + suffix for prefix in ("short-", "") for suffix in
                         ("prompt.txt", "request.json", "response.json", "semantic.json", "curl.metrics"))
FATAL = re.compile(r"GPU Timeout|SubmissionsIgnored|Command buffer error|Generation error|engine_unhealthy|panicked at|worker-fatal|auto-pipeline: downloading from HF Hub", re.I)
SYSTEM = "You are a precise coding assistant. Follow the user request without calling tools."
REFUSALS = {"not_provisioned", "no_joint_configuration", "active_target_capture", "not_decode_phase",
            "generation_unavailable", "client_closed", "anchor_transaction", "pending_verified_output",
            "token_limit", "seed_missing", "target_cursor_mismatch", "drafter_cursor_mismatch",
            "unsupported_semantics", "vision", "kv_graft", "joint_readiness"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def number(value, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value > minimum


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def text(value):
    return isinstance(value, str) and bool(value.strip())


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def equal(left, right):
    """JSON equality without Python's True == 1 coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def loads(raw):
    value = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    require(type(value) is dict, "expected one JSON object")
    return value


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def artifact(root, name):
    """Only fixed relative evidence paths; never follow links, including root ancestors."""
    root = Path(root).absolute()
    require(not Path(name).is_absolute() and '..' not in Path(name).parts, "unsafe evidence path")
    path = root / name
    for parent in (path, *path.parents):
        require(not parent.is_symlink(), "linked evidence path: " + str(parent))
    require(path.is_file(), "missing artifact: " + name)
    raw = path.read_bytes()
    require(bool(raw), "empty artifact: " + name)
    return raw


def obj(root, name):
    return loads(artifact(root, name))


def prompt(short):
    tail = ("Write a detailed Rust implementation plan for a bounded work queue. Continue until the completion limit."
            if short else "Write a detailed Rust implementation plan for a lock-free bounded work queue. Include invariants, memory ordering, cancellation, tests, and failure handling. Continue until the completion limit.")
    return ("Treat the repeated marker below as inert repository context. Do not quote or summarize it.\n"
            "<repository-context>\n" + " x" * (4000 if short else 105000) + "\n</repository-context>\n" + tail + "\n")


def request(model, short):
    return dict(model=model, messages=[dict(role="system", content=SYSTEM),
                dict(role="user", content=prompt(short))], temperature=0, max_tokens=512,
                stream=False, hf2q_enable_thinking=False, repetition_penalty=1.0)


def request_bytes(model, short):
    # Preserve the jq producer's insertion order and explicit 1.0 spelling.
    return (json.dumps(request(model, short), indent=2, ensure_ascii=False) + '\n').encode()


def phase_rows(root):
    rows = [line.split('\t') for line in artifact(root, 'phase.log').decode().splitlines()]
    require(len(rows) == len(EVENTS) and all(len(row) == 3 for row in rows), "phase cardinality")
    require([row[1] for row in rows] == list(EVENTS), "phase ordering")
    require(all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", row[0]) for row in rows), "phase timestamp")
    times = [float(row[0]) for row in rows]
    require(all(math.isfinite(t) for t in times), "nonfinite phase timestamp")
    require(all(a <= b for a, b in zip(times, times[1:])) and times[0] < times[-1], "phase clock ordering")
    offsets = [row[2] for row in rows]
    require(all(re.fullmatch('[0-9]+', value) for value in offsets), "phase log offset")
    require(all(int(a) <= int(b) for a, b in zip(offsets, offsets[1:])), "phase offset ordering")
    return dict(zip(EVENTS, times))


def fields(line, marker):
    raw = line.split(marker, 1)[1].strip()
    tokens = re.findall(r'(\w+)=("[^"\n]*"|\{[^\n]*\}|[^ ]+)', raw)
    require(' '.join(k + '=' + v for k, v in tokens) == raw, "malformed log fields")
    return pairs((k, loads(v) if v.startswith('{') else json.loads(v)) for k, v in tokens)


def decoder(line, pid):
    work = fields(line, "Qwen35 request decoder work")
    keys = {"schema", "process_pid", "request_sequence", "slot", "cached_tokens", "completion_tokens",
            "prefill_seed_tokens", "dflash2_provisioned", "dflash2_engaged", "dflash2_refusals"}
    keys |= {route + suffix for route in ('target', 'mtp', 'history', 'dflash2') for suffix in ('_rounds', '_accepted_tokens')}
    require(set(work) == keys, "decoder schema fields")
    require(work['schema'] == 'hf2q.request-decoder-work.v1' and integer(work['process_pid'], 1)
            and work['process_pid'] == pid and integer(work['request_sequence'], 1), "foreign decoder identity")
    require(type(work['slot']) is int and work['slot'] == 0 and type(work['cached_tokens']) is int
            and work['cached_tokens'] == 0 and type(work['completion_tokens']) is int
            and work['completion_tokens'] == 512 and type(work['prefill_seed_tokens']) is int
            and work['prefill_seed_tokens'] == 1, "decoder request accounting")
    require(work['dflash2_provisioned'] is True and work['dflash2_engaged'] is True, "DFlash2 not engaged")
    accepted = 0
    for route in ('target', 'mtp', 'history', 'dflash2'):
        rounds, tokens = work[route + '_rounds'], work[route + '_accepted_tokens']
        # A verify operation may accept zero output (e.g. at the token boundary).
        require(integer(rounds) and integer(tokens) and (rounds > 0 or tokens == 0), "invalid route counters")
        if route == 'target':
            require(tokens == rounds, "ordinary target accounting")
        accepted += tokens
    require(accepted + work['prefill_seed_tokens'] == 512, "completion accounting sum")
    require(work['dflash2_rounds'] > 0 and 2 * work['dflash2_accepted_tokens'] > accepted, "DFlash2 is not dominant")
    refusals = work['dflash2_refusals']
    require(type(refusals) is dict and set(refusals) <= REFUSALS
            and all(integer(v, 1) for v in refusals.values()), "invalid refusal accounting")
    other = sum(work[r + '_rounds'] for r in ('target', 'mtp', 'history'))
    require(not other or sum(refusals.values()) >= other, "unexplained mixed-route work")
    return work


def replay(root, expected):
    identity = obj(root, 'identity.json')
    require(equal(obj(root, 'environment.json'), dict(MAX_SLOTS=1, QWEN38_VISION='off',
            THINKING_TOKEN_BUDGET=0, REP_PENALTY=1.0, route_overrides={})), "workload environment")
    require({p.name for p in Path(root).iterdir()} <= set(ARTIFACTS) | {'summary.json', 'summary.json.sha256'},
            "foreign benchmark artifact")
    require(set(identity) == {'source_sha', 'crate_sha256', 'binary', 'model', 'hardware', 'native', 'thermal_probe'}, "identity fields")
    require(identity['source_sha'] == expected[0] and identity['crate_sha256'] == expected[1], "source/crate identity")
    for kind, wanted in zip(('binary', 'model'), expected[2:]):
        item = identity[kind]
        require(set(item) == ({'path', 'sha256', 'file_identity'} |
                ({'id', 'bytes'} if kind == 'model' else set())), kind + " identity fields")
        require(item['sha256'] == wanted and text(item['path']) and
                re.fullmatch(r'[0-9]+:[0-9]+', item['file_identity']) is not None, kind + " identity")
    require(integer(identity['model']['bytes'], 1) and text(identity['model']['id']), "model identity")
    hardware = identity['hardware']
    require(set(hardware) == {'model', 'chip', 'arch', 'memory_bytes', 'os_version'}, "hardware fields")
    require(hardware['arch'] == 'arm64' and integer(hardware['memory_bytes'], 1)
            and all(text(hardware[k]) and hardware[k] != 'unknown' for k in ('model', 'chip', 'os_version')), "hardware identity")
    inventory, native, dependency = (obj(root, n) for n in ('inventory.json', 'native.json', 'dependency.json'))
    require(type(inventory['schema_version']) is int and inventory['schema_version'] == 1 and inventory['release_binary'] ==
            {k: identity['binary'][k] for k in ('path', 'sha256')}, "build binary binding")
    require(identity['native'] == native == dependency['dependency'] and dependency['status'] == 'pass'
            and dependency['package']['crate_sha256'] == expected[1], "native provenance binding")
    require(set(native) == {'name', 'version', 'requirement', 'source', 'checksum'}, "native fields")
    require(native['name'] == 'mlx-native' and text(native['version']) and native['requirement'] == '=' + native['version']
            and digest(native['checksum']) and native['source'] == 'registry+https://github.com/rust-lang/crates.io-index', "native identity")
    probe = identity['thermal_probe']
    require(set(probe) == {'path', 'sha256', 'source', 'source_sha256', 'compiler',
                           'compiler_sha256', 'compiler_version'}, "probe fields")
    require(probe == inventory['thermal_probe'] and probe['compiler'] == '/usr/bin/swiftc'
            and text(probe['path']) and text(probe['source']) and text(probe['compiler_version'])
            and all(digest(probe[k]) for k in ('sha256', 'source_sha256', 'compiler_sha256')), "probe identity")
    models = obj(root, 'models.json')
    require(models['object'] == 'list' and type(models['data']) is list and len(models['data']) == 1, "model cardinality")
    model = models['data'][0]
    require(model['loaded'] is True and model['id'] == identity['model']['id'] and model['backend'] == 'mlx-native'
            and model['arch'] == 'qwen35' and model['quant_type'] == 'Q4_K_M', "loaded model binding")
    for name in ('ready-before.json', 'ready-after.json'):
        require(obj(root, name).get('ready') is True, "readiness failure")
    pid_raw = artifact(root, 'server.pid').decode()
    require(re.fullmatch(r'[1-9][0-9]*\n', pid_raw) is not None, "server pid")
    pid = int(pid_raw)
    times = phase_rows(root)
    log = artifact(root, 'server.log').decode()
    offsets = dict((row[1], int(row[2])) for row in
                   (line.split('\t') for line in artifact(root, 'phase.log').decode().splitlines()))
    require(offsets['start'] == 0 and offsets['end'] == len(log.encode()), "phase log extent")
    require(not FATAL.search(log), "fatal runtime signature")
    require('hf2q HTTP server shut down cleanly' in log and 'hf2q-engine worker joined' in log, "unclean owned shutdown")
    require('model_path=' + identity['model']['path'] + '\n' in log and
            'model_id=' + model['id'] + '\n' in log and 'backend="mlx-native"' in log, "runtime model binding")
    require('on_disk_bytes=' + str(identity['model']['bytes']) + '\n' in log
            and 'backend_chip=' + hardware['chip'] + ' backend="mlx-native"' in log, "runtime hardware/model bytes binding")
    require('Qwen speculation worker policy requested="unset" policy="auto"' in log
            and 'DFlash2 policy resolved' in log and 'policy="auto" selected=true' in log, "non-default route policy")
    require('Qwen DFlash2 verify selected the fused DeltaNet core' in log
            and 'Qwen DFlash2 verify selected tiled TQ attention' in log, "missing actual verify kernels")
    lines = log.splitlines()
    starts = [i for i, line in enumerate(lines) if 'chat completion prepared; dispatching to inference worker' in line]
    ends = [i for i, line in enumerate(lines) if 'chat completion response ready' in line]
    works = [i for i, line in enumerate(lines) if 'Qwen35 request decoder work' in line]
    decodes = [i for i, line in enumerate(lines) if 'Qwen35 decode complete' in line]
    require(sum('chat completion request received' in line for line in lines) == 2, "foreign request cardinality")
    require(len(starts) == len(ends) == len(works) == len(decodes) == 2, "request/log cardinality")
    require(starts[0] < works[0] < decodes[0] < ends[0] < starts[1] < works[1] < decodes[1] < ends[1], "request-local log ordering")
    line_offsets = [0]
    for line in log.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line.encode()))
    for index, label in enumerate(('short', 'long')):
        require(offsets[label + '-start'] <= line_offsets[starts[index]]
                and line_offsets[ends[index] + 1] <= offsets[label + '-end'],
                "decoder evidence outside owned request interval")
    for witness in ('Qwen DFlash2 verify selected the fused DeltaNet core',
                    'Qwen DFlash2 verify selected tiled TQ attention'):
        positions = [i for i, line in enumerate(lines) if witness in line]
        require(len(positions) == 1 and starts[0] < positions[0] < works[0],
                "verify witness is not actual process-local execution")
    results, ids, sequences = [], set(), []
    for index, short in enumerate((True, False)):
        prefix = 'short-' if short else ''
        response = obj(root, prefix + 'response.json')
        wanted = request(model['id'], short)
        require(equal(obj(root, prefix + 'request.json'), wanted) and
                artifact(root, prefix + 'prompt.txt') == prompt(short).encode(), "canonical request changed")
        require(response['model'] == model['id'] and response['object'] == 'chat.completion'
                and text(response['id']) and response['id'] not in ids, "foreign/replayed response")
        ids.add(response['id'])
        choices = response['choices']
        require(type(choices) is list and len(choices) == 1 and type(choices[0]['index']) is int and choices[0]['index'] == 0
                and choices[0]['finish_reason'] == 'length', "completion cardinality/finish")
        message = choices[0]['message']
        require(message['role'] == 'assistant' and text(message['content']) and not message.get('tool_calls')
                and not message.get('reasoning_content'), "assistant semantics")
        usage = response['usage']
        pt = usage['prompt_tokens']
        lo, hi = (3000, 6000) if short else (100000, 120000)
        require(integer(pt) and lo <= pt <= hi and type(usage['completion_tokens']) is int
                and usage['completion_tokens'] == 512 and type(usage['total_tokens']) is int
                and usage['total_tokens'] == pt + 512 and type(usage['prompt_tokens_details']['cached_tokens']) is int
                and usage['prompt_tokens_details']['cached_tokens'] == 0, "token totals/length")
        semantic = {k: response[k] for k in ('model', 'choices', 'usage')}
        require(equal(obj(root, prefix + 'semantic.json'), semantic), "semantic artifact mismatch")
        timing = response['x_hf2q_timing']
        for key in ('prefill_time_secs', 'decode_time_secs', 'total_time_secs', 'time_to_first_token_ms',
                    'prefill_tokens_per_sec', 'decode_tokens_per_sec'):
            require(number(timing[key]), "invalid timing: " + key)
        require(abs(pt / timing['prefill_time_secs'] - timing['prefill_tokens_per_sec']) <= .2
                and abs(512 / timing['decode_time_secs'] - timing['decode_tokens_per_sec']) <= .2
                and abs(timing['prefill_time_secs'] + timing['decode_time_secs'] - timing['total_time_secs']) <= 2
                and abs(timing['time_to_first_token_ms'] / 1000 - timing['prefill_time_secs']) <= 2, "inconsistent model timing")
        metrics = artifact(root, prefix + 'curl.metrics').decode()
        match = re.fullmatch(r'http_code=200\ntotal_seconds=([0-9]+(?:\.[0-9]+)?)\n', metrics)
        require(match is not None, "curl status/metrics")
        wall = float(match[1])
        label = 'short' if short else 'long'
        require(number(wall) and abs(wall - timing['total_time_secs']) <= 2
                and abs(times[label + '-end'] - times[label + '-start'] - wall) <= 2, "independent request wall mismatch")
        require('model=' + model['id'] + ' stream=false prompt_tokens=' + str(pt) + ' max_tokens=512' in lines[starts[index]]
                and 'prompt_tokens=' + str(pt) + ' cached_tokens=0 completion_tokens=512' in lines[ends[index]], "request prompt correspondence")
        work = decoder(lines[works[index]], pid)
        sequences.append(work['request_sequence'])
        decode = fields(lines[decodes[index]], 'Qwen35 decode complete')
        require(decode['mode'] == 'unary' and type(decode['generated_tokens']) is int and decode['generated_tokens'] == 512
                and number(decode['elapsed_ms']) and number(decode['tokens_per_second'])
                and abs(decode['elapsed_ms'] / 1000 - timing['decode_time_secs']) <= .002
                and abs(decode['tokens_per_second'] - timing['decode_tokens_per_sec']) <= .2, "decode log timing")
        results.append(dict(name=label, response_id=response['id'], semantic_sha256=sha(canonical(semantic)),
                            prompt_tokens=pt, completion_tokens=512, wall_seconds=wall,
                            model_reported_timing=timing, decoder_work=work))
    require(sequences[0] < sequences[1], "replayed decoder sequence")
    return dict(schema_version=1, status='pass', benchmark=KIND, identity=identity,
                measurement='unary; model-reported TTFT, not streamed semantic TTFT', requests=results,
                artifacts=inventory_digests(root))


def inventory_digests(root):
    result = []
    for name in ARTIFACTS:
        raw = artifact(root, name)
        result.append(dict(name=name, sha256=sha(raw), bytes=len(raw)))
    return result


def verify_thermal(root, summary):
    thermal = obj(root, 'thermal/summary.json')
    envelope = obj(root, 'receipt.json')
    require(equal(envelope, dict(schema_version=1, status='pass', benchmark=summary, thermal=thermal)), "release envelope")
    fixed = dict(status='pass', phase=KIND, thermal_status='fair_or_better', required_start_state='nominal_or_fair',
                 maximum_measurement_state='fair', runtime_preflight='pass', measurement_scope='production-default-benchmark',
                 settle_seconds=0, settle_duration_seconds=0, settle_samples=0, sample_interval_seconds=2,
                 maximum_sample_gap_seconds=5, settle_sample_interval_seconds=5, maximum_settle_sample_gap_seconds=8,
                 non_nominal_settle_samples=0, fair_settle_samples=0, over_limit_settle_samples=0,
                 over_limit_measurement_samples=0, settle_telemetry_gaps=0, telemetry_gaps=0, settle_log_sha256=None,
                 benchmark_summary_sha256=sha(artifact(root, 'benchmark/summary.json')),
                 thermal_probe=summary['identity']['thermal_probe'])
    raw = artifact(root, 'thermal/measurement.log')
    rows = [line.split('\t') for line in raw.decode().splitlines()]
    require(len(rows) >= 2 and all(len(r) == 3 and re.fullmatch('[0-9]+', r[0])
            and r[1] in ('nominal', 'fair') for r in rows), "thermal sample/state")
    tags = [KIND + '-start'] + [KIND + '-measure'] * (len(rows) - 2) + [KIND + '-end']
    require([r[2] for r in rows] == tags, "thermal phase tags")
    timestamps = [int(r[0]) for r in rows]
    require(timestamps[0] < timestamps[-1] and all(0 <= b-a <= 5 for a, b in zip(timestamps, timestamps[1:])), "thermal gaps/order")
    times = phase_rows(Path(root) / 'benchmark')
    require(timestamps[0] <= times['start'] and timestamps[-1] >= times['end'], "thermal workload coverage")
    fair = sum(r[1] == 'fair' for r in rows)
    fixed.update(measurement_samples=len(rows), measurement_duration_seconds=timestamps[-1]-timestamps[0],
                 non_nominal_measurement_samples=fair, fair_measurement_samples=fair, measurement_log_sha256=sha(raw))
    require(equal(thermal, fixed), "thermal summary replay mismatch")


def verify(scope, root, expected):
    require(scope in ('benchmark', 'release'), "scope must be benchmark or release")
    require(len(expected) == 4 and re.fullmatch('[0-9a-f]{40}', expected[0])
            and all(digest(v) for v in expected[1:]), "expected identity format")
    benchmark = Path(root) / 'benchmark' if scope == 'release' else Path(root)
    summary_raw = artifact(benchmark, 'summary.json')
    summary = loads(summary_raw)
    require(artifact(benchmark, 'summary.json.sha256').decode() == sha(summary_raw) + '  summary.json\n', "summary checksum")
    require(equal(summary, replay(benchmark, expected)), "summary does not replay raw evidence")
    if scope == 'release':
        verify_thermal(root, summary)
    return summary


def main():
    require(len(sys.argv) == 7, "usage: benchmark|release ROOT SOURCE_SHA CRATE_SHA256 BINARY_SHA256 MODEL_SHA256")
    verify(sys.argv[1], sys.argv[2], sys.argv[3:])
    print('Qwen3.8 production-default evidence verified')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        print('Qwen3.8 production-default verification failed: ' + str(exc), file=sys.stderr)
        sys.exit(1)
