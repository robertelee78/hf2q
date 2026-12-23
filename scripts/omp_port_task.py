"""A1 task facts, deliberately separate from the unchanged frozen OMP oracle."""
import copy
from pathlib import Path
import re

from adr066_reference_task_client import FLAGS, _session_files, _session_path, _validate_output
from adr066_reference_task_fixture import (TURNS, bootstrap_content, check_controls,
    confined_command, expected_call, final_content, safe_bytes)
from adr066_reference_task_validate import (complete_history, loads, schema_valid,
    text_content, validate_prompt)
from deepseek_omp_task import SETTINGS
from adr066_reference_wire import digest, encode
from verify_adr066_reference_lock import file_identity, require


def save(path, value):
    path.write_bytes(encode(value) + b'\n')


def oracle_verdict(receipt, client, turn, stdout):
    oracle_input = copy.deepcopy(receipt)
    oracle_input['stdout_path'] = str(stdout)
    try:
        _validate_output(oracle_input, client, turn)
        return {'passed': True, 'error': None}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {'passed': False, 'error': str(error)}


def task_output(receipt, client, turn, stdout):
    """Validate native execution, retaining the oracle's verdict without mutating its input."""
    argv = [client['binary'], *FLAGS, '--provider', client['provider'], '--model', client['model'],
            '--thinking', client['thinking'], '--session-dir', client['session_dir']]
    if turn < 0:
        argv += ['--session-id', client['session_id']]
    else:
        actual = receipt['argv']
        require('--resume' in actual, 'missing actual session resume')
        session = actual[actual.index('--resume') + 1]
        require(str(Path(session).parent) == client['session_dir'] and
                Path(session).suffix == '.jsonl', 'wrong resumed session path')
        argv += ['--resume', session]
    argv += ['--', client['bootstrap_prompt'] if turn < 0 else client['prompts'][turn]]
    require(receipt['argv'] == ['/usr/bin/sandbox-exec', '-p', client['sandbox']['text'], *argv] and
            receipt['env'] == client['env'] and receipt['cwd'] == client['workspace'],
            'changed pinned OMP argv/environment/workspace')
    require(receipt['exit'] == 0 and not receipt.get('error') and
            receipt['cleanup']['reaped'] and receipt['cleanup']['process_group_absent'] and
            not receipt['cleanup']['signals'], 'failed/unclean OMP process')
    require(receipt['confinement'] == {'policy_sha256': client['sandbox']['sha256'],
            'env_sha256': client['env_sha256'], 'controls_verified': True}, 'unconfined OMP process')
    for channel in ('stdout', 'stderr'):
        path = stdout.with_name(channel + '.bin')
        require(path.stat().st_size == receipt[channel + '_bytes'] <= 8 * 1024 * 1024 and
                digest(path) == receipt[channel + '_sha256'], 'changed/bounded real OMP output')
    events = [loads(line) for line in stdout.read_bytes().splitlines() if line.strip()]
    headers = [e for e in events if e.get('type') == 'session']
    require(len(headers) == 1 and headers[0]['id'] == client['session_id'], 'wrong session header')
    assistants, tools, pending, results = [], {}, set(), {}
    for event in events:
        kind = event.get('type')
        if kind == 'message_end':
            message = event['message']
            if message['role'] == 'assistant':
                require(message['model'] == client['model'] and message['provider'] == client['provider'] and
                        not message.get('errorMessage') and message['stopReason'] in ('stop', 'toolUse'),
                        'wrong model or failed native assistant')
                assistants.append(message)
            elif message['role'] == 'toolResult':
                key = message['toolCallId']
                require(key in tools and key not in results and not message.get('isError') and
                        message['toolName'] == tools[key]['start']['toolName'] and
                        message['content'] == tools[key]['end']['result']['content'], 'native tool result mismatch')
                results[key] = message
        elif kind == 'tool_execution_start':
            key = event['toolCallId']
            require(key not in tools and event['toolName'] in ('read', 'write', 'bash'), 'duplicate/unknown tool start')
            tools[key] = {'start': event}
            pending.add(key)
        elif kind == 'tool_execution_end':
            key = event['toolCallId']
            require(key in pending and event['toolName'] == tools[key]['start']['toolName'] and
                    event.get('isError') is False, 'failed/orphan tool execution')
            tools[key]['end'] = event
            pending.remove(key)
    require(assistants and not pending and tools.keys() == results.keys(), 'missing assistant/tool completion')
    final = assistants[-1]
    text = ''.join(b.get('text', '') for b in final['content'] if b['type'] == 'text')
    wanted = bootstrap_content(client['sentinel']) if turn < 0 else final_content(turn, client['sentinel'])
    stripped = text.rstrip()
    require(final['stopReason'] == 'stop' and not any(b['type'] == 'toolCall' for b in final['content']) and
            stripped.endswith(wanted) and
            (stripped == wanted or stripped[-len(wanted) - 1].isspace()) and
            re.findall(r'(?<![A-Za-z0-9_])B6_[A-Za-z0-9_-]+', text) == [wanted],
            'wrong final task marker')
    native_calls = [b for m in assistants for b in m['content'] if b['type'] == 'toolCall']
    require(len(native_calls) == len(tools) and {c['id'] for c in native_calls} == tools.keys(), 'native call/start mismatch')
    for call in native_calls:
        start = tools[call['id']]['start']
        arguments = {k: v for k, v in call['arguments'].items() if k != 'i'}
        require(call['name'] == start['toolName'] and arguments == start['args'], 'executed arguments changed')
    if turn < 0:
        require(not tools, 'bootstrap executed tools')
    else:
        expected = expected_call(turn, Path(client['workspace']), client['sentinel'])
        wanted_args = {k: v for k, v in expected['arguments'].items() if k != 'i' and v is not None}
        matches = [c for c in native_calls if c['name'] == expected['name'] and
                   {k: v for k, v in c['arguments'].items() if k != 'i' and v is not None} == wanted_args]
        require(matches and any(all(piece in text_content(results[c['id']]) for piece in expected['result_contains'])
                               for c in matches), 'missing requested successful task tool')
    return {'valid': True, 'frozen_oracle': oracle_verdict(receipt, client, turn, stdout), 'final_content': text,
            'assistants': assistants, 'tools': tools}


def run_task_turn(client, binary, turn, timeout, *, after=None, evidence_name=None):
    """Run a frozen step; an explicit predecessor permits a genuine post-restart repeat."""
    require(-1 <= turn < len(TURNS), 'invalid task turn')
    require(after is None or turn >= 0, 'bootstrap cannot resume a predecessor')
    root = Path(client['root'])
    label = evidence_name if evidence_name is not None else ('bootstrap' if turn < 0 else f'{turn:02}')
    require(isinstance(label, str) and Path(label).parts == (label,) and label not in ('.', '..'),
            'evidence name must be one relative component')
    evidence = root / 'turns' / label
    require(str(binary.resolve()) == client['binary'] and
            list(file_identity(binary.stat())) == client['file_identity'], 'client binary changed')
    check_controls(client)
    argv = [str(binary.resolve()), *FLAGS, '--provider', client['provider'], '--model', client['model'],
            '--thinking', client['thinking'], '--session-dir', client['session_dir']]
    before = _session_files(client)
    if turn >= 0:
        previous = after if after is not None else (
            'turns/' + ('bootstrap' if turn == 0 else f'{turn - 1:02}') + '/a1-receipt.json')
        prior = loads(safe_bytes(root, previous))
        require(prior['valid'] and before == prior['session_files_after'], 'previous A1 failure/session changed')
        argv += ['--resume', str(_session_path(client))]
    else:
        require(not before, 'bootstrap requires empty session directory')
        argv += ['--session-id', client['session_id']]
    argv += ['--', client['bootstrap_prompt'] if turn < 0 else client['prompts'][turn]]
    original = confined_command(client, argv, evidence, timeout)
    # receipt.json is the original confined process receipt: never rewritten or cleared.
    receipt = dict(original, valid=False, turn=turn, session_id=client['session_id'],
                   session_files_before=before, process_receipt_sha256=digest(evidence / 'receipt.json'))
    if after is not None:
        receipt['resumed_from'] = previous
    try:
        receipt.update(task_output(original, client, turn, evidence / 'stdout.bin'))
        check_controls(client)
        receipt['session_files_after'] = _session_files(client)
        receipt['session_path'] = str(_session_path(client))
    except (OSError, ValueError, KeyError, TypeError) as error:
        receipt.update(valid=False, failure=f'{type(error).__name__}: {error}')
        raise
    finally:
        receipt['frozen_oracle'] = oracle_verdict(original, client, turn, evidence / 'stdout.bin')
        save(evidence / 'a1-receipt.json', receipt)
    return receipt


def _template_controls(model):
    """The pinned OMP vLLM dialect, not an inference about weight architecture.

    ef465a6 catalog taxonomy reads the numeric revision after the bounded
    `qwen` wire-ID prefix: `qwen36-...` is revision 36, not 3.6. Its local
    Qwen >=3.8 policy requires effort even when the CLI requested off.
    Explicit compat suppresses effort emission, but not that enabled state.
    """
    bare = model.strip().lower().rsplit('/', 1)[-1]
    qwen = re.match(r'qwen(?=[-_.:0-9]|$)', bare)
    enabled = False
    if qwen:
        revision = re.search(r'[0-9]+(?:\.[0-9]+)*', bare[len('qwen'):])
        if revision:
            parts = [int(part) for part in revision[0].split('.')]
            enabled = (parts[0], parts[1] if len(parts) > 1 else 0) >= (3, 8)
    result = {'thinking': enabled, 'enable_thinking': enabled}
    if qwen:
        result['preserve_thinking'] = True
    return result


def _request_controls(body, client):
    require(client['thinking'] == 'off' and body['model'] == client['model'] and
            body['stream'] is True and body['stream_options'] == {'include_usage': True},
            'wrong model, thinking request or transport')
    require(body['hf2q_enable_thinking'] is False and 'reasoning' not in body and
            'reasoning_effort' not in body, 'effort changed')
    expected = _template_controls(client['model'])
    kwargs = body.get('chat_template_kwargs')
    require(isinstance(kwargs, dict) and kwargs.keys() == expected.keys() and
            all(kwargs[key] is value for key, value in expected.items()), 'template changes thinking')
    require(all(body.get(k) == v and not isinstance(body.get(k), bool) for k, v in SETTINGS.items()),
            'sampling or budget changed')
    allowed = SETTINGS.keys() | {'model', 'stream', 'stream_options', 'hf2q_enable_thinking',
                                'chat_template_kwargs', 'messages', 'tools', 'tool_choice'}
    require(body.keys() <= allowed, 'unsupported request settings')
    require(body.get('tool_choice', 'auto') == 'auto' and len(body['tools']) == 3 and
            all(tool['type'] == 'function' for tool in body['tools']) and
            {tool['function']['name'] for tool in body['tools']} == {'read', 'write', 'bash'},
            'unrestricted tools or forced call')
    return {'requested_omp_level': client['thinking'],
            'hf2q_enable_thinking': body['hf2q_enable_thinking'],
            'chat_template_kwargs': dict(kwargs)}


def wire_history(client, previous, body, reply, turn, position, receipt, seen):
    """Bind every response to native OMP output and every continuation to real results."""
    thinking = _request_controls(body, client)
    native = receipt['assistants'][position]
    text = ''.join(b.get('text', '') for b in native['content'] if b['type'] == 'text')
    reasoning = ''.join(b.get('thinking', '') for b in native['content'] if b['type'] == 'thinking')
    native_calls = [{k: b[k] for k in ('id', 'name', 'arguments')}
                    for b in native['content'] if b['type'] == 'toolCall']
    require(native.get('responseId') == reply['response_id'] and
            text == reply['content'] and reasoning == reply['reasoning'] and
            native_calls == reply['calls'] and
            native['stopReason'] == ('toolUse' if reply['calls'] else 'stop'),
            'wire/native assistant mismatch')
    messages = body['messages']
    calls, results = complete_history(messages)
    require(calls.keys() == seen, 'foreign/missing historical calls')
    if previous is None:
        # The pinned completions serializer emits zero, one or several ordered
        # system messages. The isolated bootstrap user prompt is mandatory in
        # every dialect; any actual system prefix remains byte-bound thereafter.
        require(turn == -1 and position == 0 and messages and
                all(m['role'] == 'system' and text_content(m).strip() for m in messages[:-1]),
                'missing bootstrap/invalid system prefix')
        tail = messages[-1:]
    else:
        prior_body, prior_reply = previous
        prior = prior_body['messages']
        require(messages[:len(prior)] == prior and body['tools'] == prior_body['tools'], 'rewritten OMP history')
        require(body['chat_template_kwargs'] == prior_body['chat_template_kwargs'], 'changed thinking dialect')
        tail = messages[len(prior):]
        require(tail and tail[0]['role'] == 'assistant' and
                text_content(tail[0]) == prior_reply['content'], 'missing resumed assistant')
        assistant = tail.pop(0)
        historical = [{'id': c['id'], 'name': c['function']['name'],
                       'arguments': loads(c['function']['arguments'])}
                      for c in assistant.get('tool_calls') or []]
        require(historical == prior_reply['calls'], 'rewritten historical tool arguments')
        if position:
            require(len(tail) == len(prior_reply['calls']) and bool(tail), 'missing tool continuation')
            for call, result in zip(prior_reply['calls'], tail):
                require(result['role'] == 'tool' and result['tool_call_id'] == call['id'] and
                        text_content(result) == text_content(receipt['tools'][call['id']]['end']['result']),
                        'wire/actual tool result mismatch')
        else:
            require(not prior_reply['calls'], 'unanswered prior turn')
    if position == 0:
        require(len(tail) == 1 and tail[0]['role'] == 'user', 'missing task prompt')
        display = client['workspace']
        if turn < 0 and display.startswith('/private/tmp/') and Path('/tmp').resolve() == Path('/private/tmp'):
            display = display.removeprefix('/private')
        validate_prompt(tail[0], client['bootstrap_prompt'] if turn < 0 else client['prompts'][turn],
                        display, turn + 1)
    for call in reply['calls']:
        require(call['id'] not in seen and call['id'] in receipt['tools'], 'foreign/duplicate executed call')
        schemas = [t['function']['parameters'] for t in body['tools'] if t['function']['name'] == call['name']]
        require(len(schemas) == 1, 'unknown tool schema')
        schema_valid(call['arguments'], schemas[0])
        require(call['arguments'].keys() <= schemas[0]['properties'].keys(), 'unknown tool argument')
        seen.add(call['id'])
    require(bool(reply['calls']) == (position < len(receipt['assistants']) - 1), 'unexpected final/extra request')
    return thinking
