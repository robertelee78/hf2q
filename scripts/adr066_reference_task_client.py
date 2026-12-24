#!/usr/bin/env python3
"""Pinned actual OMP subprocesses; no user configuration or credentials are inherited."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from adr066_reference_task_fixture import (
    TURNS, create_fixture, expected_call, final_content, isolated_env, owned_command,
    sha256, turn_prompt, bootstrap_content, bootstrap_prompt, check_controls,
    confined_command, safe_bytes, tree_snapshot,
)
from verify_adr066_reference_lock import file_identity

PIN_VERSION = '19.4.10'
PIN_SIZE = 298318128
PIN_SHA256 = 'd958bb3fa8719de2a32f58a62eb5403ac5a05fd77f90eb9dc14cb6d17bfd3539'
PIN_URL = 'https://github.com/can1357/oh-my-pi/releases/download/v19.4.10/omp-darwin-arm64'
PIN_SOURCE = 'ef465a626f142ab7c31f812dae4a510193e31a6c'
PIN = {'version': PIN_VERSION, 'size': PIN_SIZE, 'sha256': PIN_SHA256,
       'url': PIN_URL, 'source': PIN_SOURCE}
SOURCE_ROOT = f'https://github.com/can1357/oh-my-pi/blob/{PIN_SOURCE}/'
SOURCE_LIMITATIONS = [
    {'limitation': 'SDK transport and empty-completion retries have no public disable setting; '
                   'session retry is disabled, and every unexpected additional request must fail offline validation.',
     'sources': [SOURCE_ROOT + 'packages/ai/src/providers/openai-completions.ts',
                 SOURCE_ROOT + 'packages/ai/src/utils/empty-completion-retry.ts',
                 SOURCE_ROOT + 'packages/coding-agent/src/session/settings-stream-fn.ts']},
    {'limitation': 'Darwin Seatbelt confines tool file access to the isolated root, selected '
                   'binary/Rust/developer toolchains and OS files; outbound TCP is confined to loopback, including native helper IPC.',
     'sources': [SOURCE_ROOT + 'docs/config-usage.md']},
]
FLAGS = ['--print', '--mode', 'json', '--no-tools', '--tools', 'read,write,bash',
         '--no-extensions', '--no-skills', '--no-rules', '--no-context-files',
         '--no-lsp', '--no-pty', '--no-title', '--offline', '--no-prewalk',
         '--no-judge', '--no-spotlight']


def _save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _artifact(binary: Path) -> dict:
    binary = binary.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError('OMP binary must be an executable regular file')
    before = file_identity(binary.stat())
    size = before[2]
    if size != PIN_SIZE:
        raise ValueError(f'OMP artifact size differs from official {PIN_VERSION} pin')
    digest = sha256(binary)
    if file_identity(binary.stat()) != before:
        raise ValueError('OMP artifact changed while hashing')
    if digest != PIN_SHA256:
        raise ValueError(f'OMP artifact SHA256 differs from official {PIN_VERSION} pin')
    return {**PIN, 'binary': str(binary), 'file_identity': list(before)}


def verify_client(binary: Path, scratch: Path) -> dict:
    """Verify the official artifact, then query version/help in new isolated child roots."""
    if not scratch.is_dir() or any(scratch.iterdir()):
        raise ValueError('verification scratch must exist and be empty')
    identity = {'pin': PIN, 'source_limitations': SOURCE_LIMITATIONS, 'verified': False,
                'receipt_path': str(scratch / 'identity.json')}
    try:
        identity.update(_artifact(binary))
        env = isolated_env(scratch)
        version = owned_command([str(binary.resolve()), '--version'], scratch, env, scratch / 'version', 15)
        help_receipt = owned_command([str(binary.resolve()), '--help'], scratch, env, scratch / 'help', 15)
        identity.update({'version_receipt': version, 'help_receipt': help_receipt})
        if list(file_identity(binary.stat())) != identity['file_identity']:
            raise ValueError('OMP artifact changed during version/help inspection')
        version_text = Path(version['stdout_path']).read_text().strip()
        help_text = Path(help_receipt['stdout_path']).read_text()
        if version_text != 'omp/' + PIN_VERSION:
            raise ValueError('OMP --version does not match the pinned version')
        required = ['--mode', '--print', '--no-tools', '--tools', '--no-extensions',
                    '--no-skills', '--no-rules', '--no-context-files', '--no-lsp',
                    '--no-pty', '--no-title', '--offline', '--no-prewalk',
                    '--thinking', '--session-id', '--session-dir', '--resume']
        if any(flag not in help_text for flag in required):
            raise ValueError('pinned OMP help lacks required isolation/resume flags')
        if any(r['exit'] != 0 or 'error' in r or not r['cleanup']['process_group_absent']
               for r in (version, help_receipt)):
            raise ValueError('pinned OMP version/help command failed or leaked an owned group')
        identity['toolchains'] = {}
        for name in ('cargo', 'rustc'):
            tool = owned_command([name, '-Vv'], scratch, env, scratch / name, 10)
            if tool['exit'] != 0 or not tool['cleanup']['process_group_absent']:
                raise ValueError('actual fixture toolchain inspection failed')
            identity['toolchains'][name] = tool
        identity['toolchains']['sdk'] = env['SDKROOT']
        identity['toolchains']['linker'] = env['CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER']
        identity['verified'] = True
    except (OSError, ValueError) as error:
        identity['error'] = str(error)
        _save(scratch / 'identity.json', identity)
        raise ValueError(f'{error}; retained {scratch / "identity.json"}') from error
    _save(scratch / 'identity.json', identity)
    return identity


def sandbox_policy(root: Path, binary: Path, env: dict, proxy_port: int) -> str:
    """Real tool effects must be confined before offline semantic adjudication."""
    if not Path('/usr/bin/sandbox-exec').is_file():
        raise ValueError('Darwin sandbox-exec is required; no unsandboxed fallback')
    developer = subprocess.check_output(['/usr/bin/xcode-select', '-p'], env=env, text=True, timeout=5).strip()
    roots = [root.resolve(), Path(env['RUSTC']).resolve().parent.parent, Path(developer).resolve()]
    quote = lambda path: json.dumps(str(path), ensure_ascii=False)
    return '\n'.join([
        '(version 1)', '(deny default)', '(allow process*)', '(allow sysctl-read)',
        '(allow mach-lookup)', '(allow file-read* (literal "/"))',
        '(allow file-write* ' + ' '.join('(subpath ' + quote(root.resolve() / name) + ')' for name in ('workspace', 'sessions', 'home', 'tmp', 'cargo-home', 'cargo-target', 'agent', 'xdg-config', 'xdg-cache', 'xdg-data', 'xdg-state')) + ' (literal "/dev/null"))',
        '(deny file-write* (literal ' + quote(root.resolve() / 'agent/models.yml') + ') (literal ' + quote(root.resolve() / 'agent/config.yml') + '))',
        '(allow file-read-metadata)', '(allow file-map-executable)',
        '(allow file-read* (subpath "/System") (subpath "/usr") (subpath "/bin") (subpath "/sbin") (subpath "/Library/Apple") (subpath "/dev") (subpath "/private/var/db/timezone"))',
        '(allow file-read* (literal "/private/etc/localtime") (literal "/private/etc/hosts") (literal "/private/etc/resolv.conf") (literal "/private/etc/ssl/openssl.cnf"))',
        '(allow file-read* (literal ' + quote(binary.resolve()) + ') ' + ' '.join('(subpath ' + quote(p) + ')' for p in roots) + ')',
        '(allow network-bind (local tcp "localhost:*"))',
        '(allow network-inbound (local tcp "localhost:*"))',
        '(allow network-outbound (remote tcp "localhost:*"))',
        '(allow network-outbound (literal "/private/var/run/syslog"))',
        '(allow network* (subpath ' + quote(root.resolve()) + '))',
    ]) + '\n'


def prepare_client(root: Path, binary: Path, proxy_port: int, model: str,
                   thinking: str, sentinel: str, request_settings: dict | None = None,
                   *, hf2q_family: str | None = None) -> dict:
    """Prepare one entirely new client; the collection owner verifies the shared binary once."""
    if thinking not in ('off', 'low', 'medium', 'high', 'max'):
        raise ValueError('thinking must be off, low, medium, high, or max')
    if not isinstance(proxy_port, int) or not 1 <= proxy_port <= 65535:
        raise ValueError('invalid loopback proxy port')
    if not model or any(c in model for c in '\r\n\0'):
        raise ValueError('model must be a nonempty single-line identifier')
    root = root.absolute()
    root.mkdir(parents=True, exist_ok=False)
    env = isolated_env(root)
    workspace = root / 'workspace'
    fixture = create_fixture(workspace, sentinel)
    session_dir = root / 'sessions'
    session_dir.mkdir()
    (root / 'turns').mkdir()
    session_id = str(uuid.uuid4())
    provider = 'hf2q' if hf2q_family else 'b6-reference'
    models, settings = client_config(proxy_port, model, thinking, request_settings, provider)
    _save(root / 'agent/models.yml', models)
    _save(root / 'agent/config.yml', settings)
    config_sha256 = {name: sha256(root / 'agent' / name) for name in ('models.yml', 'config.yml')}
    policy = root / 'sandbox.sb'
    policy.write_text(sandbox_policy(root, binary, env, proxy_port))
    record = {'root': str(root), 'workspace': str(workspace), 'session_dir': str(session_dir),
              'provider': provider,
              'session_id': session_id, 'sentinel': sentinel, 'model': model, 'thinking': thinking,
              'config_sha256': config_sha256, 'env': env, 'binary': str(binary.resolve(strict=True)),
              'file_identity': list(file_identity(binary.stat())),
              'sandbox': {'path': str(policy), 'sha256': sha256(policy), 'enforced': True,
                          'text': policy.read_text()},
              'pin': PIN, 'fixture_initial': fixture, 'source_limitations': SOURCE_LIMITATIONS,
              # Preserve identical prompts on both sides of the B6 1017 comparison.
              'bootstrap_prompt': bootstrap_prompt(workspace, sentinel,
                  thinking=hf2q_family == '0731' and thinking != 'off'),
              'prompts': [turn_prompt(turn, workspace, sentinel) for turn in range(len(TURNS))]}
    record['env_sha256'] = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    record['directory_identity'] = {
        name: [info.st_dev, info.st_ino]
        for name in ('.', 'workspace', 'sessions', 'agent', 'home', 'tmp', 'cargo-home',
                     'cargo-target', 'xdg-config', 'xdg-cache', 'xdg-data', 'xdg-state')
        for info in [(root / name).lstat()]}
    _save(root / 'client.json', record)
    return record


def _session_files(client: dict) -> dict[str, str]:
    root = Path(client['session_dir'])
    return {str(root / name): entry['sha256'] for name, entry in tree_snapshot(root).items()
            if entry['type'] == 'file' and name.endswith('.jsonl')}


def _session_path(client: dict) -> Path:
    matches = []
    for name in _session_files(client):
        path = Path(name)
        for line in safe_bytes(Path(client['session_dir']), str(path.relative_to(client['session_dir']))).decode().splitlines():
            entry = json.loads(line)
            if entry.get('type') == 'session':
                if entry.get('id') == client['session_id']:
                    matches.append(path)
                break
    if len(matches) != 1:
        raise ValueError('exactly one persisted session with the assigned UUID is required for resume')
    return matches[0]


def _validate_output(receipt: dict, client: dict, turn: int) -> None:
    if receipt['stdout_bytes'] > 8 * 1024 * 1024 or receipt['stderr_bytes'] > 8 * 1024 * 1024:
        raise ValueError('client output exceeds bounded evidence size')
    events = [json.loads(line) for line in Path(receipt['stdout_path']).read_text().splitlines() if line.strip()]
    headers = [event for event in events if event.get('type') == 'session']
    if len(headers) != 1 or headers[0].get('id') != client['session_id']:
        raise ValueError('JSON print output has no unique assigned session header')
    messages = [event['message'] for event in events if event.get('type') == 'message_end']
    assistants = [message for message in messages if message.get('role') == 'assistant']
    if not assistants:
        raise ValueError('client emitted no completed assistant response')
    last = assistants[-1]
    text = ''.join(block.get('text', '') for block in last.get('content', []) if block.get('type') == 'text')
    expected_text = bootstrap_content(client['sentinel']) if turn == -1 else final_content(turn, client['sentinel'])
    if text != expected_text or last.get('stopReason') != 'stop' or last.get('errorMessage'):
        raise ValueError('client final response/finish does not match its own exact turn marker')
    starts = [event for event in events if event.get('type') == 'tool_execution_start']
    results = [event for event in events if event.get('type') == 'tool_execution_end']
    if turn == -1:
        if starts or results:
            raise ValueError('session bootstrap executed an unplanned tool')
        receipt['final_content'] = text
        return
    expected = expected_call(turn, Path(client['workspace']), client['sentinel'])
    if len(starts) != 1 or len(results) != 1 or starts[0].get('toolName') != expected['name']:
        raise ValueError('client must execute exactly the one requested real tool')
    if results[0].get('isError'):
        raise ValueError('actual client tool failed')
    receipt['final_content'] = text
    receipt['tool_name'] = expected['name']
    receipt['tool_call_id'] = starts[0].get('toolCallId')


def run_turn(client: dict, binary: Path, turn: int, timeout: float) -> dict:
    if not -1 <= turn < len(TURNS):
        raise ValueError('turn must be bootstrap -1 or coding 0..5')
    root = Path(client['root'])
    evidence = root / 'turns' / ('bootstrap' if turn == -1 else f'{turn:02d}')
    argv = [str(binary.resolve()), *FLAGS, '--provider', client['provider'],
            '--model', client['model'], '--thinking', client['thinking'],
            '--session-dir', client['session_dir']]
    prelaunch_error, before = None, {}
    try:
        if str(binary.resolve()) != client['binary']:
            raise ValueError('client binary changed from prepared artifact')
        if list(file_identity(binary.stat())) != client['file_identity']:
            raise ValueError('client binary stat identity changed from prepared artifact')
        check_controls(client)
        if turn >= 0:
            previous = 'turns/' + ('bootstrap' if turn == 0 else f'{turn - 1:02d}') + '/receipt.json'
            if json.loads(safe_bytes(root, previous)).get('error'):
                raise ValueError('resumption requires the immediately preceding successful turn receipt')
            argv += ['--resume', str(_session_path(client))]
        elif _session_files(client):
            raise ValueError('session bootstrap requires an empty session directory')
        else:
            argv += ['--session-id', client['session_id']]
        before = _session_files(client)
    except (OSError, ValueError) as error:
        prelaunch_error = str(error)
    argv += ['--', client['bootstrap_prompt'] if turn == -1 else client['prompts'][turn]]
    if prelaunch_error:
        evidence.mkdir(parents=True, exist_ok=False)
        stdout_path, stderr_path = evidence / 'stdout.bin', evidence / 'stderr.bin'
        stdout_path.touch()
        stderr_path.touch()
        receipt = {'argv': argv, 'env': client['env'], 'pid': None, 'exit': None,
                   'error': prelaunch_error, 'cleanup': {'reaped': True, 'process_group_absent': True},
                   'started_ns': time.monotonic_ns(), 'finished_ns': time.monotonic_ns(),
                   'stdout_path': str(stdout_path), 'stderr_path': str(stderr_path),
                   'stdout_sha256': sha256(stdout_path), 'stderr_sha256': sha256(stderr_path),
                   'stdout_bytes': 0, 'stderr_bytes': 0, 'receipt_path': str(evidence / 'receipt.json')}
    else:
        receipt = confined_command(client, argv, evidence, timeout)
    receipt.update({'session_id': client['session_id'], 'turn': turn, 'session_files_before': before})
    try:
        if 'error' in receipt:
            raise ValueError(receipt['error'])
        receipt['session_files_after'] = _session_files(client)
        if receipt['exit'] != 0 or not receipt['cleanup']['process_group_absent']:
            raise ValueError('OMP failed or left an owned process group')
        _validate_output(receipt, client, turn)
        receipt['session_path'] = str(_session_path(client))
    except (OSError, ValueError, KeyError, TypeError) as error:
        receipt['error'] = str(error)
    _save(evidence / 'receipt.json', receipt)
    if 'error' in receipt:
        raise ValueError(f'{receipt["error"]}; retained {evidence / "receipt.json"}')
    return receipt


def client_config(proxy_port: int, model: str, thinking: str,
                  request_settings: dict | None, provider: str) -> tuple[dict, dict]:
    # Explicit compatibility selects the wire dialect without online detection/probe completions.
    extra = dict(request_settings or {})
    extra['hf2q_enable_thinking' if provider == 'hf2q' else 'enable_thinking'] = thinking != 'off'
    if thinking != 'off':
        extra['reasoning_effort'] = thinking
    else:
        extra.pop('reasoning_effort', None)
    output_tokens = extra.get('max_tokens', 2048)
    if not isinstance(output_tokens, int) or output_tokens <= 0:
        raise ValueError('max_tokens must be a positive integer')
    compat = {'supportsStore': False, 'supportsDeveloperRole': False,
              'supportsReasoningEffort': False, 'supportsUsageInStreaming': True,
              'maxTokensField': 'max_tokens', 'supportsStrictMode': False,
              'toolStrictMode': 'none', 'thinkingFormat': 'chat-template',
              'reasoningDisableMode': 'chat-template-thinking-false',
              'extraBody': extra}
    efforts = ['low', *(['medium'] if thinking == 'medium' else []), 'high', 'max']
    models = {'providers': {provider: {
        'type': 'vllm', 'api': 'openai-completions',
        'baseUrl': f'http://127.0.0.1:{proxy_port}/v1',
        'apiKey': 'b6-isolated-nonsecret', 'authHeader': False,
        'disableStrictTools': True,
        'models': [{'id': model, 'name': 'B6 pinned reference task' if provider == 'b6-reference' else 'E6 hf2q',
                    'reasoning': True,
                    'thinking': {'mode': 'effort', 'efforts': efforts, 'defaultLevel': 'low'},
                    'input': ['text'], 'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0},
                    'contextWindow': 131072, 'maxTokens': output_tokens, 'compat': compat}],
    }}}
    settings = {
        'auth': {'encrypt': False},
        'modelRoles': {role: f'{provider}/{model}' for role in ('default', 'smol', 'slow')},
        'defaultThinkingLevel': thinking,
        'retry': {'enabled': False, 'maxRetries': 0, 'modelFallback': False,
                  'usageAwareFallback': False, 'fallbackChains': {}},
        'contextPromotion': {'enabled': False},
        'compaction': {'enabled': False, 'midTurnEnabled': False, 'asyncEnabled': False,
                       'idleEnabled': False, 'autoContinue': False, 'supersedeReads': False,
                       'dropUseless': False},
        'providers': {'cacheWarming': 'off',
                      'openaiWebsockets': 'off', 'openaiResponsesWebsockets': False},
        'prewalk': {'enabled': False, 'auto': 'off'},
        'tools': {'intentTracing': True, 'maxTimeout': 30, 'outputMaxColumns': 0},
        'edit': {'autoRepair': {'enabled': False}},
        'shellMinimizer': {'enabled': False}, 'bash': {'direnv': 'off'},
        'autolearn': {'enabled': False}, 'memory': {'backend': 'off'},
        'ttsr': {'enabled': False, 'judge': 'off', 'builtinRules': False},
        'features': {'unexpectedStopDetection': 'none'},
        'includeWorkspaceTree': False, 'images': {'describeForTextModels': False},
    }
    # JSON is valid YAML. Only these new isolated files are read by OMP.
    return models, settings
