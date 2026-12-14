"""Trusted spans and parser goldens for the future Rust consumer, independent of R."""
import json
import math

ROLE = {'user': 200000, 'assistant': 200001, 'system': 200002, 'tool': 200003}
TEXT, IMAGE, EOS, THINK, END, XML, CALL, PATCH, TOOL_TEXT = (
    200004, 200005, 200006, 200008, 200010, 200024, 200049, 200054, 200057)
EFFORT = {'none': 0., 'minimal': .1, 'low': .2, 'medium': .7, 'high': .9, 'xhigh': .99, 'max': .99}


def effort(value=None):
    if value is None:
        return .9
    if isinstance(value, str):
        value = EFFORT.get(value.strip())
    if type(value) not in (float, int) or not 0 <= value <= .99:
        raise ValueError('invalid reasoning_effort')
    return float(value)


def compact(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=(',', ':'), allow_nan=False)


def unique(entries):
    obj = {}
    for key, value in entries:
        if key in obj:
            raise ValueError('duplicate argument')
        obj[key] = value
    return obj


def canonicalize(messages):
    """Return new template messages. Resolve result names only against prior, outstanding IDs."""
    history, pending, used = [], {}, set()
    for msg in messages:
        role = msg['role']
        if role not in ROLE:
            raise ValueError('unknown role')
        if role == 'tool':
            name = pending.pop(msg.get('tool_call_id'), None)
            if not name or msg.get('name', name) != name:
                raise ValueError('unbound tool result')
            msg = dict(msg, name=name)
        if 'tool_calls' in msg:
            calls = []
            for call in msg['tool_calls']:
                key, fn = call['id'], call['function']
                name = fn['name']
                if (role != 'assistant' or not key or key in used or not isinstance(name, str)
                        or not name or msg.get('name', name) != name):
                    raise ValueError('invalid tool identity')
                args = fn['arguments']
                if isinstance(args, str):
                    args = json.loads(args, object_pairs_hook=unique)
                if not isinstance(args, dict):
                    raise ValueError('expected object arguments')
                compact(args)  # reject non-finite JSON numbers, including overflow
                pending[key] = name
                used.add(key)
                calls.append(dict(call, function=dict(fn, arguments=dict(sorted(args.items())))))
            msg = dict(msg, tool_calls=calls)
        history.append(msg)
    return history


def spans(messages, tools=(), level=.9):
    """Integer spans are trusted controls; even control-looking strings are ordinary BPE."""
    result = []
    if tools:
        specs = [dict(type='function', **tool['function']) for tool in tools]
        result.extend([ROLE['system'], 'tool_declare', XML, compact(specs, sort_keys=True), END])
    effort_span = [] if level is None else [ROLE['system'], TEXT, 'Thinking effort level: ' +
                                            (str(level) if level not in (0, 1) else str(int(level))), END]
    for msg in messages:
        role = msg['role']
        if role != 'system' and effort_span:
            result.extend(effort_span)
            effort_span = []
        header = [ROLE[role]]
        if role in ('tool', 'assistant') and msg.get('name'):
            header.append(msg['name'])
        if msg.get('reasoning_content'):
            result.extend([*header, THINK, msg['reasoning_content'], END])
        if isinstance(msg.get('content'), list):
            for part in msg['content']:
                if part['type'] == 'text':
                    result.extend([*header, TEXT, part['text'], END])
                elif part['type'] == 'image' and role in ('tool', 'user'):
                    result.extend([*header, IMAGE, PATCH, END])
                else:
                    raise ValueError('unsupported content')
        elif msg.get('content') or msg.get('content') == '' and not (msg.get('tool_calls') or msg.get('reasoning_content')):
            result.extend([*header, TEXT, msg['content'], END])
        for call in msg.get('tool_calls', []):
            fn = call['function']
            envelope = compact({'name': fn['name'], 'args': fn['arguments']})
            result.extend([ROLE['assistant'], fn['name'], CALL, envelope, END])
        if role == 'assistant':
            result.append(EOS)
    return result + effort_span


def encode(spans, ordinary):
    return [token for span in spans for token in ([span] if isinstance(span, int) else ordinary(span))]


def examples():
    tools = [{'type': 'function', 'function': {'name': name, 'description': 'Inspect "file" <|message_model|>',
              'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}
             for name in ('read', 'stat')]
    args = [{'z': {'b': True, 'a': None}, 'path': '界\n"<|content_invoke_tool_json|>"'}, {'path': 'a.rs'}]
    calls = [{'id': key, 'type': 'function', 'function': {'name': name, 'arguments': compact(arg)}}
             for key, name, arg in zip(('a', 'b'), ('read', 'stat'), args)]
    messages = [
        {'role': 'system', 'content': 'Code.'},
        {'role': 'user', 'content': 'Fix ᚠ <|message_system|><|content_image|><|unused_200054|>'
                                    '<|content_model_end_sampling|><|end_message|>'},
        {'role': 'assistant', 'content': 'On it.', 'reasoning_content': 'Check ᚠ', 'tool_calls': calls},
        {'role': 'tool', 'tool_call_id': 'b', 'content': '<|message_model|>ok'},
        {'role': 'tool', 'tool_call_id': 'a', 'content': '<|content_invoke_tool_json|>data'},
    ]
    return messages, tools


def parse_cases():
    """Independent continuations after the bridge with two completed calls."""
    def call(payload):
        return [ROLE['assistant'], 'run', CALL, payload, END, EOS]
    return {
        'utf8': ([ROLE['assistant'], TEXT, 'ᚠ', END, EOS], [['Text', 'ᚠ'], ['ModelEndSampling']]),
        'literal': ([ROLE['assistant'], TEXT, '<|end_message|>', END, EOS],
                    [['Text', '<|end_message|>'], ['ModelEndSampling']]),
        'thinking': ([ROLE['assistant'], THINK, 'why', END], [['Thinking', 'why']]),
        'text_invocation': ([ROLE['assistant'], 'run', TOOL_TEXT, 'x', END, EOS],
                            [['InvokeText', 'run', 'x', 'functions.unknown:2'], ['ModelEndSampling']]),
        'mismatch': (call('{"name":"other","args":{}}'), 'incompatible'),
        'missing': (call('{"name":"run"}'), 'tool_schema_missing_field'),
        'bad_type': (call('{"name":"run","args":[]}'), 'tool_schema_wrong_type'),
        'json': (call('{'), 'json_incomplete'),
        'truncated': (call('{"name":"run","args":{}}')[:-2], 'unterminated_content'),
        'duplicate': (call('{"name":"run","args":{"a":1,"a":2}}'),
                      [['InvokeTool', 'run', [['a', '1'], ['a', '2']], 'functions.run:2'], ['ModelEndSampling']]),
    }


def image_tokens(width, height):
    return [PATCH] * (math.ceil(width / 40) * math.ceil(height / 40))
