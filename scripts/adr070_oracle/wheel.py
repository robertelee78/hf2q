"""Opt-in executable reference only. Enter via reference.renderer after authenticating R."""
import base64
import json

from .common import compare
from . import render


def template(data):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment()
    env.filters['tojson'] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)

    def refuse(message):
        raise ValueError(message)

    env.globals['raise_exception'] = refuse
    # Generation tags annotate loss masks; neither emits text.
    text = data.decode().replace('{%- generation -%}', '').replace('{%- endgeneration -%}', '')
    return env.from_string(text)


def tokenizer(data, tok):
    import tiktoken
    from tokenizers import Tokenizer
    hf = Tokenizer.from_str(data['tokenizer.json'].decode())
    # Pass added-token spellings through ordinary BPE instead of matching them.
    hf.encode_special_tokens = True
    spec = json.loads(data['tokenizer.json'])
    pattern = spec['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    ranks = {base64.b64decode(k): int(v) for k, v in map(bytes.split, data['tiktoken/tokenizer.model'].splitlines())}
    controls = {int(k): v['content'] for k, v in json.loads(data['tokenizer_config.json'])['added_tokens_decoder'].items()}
    # H's flat rank file also contains all 60 reserved tokens. Never build
    # the ordinary encoder from the entire file.
    for rank, text in controls.items():
        compare(rank, ranks.pop(text.encode()), 'reserved rank')
    compare(len(spec['model']['vocab']), len(ranks), 'H ordinary vocab')
    enc = tiktoken.Encoding(name='H', pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    compare(199998, len(ranks), 'ordinary rank count')
    for text, rank in ranks.items():
        compare(text, tok.decode_bytes([rank]), f'ordinary bytes at {rank}')
    diff = {str(k): tok.decode([k]) for k, v in controls.items() if tok.decode([k]) != v}
    compare({'200020': '<|content_audio_input|>', '200023': '<|audio|>', '200043': '<|audio_end|>'}, diff,
            'reserved spelling differences')

    def ordinary(text):
        ids = enc.encode_ordinary(text)
        compare(ids, hf.encode(text, add_special_tokens=False).ids, 'H BPE')
        compare(ids, tok.encode_ordinary(text), 'R BPE')
        return ids

    for spelling in controls.values():
        ordinary(spelling)
    for text in ["He'll rewrite HTTPServer1234567.\r\n", 'a  \t\n bᚠe\u0301界', ' +!!!//\n  ', ''.join(controls.values())]:
        ordinary(text)
    return ordinary, controls, diff


def content(message):
    if message.author.kind.name != 'Model':
        raise ValueError('R returned non-model content for generated turn')
    item = message.content
    kind = type(item).__name__
    if kind in ('Text', 'Thinking'):
        return [kind, item.text]
    if kind == 'InvokeTool':
        if item.text is not None:
            return ['InvokeText', message.author.name, item.text, item.tool_call_id]
        return [kind, item.name, [[arg.name, arg.value] for arg in item.args], item.tool_call_id]
    if kind != 'ModelEndSampling':
        raise ValueError(f'unexpected R output: {kind}')
    return [kind]


def parsed(parser, tokens, expected, name):
    from tml_renderers import chat
    from tml_renderers.parse_errors import ParseError
    report = {'ids': tokens}
    for stride in (0, 1, 3):
        completed, counts, chunks = [], [], []
        try:
            if stride == 0:
                result = parser.parse_tokens(tokens)
                completed = [content(m) for m in result.messages]
                counts = result.token_counts
            else:
                with parser.parse_stream() as stream:
                    for start in range(0, len(tokens) + stride, stride):
                        updates = stream.feed(tokens[start:start + stride]) if start < len(tokens) else stream.finish()
                        for event in updates:
                            item = event.update
                            if isinstance(item, chat.Message):
                                completed.append(content(item))
                                counts.append(event.num_tokens)
                            elif isinstance(item, chat.StreamingContent):
                                chunks.append([start, type(item.content).__name__, item.content.text])
        except ParseError as error:
            if chunks:
                raise ValueError('partial malformed tool call leaked') from error
            if not isinstance(expected, str) or expected not in str(error) or completed:
                raise
            report[f'error{stride}'] = str(error)
            continue
        compare(expected, completed, f'{name}/parser/{stride}')
        compare(len(tokens), sum(counts), name + '/accounting')
        if stride:
            compare(report['counts'], counts, name + '/stream/counts')
            visible = ''.join(c[1] for c in completed if c[0] in ('Text', 'Thinking'))
            compare(visible, ''.join(c[2] for c in chunks), name + '/stream/content')
            if stride == 1:
                report['chunks'] = chunks
        else:
            report.update(messages=completed, counts=counts)
    if name == 'utf8':
        compare([[4, 'Text', 'ᚠ']], report['chunks'], 'split UTF-8 completion')
    return report


def exercise(data):
    from tml_renderers import chat, renderers
    renderer = renderers.Inkling2(.9)
    compare([render.EOS], renderer.stop(), 'R stops')
    ordinary, controls, diff = tokenizer(data, renderer.tokenizer)
    jinja = template(data['chat_template.jinja'])

    def check(messages, tools, level, *, template_level=None, check_jinja=True):
        canonical = render.canonicalize(messages)
        spans = render.spans(canonical, tools, level)
        if check_jinja:
            args = {} if template_level is None else dict(reasoning_effort=template_level)
            text = ''.join(controls[x] if isinstance(x, int) else x for x in spans)
            compare(text, jinja.render(messages=canonical, tools=tools, **args), 'H template')
        return render.encode(spans, ordinary)

    def flatten(spans):
        tokens = []
        for wrapper in spans:
            span = wrapper.span
            if isinstance(span, chat.ImageAssetPointerTokenSpan):
                tokens.extend([render.PATCH] * span.num_tokens)
            else:
                tokens.extend(span.tokens)
        return tokens

    openai = chat.OpenAIMessage.from_openai_chat_dicts
    prompt = [{'role': 'user', 'content': 'Hi'}]
    report = {'reserved_differences': diff, 'stops': renderer.stop(), 'effort': {}}
    for key in [None, *render.EFFORT, .99]:
        level = render.effort(key)
        expected = check(prompt, [], level, template_level=key)
        actual, _ = renderers.Inkling2(level).render_for_completion(openai(prompt))
        compare(expected, flatten(actual), f'effort={key}')
        report['effort']['absent' if key is None else str(key)] = expected
    for key, observed in [(None, None), (1., 1.), (.125, .12), (.545, .55), (.575, .57), (.0051, 0.)]:
        actual, _ = renderers.Inkling2(key).render_for_completion(openai(prompt))
        ids = flatten(actual)
        compare(check(prompt, [], observed, check_jinja=False), ids, f'R raw effort={key}')
        report['effort'][f'R:{key}'] = ids
        if key is not None and key < 1:
            report['effort'][f'H:{key}'] = check(prompt, [], key, template_level=key)
    try:
        jinja.render(messages=prompt, reasoning_effort=1.)
    except ValueError as exc:
        compare('reasoning_effort must be in [0.0, 0.99]', str(exc), 'H rejects one')
    else:
        raise ValueError('H admitted effort 1')

    messages, tools = render.examples()
    converted = openai(messages, tools)
    # R inserts a tool declaration as a separate leading system message.
    prefix, parser = renderer.render_for_completion(converted[:-3])
    answer = check(messages[:3], tools, .9)
    prompt_ids = check(messages[:2], tools, .9)
    compare(prompt_ids, flatten(prefix), 'R/prompt')
    completed, _ = renderer.render_for_completion(converted[:-2])
    compare(answer, flatten(completed), 'R/history')
    compare(prompt_ids, answer[:len(prompt_ids)], 'stable prefix')
    completion = answer[len(prompt_ids):]
    calls = render.canonicalize(messages)[2]['tool_calls']
    expected = [['Thinking', 'Check ᚠ'], ['Text', 'On it.']]
    for i, call in enumerate(calls):
        fn = call['function']
        args = [[k, render.compact(v)] for k, v in fn['arguments'].items()]
        expected.append(['InvokeTool', fn['name'], args, f"functions.{fn['name']}:{i}"])
    expected.append(['ModelEndSampling'])
    report['multiple'] = parsed(parser, completion, expected, 'multiple')
    bridge, suffix, next_parser = renderer.bridge_to_next_turn(completed, converted[:-2], converted[-2:])
    full = check(messages, tools, .9)
    compare(full, flatten(bridge), 'R/bridge')
    compare(full[len(answer):], flatten(suffix), 'R/delta')
    compare(full, answer + flatten(suffix), 'R/append')
    report.update(messages=messages, tools=tools, prompt=prompt_ids, bridge=flatten(suffix))
    report['parser'] = {name: parsed(next_parser, render.encode(parts, ordinary), result, name)
                        for name, (parts, result) in render.parse_cases().items()}

    for role, author in [('user', chat.AuthorKind.User), ('tool', chat.AuthorKind.Tool)]:
        name = 'run' if role == 'tool' else None
        msg = chat.Message(chat.ImagePointer('image', chat.ImageFormat.Png, 83, 41), chat.Author(author, name))
        actual, _ = renderer.render_for_completion([msg])
        image = [{'role': role, 'name': name, 'content': [{'type': 'image'}]}]
        spans = render.spans(image)
        text = ''.join(controls[x] if isinstance(x, int) else x for x in spans)
        compare(text, jinja.render(messages=image), f'H/{role}/image')
        index = spans.index(render.PATCH)
        spans[index:index + 1] = render.image_tokens(83, 41)
        expected = render.encode(spans, ordinary)
        compare(expected, flatten(actual), f'R/{role}/image')
        report[f'{role}_image'] = expected
    return report
