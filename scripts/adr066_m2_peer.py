#!/usr/bin/env python3
"""Frozen-ledger adapter for standalone, unchanged-engine M2 peers.

Text IDs and native mtmd whole-prefix cases stream selected raw F32LE rows.
Media-prefix digests are explicitly typed; no JSON float logits or M2 verdict.
"""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

SCHEMA = 'hf2q/adr066-m2-peer-v1'
VOCAB = 129280
ROW_BYTES = VOCAB * 4
COMMIT = '237d04487aef89b40e1b564bda5843308ac71b48'
ARCHIVE = 'e3133402a11bb34ea4a80804a6211a710b029cd5037f71cffe29e90cb6517d4f'
LIBRARIES = dict(zip(
    ('llama', 'llama-common', 'ggml', 'ggml-base', 'ggml-cpu', 'ggml-metal', 'ggml-blas', 'ggml-rpc'),
    ('5a194c76aeefbba574f57904edb7427a644db4d6e104d919875dab221a8ed52f',
     '0b0932f276bdeeccdf01ffd92643edfd6b83ae50813513ac2493b998158d3b92',
     'd6761ed15d56591962c45b2f09e62d6dc0dad1529d9f7edbc634ab5665279c21',
     '59dcb96f0812150c380f668505ce37f516466f34c88feb5e9e7dccf71487ab92',
     'd47f960dcf52635e2c2b6a91143f9d46cbcae0c99777056c56ee7eb46e1de5e6',
     '42fcf8d0f3c82bf5e674cb5a53facc1367e62720d39df7c472012bdacbda2cd2',
     '9efcc513016dfb65996c12e273a3b1b601b1de63d9bfe42f882c24a605efbeca',
     '36e2ea47816ee35d75dd6c0b0833f9cfac814a4570c9876ff4bef3140a744a0e')))
LIBRARIES = {f'lib{name}.dylib': value for name, value in LIBRARIES.items()}
LIBRARIES['libmtmd.dylib'] = 'ffc9d33970d56423ccf99f55fa7fd79e678b1e7d7761159d4fec3d9eb1769a6c'
MEDIA_DOMAIN = b'hf2q/adr066-m2-peer-media-prefix-v1\0'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def load_json(raw):
    def invalid(value):
        raise ValueError(f'nonfinite JSON: {value}')
    return json.loads(raw, object_pairs_hook=_object, parse_constant=invalid)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def validate_input(document):
    require(type(document) is dict and {'schema', 'binding', 'cases'} <= document.keys() and
            document.keys() <= {'schema', 'binding', 'cases', 'media_cases'}, 'input fields/schema')
    require(document['schema'] == SCHEMA and type(document['binding']) is dict, 'input schema/binding')
    canonical(document['binding'])
    settings = document['binding'].get('settings')
    require(type(settings) is dict and {'args', 'n_ctx', 'n_batch', 'n_ubatch'} <= settings.keys(), 'binding.settings')
    require(all(type(settings[key]) is int and 0 < settings[key] <= 2**31 - 1
                for key in ('n_ctx', 'n_batch', 'n_ubatch')), 'positive native settings sizes')
    require(settings['n_ubatch'] <= settings['n_batch'] <= settings['n_ctx'], 'batch/context geometry')
    args = settings['args']
    require(type(args) is list and args and all(type(x) is str and '\0' not in x for x in args), 'stock common CLI args')
    require('--' not in args, 'nested CLI separator')
    cases = document['cases']
    media_cases = document.get('media_cases', [])
    require(type(cases) is list and type(media_cases) is list and (cases or media_cases), 'empty cases')
    names = set()
    for case in cases:
        require(type(case) is dict and set(case) == {'name', 'workload', 'ids', 'positions', 'prompt_tokens'},
                'case fields: media/chunks/embeddings are unsupported; use frozen text IDs only')
        require(type(case['name']) is str and case['name'] and case['name'] not in names, 'unique nonempty case name')
        names.add(case['name'])
        require(type(case['workload']) is str and case['workload'] and
                not any(x in case['workload'].lower() for x in ('image', 'media', 'vision', 'mixed', 'audio', 'video')),
                'text workload required; native mtmd selected-position integration is not implemented')
        ids, positions = case['ids'], case['positions']
        require(type(ids) is list and 0 < len(ids) <= settings['n_ctx'], 'token count/context')
        require(type(case['prompt_tokens']) is int and 1 <= case['prompt_tokens'] <= len(ids), 'prompt_tokens boundary')
        require(all(type(token) is int and 0 <= token < VOCAB for token in ids), 'token ID outside vocabulary')
        require(type(positions) is list and positions, 'no selected positions')
        previous = 0
        for position in positions:
            require(type(position) is int and previous < position <= len(ids), 'positions must increase uniquely in range')
            previous = position
    for case in media_cases:
        validate_media_case(case, settings)
        require(case['name'] not in names, 'duplicate text/media case name')
        names.add(case['name'])
    return document


def validate_media_case(case, settings):
    fields = {'name', 'workload', 'prompt_utf8', 'media', 'mmproj', 'chunks', 'tokenization', 'response_ids', 'positions'}
    require(type(case) is dict and set(case) == fields, 'media case fields')
    require(type(case['name']) is str and case['name'], 'nonempty media case name')
    require(type(case['prompt_utf8']) is str and case['prompt_utf8'] and '\0' not in case['prompt_utf8'], 'UTF-8 prompt')
    require(type(case['media']) is list and case['workload'] == ('image' if case['media'] else 'text'), 'still-image or text mtmd control workload')
    for source in [case['mmproj'], *case['media']]:
        require(type(source) is dict and set(source) == {'path', 'sha256'} and
                type(source['path']) is str and source['path'] and '\0' not in source['path'] and
                type(source['sha256']) is str and len(source['sha256']) == 64 and
                all(c in '0123456789abcdef' for c in source['sha256']), 'frozen media/projector path and SHA256')
    tokenization = case['tokenization']
    require(type(tokenization) is dict and set(tokenization) == {'media_marker', 'add_special', 'parse_special'} and
            type(tokenization['media_marker']) is str and tokenization['media_marker'] and
            '\0' not in tokenization['media_marker'] and
            type(tokenization['add_special']) is bool and type(tokenization['parse_special']) is bool, 'frozen native tokenization policy')
    response, positions = case['response_ids'], case['positions']
    require(type(response) is list and 0 < len(response) <= settings['n_ctx'] and
            all(type(token) is int and 0 <= token < VOCAB for token in response), 'frozen response IDs')
    require(type(positions) is list and len(positions) == len(response) and
            all(type(p) is int and p == i + 1 for i, p in enumerate(positions)), 'every response prediction position is required')
    chunks = case['chunks']
    require(type(chunks) is list and chunks, 'frozen ordered native chunks')
    n_past = n_tokens = 0
    for chunk in chunks:
        common = {'type', 'token_count', 'embedding_count', 'start_n_past', 'n_pos'}
        require(type(chunk) is dict and chunk.get('type') in ('text', 'image') and
                set(chunk) == (common | {'ids'} if chunk['type'] == 'text' else common), 'native chunk fields/type')
        require(all(type(chunk[key]) is int and 0 <= chunk[key] <= settings['n_ctx']
                    for key in ('token_count', 'embedding_count', 'start_n_past', 'n_pos')) and
                chunk['start_n_past'] == n_past, 'chunk counts/position continuity')
        if chunk['type'] == 'text':
            require(type(chunk['ids']) is list and len(chunk['ids']) == chunk['token_count'] == chunk['n_pos'] and
                    chunk['embedding_count'] == 0 and
                    all(type(token) is int and 0 <= token < VOCAB for token in chunk['ids']), 'frozen native text IDs')
        else:
            require(chunk['token_count'] == 0 and chunk['embedding_count'] > 0 and chunk['n_pos'] > 0 and case['media'],
                    'image embedding chunk geometry')
        n_past += chunk['n_pos']
        n_tokens += chunk['token_count'] + chunk['embedding_count']
    require(chunks[-1]['type'] == 'text' and chunks[-1]['token_count'] > 0,
            'whole-prefix helper requires a genuine final nonempty text chunk; no image-final/empty-tail fallback')
    require(max(n_past, n_tokens) + len(response) - 1 <= settings['n_ctx'], 'media prefix/response exceeds context')


def media_prefix_identity(case):
    return dict(prompt_utf8_sha256=sha(case['prompt_utf8'].encode('utf-8')),
                media_sha256=[source['sha256'] for source in case['media']],
                mmproj_sha256=case['mmproj']['sha256'], chunks=case['chunks'], tokenization=case['tokenization'])


def media_prefix_hashes(case):
    digest = hashlib.sha256(MEDIA_DOMAIN + canonical(media_prefix_identity(case)))
    for index, token in enumerate(case['response_ids']):
        # Before consuming response token r, this row predicts that token.
        yield digest.hexdigest()
        if index + 1 < len(case['response_ids']):
            digest.update(struct.pack('<I', token))


def write_ledger(path, case, settings):
    with open(path, 'xb') as out:
        out.write(b'M2PEER1\n')
        out.write(struct.pack('<IIIIII', len(case['ids']), len(case['positions']),
                              settings['n_ctx'], settings['n_batch'], settings['n_ubatch'], case['prompt_tokens']))
        for values in (case['ids'], case['positions']):
            for value in values:
                out.write(struct.pack('<I', value))


def check_ledger(path, case, settings):
    with open(path, 'rb') as stream:
        require(stream.read(8) == b'M2PEER1\n', 'ledger magic')
        require(stream.read(24) == struct.pack('<IIIIII', len(case['ids']), len(case['positions']),
                                              settings['n_ctx'], settings['n_batch'], settings['n_ubatch'], case['prompt_tokens']),
                'ledger geometry differs from frozen input')
        for values in (case['ids'], case['positions']):
            for value in values:
                require(stream.read(4) == struct.pack('<I', value), 'ledger IDs/positions differ from frozen input')
        require(stream.read(1) == b'', 'extra ledger bytes')


def prefix_hashes(case):
    """One pass; prediction position p consumes exactly ids[:p], U32LE."""
    digest = hashlib.sha256()
    selected = iter(case['positions'])
    position = next(selected)
    for index, token in enumerate(case['ids'], 1):
        digest.update(struct.pack('<I', token))
        if index == position:
            yield digest.hexdigest()
            position = next(selected, None)
            if position is None:
                return


def decode_row(data):
    require(len(data) == ROW_BYTES, 'truncated raw F32 row')
    row = array.array('f')
    row.frombytes(data)
    if sys.byteorder != 'little':
        row.byteswap()
    require(all(math.isfinite(value) for value in row), 'nonfinite raw F32 row')
    return row


def validate_schedule(records, case, settings):
    require(records and records[0]['type'] == 'settings', 'missing observed settings')
    observed = records[0]
    require(all(observed[key] == settings[key] for key in ('n_ctx', 'n_batch', 'n_ubatch')), 'resolved settings differ from binding')
    require(observed['vocab'] == VOCAB, 'observed vocabulary')
    expected_start = 0
    selected = 0
    for piece in records[1:]:
        require(piece['type'] == 'piece' and piece['start'] == expected_start, 'piece gap/order')
        prefill = expected_start < case['prompt_tokens']
        count = min(settings['n_batch'], case['prompt_tokens'] - expected_start) if prefill else 1
        require(count > 0 and piece['count'] == count and piece['phase'] == ('prefill' if prefill else 'continuation'),
                'piece differs from bounded prefill/scalar greedy continuation schedule')
        expected = []
        while selected < len(case['positions']) and case['positions'][selected] <= expected_start + count:
            position = case['positions'][selected]
            expected.append(dict(position=position, batch_index=position - expected_start - 1, output_index=len(expected)))
            selected += 1
        require(piece['outputs'] == expected, 'wrong positive batch-to-output mapping')
        expected_start += count
    require(expected_start == len(case['ids']) and selected == len(case['positions']), 'incomplete schedule')
    return observed


def media_transport(case, settings, input_directory):
    native = load_json(canonical(case))
    for source in [native['mmproj'], *native['media']]:
        source['path'] = str((input_directory / source['path']).resolve())
    return dict(schema='hf2q/adr066-m2-peer-media-case-v1', settings=settings, case=native)


def validate_media_schedule(records, case, settings):
    require(len(records) == len(case['response_ids']) + 1 and records[0]['type'] == 'settings', 'complete media schedule')
    observed = records[0]
    require(all(observed[key] == settings[key] for key in ('n_ctx', 'n_batch', 'n_ubatch')) and
            observed['vocab'] == VOCAB, 'resolved media settings differ from binding')
    prefix = records[1]
    n_past = sum(chunk['n_pos'] for chunk in case['chunks'])
    require(prefix['type'] == 'prefix' and prefix['method'] == 'mtmd_helper_eval_chunks' and
            prefix['chunks'] == case['chunks'] and prefix['start_n_past'] == 0 and
            prefix['new_n_past'] == n_past and prefix['n_batch'] == settings['n_batch'] and
            prefix['logits_last'] is True and prefix['output'] == dict(position=1, logits_query_index=-1) and
            prefix['internal_submissions'] == 'unobserved inside published mtmd helper', 'whole native prefix invocation/output binding')
    for index, piece in enumerate(records[2:]):
        require(piece == dict(type='piece', phase='continuation', response_input_index=index,
                              start_n_past=n_past + index, count=1,
                              outputs=[dict(position=index + 2, batch_index=0, output_index=0)]),
                'forced response must use actual scalar pieces in order')
    return observed


def _file_identity(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def collect(input_path, output_dir, binary, library_dir):
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir)
    binary, library_dir = Path(binary).resolve(), Path(library_dir).resolve()
    original = input_path.read_bytes()
    document = validate_input(load_json(original))
    settings = document['binding']['settings']
    build_path = binary.parent / 'build-identity.json'
    build_raw = build_path.read_bytes()
    compile_path = binary.parent / 'compile_commands.json'
    compile_raw = compile_path.read_bytes()
    build = load_json(build_raw)
    require(build['schema'] == 'hf2q/adr066-m2-peer-build-v1' and build['peer_commit'] == COMMIT and
            build['archive_sha256'] == ARCHIVE and build['libraries'] == LIBRARIES, 'wrong build identity')
    source_dir = Path(__file__).with_suffix('')
    require(all(build[key] == file_sha(source_dir / name) for key, name in
                [('collector_sha256', 'collect.cpp'), ('media_sha256', 'media.cpp'), ('cmake_sha256', 'CMakeLists.txt')]),
            'collector differs from build identity')
    before = {name: file_sha(library_dir / name) for name in LIBRARIES}
    require(before == LIBRARIES, 'published library digest mismatch')
    # Never silently discard numerical/backend settings outside the frozen CLI.
    overrides = sorted(key for key in os.environ if key.startswith(('DYLD_', 'LLAMA_', 'GGML_', 'MTMD_')))
    require(not overrides, f'unrepresented engine environment settings: {overrides}')
    environment = dict(os.environ)
    media_binary = binary.parent / 'adr066-m2-peer-media'
    binaries = [binary] + ([media_binary] if document.get('media_cases') else [])
    binary_hashes = {str(path): file_sha(path) for path in binaries}
    for path in binaries:
        rpaths = subprocess.check_output(['otool', '-l', str(path)], text=True)
        require(f'path {library_dir} (offset ' in rpaths, 'collector rpath differs from published library directory')
    transports = {case['name']: media_transport(case, settings, input_path.parent)
                  for case in document.get('media_cases', [])}
    source_files = {}
    for transport in transports.values():
        native = transport['case']
        for source in [native['mmproj'], *native['media']]:
            path = source['path']
            if path in source_files:
                require(source_files[path]['sha256'] == source['sha256'], 'conflicting frozen file identities')
                continue
            identity = _file_identity(path)
            require(file_sha(path) == source['sha256'] and _file_identity(path) == identity, 'changed/wrong media or projector bytes')
            source_files[path] = dict(sha256=source['sha256'], stat_identity=identity)
    output_dir.mkdir(parents=True, exist_ok=False)
    adapter_hash = file_sha(__file__)
    manifest = dict(schema='hf2q/adr066-m2-peer-rows-v1', binding=document['binding'],
                    input_sha256=sha(original), input=document, vocab=VOCAB, dtype='F32LE',
                    prefix_hash_encoding='text: U32LE ids[:position]; media: domain+canonical prefix identity+U32LE response_ids[:position-1]',
                    observed_provenance=dict(binaries_sha256=binary_hashes, adapter_sha256=adapter_hash, build=build,
                                             build_identity_sha256=sha(build_raw), libraries=before,
                                             compile_commands=load_json(compile_raw), compile_commands_sha256=sha(compile_raw),
                                             media_source_files=source_files), cases=[])
    frozen_cases = document['cases'] + document.get('media_cases', [])
    for number, case in enumerate(frozen_cases):
        is_media = 'response_ids' in case
        stem = f'case-{number:04d}'
        ledger = output_dir / (stem + ('.media.json' if is_media else '.ids'))
        raw, schedule = output_dir / (stem + '.f32'), output_dir / (stem + '.schedule.jsonl')
        if is_media:
            ledger.write_bytes(canonical(transports[case['name']]) + b'\n')
        else:
            write_ledger(ledger, case, settings)
        ledger_hash = file_sha(ledger)
        command = [str(media_binary if is_media else binary), str(ledger), str(raw), str(schedule), '--', *settings['args']]
        with open(output_dir / (stem + '.stdout'), 'xb') as stdout, open(output_dir / (stem + '.stderr'), 'xb') as stderr:
            subprocess.run(command, env=environment, stdout=stdout, stderr=stderr, check=True)
        require(file_sha(ledger) == ledger_hash and
                all(_file_identity(path) == held['stat_identity'] for path, held in source_files.items()), 'frozen input changed during native collection')
        records = [load_json(line) for line in schedule.read_bytes().splitlines()]
        observed = (validate_media_schedule if is_media else validate_schedule)(records, case, settings)
        require(raw.stat().st_size == len(case['positions']) * ROW_BYTES, 'raw extent/extraneous rows')
        rows = []
        hashes = media_prefix_hashes(case) if is_media else prefix_hashes(case)
        with raw.open('rb') as stream:
            for index, (position, prefix) in enumerate(zip(case['positions'], hashes)):
                data = stream.read(ROW_BYTES)
                decode_row(data)
                row = dict(position=position, byte_offset=index * ROW_BYTES, sha256=sha(data))
                if is_media:
                    row.update(response_input_index=None if position == 1 else position - 2, prefix_media_u32le_sha256=prefix)
                else:
                    row.update(input_index=position - 1, prefix_u32le_sha256=prefix)
                rows.append(row)
        manifest['cases'].append(dict(name=case['name'], workload=case['workload'], raw=raw.name,
                                     raw_bytes=raw.stat().st_size, raw_sha256=file_sha(raw),
                                     ledger=ledger.name, ledger_sha256=ledger_hash,
                                     schedule=schedule.name, schedule_sha256=file_sha(schedule),
                                     observed_settings=observed, command=command, rows=rows,
                                     stdout=stem + '.stdout', stdout_sha256=file_sha(output_dir / (stem + '.stdout')),
                                     stderr=stem + '.stderr', stderr_sha256=file_sha(output_dir / (stem + '.stderr'))))
    require(input_path.read_bytes() == original and build_path.read_bytes() == build_raw and
            compile_path.read_bytes() == compile_raw and file_sha(__file__) == adapter_hash and
            all(file_sha(path) == digest for path, digest in binary_hashes.items()) and
            all(file_sha(library_dir / name) == digest for name, digest in before.items()) and
            all(_file_identity(path) == held['stat_identity'] for path, held in source_files.items()),
            'input/build/binary/library/media binding changed during collection')
    (output_dir / 'manifest.json').write_bytes(canonical(manifest) + b'\n')
    return manifest


def _pathless_media_case(case):
    result = load_json(canonical(case))
    for source in [result['mmproj'], *result['media']]:
        source['path'] = ''
    return result


def iter_rows(directory, *, binding):
    """Validate complete manifest and stream one owned row at a time (no mmap)."""
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    original = manifest_path.read_bytes()
    manifest = load_json(original)
    require(manifest['schema'] == 'hf2q/adr066-m2-peer-rows-v1' and manifest['vocab'] == VOCAB and
            manifest['dtype'] == 'F32LE' and canonical(manifest['binding']) == canonical(binding), 'output schema/binding changed')
    document = validate_input(manifest['input'])
    frozen_cases = document['cases'] + document.get('media_cases', [])
    require(canonical(document['binding']) == canonical(binding) and len(manifest['cases']) == len(frozen_cases),
            'output input binding/case count')
    for case, frozen in zip(manifest['cases'], frozen_cases):
        is_media = 'response_ids' in frozen
        require(case['name'] == frozen['name'] and case['workload'] == frozen['workload'] and
                [row['position'] for row in case['rows']] == frozen['positions'], 'output case/positions changed')
        paths = {}
        for field in ('raw', 'ledger', 'schedule'):
            name = case[field]
            require(type(name) is str and Path(name).name == name, 'unsafe output path')
            paths[field] = directory / name
            require(file_sha(paths[field]) == case[field + '_sha256'], f'changed {field}')
        require(paths['raw'].stat().st_size == case['raw_bytes'] == len(case['rows']) * ROW_BYTES, 'raw extent')
        if is_media:
            transport = load_json(paths['ledger'].read_bytes())
            require(transport['schema'] == 'hf2q/adr066-m2-peer-media-case-v1' and
                    canonical(transport['settings']) == canonical(binding['settings']) and
                    _pathless_media_case(transport['case']) == _pathless_media_case(frozen), 'frozen media transport changed')
        else:
            check_ledger(paths['ledger'], frozen, binding['settings'])
        records = [load_json(line) for line in paths['schedule'].read_bytes().splitlines()]
        (validate_media_schedule if is_media else validate_schedule)(records, frozen, binding['settings'])
        hashes = media_prefix_hashes(frozen) if is_media else prefix_hashes(frozen)
        with paths['raw'].open('rb') as stream:
            for index, (row, prefix) in enumerate(zip(case['rows'], hashes)):
                require(row['byte_offset'] == index * ROW_BYTES, 'row byte offset changed')
                if is_media:
                    require(row['response_input_index'] == (None if row['position'] == 1 else row['position'] - 2) and
                            row['prefix_media_u32le_sha256'] == prefix and 'prefix_u32le_sha256' not in row,
                            'media response/prefix binding changed')
                else:
                    require(row['input_index'] == row['position'] - 1 and row['prefix_u32le_sha256'] == prefix,
                            'text row prefix/index binding changed')
                data = stream.read(ROW_BYTES)
                require(sha(data) == row['sha256'], 'row digest mismatch')
                yield case['name'], row['position'], decode_row(data)
        require(all(file_sha(path) == case[field + '_sha256'] for field, path in paths.items()), 'output changed while reading')
    require(manifest_path.read_bytes() == original, 'manifest changed while reading')


def main():
    from adr066_m2_controls import (image_change_control, mtmd_text_control,
                                   probability_control, repeat_control,
                                   server_control, stock_control)

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate-input')
    validate.add_argument('input')
    run = commands.add_parser('collect')
    for name in ('input', 'output', 'binary', 'libraries'):
        run.add_argument('--' + name, required=True)
    for name in ('stock-control', 'server-control'):
        sub = commands.add_parser(name)
        sub.add_argument('--output', required=True)
        sub.add_argument('--binding', required=True, help='JSON file containing the original binding object')
        sub.add_argument('--stock' if name == 'stock-control' else '--choices', required=True)
        if name == 'stock-control':
            sub.add_argument('--case', required=True)
    text_control = commands.add_parser('mtmd-text-control')
    text_control.add_argument('--output', required=True)
    text_control.add_argument('--binding', required=True)
    text_control.add_argument('--text-case', required=True)
    text_control.add_argument('--media-case', required=True)
    image_control = commands.add_parser('image-change-control')
    image_control.add_argument('--output', required=True)
    image_control.add_argument('--binding', required=True)
    image_control.add_argument('--first-case', required=True)
    image_control.add_argument('--second-case', required=True)
    repeat = commands.add_parser('repeat-control')
    repeat.add_argument('--first', required=True)
    repeat.add_argument('--second', required=True)
    repeat.add_argument('--binding', required=True)
    probabilities = commands.add_parser('probability-control')
    probabilities.add_argument('--output', required=True)
    probabilities.add_argument('--binding', required=True)
    probabilities.add_argument('--stock', required=True)
    probabilities.add_argument('--binary', required=True)
    args = parser.parse_args()
    if args.command == 'repeat-control':
        result = repeat_control(args.first, args.second, binding=load_json(Path(args.binding).read_bytes()))
    elif args.command == 'probability-control':
        result = probability_control(args.output, load_json(Path(args.stock).read_bytes()), args.binary,
                                     binding=load_json(Path(args.binding).read_bytes()))
    elif args.command == 'validate-input':
        validate_input(load_json(Path(args.input).read_bytes()))
        result = dict(valid=True, schema=SCHEMA)
    elif args.command == 'collect':
        result = collect(args.input, args.output, args.binary, args.libraries)
        result = dict(manifest=str(Path(args.output) / 'manifest.json'), cases=len(result['cases']))
    else:
        binding = load_json(Path(args.binding).read_bytes())
        if args.command == 'stock-control':
            result = stock_control(args.output, args.case, args.stock, binding=binding)
        elif args.command == 'server-control':
            result = server_control(args.output, load_json(Path(args.choices).read_bytes()), binding=binding)
        elif args.command == 'mtmd-text-control':
            result = mtmd_text_control(args.output, args.text_case, args.media_case, binding=binding)
        else:
            result = image_change_control(args.output, args.first_case, args.second_case, binding=binding)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    if result.get('passed') is False:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
