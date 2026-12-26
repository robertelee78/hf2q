"""Native readout controls; no model execution or numerical acceptance policy."""
import math
from pathlib import Path
import struct
import subprocess

from adr066_m2_peer import (COMMIT, ROW_BYTES, VOCAB, canonical, file_sha, iter_rows,
                            load_json, media_prefix_hashes, prefix_hashes, require, sha)


def stock_tensor_offsets(path):
    """Read GGUF metadata only; stock's swapped declared shape is NOT reshaped."""
    with open(path, 'rb') as stream:
        def unpack(fmt):
            size = struct.calcsize(fmt)
            data = stream.read(size)
            require(len(data) == size, 'truncated GGUF metadata')
            return struct.unpack(fmt, data)[0]
        def string():
            length = unpack('<Q')
            require(length <= 16 * 1024 * 1024, 'oversized GGUF string')
            value = stream.read(length)
            require(len(value) == length, 'truncated GGUF string')
            return value.decode()
        def value(kind):
            formats = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
            if kind == 8:
                return string()
            if kind == 9:
                item, length = unpack('<I'), unpack('<Q')
                require(length <= 10**7 and item != 9, 'invalid GGUF metadata array')
                for _ in range(length):
                    value(item)
                return None
            require(kind in formats, 'unknown GGUF metadata type')
            return unpack(formats[kind])
        require(stream.read(4) == b'GGUF' and unpack('<I') == 3, 'GGUF v3 required')
        count, n_meta = unpack('<Q'), unpack('<Q')
        require(count <= 1024 and n_meta <= 100000, 'GGUF header geometry')
        alignment = 32
        for _ in range(n_meta):
            key, item = string(), value(unpack('<I'))
            if key == 'general.alignment':
                alignment = item
        require(type(alignment) is int and 0 < alignment <= 1024 * 1024, 'GGUF alignment')
        tensors = {}
        for _ in range(count):
            name, dimensions = string(), unpack('<I')
            require(0 < dimensions <= 4 and name not in tensors, 'GGUF tensor declaration')
            shape = [unpack('<Q') for _ in range(dimensions)]
            shape.extend([1] * (4 - dimensions))
            kind, offset = unpack('<I'), unpack('<Q')
            tensors[name] = dict(shape=shape, kind=kind, offset=offset)
        base = (stream.tell() + alignment - 1) // alignment * alignment
        for tensor in tensors.values():
            tensor['offset'] += base
        return tensors


def stock_control(directory, case_name, stock_path, *, binding):
    manifest = load_json((Path(directory) / 'manifest.json').read_bytes())
    matches = [case for case in manifest['input']['cases'] if case['name'] == case_name]
    require(len(matches) == 1, 'unknown stock control case')
    case = matches[0]
    tensors = stock_tensor_offsets(stock_path)
    require(case['prompt_tokens'] == len(case['ids']) <= binding['settings']['n_batch'],
            'stock control requires all IDs in one identical prefill piece')
    require(tensors['tokens']['kind'] == 26 and tensors['tokens']['shape'] == [len(case['ids']), 1, 1, 1] and
            tensors['logits']['kind'] == 0 and tensors['logits']['shape'] == [len(case['ids']), VOCAB, 1, 1], 'stock tensor declarations')
    compared = 0
    with open(stock_path, 'rb') as stock, open(Path(directory) / next(c['raw'] for c in manifest['cases'] if c['name'] == case_name), 'rb') as raw:
        stock.seek(tensors['tokens']['offset'])
        require(stock.read(len(case['ids']) * 4) == b''.join(struct.pack('<I', x) for x in case['ids']), 'stock tokens differ; no parser reconstruction allowed')
        for name, position, _row in iter_rows(directory, binding=binding):
            if name != case_name:
                continue
            stock.seek(tensors['logits']['offset'] + (position - 1) * ROW_BYTES)
            # Actual stock write is logits_data[i*n_vocab+j], despite its [n_tokens,n_vocab] declaration.
            require(stock.read(ROW_BYTES) == raw.read(ROW_BYTES), f'stock bit-equality failed at {position}')
            compared += 1
    return dict(control='unmodified-stock-results-bit-equality', case=case_name, rows=compared, passed=True,
                stock_sha256=file_sha(stock_path), schedule_requirement='same pieces; short case <= n_batch')


def server_control(directory, choices, *, binding):
    """Choices are retained stock-server same-token greedy IDs, never parsed text."""
    require(choices.get('schema') == 'hf2q/adr066-m2-peer-server-choices-v1' and
            canonical(choices.get('binding')) == canonical(binding), 'server choices binding')
    expected = {}
    for case in choices['cases']:
        for row in case['rows']:
            key = (case['name'], row['position'])
            require(key not in expected and type(row['token_id']) is int and 0 <= row['token_id'] < VOCAB, 'invalid server choice')
            expected[key] = row['token_id']
    differences, count = [], 0
    for name, position, row in iter_rows(directory, binding=binding):
        key = (name, position)
        require(key in expected, 'missing server same-token position')
        argmax = max(range(VOCAB), key=row.__getitem__)
        actual = expected.pop(key)
        if argmax != actual:
            reason = ('equal-maximum tie policy' if row[argmax] == row[actual] else
                      'not a maximum tie; reconcile retained server settings, schedule and same-token provenance')
            differences.append(dict(case=name, position=position, raw_argmax=argmax, server_token=actual, reason=reason))
        count += 1
    require(not expected, 'extra server choices')
    return dict(control='unmodified-stock-server-same-token-greedy', rows=count, passed=not differences,
                differences=differences, choices_sha256=sha(canonical(choices)))


def _control_manifest(directory, binding):
    # Consume validation without retaining rows. Comparisons below read raw bytes.
    for _ in iter_rows(directory, binding=binding):
        pass
    manifest = load_json((Path(directory) / 'manifest.json').read_bytes())
    frozen = manifest['input']['cases'] + manifest['input'].get('media_cases', [])
    return manifest, {case['name']: case for case in frozen}, {case['name']: case for case in manifest['cases']}


def mtmd_text_control(directory, text_name, media_name, *, binding):
    manifest, frozen, output = _control_manifest(directory, binding)
    text, media = frozen[text_name], frozen[media_name]
    require('ids' in text and 'response_ids' in media and not media['media'], 'text and image-free native mtmd cases required')
    prompt = text['prompt_tokens']
    response = media['response_ids']
    require(prompt % binding['settings']['n_batch'] != 0 and len(response) >= 2,
            'mtmd text control must exercise ragged prompt tail and multiple response rows')
    require(all(chunk['type'] == 'text' for chunk in media['chunks']) and
            sum(len(chunk['ids']) for chunk in media['chunks']) == prompt and
            len(text['ids']) == prompt + len(response) - 1, 'same native text prompt/forced response geometry')
    index = 0
    for chunk in media['chunks']:
        for token in chunk['ids']:
            require(text['ids'][index] == token, 'mtmd/text prompt IDs differ')
            index += 1
    require(all(text['ids'][prompt + i] == response[i] for i in range(len(response) - 1)) and
            len(text['positions']) == len(response) and
            all(position == prompt + i for i, position in enumerate(text['positions'])),
            'mtmd/text forced IDs or scored response rows differ')
    with open(Path(directory) / output[text_name]['raw'], 'rb') as text_raw, \
         open(Path(directory) / output[media_name]['raw'], 'rb') as media_raw:
        for position in media['positions']:
            require(text_raw.read(ROW_BYTES) == media_raw.read(ROW_BYTES),
                    f'mtmd/text bit-equality failed at response position {position}')
    return dict(control='native-mtmd-text-bit-equality', passed=True, rows=len(response),
                prompt_tokens=prompt, ragged_prompt_tail=prompt % binding['settings']['n_batch'],
                manifest_sha256=sha(canonical(manifest)))


def image_change_control(directory, first_name, second_name, *, binding):
    manifest, frozen, output = _control_manifest(directory, binding)
    first, second = frozen[first_name], frozen[second_name]
    require('response_ids' in first and 'response_ids' in second and first['media'] and second['media'], 'two image cases required')
    require(len(first['media']) == len(second['media']) and
            [source['sha256'] for source in first['media']] != [source['sha256'] for source in second['media']] and
            first['mmproj']['sha256'] == second['mmproj']['sha256'] and
            all(first[key] == second[key] for key in ('prompt_utf8', 'tokenization', 'chunks', 'response_ids', 'positions')),
            'image sensitivity requires different bytes, otherwise identical frozen prompt/projector/chunks/response')
    changed = []
    with open(Path(directory) / output[first_name]['raw'], 'rb') as first_raw, \
         open(Path(directory) / output[second_name]['raw'], 'rb') as second_raw:
        for position in first['positions']:
            if first_raw.read(ROW_BYTES) != second_raw.read(ROW_BYTES):
                changed.append(position)
    return dict(control='different-image-logit-sensitivity', passed=bool(changed), changed_positions=changed,
                manifest_sha256=sha(canonical(manifest)))


def repeat_control(first, second, *, binding):
    left, _, left_cases = _control_manifest(first, binding)
    right, _, right_cases = _control_manifest(second, binding)
    require(canonical(left['input']) == canonical(right['input']), 'repeat input differs')
    for key in ('binaries_sha256', 'adapter_sha256', 'build_identity_sha256', 'libraries'):
        require(left['observed_provenance'][key] == right['observed_provenance'][key],
                'repeat implementation differs')
    differences = [name for name in left_cases
                   if left_cases[name]['raw_sha256'] != right_cases[name]['raw_sha256']]
    return dict(control='same-binary-full-f32-repeat', passed=not differences,
                cases=len(left_cases), rows=sum(len(case['rows']) for case in left_cases.values()),
                differences=differences, control_implementation_sha256=file_sha(__file__))


def raw_probabilities(path, binary):
    binary = Path(binary).resolve()
    build_path = binary.parent / 'probabilities-build.json'
    build = load_json(build_path.read_bytes())
    source = Path(__file__).with_name('adr066_m2_peer') / 'probabilities.cpp'
    require(build['schema'] == 'hf2q/adr066-m2-probabilities-build-v1' and
            build['peer_commit'] == COMMIT and build['probabilities_sha256'] == file_sha(source) and
            build['server_common_sha256'] == '7d2085f12ad3674e3e24128b832c745979dd615ba96148bf925f6f4877d50ff6' and
            build['server_task_sha256'] == '4e314a954e8b1472eab147ccb6598830f478144a488a989d52bb383343d63ddc',
            'wrong raw-probability implementation')
    binary_hash = file_sha(binary)
    result = subprocess.run([str(binary), str(path), '20'], capture_output=True, check=True)
    require(file_sha(binary) == binary_hash and load_json(build_path.read_bytes()) == build,
            'raw-probability implementation changed')
    document = load_json(result.stdout)
    require(document['schema'] == 'hf2q/adr066-m2-raw-toplogprobs-v1' and
            document['vocab'] == VOCAB and document['n_top'] == 20, 'wrong probability output')
    return document['rows'], dict(binary_sha256=binary_hash, build=build)


def probability_control(directory, stock, binary, *, binding):
    manifest, frozen, outputs = _control_manifest(directory, binding)
    require(stock.get('schema') == 'hf2q/adr066-m2-peer-server-probabilities-v1' and
            canonical(stock.get('binding')) == canonical(binding), 'stock probability binding')
    repetitions = stock.get('repetitions')
    require(type(repetitions) is list and len(repetitions) >= 2, 'two stock repetitions required')
    reference = {}
    for repeat in repetitions:
        cases = repeat['cases']
        require(len(cases) == len(frozen) and {case['name'] for case in cases} == set(frozen),
                'stock probability case inventory')
        for case in cases:
            original = frozen[case['name']]
            require([row['position'] for row in case['rows']] == original['positions'],
                    'stock probability positions')
            media = 'response_ids' in original
            field = 'prefix_media_u32le_sha256' if media else 'prefix_u32le_sha256'
            prefixes = media_prefix_hashes(original) if media else prefix_hashes(original)
            for row, prefix in zip(case['rows'], prefixes):
                require(row[field] == prefix, 'stock repetition no longer has the same forced prefix')
                require(type(row['token_id']) is int and 0 <= row['token_id'] < VOCAB,
                        'invalid stock sampled ID')
                top = row['top_logprobs']
                require(len(top) == 20 and len({item['id'] for item in top}) == 20 and
                        all(type(item['id']) is int and 0 <= item['id'] < VOCAB and
                            type(item['logprob']) in (int, float) and math.isfinite(item['logprob'])
                            for item in top), 'invalid stock top20')
                reference.setdefault((case['name'], row['position']), []).append(row)
    differences, rows, spread = [], 0, 0.
    provenance = None
    for name, case in outputs.items():
        probabilities, observed = raw_probabilities(Path(directory) / case['raw'], binary)
        require(len(probabilities) == len(case['rows']), 'probability row count')
        if provenance is None:
            provenance = observed
        require(provenance == observed, 'probability implementation changed across cases')
        for index, (row, actual) in enumerate(zip(case['rows'], probabilities)):
            require(actual['row'] == index and len(actual['top_logprobs']) == 20,
                    'probability output ordering')
            expected = reference[(name, row['position'])]
            if actual['argmax'] not in {item['token_id'] for item in expected}:
                differences.append(dict(case=name, position=row['position'], kind='argmax',
                                        actual=actual['argmax']))
            for rank, value in enumerate(actual['top_logprobs']):
                allowed = {item['top_logprobs'][rank]['id'] for item in expected}
                samples = [entry['logprob'] for item in expected for entry in item['top_logprobs']
                           if entry['id'] == value['id']]
                if value['id'] not in allowed or not samples:
                    differences.append(dict(case=name, position=row['position'], kind='top20-id',
                                            rank=rank, actual=value['id']))
                    continue
                low, high = min(samples), max(samples)
                spread = max(spread, high - low)
                if not low <= value['logprob'] <= high:
                    differences.append(dict(case=name, position=row['position'], kind='logprob',
                                            token_id=value['id'], actual=value['logprob'],
                                            stock_min=low, stock_max=high))
            rows += 1
    return dict(control='stock-argmax-and-top20-within-measured-stock-spread',
                passed=not differences, rows=rows, top=20, stock_repetitions=len(repetitions),
                largest_stock_logprob_spread=spread, differences=differences,
                probability_implementation=provenance, stock_sha256=sha(canonical(stock)),
                control_implementation_sha256=file_sha(__file__))


