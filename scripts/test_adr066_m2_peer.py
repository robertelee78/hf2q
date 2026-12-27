"""Tiny CPU/data-only adapter cases; never load or invoke a model/engine."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import adr066_m2_peer as peer
import adr066_m2_controls as controls


def fixture():
    return dict(schema=peer.SCHEMA, binding=dict(model='frozen-model', fixture='frozen-fixture',
                settings=dict(args=['--model', 'frozen.gguf', '--batch-size', '3', '--ubatch-size', '2'],
                              n_ctx=16, n_batch=3, n_ubatch=2)),
                cases=[dict(name='short', workload='text', ids=[7, 1, 128000, 5, 2], positions=[2, 5], prompt_tokens=3)])


def observed(document):
    settings = dict(type='settings', vocab=peer.VOCAB, n_ctx=16, n_batch=3, n_ubatch=2)
    return [settings,
            dict(type='piece', phase='prefill', start=0, count=3, outputs=[dict(position=2, batch_index=1, output_index=0)]),
            dict(type='piece', phase='continuation', start=3, count=1, outputs=[]),
            dict(type='piece', phase='continuation', start=4, count=1, outputs=[dict(position=5, batch_index=0, output_index=0)])]


def make_output(directory, document):
    case = document['cases'][0]
    raw = directory / 'case.f32'
    row = bytearray(peer.ROW_BYTES)
    struct.pack_into('<f', row, 4 * 9, 2.5)
    raw.write_bytes(row * len(case['positions']))
    peer.write_ledger(directory / 'case.ids', case, document['binding']['settings'])
    (directory / 'case.schedule.jsonl').write_text('\n'.join(json.dumps(record) for record in observed(document)) + '\n')
    rows = [dict(position=position, input_index=position - 1, byte_offset=index * peer.ROW_BYTES,
                 sha256=peer.sha(row), prefix_u32le_sha256=prefix)
            for index, (position, prefix) in enumerate(zip(case['positions'], peer.prefix_hashes(case)))]
    output = dict(name=case['name'], workload=case['workload'], raw=raw.name,
                  raw_bytes=raw.stat().st_size, raw_sha256=peer.file_sha(raw),
                  ledger='case.ids', ledger_sha256=peer.file_sha(directory / 'case.ids'),
                  schedule='case.schedule.jsonl', schedule_sha256=peer.file_sha(directory / 'case.schedule.jsonl'), rows=rows)
    manifest = dict(schema='hf2q/adr066-m2-peer-rows-v1', vocab=peer.VOCAB, dtype='F32LE',
                    binding=document['binding'], input=document, cases=[output])
    (directory / 'manifest.json').write_bytes(peer.canonical(manifest))
    return manifest


def media_fixture():
    document = fixture()
    document['cases'] = []
    document['binding']['settings']['n_ctx'] = 32
    case = dict(name='image-a', workload='image', prompt_utf8='décrire <__media__> answer',
                media=[dict(path='a.png', sha256='1' * 64)], mmproj=dict(path='projector.gguf', sha256='2' * 64),
                tokenization=dict(media_marker='<__media__>', add_special=True, parse_special=True),
                chunks=[dict(type='text', token_count=2, embedding_count=0, start_n_past=0, n_pos=2, ids=[7, 1]),
                        dict(type='image', token_count=0, embedding_count=2, start_n_past=2, n_pos=2),
                        dict(type='text', token_count=1, embedding_count=0, start_n_past=4, n_pos=1, ids=[4])],
                response_ids=[17, 18, 19], positions=[1, 2, 3])
    document['media_cases'] = [case]
    return document


def media_records(document, case):
    settings = document['binding']['settings']
    n_past = sum(chunk['n_pos'] for chunk in case['chunks'])
    records = [dict(type='settings', vocab=peer.VOCAB, **{key: settings[key] for key in ('n_ctx', 'n_batch', 'n_ubatch')}),
               dict(type='prefix', method='mtmd_helper_eval_chunks', chunks=copy.deepcopy(case['chunks']),
                    start_n_past=0, new_n_past=n_past, n_batch=settings['n_batch'], logits_last=True,
                    internal_submissions='unobserved inside published mtmd helper',
                    output=dict(position=1, logits_query_index=-1))]
    for index in range(len(case['response_ids']) - 1):
        records.append(dict(type='piece', phase='continuation', response_input_index=index,
                            start_n_past=n_past + index, count=1,
                            outputs=[dict(position=index + 2, batch_index=0, output_index=0)]))
    return records


def make_control_output(directory, document, changed_case=None):
    outputs = []
    for number, case in enumerate(document['cases'] + document.get('media_cases', [])):
        media = 'response_ids' in case
        stem = f'case-{number}'
        ledger = directory / (stem + ('.json' if media else '.ids'))
        if media:
            ledger.write_bytes(peer.canonical(peer.media_transport(case, document['binding']['settings'], directory)))
            records = media_records(document, case)
            prefixes = peer.media_prefix_hashes(case)
        else:
            peer.write_ledger(ledger, case, document['binding']['settings'])
            settings = document['binding']['settings']
            records = [dict(type='settings', vocab=peer.VOCAB, **{key: settings[key] for key in ('n_ctx', 'n_batch', 'n_ubatch')})]
            start = 0
            while start < len(case['ids']):
                prefill = start < case['prompt_tokens']
                count = min(settings['n_batch'], case['prompt_tokens'] - start) if prefill else 1
                selected = [position for position in case['positions'] if start < position <= start + count]
                records.append(dict(type='piece', phase='prefill' if prefill else 'continuation', start=start, count=count,
                                    outputs=[dict(position=position, batch_index=position - start - 1, output_index=index)
                                             for index, position in enumerate(selected)]))
                start += count
            prefixes = peer.prefix_hashes(case)
        schedule = directory / (stem + '.schedule')
        schedule.write_text('\n'.join(json.dumps(record) for record in records) + '\n')
        raw = directory / (stem + '.f32')
        data = bytearray(peer.ROW_BYTES)
        struct.pack_into('<f', data, 4 * 9, 3.5 if case['name'] == changed_case else 2.5)
        raw.write_bytes(data * len(case['positions']))
        rows = []
        for index, (position, prefix) in enumerate(zip(case['positions'], prefixes)):
            row = dict(position=position, byte_offset=index * peer.ROW_BYTES, sha256=peer.sha(data))
            if media:
                row.update(response_input_index=None if position == 1 else position - 2, prefix_media_u32le_sha256=prefix)
            else:
                row.update(input_index=position - 1, prefix_u32le_sha256=prefix)
            rows.append(row)
        outputs.append(dict(name=case['name'], workload=case['workload'], raw=raw.name,
                            raw_bytes=raw.stat().st_size, raw_sha256=peer.file_sha(raw),
                            ledger=ledger.name, ledger_sha256=peer.file_sha(ledger),
                            schedule=schedule.name, schedule_sha256=peer.file_sha(schedule), rows=rows))
    manifest = dict(schema='hf2q/adr066-m2-peer-rows-v1', vocab=peer.VOCAB, dtype='F32LE',
                    binding=document['binding'], input=document, cases=outputs)
    (directory / 'manifest.json').write_bytes(peer.canonical(manifest))
    return manifest


class InputTests(unittest.TestCase):
    def test_prompt_boundary_cannot_be_missing_or_crossed_by_prefill(self):
        document = fixture()
        del document['cases'][0]['prompt_tokens']
        with self.assertRaises(ValueError):
            peer.validate_input(document)
        document = fixture()
        document['cases'][0]['prompt_tokens'] = 2
        with self.assertRaisesRegex(ValueError, 'prefill/scalar'):
            peer.validate_schedule(observed(document), document['cases'][0], document['binding']['settings'])

    def test_prefix_prediction_position_uses_u32le_not_i64(self):
        case = fixture()['cases'][0]
        expected = [hashlib.sha256(b''.join(struct.pack('<I', token) for token in case['ids'][:position])).hexdigest()
                    for position in case['positions']]
        self.assertEqual(list(peer.prefix_hashes(case)), expected)

    def test_invalid_ids_positions_and_media_fail_closed(self):
        for key, values in [('ids', [True, 1]), ('ids', [-1, 1]), ('ids', [peer.VOCAB]),
                            ('positions', [2, 2]), ('positions', [5, 2]), ('positions', [0]),
                            ('positions', [6]), ('positions', [True]), ('positions', [])]:
            with self.subTest(key=key, values=values):
                document = fixture()
                document['cases'][0][key] = values
                with self.assertRaises(ValueError):
                    peer.validate_input(document)
        for extra in ('media', 'chunks', 'embeddings'):
            document = fixture()
            document['cases'][0][extra] = []
            with self.assertRaisesRegex(ValueError, 'media'):
                peer.validate_input(document)

    def test_binary_ledger_preserves_ids_settings_and_positions(self):
        document = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ledger'
            peer.write_ledger(path, document['cases'][0], document['binding']['settings'])
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b'M2PEER1\n')
            self.assertEqual(struct.unpack('<13I', raw[8:]), (5, 2, 16, 3, 2, 3, 7, 1, 128000, 5, 2, 2, 5))

    def test_sparse_batch_index_is_not_output_rank(self):
        document = fixture()
        records = observed(document)
        peer.validate_schedule(records, document['cases'][0], document['binding']['settings'])
        records[1]['outputs'][0]['batch_index'] = 0
        with self.assertRaisesRegex(ValueError, 'mapping'):
            peer.validate_schedule(records, document['cases'][0], document['binding']['settings'])

    def test_missing_piece_extra_output_and_resolved_size_rejected(self):
        document = fixture()
        for mutation in ('missing', 'extra', 'size'):
            records = observed(document)
            if mutation == 'missing':
                records.pop()
            elif mutation == 'extra':
                records[1]['outputs'].append(dict(position=3, batch_index=2, output_index=1))
            else:
                records[0]['n_ubatch'] = 1
            with self.assertRaises(ValueError):
                peer.validate_schedule(records, document['cases'][0], document['binding']['settings'])


class OutputTests(unittest.TestCase):
    def test_owned_rows_and_server_mismatch_remain_failure(self):
        document = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            make_output(path, document)
            rows = list(peer.iter_rows(path, binding=document['binding']))
            self.assertEqual([(name, position, row[9]) for name, position, row in rows],
                             [('short', 2, 2.5), ('short', 5, 2.5)])
            choices = dict(schema='hf2q/adr066-m2-peer-server-choices-v1', binding=document['binding'],
                           cases=[dict(name='short', rows=[dict(position=2, token_id=9), dict(position=5, token_id=8)])])
            result = controls.server_control(path, choices, binding=document['binding'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['differences'], [dict(case='short', position=5, raw_argmax=9, server_token=8,
                reason='not a maximum tie; reconcile retained server settings, schedule and same-token provenance')])

    def test_changed_binding_truncation_and_nonfinite_rejected(self):
        for mutation in ('binding', 'truncate', 'nonfinite'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                path, document = Path(tmp), fixture()
                manifest = make_output(path, document)
                binding = copy.deepcopy(document['binding'])
                if mutation == 'binding':
                    binding['fixture'] = 'other-fixture'
                else:
                    raw_path = path / 'case.f32'
                    raw = bytearray(raw_path.read_bytes())
                    if mutation == 'truncate':
                        del raw[-1:]
                    else:
                        struct.pack_into('<f', raw, 0, float('nan'))
                    raw_path.write_bytes(raw)
                    manifest['cases'][0]['raw_sha256'] = peer.file_sha(raw_path)
                    manifest['cases'][0]['rows'][0]['sha256'] = peer.sha(raw[:peer.ROW_BYTES])
                    (path / 'manifest.json').write_bytes(peer.canonical(manifest))
                with self.assertRaises(ValueError):
                    list(peer.iter_rows(path, binding=binding))

    def test_row_and_prefix_tampering_rejected(self):
        for field in ('prefix_u32le_sha256', 'byte_offset', 'position'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                path, document = Path(tmp), fixture()
                manifest = make_output(path, document)
                manifest['cases'][0]['rows'][0][field] = 'bad' if field.endswith('sha256') else 1
                (path / 'manifest.json').write_bytes(peer.canonical(manifest))
                with self.assertRaises(ValueError):
                    list(peer.iter_rows(path, binding=document['binding']))

    def test_stock_swapped_shape_reads_actual_token_major_layout(self):
        document = fixture()
        document['binding']['settings'].update(n_batch=8, n_ubatch=2)
        document['cases'][0]['prompt_tokens'] = 5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = make_output(path, document)
            schedule = [dict(type='settings', vocab=peer.VOCAB, n_ctx=16, n_batch=8, n_ubatch=2),
                        dict(type='piece', phase='prefill', start=0, count=5, outputs=[dict(position=2, batch_index=1, output_index=0),
                                                                  dict(position=5, batch_index=4, output_index=1)])]
            (path / 'case.schedule.jsonl').write_text('\n'.join(json.dumps(record) for record in schedule) + '\n')
            manifest['cases'][0]['schedule_sha256'] = peer.file_sha(path / 'case.schedule.jsonl')
            (path / 'manifest.json').write_bytes(peer.canonical(manifest))
            def string(value):
                raw = value.encode()
                return struct.pack('<Q', len(raw)) + raw
            tokens = b''.join(struct.pack('<I', token) for token in document['cases'][0]['ids'])
            logits_offset = (len(tokens) + 31) // 32 * 32
            header = b'GGUF' + struct.pack('<IQQ', 3, 2, 0)
            header += string('tokens') + struct.pack('<IQQQQIQ', 4, 5, 1, 1, 1, 26, 0)
            header += string('logits') + struct.pack('<IQQQQIQ', 4, 5, peer.VOCAB, 1, 1, 0, logits_offset)
            header += b'\0' * (-len(header) % 32)
            row = (path / 'case.f32').read_bytes()[:peer.ROW_BYTES]
            stock = path / 'stock.gguf'
            stock.write_bytes(header + tokens + b'\0' * (logits_offset - len(tokens)) + row * 5)
            result = controls.stock_control(path, 'short', stock, binding=document['binding'])
            self.assertTrue(result['passed'])
            self.assertEqual(result['rows'], 2)


class MediaTests(unittest.TestCase):
    def test_media_digest_is_utf8_pathless_typed_and_response_positioned(self):
        document = media_fixture()
        case = document['media_cases'][0]
        peer.validate_input(document)
        identity = dict(prompt_utf8_sha256=hashlib.sha256(case['prompt_utf8'].encode('utf-8')).hexdigest(),
                        media_sha256=['1' * 64], mmproj_sha256='2' * 64,
                        chunks=case['chunks'], tokenization=case['tokenization'])
        frozen = json.dumps(identity, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        prefix = b'hf2q/adr066-m2-peer-media-prefix-v1\0' + frozen
        expected = [hashlib.sha256(prefix + b''.join(struct.pack('<I', token) for token in case['response_ids'][:p - 1])).hexdigest()
                    for p in case['positions']]
        self.assertEqual(list(peer.media_prefix_hashes(case)), expected)
        moved = copy.deepcopy(case)
        moved['media'][0]['path'] = '/different/place.png'
        moved['mmproj']['path'] = '/different/projector.gguf'
        self.assertEqual(list(peer.media_prefix_hashes(moved)), expected)
        moved['media'][0]['sha256'] = '3' * 64
        self.assertNotEqual(list(peer.media_prefix_hashes(moved)), expected)

    def test_media_rejects_missing_response_rows_bad_chunks_and_image_final(self):
        for mutation in ('position', 'id', 'n_pos', 'image-final', 'empty-tail'):
            with self.subTest(mutation=mutation):
                document = media_fixture()
                case = document['media_cases'][0]
                if mutation == 'position':
                    case['positions'] = [1, 3]
                elif mutation == 'id':
                    case['chunks'][0]['ids'][0] = True
                elif mutation == 'n_pos':
                    case['chunks'][1]['n_pos'] = 1
                elif mutation == 'image-final':
                    case['chunks'].pop()
                else:
                    case['chunks'].append(dict(type='text', token_count=0, embedding_count=0, start_n_past=5, n_pos=0, ids=[]))
                with self.assertRaises(ValueError):
                    peer.validate_input(document)

    def test_native_chunk_mismatch_and_bulk_response_schedule_rejected(self):
        document = media_fixture()
        case = document['media_cases'][0]
        for mutation in ('chunks', 'prefix-position', 'bulk'):
            records = media_records(document, case)
            if mutation == 'chunks':
                records[1]['chunks'][0]['ids'][0] = 8
            elif mutation == 'prefix-position':
                records[1]['new_n_past'] += 1
            else:
                records[2]['count'] = 2
            with self.assertRaises(ValueError):
                peer.validate_media_schedule(records, case, document['binding']['settings'])

    def test_media_rows_keep_prefix_row_and_scalar_response_order(self):
        document = media_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = make_control_output(path, document)
            rows = list(peer.iter_rows(path, binding=document['binding']))
            self.assertEqual([(name, position, row[9]) for name, position, row in rows],
                             [('image-a', 1, 2.5), ('image-a', 2, 2.5), ('image-a', 3, 2.5)])
            indexes = [row['response_input_index'] for row in manifest['cases'][0]['rows']]
            self.assertEqual(indexes, [None, 0, 1])

    def test_mtmd_text_control_requires_all_ragged_tail_response_rows(self):
        document = media_fixture()
        media = document['media_cases'][0]
        media.update(name='mtmd-text', workload='text', media=[],
                     chunks=[dict(type='text', token_count=5, embedding_count=0, start_n_past=0, n_pos=5, ids=[7, 1, 2, 3, 4])])
        document['cases'] = [dict(name='direct-text', workload='text', ids=[7, 1, 2, 3, 4, 17, 18],
                                  prompt_tokens=5, positions=[5, 6, 7])]
        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                make_control_output(path, document, changed_case='mtmd-text' if mismatch else None)
                if mismatch:
                    with self.assertRaisesRegex(ValueError, 'bit-equality'):
                        controls.mtmd_text_control(path, 'direct-text', 'mtmd-text', binding=document['binding'])
                else:
                    result = controls.mtmd_text_control(path, 'direct-text', 'mtmd-text', binding=document['binding'])
                    self.assertTrue(result['passed'])
                    self.assertEqual((result['rows'], result['ragged_prompt_tail']), (3, 2))

    def test_different_image_control_does_not_pass_unchanged_rows(self):
        document = media_fixture()
        second = copy.deepcopy(document['media_cases'][0])
        second.update(name='image-b', media=[dict(path='b.png', sha256='3' * 64)])
        document['media_cases'].append(second)
        for changed in (False, True):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                make_control_output(path, document, changed_case='image-b' if changed else None)
                result = controls.image_change_control(path, 'image-a', 'image-b', binding=document['binding'])
                self.assertEqual(result['passed'], changed)
                self.assertEqual(result['changed_positions'], [1, 2, 3] if changed else [])


if __name__ == '__main__':
    unittest.main()
