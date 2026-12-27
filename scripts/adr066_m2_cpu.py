#!/usr/bin/env python3
"""Frozen-ledger CPU reference planning/execution, never production inference or C output.

Execution must run under the separately declared CPU-reference resource
supervisor. --stop-file cooperates at complete-layer boundaries. Plan mode is
read-only and does not open weights. Optional/not-run cells stay unexecuted.
Execution settings select reduction_order: forward (O, default) or reverse
(canonical P). A reverse run needs its own authorization and output directory.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import stat
import sys

import torch

from adr066_ista_reader import IstaReader
from adr066_m2_oracle import ledger, prefix, text
from adr066_m2_oracle.compiled import Kernel
from adr066_m2_projector import ProjectorReader
from adr066_oracle import runner
from adr066_oracle.graft_donor import tensor_sha
from adr066_oracle.reference import locked_sources


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _write(path, document):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _completed(directory, binding, implementation, kernel, *, context, physical_max_seq_len,
               query_byte_budget, projector_binding, expert_outer=False, transition=None):
    path = directory / 'manifest.json'
    if not path.exists():
        return None
    document = json.loads(path.read_text())
    _require(not path.is_symlink() and
             document['schema'] == 'hf2q/adr066-m2-canonical-oracle-v1' and
             document['implementation_sha256'] == implementation and len(document['cases']) == 1,
             'completed O manifest implementation or schema differs')
    recorded_reader = dict(document['reader'])
    del recorded_reader['accesses']
    _require(document['source'] == binding['source'] and recorded_reader == binding['reader'],
             'completed O manifest source or reader differs')
    row = document['cases'][0]
    trace = row['trace']
    execution = trace['execution']
    _require(execution.get('expert_schedule') == ('expert-outer-v1' if expert_outer else None),
             'completed O expert schedule differs')
    from adr066_m2_oracle.transition import candidate_execution, validate_transition
    validated_transition = validate_transition(transition, execution, directory / '000')
    recorded_binding = dict(execution['binding'])
    projector = recorded_binding.pop('projector')
    case = binding['case']
    _require(type(context) is int and type(physical_max_seq_len) is int and
             len(case['ids']) <= context <= physical_max_seq_len < 2 ** 31 and
             recorded_binding == binding and execution['compiled_arithmetic'] == kernel and
             execution['implementation_sha256'] == implementation and
             execution['model_args']['max_seq_len'] == context and
             execution.get('physical_max_seq_len') == physical_max_seq_len and
             execution['query_byte_budget'] == query_byte_budget and
             execution['positions'] == case['positions'] and
             execution['ids_i64_sha256'] == tensor_sha(torch.tensor(case['ids'], dtype=torch.int64)) and
             row['name'] == case['name'] and row['workload'] == case['workload'] and
             row['positions'] == case['positions'] and row['model_args'] == execution['model_args'] and
             row['expert_cache_budget'] == binding['expert_cache_bytes'] and
             row.get('expert_cache_peak') is None and row.get('expert_cache_peak_scope') == 'cohort' and
             document.get('expert_cache_peak_scope') == 'cohort' and
             type(document.get('expert_cache_peak')) is int and
             0 <= document['expert_cache_peak'] <= binding['expert_cache_bytes'] and
             trace['schedule'] == execution['schedule'] == 'canonical-whole-prefix/serial-attention-slots-v1' and
             trace['rows'] == len(case['positions']) and len(trace['layers']) == 40,
             'completed O manifest case, operands, environment or row coverage differs')
    if projector_binding is None:
        _require(projector is None and execution['initial_hidden_sha256'] is None and
                 execution['token_types_sha256'] is None, 'text pass has a completed image projector')
    else:
        _require(type(projector) is dict, 'image pass has no completed projector')
        recorded_projector = dict(projector['reader'])
        del recorded_projector['accesses']
        _require(recorded_projector == projector_binding, 'completed O publisher projector differs')
        projector_source = projector['source']
        source = binding['source']
        _require(all(projector_source[key] == source[key]
                     for key in ('repository', 'revision', 'inventory_sha256')) and
                 all(record == source['files'][name] for name, record in projector_source['files'].items()) and
                 set(projector_source['files']) == {'vision.py', 'model.py', 'image_processor.py', 'config.json'} and
                 projector['implementation_sha256'] == implementation['adr066_m2_oracle/vision.py'] and
                 projector['inputs']['input_ids']['sha256'] == execution['ids_i64_sha256'] and
                 projector['inputs']['token_types']['sha256'] ==
                 execution['token_types_sha256'] == tensor_sha(torch.tensor(case['token_types'], dtype=torch.int64)) and
                 projector['merged_embeddings']['sha256'] == execution['initial_hidden_sha256'] and
                 [(image['start'], image['stop'], image['sha256']) for image in projector['inputs']['images']] ==
                 [(image['start'], image['stop'], image['sha256']) for image in case['images']],
                 'completed O publisher projector source or image operands differs')
    for layer, record in enumerate(trace['layers']):
        archive = directory / '000' / 'layers' / f'{layer:02}'
        _require(record['layer'] == layer and Path(record['archive']) == archive and
                 not archive.is_symlink() and (archive / 'manifest.json').is_file() and
                 not (archive / 'manifest.json').is_symlink(), 'completed O layer archive is missing or linked')
        publication = json.loads((archive / 'manifest.json').read_text())
        _require(publication['binding'] == candidate_execution(layer, execution, validated_transition) and
                 publication['next_layer'] == layer + 1 and
                 publication['trace'] == trace['layers'][:layer + 1],
                 'completed O layer archive binding or publication differs')
    restored = prefix._restore(directory / '000', execution, 40, validated_transition)
    _require(restored is not None and restored['next_layer'] == 40 and restored['trace'] == trace['layers'],
             'completed O archive does not match its output trace')
    del restored
    raw = Path(trace['file'])
    _require(raw.parent == directory / '000', 'completed O row file escapes its pass directory')
    info = raw.lstat()
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
             info.st_size == len(case['positions']) * ledger.VOCAB * 4,
             'completed O row file extent/type differs')
    with raw.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    _require(digest == trace['logits_f32_sha256'], 'completed O row bytes changed')
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--ledger-sha256', required=True)
    parser.add_argument('--pass-id', action='append', default=[])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args()
    document = ledger.load(args.ledger, expected_sha256=args.ledger_sha256)
    available = {row['id'] for row in document['passes']}
    _require(not args.pass_id or set(args.pass_id) <= available, 'unknown or optional pass requested')
    _require(len(args.pass_id) == len(set(args.pass_id)), 'duplicate pass selection')
    selected = [row for row in document['passes'] if not args.pass_id or row['id'] in args.pass_id]
    physical_max_seq_len = max(row['context'] for row in document['passes'])
    plan = dict(schema='hf2q/adr066-m2-cpu-execution-plan-v1', ledger_sha256=args.ledger_sha256,
                physical_max_seq_len=physical_max_seq_len,
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                passes=[dict(id=row['id'], tokens=row['token_count'], scored_rows=len(row['scored_positions']),
                             context=row['context'], image=bool(row.get('images'))) for row in selected],
                compute_tokens=sum(row['token_count'] for row in selected),
                scored_rows=sum(len(row['scored_positions']) for row in selected),
                optional_cases=[dict(name=row['name'], status=row['status']) for row in document['optional_cases']],
                not_run=document['not_run'], scope='Reference inputs only; not caps, C output, task/serving qualification or acceptance')
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    _require(args.settings is not None and args.output is not None and args.stop_file is not None,
             '--execute requires settings, output and a cooperating stop-file')
    settings = json.loads(args.settings.read_text())
    reduction_order = settings.get('reduction_order', 'forward')
    _require(reduction_order in ('forward', 'reverse'), 'unknown reduction order')
    expert_outer = settings.get('expert_outer', False)
    transition = settings.get('transition')
    _require(type(expert_outer) is bool and (transition is None or expert_outer),
             'checkpoint transition requires expert_outer=true')
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    reference_role = 'O' if reduction_order == 'forward' else 'P'
    progress = dict(plan=plan, reference_role=reference_role, state='executing',
                    completed=[], completed_layers={}, paused_pass=None)
    _write(output / 'run.json', progress)
    token_map = json.loads(Path(settings['token_map']).read_text())
    text.tokens.checked(token_map, settings['source'])
    source_binding = locked_sources(settings['source'])
    text._configure(1)
    with ExitStack() as resources:
        reader = resources.enter_context(IstaReader({name: Path(path) for name, path in settings['members'].items()},
                                                   decoder=Path(settings['decoder'])))
        kernel = resources.enter_context(Kernel(Path(settings['library']), threads=settings['threads'],
                                               reduction_order=reduction_order))
        projector = None
        if any(row.get('images') for row in selected):
            descriptor = settings['projector']
            _require(descriptor['sha256'] == document['provenance']['projector_sha256'],
                     'projector differs from frozen input ledger')
            projector = resources.enter_context(ProjectorReader(Path(descriptor['path']),
                expected_sha256=descriptor['sha256'], expected_bytes=descriptor['bytes']))
        implementation, provenance = text._implementation(), kernel.provenance()
        reader_binding = reader.provenance()
        del reader_binding['accesses']
        projector_binding = None
        if projector is not None:
            projector_binding = projector.provenance()
            del projector_binding['accesses']
        reports, pending, bindings = {}, [], {}

        def completed(row, report, reused):
            reports[row['id']] = report
            trace = report['cases'][0]['trace']
            entry = dict(id=row['id'], manifest=str(output / row['id'] / 'manifest.json'),
                         reused_completed=reused, file=trace['file'], rows=trace['rows'],
                         logits_f32_sha256=trace['logits_f32_sha256'], positions=row['scored_positions'])
            entries = {item['id']: item for item in progress['completed']}
            entries[row['id']] = entry
            progress['completed'] = [entries[item['id']] for item in selected if item['id'] in entries]
            progress['completed_layers'][row['id']] = 40
            _write(output / 'run.json', progress)

        def previous(row):
            return _completed(output / row['id'], bindings[row['id']], implementation, provenance,
                              context=row['context'], physical_max_seq_len=physical_max_seq_len,
                              query_byte_budget=settings['query_byte_budget'],
                              projector_binding=projector_binding if row.get('images') else None,
                              expert_outer=expert_outer, transition=transition)

        for row in selected:
            case = ledger.oracle_case(row, args.ledger.resolve().parent, ledger_sha256=args.ledger_sha256)
            bindings[row['id']] = dict(source=source_binding, reader=reader_binding,
                token_map=token_map['token_map_u32le_sha256'], case=case,
                expert_cache_bytes=settings['expert_cache_bytes'], environment=runner.environment())
            report = previous(row)
            if report is None:
                pending.append(row)
            else:
                completed(row, report, True)

        def on_layer(index, next_layer):
            progress['completed_layers'][pending[index]['id']] = next_layer
            _write(output / 'run.json', progress)

        if pending:
            if args.stop_file.exists():
                progress.update(state='paused-at-boundary', paused_pass=None)
                _write(output / 'run.json', progress)
                raise SystemExit(75)
            try:
                report = text.run(settings['source'], reader, token_map,
                    [bindings[row['id']]['case'] for row in pending], output,
                    context=physical_max_seq_len, expert_cache_bytes=settings['expert_cache_bytes'], kernel=kernel,
                    threads=1, stop=args.stop_file.exists, projector_reader=projector,
                    projector_budget_bytes=settings.get('projector_budget_bytes'),
                    schedule='canonical-prefix', query_byte_budget=settings['query_byte_budget'],
                    case_contexts={row['id']: row['context'] for row in pending},
                    case_outputs={row['id']: output / row['id'] for row in pending}, on_layer=on_layer,
                    expert_outer=expert_outer, transition=transition)
            except text.Paused:
                # Scoring may have published some one-case manifests before
                # STOP. Preserve them without guessing which pass was active.
                for row in pending:
                    published = previous(row)
                    if published is not None:
                        completed(row, published, False)
                progress.update(state='paused-at-layer-boundary', paused_pass=None)
                _write(output / 'run.json', progress)
                raise SystemExit(75)
            _require(text._implementation() == implementation, 'reference implementation changed during the cohort')
            for row, result in zip(pending, report['cases'], strict=True):
                completed(row, dict(report, cases=[result]), False)
        aggregate = dict(reports[selected[0]['id']],
                         cases=[reports[row['id']]['cases'][0] for row in selected],
                         reader=reader.provenance(),
                         expert_cache_peak=max(report['expert_cache_peak'] for report in reports.values()),
                         expert_cache_peak_scope='cohort')
        _write(output / 'manifest.json', aggregate)
        progress['state'] = f'selected-{reference_role}-passes-complete'
        _write(output / 'run.json', progress)
        print(json.dumps(dict(state=progress['state'], passes=len(progress['completed']),
                              ledger_sha256=args.ledger_sha256), indent=2))


if __name__ == '__main__':
    main()
