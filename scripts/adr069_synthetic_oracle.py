#!/usr/bin/env python3
"""Developer-only ADR-069 B2. Requires Python 3.11+, torch, safetensors and clang.

With a B1-verified target and the host reserved, outside the checkout:
  python3 scripts/adr069_synthetic_oracle.py fetch --source "$SOURCE"
  python3 scripts/adr069_synthetic_oracle.py proof --source "$SOURCE" --target "$B1" --output "$PROOF"

Only fetch accesses the network. Proof runs two isolated CPU captures, including
three cache schedules and analytic controls. Full local evidence stays in PROOF;
summary.json is the small review record. No serving or converter integration.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def external(value):
    path = Path(value).resolve()
    if path.is_relative_to(ROOT):
        raise argparse.ArgumentTypeError('generated artifacts must stay outside the checkout')
    return path


def padded_and_packed(ref, model, out):
    import torch
    from adr069_oracle import controls
    from adr069_oracle.reference import cache, require
    lm = model.model.language_model
    ple = lm.layers[1].ple.ple_embedding
    ids = torch.tensor([[4, 5, 6, 7, 248044, 9], [2, 3, 4, 5, 6, 7]])
    padding = torch.tensor([[0, 0, 1, 1, 1, 1], [0]*6])
    state = cache(ref, lm.config)
    rows, indices = [], []
    with ple.ngram_embedding.register_forward_pre_hook(lambda m, a: rows.append(a[0])), \
            lm.layers[3].self_attn.indexer.register_forward_hook(lambda m, a, y: indices.append(y)):
        lm(input_ids=ids, attention_mask=padding, cache=state)
    expected = torch.where(padding.bool(), ids, 248044)
    controls.exact(rows[0], controls.hash_rows(expected, ple), 'padded EOS hashes')
    require((indices[0][1] == -1).all(), 'empty slot selected tokens')
    require(not state.layers[1].recurrent_states[0][1].any(), 'empty slot wrote recurrent state')
    seq = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
    with ple.ngram_embedding.register_forward_pre_hook(lambda m, a: rows.append(a[0])):
        ple(ids, None, seq_idx=seq)
    controls.exact(rows[1], controls.hash_rows(ids, ple, seq), 'packed segment hashes')
    out.update({'padding.ids': ids, 'padding.valid': padding, 'padding.indices': indices[0],
                'padding.rows': rows[0], 'packed.seq': seq, 'packed.rows': rows[1]})


def capture(args):
    import platform
    import safetensors
    import torch
    from adr069_oracle import codecs, controls, evidence, graph, real, reference as ref
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe = json.loads(ref.RECIPE.read_text())
    data, origins = ref.sources(args.source)
    cfg, index, receipt = ref.checkpoint_metadata(args.target)
    engine = ref.load(data)
    controls.canonicalize(engine)
    root = args.output
    root.mkdir()
    counts, metrics, primitives = {}, {}, {}
    with torch.no_grad():
        torch.manual_seed(recipe['seed'])
        codecs.capture(data['ggml-quants.c'], primitives)
        for name, digest in recipe['encoded_sha256'].items():
            ref.require(ref.sha(primitives[name].numpy()) == digest, 'codec drift: '+name)
        controls.boundaries(engine, primitives)
        torch.manual_seed(recipe['seed'])
        model = graph.tiny_checkpoint(engine, cfg, root / 'checkpoint')
        # Keep original non-executable companions for downstream converter
        # tests. This is not a tokenizer implementation or a compatibility BPE.
        for name in ('LICENSE', 'generation_config.json', 'tiktoken.model', 'tokenizer_config.json',
                     'processor_config.json', 'preprocessor_config.json', 'video_preprocessor_config.json'):
            entry = receipt['files'][name]
            with (args.target / name).open('rb') as member:
                body = ref.verified(member.read(entry['size'] + 1), entry['sha256'], name)
            (root / 'checkpoint' / name).write_bytes(body)
        padded_and_packed(engine, model, primitives)
        counts['controls'] = evidence.save(root / 'controls.safetensors', primitives)
        n = len(recipe['ids'])
        plans = {'prefill': [n], 'serial': [1]*n, 'split': recipe['splits']}
        bf16 = {}
        for mode in ('bf16', 'f32'):
            if mode == 'f32':
                model.float()  # same source BF16 values, widened; not new random parameters
            inputs = graph.media_inputs(model.model, recipe)
            counts[mode+'.media'] = evidence.save(root / f'{mode}.media.safetensors', inputs)
            for plan, chunks in plans.items():
                name = f'{mode}.{plan}'
                sites, snapshots = graph.schedule(engine, model, inputs, recipe, chunks,
                                                 analytic=name == 'f32.prefill')
                counts[name] = evidence.save(root / (name+'.safetensors'), {**sites, **snapshots})
                sites.update({k: v for k, v in snapshots.items() if k.startswith(f'cache.{n}.')})
                if plan == 'prefill':
                    baseline = sites
                else:
                    metrics[name] = evidence.compare(baseline, sites)
                    if plan == 'serial':
                        serial = snapshots
                    else:
                        evidence.prefix_states(serial, snapshots, chunks, metrics[name])
                if mode == 'bf16':
                    bf16[plan] = sites
                else:
                    metrics['rounding.'+plan] = evidence.compare(sites, bf16.pop(plan), rounding=True)
        faults = evidence.perturbations(engine, model, baseline, primitives)
        selected = real.Slices(args.target, index, receipt)
        layers = {}
        real.capture(engine, cfg, selected, recipe, layers)
        ranges = selected.receipt()
        ref.require(ranges['ranges_sha256'] == recipe['ranges_sha256'], 'B1 selected ranges changed')
        evidence.write(root / 'selected-ranges.json', selected.reads)
        counts['real'] = evidence.save(root / 'real.safetensors', layers)
    environment = {'python': platform.python_version(), 'system': platform.system(), 'arch': platform.machine(),
                   'torch': torch.__version__, 'safetensors': safetensors.__version__, 'threads': 1,
                   'compiler': subprocess.check_output(['clang', '--version'], text=True).splitlines()[0]}
    manifest = {'schema': recipe['schema'], 'implementation': evidence.implementation(), 'source': origins,
                'recipe_sha256': ref.sha(ref.RECIPE.read_bytes()), 'target': receipt['revision'],
                'environment': environment, 'real': ranges, 'plans': plans, 'tensor_counts': counts,
                'fault_controls': faults, 'findings': recipe['findings'],
                'witnesses': {
                    'qsa_visible_at_2049_to_2053': primitives['qsa.over.mask'].sum(-1)[0].tolist(),
                    'moe_256_equal_scores': primitives['moe.canonical'][0].tolist(),
                    'ple_layer_ordinal': [1, 0],
                    'first_image_rows': layers['ple.rows'][0, recipe['ids'].index(248056)].tolist(),
                    'first_video_rows': layers['ple.rows'][0, recipe['ids'].index(248057)].tolist(),
                    'real_mtp_handoff': list(layers['mtp.capture'].shape),
                    'real_gdn_state': list(layers['cache.1.state'].shape),
                    'real_qsa_query': list(layers['qsa.q'].shape),
                    'real_qsa_pool': list(layers['qsa.pools'].shape),
                },
                'comparison': {k: evidence.compact(v) for k, v in metrics.items()},
                'quantization_error': {label: evidence.error(primitives['codec.'+label+'.decoded'],
                                      primitives['codec.input']) for label in ('q8_0', 'q4_K')},
                'production_fallback': False}
    evidence.write(root / 'per-site.json', metrics)
    evidence.write(root / 'capture.json', manifest)


def proof(args):
    root = args.output
    root.mkdir()
    for run in ('a', 'b'):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), 'capture', '--source', str(args.source),
                        '--target', str(args.target), '--output', str(root / run)],
                       stdin=subprocess.DEVNULL, check=True)
    from adr069_oracle import evidence
    first, second = (evidence.inventory(root / run) for run in ('a', 'b'))
    evidence.match(first, second)
    summary = json.loads((root / 'a/capture.json').read_text())
    summary.update(two_processes_byte_identical=True, file_sha256=first,
                   independent_source_review='separate review required; not implied by this proof')
    evidence.write(root / 'summary.json', summary)
    evidence.write(root / 'review.json', evidence.review(summary, root / 'summary.json'))
    print(json.dumps({'identical_files': len(first), 'tensors': sum(summary['tensor_counts'].values()),
                      'real': summary['real'], 'evidence': str(root / 'summary.json')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('fetch', 'capture', 'proof'):
        command = commands.add_parser(name)
        command.add_argument('--source', type=external if name == 'fetch' else Path, required=True)
        if name != 'fetch':
            command.add_argument('--target', type=Path, required=True)
            command.add_argument('--output', type=external, required=True)
    args = parser.parse_args()
    for key in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    if args.action == 'fetch':
        from adr069_oracle.reference import sources
        print(json.dumps(sources(args.source, fetch=True)[1], sort_keys=True))
    elif args.action == 'proof':
        proof(args)
    else:
        capture(args)


if __name__ == '__main__':
    main()
