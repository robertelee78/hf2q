"""Site-local evidence. No candidate tolerances or B3 acceptance thresholds."""
import hashlib
from itertools import accumulate
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from . import controls
from .reference import require, sha


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + '\n')


def inventory(root):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                result[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def match(first, second):
    for name in sorted(first.keys() | second.keys()):
        require(name in first and name in second and first[name] == second[name], f'capture mismatch: {name}')


def save(path, tensors):
    # A layer's output is also the next layer's input. Safetensors requires
    # distinct ranges even when two capture names intentionally alias.
    values, used = {}, set()
    for name, data in tensors.items():
        value = data.detach().contiguous()
        if value.untyped_storage().data_ptr() in used:
            value = value.clone()
        if value.is_floating_point():
            require(torch.isfinite(value).all(), 'nonfinite: '+name)
        used.add(value.untyped_storage().data_ptr())
        values[name] = value
    save_file(values, path)
    return len(values)


def error(actual, expected):
    delta = actual.float() - expected.float()
    return {'max_abs': float(delta.abs().max()), 'rms': float(delta.square().mean().sqrt())}


def distribution(a, b):
    logp = a.double().log_softmax(-1)
    logq = b.double().log_softmax(-1)
    # Sum generalized KL. expm1 avoids catastrophic cancellation (and
    # apparent negative KL) for the near-identical serial/chunked controls.
    delta = logq - logp
    kl = (logp.exp() * (delta.expm1() - delta)).sum(-1)
    return {'max_kl': float(kl.max()), 'mean_kl': float(kl.mean()),
            'top1_changes': int((a.argmax(-1) != b.argmax(-1)).sum())}


def compare(reference, other, rounding=False):
    require(reference.keys() == other.keys(), 'capture sites differ')
    numeric, discrete = {}, {}
    for key, value in reference.items():
        actual = other[key]
        require(value.shape == actual.shape, 'shape mismatch: '+key)
        if not value.is_floating_point():
            # Different arithmetic can change router/index scores, but not ID,
            # count or hash inputs. At identical scores decisions stay exact.
            if not rounding or not key.endswith(('.experts', '.indices', 'top1')):
                controls.exact(value, actual, key)
            else:
                # Score identity is row-local: a change in another row cannot
                # excuse a different decision for this one.
                site, _, decision = key.rpartition('.')
                inputs = {'experts': site+'.router', 'indices': site+'.scores',
                          'top1': (site+'.' if site else '')+'logits'}[decision]
                identical = (reference[inputs] == other[inputs]).all(-1)
                controls.exact(value[identical], actual[identical], key+' at equal scores')
            discrete[key] = int((value != actual).sum())
        else:
            stats = error(actual, value)
            if rounding and actual.dtype == torch.bfloat16:
                once = value.bfloat16()
                stats['cast_only'] = error(once, value)
                stats['live_vs_cast'] = error(actual, once)
            numeric[key] = stats
    return {'errors': numeric, 'changed_elements': discrete,
            'target': distribution(reference['logits'], other['logits']),
            'mtp': distribution(reference['mtp.logits'], other['mtp.logits'])}


def prefix_states(serial, split, chunks, report):
    final = sum(chunks)
    suffixes = [k.split('.', 2)[2] for k in serial if k.startswith(f'cache.{final}.')]
    expected = {f'cache.{stop}.{name}' for stop in accumulate(chunks) for name in suffixes}
    require(expected == split.keys(), 'split state coverage differs from serial')
    for key, value in split.items():
        if value.is_floating_point():
            report['errors']['prefix.'+key] = error(value, serial[key])
        else:
            controls.exact(value, serial[key], 'split '+key)


def compact(comparison):
    sites = comparison['errors']
    return {'target': comparison['target'], 'mtp': comparison['mtp'],
            'logits': sites['logits'], 'max_abs': max(v['max_abs'] for v in sites.values()),
            'changes': {k: v for k, v in comparison['changed_elements'].items() if v}}


def perturbations(ref, model, data, controls_out):
    """Fault injections on the same stored inputs. Not production quality claims."""
    tensors = {name.removeprefix('gdn.16x128.'): x for name, x in controls_out.items()
               if name.startswith('gdn.16x128.')}
    q, k = tensors['q'], tensors['k']
    results = {}
    for name, query, key in (('modulo', q.repeat(1, 1, 2, 1), k.repeat(1, 1, 2, 1)),
                             ('mean_epsilon', q / 128**0.5, k / 128**0.5)):
        bad, _ = ref.torch_recurrent_gated_delta_rule(query, key, tensors['v'], tensors['log_decay'],
                    tensors['beta'], initial_state=tensors['initial'], use_qk_l2norm_in_kernel=True)
        results[name] = error(bad, tensors['serial'])['max_abs']
    ids = data['1.ids'].clone()
    ids[ids == 248057] = 248056
    wrong = controls.hash_rows(ids, model.model.language_model.layers[1].ple.ple_embedding)
    results['video_as_image_hash_changes'] = int((wrong != data['1.rows']).sum())
    for a, b in (('mean', 'final'), ('mean', 'next'), ('final', 'next')):
        results[a+'_vs_'+b] = error(data['tap.'+a], data['tap.'+b])['max_abs']
    # Compare an omitted learned final mixer to the actual teacher-forced logits.
    mean = data['mtp.capture'].unflatten(-1, (4, -1)).mean(-2)
    bad = model.lm_head(mean)
    results['omit_mixer_max_abs'] = error(bad, data['logits'])['max_abs']
    require(all(v > 0 for v in results.values()), 'perturbation went undetected')
    results['omit_mixer'] = distribution(data['logits'], bad)
    return results


def implementation():
    module = Path(__file__).resolve().parent
    files = [*module.glob('*.py'), module.parent / 'adr069_synthetic_oracle.py']
    return {p.name: sha(p.read_bytes()) for p in sorted(files)}


def review(summary, path):
    record = {k: summary[k] for k in ('schema', 'environment', 'recipe_sha256', 'target', 'real',
              'two_processes_byte_identical', 'witnesses', 'fault_controls', 'quantization_error',
              'independent_source_review', 'findings')}
    record.update(summary_sha256=sha(path.read_bytes()), files=len(summary['file_sha256']),
                  tensors=sum(summary['tensor_counts'].values()),
                  comparison={k: v for k, v in summary['comparison'].items()
                              if not k.startswith('rounding.') or k == 'rounding.prefill'},
                  artifact_sha256={k: v for k, v in summary['file_sha256'].items()
                                   if k.endswith('.safetensors') or k == 'per-site.json'})
    return record
