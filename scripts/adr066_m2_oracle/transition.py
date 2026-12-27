"""Explicit expert-schedule cutover receipts; never rewrite completed archives.

The operator supplies a proof file and its exact SHA256. The receipt binds the
old/new execution, per-pass completed-layer boundary and every old manifest.
It records measured evidence, not a replacement for producing that evidence.
Synthetic receipts are accepted only through an explicit test-only argument.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import stat

from .compiled import _OUTER_POLICY, _OUTER_POLICY_SHA256
from .resume import StateCheckpoint, _canonical, _decode, _identity, _require


SCHEMA = 'hf2q/adr066-m2-expert-transition-v1'
PROOF_SCHEMA = 'hf2q/adr066-m2-expert-transition-proof-v1'
_PROVENANCE = {'implementation_sha256', 'compiled_arithmetic'}
_CHANGES = _PROVENANCE | {'expert_schedule'}
_EVIDENCE = {'state_bytes_equal', 'capture_bytes_equal', 'output_bytes_equal',
             'planted_fault_detected', 'peak_rss_bytes', 'remaining_savings_seconds'}


def _sha(value):
    return (type(value) is str and len(value) == 64 and
            all(char in '0123456789abcdef' for char in value))


@contextmanager
def _document(path):
    """Read one held, regular, singly linked JSON inode, without following it."""
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        initial = _identity(os.fstat(fd))

        def check():
            info = os.fstat(fd)
            named = path.lstat()
            _require(stat.S_ISREG(info.st_mode) and stat.S_ISREG(named.st_mode) and
                     info.st_nlink == 1 and _identity(info) == _identity(named) == initial,
                     'transition document changed or is not a singly linked regular file')

        check()
        data = os.pread(fd, initial[2], 0)
        _require(len(data) == initial[2], 'truncated transition document')
        value = _decode(data)
        digest = hashlib.sha256(data).hexdigest()
        check()
        yield value, digest
        check()
    finally:
        os.close(fd)


def _absolute(value):
    _require(type(value) is str and Path(value).is_absolute() and
             str(Path(value).absolute()) == value, 'transition paths must be absolute and normalized')
    _require('..' not in Path(value).parts, 'transition paths must not traverse parents')
    return Path(value)


def _same(left, right):
    return _canonical(left) == _canonical(right)


def _execution_pair(old, new, old_provenance, new_provenance):
    _require(type(old) is dict and type(new) is dict and
             'transition' not in old and 'transition' not in new and
             'expert_schedule' not in old and new.get('expert_schedule') == 'expert-outer-v1',
             'transition must introduce only the expert-outer-v1 schedule')
    _require(_PROVENANCE <= old.keys() and _PROVENANCE <= new.keys(),
             'transition execution lacks implementation/kernel provenance')
    _require(_same({key: value for key, value in old.items() if key not in _CHANGES},
                   {key: value for key, value in new.items() if key not in _CHANGES}),
             'transition changes a non-expert execution field')
    for execution, provenance in ((old, old_provenance), (new, new_provenance)):
        _require(_same({key: execution[key] for key in _PROVENANCE}, provenance),
                 'transition implementation/kernel provenance differs from proof')
        hashes = execution['implementation_sha256']
        _require(type(hashes) is dict and hashes and
                 all(type(name) is str and _sha(digest) for name, digest in hashes.items()),
                 'invalid transition implementation hashes')
        _require(type(execution['compiled_arithmetic']) is dict and execution['compiled_arithmetic'],
                 'invalid transition kernel provenance')
    # Build/source/library evidence may change (including ABI1 -> ABI2), but
    # arithmetic conventions and execution resources are not part of this switch.
    build_fields = {'binding', 'build_sha256', 'command', 'library_sha256', 'loaded_library'}
    old_kernel, new_kernel = old['compiled_arithmetic'], new['compiled_arithmetic']
    old_build, new_build = old_kernel.get('binding'), new_kernel.get('binding')
    _require(type(old_build) is dict and type(new_build) is dict,
             'transition kernel lacks build binding')
    _require(old_build.get('schema') in ('adr066-m2-compiled-v1', 'adr066-m2-compiled-v2') and
             new_build.get('schema') == 'adr066-m2-compiled-v2',
             'unsupported transition kernel build schema')
    old_policy = {key: value for key, value in old_kernel.items() if key not in build_fields}
    new_policy = {key: value for key, value in new_kernel.items() if key not in build_fields}
    order_fields = {'reduction_order', 'outer_order_policy', 'outer_order_policy_sha256'}
    if old_build['schema'] == 'adr066-m2-compiled-v1' and not order_fields & old_kernel.keys():
        # ABI1 exposed only forward arithmetic and no order metadata. Normalize
        # that precise historical shape for comparison only; the receipt and
        # checkpoint loader retain the original, exact producer binding.
        old_policy.update(reduction_order='forward', outer_order_policy=_OUTER_POLICY,
                          outer_order_policy_sha256=_OUTER_POLICY_SHA256)
    _require(old_policy.get('reduction_order') == new_policy.get('reduction_order') == 'forward',
             'transition is authorized only for forward kernel arithmetic policy')
    _require(new_policy.get('outer_order_policy') == _OUTER_POLICY and
             new_policy.get('outer_order_policy_sha256') == _OUTER_POLICY_SHA256,
             'transition kernel arithmetic policy lacks exact v2 order metadata')
    _require(_same(old_policy, new_policy),
             'transition changes kernel arithmetic policy or execution resources')
    build_changes = {'schema', 'source_sha256', 'source', 'library'}
    _require(_same({key: value for key, value in old_build.items() if key not in build_changes},
                   {key: value for key, value in new_build.items() if key not in build_changes}),
             'transition changes kernel build policy or platform')


@dataclass(frozen=True)
class ValidatedTransition:
    """Detached receipt snapshot; construct with :func:`validate_transition`."""
    directory: Path
    next_layer: int
    proof_file: Path
    proof_sha256: str
    _execution: bytes
    _old_execution: bytes
    _archives: tuple


def validate_transition(descriptor, execution, directory, *, allow_test_proof=False):
    """Authenticate a receipt and all old manifests for this particular pass.

    ``proof.passes[*].new_execution`` omits only the optional ``transition``
    descriptor, preventing a proof/hash circularity. Every other field is bound.
    Completed old payloads are checked by ``load_checkpoint``, never migrated.
    """
    _require(type(execution) is dict, 'transition execution must be an object')
    if descriptor is None:
        _require('transition' not in execution, 'execution has an unauthenticated transition')
        return None
    _require(type(descriptor) is dict and set(descriptor) == {'schema', 'proof_file', 'proof_sha256'} and
             descriptor['schema'] == SCHEMA and _sha(descriptor['proof_sha256']),
             'invalid expert transition descriptor')
    _require('transition' not in execution or _same(execution['transition'], descriptor),
             'execution transition descriptor differs')
    proof_file = _absolute(descriptor['proof_file'])
    directory = Path(directory).absolute()
    info = directory.lstat()
    _require(stat.S_ISDIR(info.st_mode), 'transition pass directory must not be linked')
    new_execution = {key: value for key, value in execution.items() if key != 'transition'}
    with _document(proof_file) as (proof, proof_sha):
        _require(proof_sha == descriptor['proof_sha256'], 'transition proof SHA256 mismatch')
        _require(type(proof) is dict and set(proof) == {
            'schema', 'kind', 'old_provenance', 'new_provenance', 'evidence', 'passes'} and
            proof['schema'] == PROOF_SCHEMA, 'invalid transition proof schema')
        _require(proof['kind'] == 'measured' or
                 (allow_test_proof is True and proof['kind'] == 'synthetic-test-only'),
                 'transition requires measured proof; synthetic fixtures are test-only')
        for provenance in (proof['old_provenance'], proof['new_provenance']):
            _require(type(provenance) is dict and set(provenance) == _PROVENANCE,
                     'invalid transition proof provenance')
        evidence = proof['evidence']
        _require(type(evidence) is dict and set(evidence) == _EVIDENCE and
                 all(evidence[key] is True for key in _EVIDENCE - {
                     'peak_rss_bytes', 'remaining_savings_seconds'}),
                 'transition lacks byte equality or planted-fault evidence')
        for key in ('peak_rss_bytes', 'remaining_savings_seconds'):
            _require(type(evidence[key]) in (int, float) and math.isfinite(evidence[key]),
                     'invalid transition measurement')
        _require(0 < evidence['peak_rss_bytes'] < 84_400_000_000 and
                 evidence['remaining_savings_seconds'] >= 7200,
                 'transition RSS or remaining-savings gate failed')
        passes = proof['passes']
        _require(type(passes) is list and passes, 'transition proof has no passes')
        selected, directories = None, set()
        for row in passes:
            _require(type(row) is dict and set(row) == {
                'directory', 'next_layer', 'old_execution', 'new_execution', 'archives'},
                'invalid transition pass receipt')
            path = _absolute(row['directory'])
            _require(path not in directories, 'duplicate transition pass directory')
            directories.add(path)
            _execution_pair(row['old_execution'], row['new_execution'],
                            proof['old_provenance'], proof['new_provenance'])
            args = row['new_execution'].get('model_args')
            layers = args.get('n_layers') if type(args) is dict else None
            boundary = row['next_layer']
            _require(type(layers) is int and 1 <= layers <= 40 and
                     type(boundary) is int and 0 <= boundary <= layers,
                     'invalid per-pass transition layer')
            archives = row['archives']
            _require(type(archives) is dict and set(archives) == {
                f'{layer:02}' for layer in range(boundary)} and
                all(_sha(value) for value in archives.values()),
                'transition must bind every completed old archive manifest')
            if path == directory:
                selected = row
        _require(selected is not None and _same(selected['new_execution'], new_execution),
                 'transition proof does not bind this pass execution')
        for name, digest in selected['archives'].items():
            archive = directory / 'layers' / name
            _require(stat.S_ISDIR(archive.lstat().st_mode), 'linked old transition archive')
            with _document(archive / 'manifest.json') as (manifest, manifest_sha):
                _require(manifest_sha == digest and type(manifest) is dict and
                         _same(manifest.get('binding'), selected['old_execution']) and
                         type(manifest.get('next_layer')) is int and
                         manifest['next_layer'] == int(name) + 1,
                         'transition old archive manifest mismatch')
        return ValidatedTransition(directory, selected['next_layer'], proof_file, proof_sha,
                                   _canonical(execution), _canonical(selected['old_execution']),
                                   tuple(sorted(selected['archives'].items())))


def _check(transition, execution):
    _require(isinstance(transition, ValidatedTransition) and
             _canonical(execution) == transition._execution,
             'validated transition belongs to another execution')
    with _document(transition.proof_file) as (_, digest):
        _require(digest == transition.proof_sha256, 'transition proof changed after validation')


def load_checkpoint(directory, execution, transition=None):
    """Load exact current state, or an authenticated immutable old archive.

    Selection never retries an older binding after an error. StateCheckpoint
    remains responsible for source, payload, inode and safetensors safeguards.
    """
    if transition is None:
        _require('transition' not in execution, 'checkpoint transition was not validated')
        return StateCheckpoint(directory, binding=execution).load()
    _check(transition, execution)
    directory = Path(directory).absolute()
    _require(directory.parent == transition.directory / 'layers' and
             directory.name in {f'{layer:02}' for layer in range(40)},
             'checkpoint is outside the authenticated transition pass')
    layer = int(directory.name)
    try:
        (directory / 'manifest.json').lstat()
    except FileNotFoundError:
        # Only an initially absent manifest is unpublished. Once observed,
        # disappearance or a missing payload must propagate, never fall back.
        _require(layer >= transition.next_layer, 'authenticated transition archive disappeared')
        return StateCheckpoint(directory, binding=execution).load()
    with _document(directory / 'manifest.json') as (manifest, digest):
        _require(type(manifest) is dict, 'invalid transition checkpoint manifest')
        if layer < transition.next_layer:
            _require(digest == dict(transition._archives)[directory.name],
                     'transition old archive manifest changed')
            binding = _decode(transition._old_execution)
        else:
            binding = execution
        _require(_same(manifest.get('binding'), binding),
                 'checkpoint execution is not allowed at this transition layer')
        restored = StateCheckpoint(directory, binding=binding).load()
        _require(restored is not None and restored['next_layer'] == layer + 1,
                 'transition archive layer mismatch')
        return restored


def candidate_execution(producer, execution, transition=None):
    """Select the exact producer execution; only pre-cutover producers are old."""
    _require(type(producer) is int and 0 <= producer < 40, 'invalid candidate producer layer')
    if transition is None:
        _require('transition' not in execution, 'candidate transition was not validated')
        return execution
    _check(transition, execution)
    return _decode(transition._old_execution) if producer < transition.next_layer else execution
