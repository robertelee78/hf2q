"""Source-bound CPU projector, original pixels and native expanded image spans.

No tokenizer, LLM allocation, candidate image vectors or network image loading.
Only the authenticated official ViT/Aligner and Transformer image methods execute.
"""
import ast
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Literal

import numpy as np
import torch
from torch import nn

from adr066_m2_projector import MAX_DECODE_BYTES


_INVENTORY = Path(__file__).resolve().parents[2] / 'docs/research/adr066-reference-inventory.json'
_REVISION = '1589ebaad349c28fa53ee02584ff0b48c1728522'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _tensor(value):
    value = value.detach().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=_sha(value.reshape(-1).view(torch.uint8).numpy()))


def _execute(name, tree, namespace=None):
    """Keep dataclass discovery scoped; never import model.py's GPU dependencies."""
    module = ModuleType(name)
    if namespace:
        module.__dict__.update(namespace)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(tree, name, 'exec'), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


class OfficialSource:
    """Authenticate local original files before executing any source bytes."""
    def __init__(self, directory):
        directory = Path(directory)
        inventory = _INVENTORY.read_bytes()
        entry = json.loads(inventory)['hub']['official']
        _require(entry['repo'] == 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
                 and entry['revision'] == _REVISION, 'unexpected official source authority')
        sources, identities = {}, {}
        for name in ('vision.py', 'model.py', 'image_processor.py', 'config.json'):
            expected = entry['files']['inference/' + name]
            with (directory / name).open('rb') as source:
                data = source.read(expected['size'] + 1)
            blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            _require(len(data) == expected['size'] and blob == expected['git_blob_sha1'],
                     f'unauthenticated official source: {name}')
            sources[name] = data
            identities[name] = dict(bytes=len(data), git_blob_sha1=blob, sha256=_sha(data))
        self.provenance = dict(repository=entry['repo'], revision=entry['revision'], files=identities,
                               inventory_sha256=_sha(inventory),
                               execution='original vision.py/image_processor.py; original ModelArgs, set_dtype, '
                                         'Transformer.encode_image and merge_image_embeddings AST nodes only')
        self.vision = _execute('_adr066_m2_official_vision', ast.parse(sources['vision.py']))
        self.image = _execute('_adr066_m2_official_image', ast.parse(sources['image_processor.py']))
        tree = ast.parse(sources['model.py'])
        declarations = [node for node in tree.body
                        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                        and node.name in ('ModelArgs', 'set_dtype')]
        transformer = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                           and node.name == 'Transformer')
        methods = [node for node in transformer.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('encode_image', 'merge_image_embeddings')]
        _require(len(declarations) == 2 and len(methods) == 2, 'official image entry points changed')
        lines = sources['model.py'].splitlines(keepends=True)
        self.provenance['entry_points'] = {}
        for method in methods:
            first = min([method.lineno] + [node.lineno for node in method.decorator_list])
            data = b''.join(lines[first - 1:method.end_lineno])
            self.provenance['entry_points']['Transformer.' + method.name] = dict(
                source_file='model.py', first_line=first, last_line=method.end_lineno,
                source_sha256=_sha(data), ast_sha256=_sha(ast.dump(method).encode()))
        # The entire original method nodes (decorators included) are compiled,
        # rather than a translation of their arithmetic or merge semantics.
        transformer.body = methods
        declarations.append(transformer)
        namespace = dict(torch=torch, nn=nn, dataclass=dataclass, Literal=Literal,
                         contextmanager=contextmanager)
        namespace.update({name: getattr(self.image, name)
                          for name in ('IMAGE', 'IMAGE_START', 'IMAGE_END', 'IMAGE_NEW_LINE')})
        self.model = _execute('_adr066_m2_official_image_methods',
                              ast.Module(body=declarations, type_ignores=[]), namespace)
        self.args = self.model.ModelArgs(**json.loads(sources['config.json']))

    def prepare(self, input_ids, token_types, spans):
        """Validate native spans using original pixels before allocating weights."""
        return _prepare(self, self.args, input_ids, token_types, spans)

    def _container(self, args):
        # Original Transformer construction uses the BF16 default, whereas the
        # vision RMSNorm explicitly owns F32 weights. Meta shells do no numeric
        # initialization or full-model work; binding replaces every parameter.
        with torch.device('meta'), self.model.set_dtype(torch.bfloat16):
            module = self.model.Transformer.__new__(self.model.Transformer)
            nn.Module.__init__(module)
            module.vision = self.vision.ViT(args)
            module.aligner = self.vision.Aligner(args)
            for name in ('image_start', 'image_end', 'image_newline'):
                module.register_parameter(name, nn.Parameter(torch.empty(args.dim)))
        return module.eval()


@dataclass(frozen=True)
class FrozenImage:
    """One native expanded span [start, stop), with exact independently frozen bytes."""
    start: int
    stop: int
    data: bytes
    sha256: str


@dataclass(frozen=True)
class PreparedImages:
    input_ids: torch.Tensor
    token_types: torch.Tensor
    images: tuple
    provenance: dict


def _ids(values, name):
    _require(isinstance(values, (list, tuple)) and len(values) > 0
             and all(type(value) is int for value in values), f'{name} must be native integer IDs')
    return torch.tensor([values], dtype=torch.int64, device='cpu')


def _prepare(source, args, input_ids, token_types, spans):
    """Do not expand, retokenize, reorder, crop or fix a native frozen prompt."""
    ids, types = _ids(input_ids, 'input_ids'), _ids(token_types, 'token_types')
    _require(ids.shape == types.shape, 'native token/type shape differs')
    _require(((ids >= 0) & (ids < args.vocab_size)).all().item(), 'native token ID out of vocabulary')
    _require(isinstance(spans, (list, tuple)) and spans, 'expected ordered frozen image spans')
    end = 0
    for span in spans:
        _require(isinstance(span, FrozenImage), 'expected FrozenImage spans')
        _require(type(span.start) is int and type(span.stop) is int
                 and end <= span.start < span.stop <= ids.size(1),
                 'native image span position/order/overlap differs')
        end = span.stop
    image, images, proofs = source.image, [], []
    end = 0
    for span in spans:
        _require((types[0, end:span.start] == image.TEXT).all().item(),
                 'native text positions have image token types')
        _require(not (ids[0, end:span.start] == args.image_token_id).any().item(),
                 'native image placeholder outside an image span')
        _require(type(span.data) is bytes and span.data
                 and isinstance(span.sha256, str) and re.fullmatch('[0-9a-f]{64}', span.sha256)
                 and _sha(span.data) == span.sha256, 'frozen local image byte identity differs')
        # Bytes-only record selects the original processor's first branch. No
        # path, URL, base64, tokenizer or rewritten pixel processor is involved.
        patches, nh, nw, lh, lw = image.load_image({'data': span.data}, args)
        canonical = image.image_token_types(lh, lw)
        _require(span.stop - span.start == canonical.numel(), 'native image span token count differs')
        _require(torch.equal(types[0, span.start:span.stop], canonical),
                 'native image span token type/reading order differs')
        _require((ids[0, span.start:span.stop] == args.image_token_id).all().item(),
                 'native image span token IDs differ')
        _require(patches.dtype == torch.bfloat16 and patches.device.type == 'cpu'
                 and tuple(patches.shape) == (nh * nw, 3, args.vision_patch_size, args.vision_patch_size)
                 and lh == math.ceil(nh / args.vision_downsample_ratio)
                 and lw == math.ceil(nw / args.vision_downsample_ratio), 'official patch/grid geometry differs')
        images.append(image.ImageInput(span.start, patches, nh, nw, canonical))
        proofs.append(dict(start=span.start, stop=span.stop, bytes=len(span.data), sha256=span.sha256,
                           vit_grid=[nh, nw], llm_grid=[lh, lw], patches=_tensor(patches), types=_tensor(canonical)))
        end = span.stop
    _require((types[0, end:] == image.TEXT).all().item(), 'native trailing text has image token types')
    _require(not (ids[0, end:] == args.image_token_id).any().item(),
             'native trailing image placeholder outside an image span')
    return PreparedImages(ids, types, tuple(images),
                          dict(input_ids=_tensor(ids), token_types=_tensor(types), images=proofs))


def _bind(module, reader, *, max_parameter_bytes, decode_bytes=MAX_DECODE_BYTES):
    """Install all domains once, casting into the original constructor's dtype."""
    _require(type(decode_bytes) is int and 0 < decode_bytes <= MAX_DECODE_BYTES,
             'decoded transport budget must be 1..64 MiB')
    _require(type(max_parameter_bytes) is int and max_parameter_bytes > 0,
             'explicit positive resident projector byte budget required')
    shells = dict(module.named_parameters())
    resident_bytes = sum(value.numel() * value.element_size() for value in shells.values())
    _require(resident_bytes <= max_parameter_bytes, 'resident projector exceeds byte budget')
    domains = {}
    for entry in reader.catalog().values():
        domains.setdefault(entry.official_name, []).append(entry)
    _require(domains.keys() == shells.keys(), 'projector/official parameter inventory differs')
    # Validate every destination before allocating or reading any operand.
    for name, shell in shells.items():
        _require(shell.is_meta and shell.dtype in (torch.bfloat16, torch.float32),
                 f'expected original meta BF16/F32 parameter: {name}')
        position = 0
        for entry in sorted(domains[name], key=lambda item: item.official_element_offset):
            _require(tuple(entry.official_shape) == tuple(shell.shape)
                     and entry.official_element_offset == position, f'projector domain shape/gap/overlap: {name}')
            _require(entry.transform in ('identity', 'reshape', 'row_slice'), 'unsupported projector transform')
            _require(entry.shape[-1] * 4 <= decode_bytes, f'projector row exceeds decoded budget: {entry.name}')
            position += math.prod(entry.shape)
        _require(position == shell.numel(), f'incomplete projector domain: {name}')
    loaded = []
    with torch.no_grad():
        for name, shell in shells.items():
            values = torch.empty(shell.shape, dtype=shell.dtype, device='cpu')
            flat = values.view(-1)
            for entry in sorted(domains[name], key=lambda item: item.official_element_offset):
                width, rows = entry.shape[-1], math.prod(entry.shape[:-1])
                step = decode_bytes // (width * 4)
                for first in range(0, rows, step):
                    count = min(step, rows - first)
                    decoded = reader.decode_rows(entry.name, first, count)
                    _require(isinstance(decoded, np.ndarray) and decoded.dtype == np.dtype('<f4')
                             and decoded.shape == (count, width) and decoded.flags.c_contiguous,
                             f'projector decoder transport differs: {entry.name}')
                    offset = entry.official_element_offset + first * width
                    flat[offset:offset + count * width].copy_(torch.from_numpy(decoded).view(-1))
                    del decoded
            parent, _, key = name.rpartition('.')
            target = module.get_submodule(parent) if parent else module
            setattr(target, key, nn.Parameter(values, requires_grad=False))
            loaded.append(dict(name=name, shape=list(values.shape), dtype=str(values.dtype),
                               stored_pieces=[entry.name for entry in domains[name]]))
    reader.unchanged()
    return dict(resident_parameter_bytes=resident_bytes, decoded_transport_bytes=decode_bytes,
                dtype_boundary='copy decoded F32 into original BF16 Linear/delimiters and F32 vision RMSNorm',
                parameters=loaded)


class Projector:
    """Resident tower+aligner only; decoder transport is bounded independently.

    prepare() requires exact native *expanded* IDs/types and ordered FrozenImages.
    merge() requires actual caller-owned embedding rows, preserving text positions;
    it invokes the original Transformer merge in place and returns those rows and
    source/operand/input/output provenance. No LLM weights are loaded here.
    """
    def __init__(self, reader, source, *, max_parameter_bytes, decode_bytes=MAX_DECODE_BYTES):
        _require(isinstance(source, OfficialSource), 'expected authenticated OfficialSource')
        self.reader, self.source, self.args = reader, source, source.args
        self.module = source._container(self.args)
        self.binding = _bind(self.module, reader, max_parameter_bytes=max_parameter_bytes,
                             decode_bytes=decode_bytes)

    def prepare(self, input_ids, token_types, spans):
        return self.source.prepare(input_ids, token_types, spans)

    def _check_prepared(self, prepared):
        _require(isinstance(prepared, PreparedImages), 'expected prepared native images')
        _require(_tensor(prepared.input_ids) == prepared.provenance['input_ids']
                 and _tensor(prepared.token_types) == prepared.provenance['token_types']
                 and len(prepared.images) == len(prepared.provenance['images']), 'prepared native inputs changed')
        for image, proof in zip(prepared.images, prepared.provenance['images']):
            _require(image.start == proof['start'] and [image.n_vit_h, image.n_vit_w] == proof['vit_grid']
                     and _tensor(image.patches) == proof['patches'] and _tensor(image.types) == proof['types'],
                     'prepared original image inputs changed')

    @torch.inference_mode()
    def encode(self, prepared):
        self._check_prepared(prepared)
        self.reader.unchanged()
        result = tuple(self.module.encode_image(image.patches, image.n_vit_h, image.n_vit_w)
                       for image in prepared.images)
        self.reader.unchanged()
        return result

    @torch.inference_mode()
    def merge(self, prepared, hidden):
        self._check_prepared(prepared)
        _require(isinstance(hidden, torch.Tensor) and hidden.device.type == 'cpu'
                 and hidden.dtype == torch.bfloat16
                 and tuple(hidden.shape) == (1, prepared.input_ids.size(1), self.args.dim),
                 'merge requires real native CPU BF16 embedding rows [1, tokens, dim]')
        incoming = _tensor(hidden)
        self.reader.unchanged()
        self.module.merge_image_embeddings([prepared.images], hidden)
        self.reader.unchanged()
        report = self.provenance()
        report.update(inputs=prepared.provenance, incoming_embeddings=incoming, merged_embeddings=_tensor(hidden))
        return hidden, report

    def provenance(self):
        return dict(schema='hf2q/adr066-m2-official-projector-v1', source=self.source.provenance,
                    model_args=asdict(self.args), binding=self.binding, reader=self.reader.provenance(),
                    implementation_sha256=_sha(Path(__file__).read_bytes()),
                    execution='CPU original tower+aligner and image methods only; no LLM parameters')
