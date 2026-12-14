"""Offline CPU B2 target. Freeze all weights; distill teacher QSA responses into direct K/V.

Two 40-block passes: teacher with the style instruction, then unprompted
student. Fit one bank at a time *inside* the second pass. The next owner
therefore sees the actual quantized interventions of all preceding owners.
No gradient through the router, no need to duplicate the model for Adam.
"""
import hashlib
import math
import sys
from types import SimpleNamespace

from safetensors import safe_open
import torch
import torch.nn.functional as F

from adr069_oracle import controls, reference
from .qwen4_bank import LAYERS, ROWS, locks, require, sha

SEED = 691038
STEPS = 32
LR = 0.025
THREADS = 8


def tensor_sha(t):
    return sha(t.contiguous().view(torch.uint8).numpy())


def splice(key, value, mask, pair):
    """AFTER real-only pooling, ranking and mask construction. Never mutate the cache."""
    if pair is None:
        return key, value, mask
    k, v = pair
    batch = key.size(0)
    require(k.shape == v.shape == (2, ROWS, 256) and key.shape == value.shape
            and k.dtype == v.dtype == key.dtype == value.dtype, 'wrong QSA plane')
    require(mask is not None and mask.is_floating_point() and mask.size(-1) == key.size(-2),
            'need the real additive QSA mask')
    # Do not turn an entirely masked (padding) row into a bank query.
    pad = torch.where((mask == 0).any(-1, keepdim=True), 0., torch.finfo(mask.dtype).min).to(mask.dtype)
    extended = torch.cat((pad.expand(*pad.shape[:-1], ROWS), mask), -1)
    return (torch.cat((k.expand(batch, -1, -1, -1), key), 2),
            torch.cat((v.expand(batch, -1, -1, -1), value), 2), extended)


def bind_weights(model, directory, index, source):
    """Hash every B1 shard before using it; retain BF16 mappings, never concatenate the 41GB table."""
    files = source['files']
    names = sorted(name for name in files if name.endswith('.safetensors'))
    require(len(names) == 33 and set(names) == set(index['weight_map'].values()), 'not B1 shards')
    prefix = 'model.language_model.'
    weights = {}
    parts = {}
    for name in names:
        path = directory / name
        before = path.stat()
        require(before.st_size == files[name]['size'], f'short shard {name}')
        with path.open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == files[name]['sha256'], f'untrusted {name}')
        with safe_open(path, framework='pt', device='cpu', backend='mmap') as member:
            for key in member.keys():
                require(index['weight_map'][key] == name, f'wrong shard {key}')
                if key.startswith(prefix) or key == 'lm_head.weight':
                    tensor = member.get_tensor(key)
                    require(tensor.dtype in (torch.bfloat16, torch.int64), f'wrong dtype {key}')
                    weights[key.removeprefix(prefix)] = tensor
        after = path.stat()
        require((before.st_dev, before.st_ino, before.st_mtime_ns, before.st_ctime_ns) ==
                (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_ctime_ns), 'changed shard')
        parts[name] = files[name]['sha256']
    head = weights.pop('lm_head.weight')
    require(head.shape == (248320, 2048) and head.dtype == torch.bfloat16, 'wrong LM head')
    table = model.layers[1].ple.ple_embedding.ngram_embedding
    base = 'layers.1.ple.ple_embedding.ngram_embedding.'
    shards = [weights.pop(f'{base}shard_{n}.weight') for n in range(128)]
    rows = table.num_embeddings // len(shards)
    require(all(x.shape == (rows, 128) and x.dtype == torch.bfloat16 for x in shards), 'wrong PLE table')

    def lookup(ids):
        return torch.stack([shards[i // rows][i % rows] for i in ids.flatten().tolist()]).view(*ids.shape, 128)

    table.forward = lookup
    result = model.load_state_dict(weights, strict=False, assign=True)
    require(result.missing_keys == [base + 'weight'] and not result.unexpected_keys, 'incomplete target')
    model.requires_grad_(False).eval()
    return head, parts


class Distill:
    def __init__(self, ref, rope, answer_rows):
        self.ref = ref
        self.answer_rows = answer_rows
        # Explicit negative T/H/W. The trained key is pre-RoPE; only its
        # post-RoPE cache form ever goes into the GGUF or the student.
        coords = torch.arange(-ROWS, 0)[None, None].expand(3, 1, ROWS)
        self.cos, self.sin = rope(torch.empty((), dtype=torch.bfloat16), coords)
        self.teachers = {}
        self.bank = {}
        self.trace = []

    def capture(self, layer, run, query):
        result = run(None)
        self.teachers[layer] = result[0][:, -self.answer_rows:].float()
        return result

    def fit(self, layer, run, query):
        goal = self.teachers.pop(layer)
        baseline = run(None)[0].float()
        require(self.answer_rows < baseline.size(1), 'empty conditioning context')
        k = torch.nn.Parameter(torch.randn(2, ROWS, 256) * 0.05)
        v = torch.nn.Parameter(torch.zeros_like(k))
        optimizer = torch.optim.Adam((k, v), lr=LR, foreach=False)
        losses = []
        initial = None
        for step in range(STEPS + 1):
            with torch.enable_grad():
                rotated = self.ref.apply_rotary_pos_emb(k.bfloat16()[None], cos=self.cos, sin=self.sin)[0]
                pair = rotated, v.bfloat16()
                output, probabilities = run(pair)
                prediction = output.float()
                # Preserve the earlier real trajectory; match style-conditioned
                # pre-gate attention over the assistant boundary and answer.
                loss = F.mse_loss(prediction[:, -self.answer_rows:], goal) + 0.25 * F.mse_loss(
                    prediction[:, :-self.answer_rows], baseline[:, :-self.answer_rows])
                losses.append(loss.item())
                require(math.isfinite(losses[-1]), 'nonfinite distillation')
                if step == 0:
                    initial = tensor_sha(torch.stack(pair))
                if step < STEPS:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((k, v), 1., error_if_nonfinite=True)
                    optimizer.step()
        self.bank[layer] = tuple(t.detach() for t in pair)
        final = tensor_sha(torch.stack(self.bank[layer]))
        require(final != initial, f'no learned KV change at {layer}')
        self.trace.append(dict(layer=layer, teacher=tensor_sha(goal), student_query=tensor_sha(query),
                               initial=initial, final=final, loss=losses))
        return output.detach(), probabilities.detach()


class Target:
    def __init__(self, source, directory):
        require(sys.byteorder == 'little', 'requires little endian CPU')
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        receipt = locks()
        data, self.origins = reference.sources(source)
        raw, index, _ = reference.checkpoint_metadata(directory)
        ref = self.ref = reference.load(data)
        controls.canonicalize(ref)
        cfg = reference.config(raw, tiny=False).text_config
        with torch.device('meta'):
            self.model = ref.Qwen4MoeTextModel(cfg)
        self.model.rotary_emb = ref.Qwen4MoeTextRotaryEmbedding(cfg)
        self.head, self.parts = bind_weights(self.model, directory, index, receipt)
        require([i for i, layer in enumerate(self.model.layers) if hasattr(layer, 'self_attn')] == list(LAYERS),
                'not the ten B1 owners')
        for layer in self.model.layers:
            if layer.layer_type == 'linear_attention':
                layer.linear_attn.register_forward_pre_hook(self._gdn)
        self.model.layers[1].ple.register_forward_pre_hook(self._ple)
        self.eager = ref.eager_attention_forward
        ref.eager_attention_forward = self._attention

    def _ple(self, module, inputs):
        controls.exact(inputs[1], self.ids, 'PLE real-only IDs')
        self.ple_calls += 1

    def _gdn(self, module, inputs):
        require(inputs[0].shape[:2] == self.ids.shape, 'fabricated GDN steps')
        self.gdn_calls += 1

    def _attention(self, module, query, key, value, mask, **kw):
        layer = module.layer_idx
        require(key.size(-2) == self.total and query.size(-2) == self.ids.size(1), 'wrong real KV cursor')
        require(key.dtype == torch.bfloat16, 'not the BF16 route')
        self.visits.append(layer)

        def run(pair):
            return self.eager(module, query, *splice(key, value, mask, pair), **kw)

        if self.training is not None:
            return self.training(layer, run, query)
        result, probs = run(None if self.bank is None else self.bank[layer])
        if self.bank is not None:
            # Report fractional mass after BF16 probability rounding.
            mass = (probs[..., :ROWS].float().sum(-1) / probs.sum(-1, dtype=torch.float32)).mean().item()
            require(math.isfinite(mass) and mass > 0, 'bank invisible')
            self.mass.append(mass)
        return result, probs

    @torch.no_grad()
    def step(self, ids, cache, start, bank=None, training=None):
        self.ids, self.total = ids, start + ids.size(1)
        self.visits, self.mass = [], []
        self.ple_calls = self.gdn_calls = 0
        self.bank, self.training = bank, training
        pos = torch.arange(start, self.total)[None].expand(ids.size(0), -1)
        # Explicit real full-length masks keep the count axis batch-shaped
        # for the B2 scalar selection oracle even on unpadded decode.
        valid = ids.new_ones((ids.size(0), self.total))
        hidden = self.model(input_ids=ids, attention_mask=valid, cache=cache, position_ids=pos)['last_hidden_state']
        require(tuple(self.visits) == LAYERS and self.ple_calls == 1 and self.gdn_calls == 30,
                'missing or repeated target layer')
        return hidden

    def train(self, rows):
        # Only the registered training partition is passed here; no tuning on evaluation results.
        torch.manual_seed(SEED)
        fit = Distill(self.ref, self.model.rotary_emb, answer_rows=6)
        for field, action in [('teacher', fit.capture), ('ids', fit.fit)]:
            ids = torch.tensor([r[field] + r['answer'] for r in rows])
            self.step(ids, None, 0, training=action)
        require(not fit.teachers, 'unconsumed teacher')
        self.training = None
        return fit.bank, fit.trace

    @torch.no_grad()
    def generate(self, prompts, bank, limit, eos):
        ids = torch.tensor(prompts)
        state = reference.cache(self.ref, self.model.config)
        start = 0
        records = [dict(output=[], logits=[]) for _ in prompts]
        masses, logits_tape = [], {}
        for step in range(limit):
            hidden = self.step(ids, state, start, bank)
            masses.append(self.mass)
            start += ids.size(1)
            logits = hidden[:, -1] @ self.head.T
            require(torch.isfinite(logits).all().item(), 'nonfinite target logits')
            logits_tape[f'step.{step}'] = logits
            ids = logits.argmax(-1, keepdim=True)
            for record, token, vector in zip(records, ids[:, 0].tolist(), logits, strict=True):
                if record['output'] and record['output'][-1] in eos:
                    continue
                record['output'].append(token)
                record['logits'].append(tensor_sha(vector))
            if all(record['output'][-1] in eos for record in records):
                break
        return records, masses, logits_tape
