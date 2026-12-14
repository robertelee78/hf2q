"""D2a CPU discriminators. Neither a training export nor a DFlash2 graph."""

import numpy as np
import torch

from verify_adr066_reference_lock import require
from . import draft, target
from .common import MODE, Weights, cap, compare, record, summary


# Visit, physical layer, one-based core pass (0 outside), P cache slot.
SITES = ((5, 5, 0, 5), (23, 11, 2, 29), (41, 17, 3, 47))


def captures(tape, control):
    """Read B2 by visit input, independently of the DSpark capture array."""
    features_tape = {}
    features = []
    for position in range(5):
        def at(visit, key='live'):
            physical, cycle, slot = target.PLAN[visit]
            path = f'target{position}/visit{visit:02}.p{physical}.pass{cycle}.slot{slot}'
            return torch.from_numpy(tape[f'{path}/{key}'])

        rows = []
        for visit, physical, cycle, slot in SITES:
            require(target.PLAN[visit] == (physical, cycle, slot), f'wrong pass/slot at {visit}')
            live = at(visit)
            compare(live.numpy(), at(visit - 1, 'output').numpy(), f'input/{visit}')
            rows.append(live)
            # Global visits have three depth reads. None is the live partial.
            for kind in ('depth', 'attention_inputs', 'output'):
                value = at(visit, kind)
                require(torch.all((value != live).any(-1)), f'{kind} collapsed at {visit}')
                record(features_tape, f'{kind}/{visit}', **{str(position): value})
            if cycle:
                earlier = at(visit - 12)
                require(not torch.equal(live, earlier), f'pass collapsed at {visit}')
                record(features_tape, f'prior_pass/{visit}', **{str(position): earlier})

        # The final pass restarts at 30. Physical 0, 6, 12 and 18 saved
        # their incoming partials. No blocks from passes one or two survive.
        raw = at(47, 'output')
        final = target.depth(control('final_query', len(raw), f32=True, scale=1),
                             [at(0), at(30), at(36), at(42), raw])
        terminal = control.norm('final_norm', final)
        require(not torch.equal(raw, terminal) and not torch.equal(final, terminal),
                'terminal norm discriminator collapsed')
        record(features_tape, f'terminal/{position}', raw=raw, depth=final, normalized=terminal)
        packed = torch.stack([*rows, terminal])
        compare(packed.numpy(), tape[f'target{position}/captures'], f'capture/{position}')
        features.append(packed)
    record(features_tape, 'capture', rows=torch.stack(features))
    return features_tape


def selector(hidden, weights, anchor):
    """SGLang lattice with D's cap order. F32 arithmetic over BF16 operands.

    This is a 32-token contiguous tile, not a full-vocabulary proposal.
    """
    project = hidden @ weights['candidate_selector.hidden_projection.weight'].T
    logits = hidden @ weights['model.llm.unembed.weight'].T
    ids = torch.argsort(logits, descending=True, stable=True)[:, :16]
    unary = logits.gather(1, ids)
    previous = torch.cat((ids.new_full((1, 16), anchor), ids[:-1]))
    pred = weights['candidate_selector.predecessor_codebook'][previous]
    succ = weights['candidate_selector.successor_codebook'][ids]
    edge = (pred * project[:, None]) @ succ.transpose(1, 2)
    scores = cap(unary[:, None] + edge)
    wrong_order = cap(unary[:, None]) + edge
    path, laws = [], []
    lane = 0
    for candidates, lattice in zip(ids, scores):
        row = lattice[lane]
        laws.append(row.softmax(-1))
        # A tie after correction need not respect the original unary order.
        lane = int(torch.where(row == row.max(), candidates, logits.shape[1]).argmin())
        path.append(int(candidates[lane]))
    return dict(hidden=hidden, logits=logits, ids=ids, unary=unary, project=project, edge=edge,
                scores=scores, before_correction=wrong_order, q=torch.stack(laws), proposals=path)


def probes(b2, weights):
    torch.set_num_threads(1)
    require(b2['mode'] == MODE and not b2['source_numeric'] and not b2['b3_qualified'],
            'wrong B2 arithmetic authority')
    tape = {}
    control, _ = target.target(tape)
    draft.real_markov(tape)
    for key, value in summary(tape).items():
        require(value == b2['digests'][key], f'B2 diagnostic drift: {key}')
    result = captures(tape, control)
    # B2's four synthetic context rows exercise the real 9216-column input;
    # these are not four captured target states or evidence of D's training.
    context = torch.from_numpy(tape['realDraft/layer1/context'])
    fc = weights['fc.weight']
    projected = fc @ context.flatten()
    swapped = fc @ context[[0, 2, 1, 3]].flatten()
    require(not torch.equal(projected, swapped), 'projection order discriminator collapsed')
    record(result, 'projection', context=context, projected=projected, swapped=swapped)
    # Seven normalized rows from the frozen real-width B2 layer, deliberately
    # bypassing D's unbound backbone. Keep the DSpark output distinct.
    synthetic = Weights('realMarkov')
    hidden = synthetic.norm('terminal', torch.from_numpy(tape['realDraft/layer1/output']))[1:]
    record(result, 'bundled', base=tape['realMarkov/base'],
           proposals=np.stack([tape[f'realMarkov/step{i}/proposal'] for i in range(7)]))
    tile = selector(hidden, weights, anchor=4)
    require(not torch.equal(tile['scores'], tile['before_correction']), 'cap order collapsed')
    record(result, 'selector', **tile)
    return result
