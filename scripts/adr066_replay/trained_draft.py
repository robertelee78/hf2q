"""Official 1017 DSpark on the target diagnostic's committed layer inputs."""
import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adr066_oracle import checkpoint, evidence, kernels, runner
from adr066_oracle.reference import reference
from adr066_replay.trained import TOKENS, digest, require


def draft(options):
    root = options.capture
    inputs = json.loads((root / 'inputs.json').read_bytes())
    reader = checkpoint.Checkpoint(options.checkpoint)
    # No hash engine is constructed for the drafter. The target inputs
    # have already undergone Engram and have a separate hash witness.
    with reference(options.source, [0]) as (model, _, provenance):
        require(provenance == inputs['source'], 'source mismatch')
        args = runner.real_config(model, options.source, len(TOKENS))
        with checkpoint.parameter_allocation():
            graph = torch.nn.Module()
            graph.hc_mult = args.hc_mult
            graph.embed = model.ParallelEmbedding(args.vocab_size, args.dim)
            graph.head = model.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
            graph.mtp = torch.nn.ModuleList(model.DSparkBlock(args.n_layers + i, args)
                                            for i in range(args.n_mtp_layers))
            for layer in graph.mtp:
                layer.embed, layer.head = graph.embed, graph.head
        reader.load(graph)
        graph.eval()
        trace = evidence.Capture()
        with torch.inference_mode(), kernels.reduction_order('forward'), evidence.captures(model, graph, trace):
            for pos, token in enumerate(TOKENS):
                trace.position = pos
                path = root / f'serial-{pos}.safetensors'
                require(digest(path) == inputs['captures'][path.name], 'changed target trace')
                target = load_file(path)
                require(target['tokens'].item() == token, 'wrong teacher input')
                taps = [target[f'blk.{i}.residual_in'].view(1, 1, 4, args.dim).to(torch.bfloat16).mean(2)
                        for i in args.dspark_target_layer_ids]
                hidden = torch.cat(taps, dim=-1)
                trace.put('main_hidden', hidden)
                result = model.Transformer.forward_spec(graph, torch.tensor([token]), hidden, pos)
                require((result is None) == (pos == 0), 'invalid seed behavior')
                if result is not None:
                    for name, value in zip(('ids', 'logits', 'confidence'), result, strict=True):
                        trace.put('dspark.' + name, value)
        dest = root / 'draft'
        dest.mkdir()
        trace.save(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'source', 'checkpoint'):
        parser.add_argument('--' + name, type=Path, required=True)
    runner.configure(1)
    draft(parser.parse_args())
