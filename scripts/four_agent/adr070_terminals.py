#!/usr/bin/env python3
"""Compare native Inkling decisions to one pinned C3 continuation, without scoring.

Use --trace from inkling-control --trace, --index from adr070_capture index,
--case for the original row number, and --count for the expected number of
requests including warmups. Supply both SHA256s from independent receipts.
All requests must have the same original prompt. Do not use prompt IDs alone
as evidence of identical images, settings, cache state or tool semantics.

Offsets count selected IDs from zero. END on a nonparallel tool is already
in generated IDs. EOS is a separate, uncharged selection only when observed.
Report an empty initial THINK separately without changing strict comparisons,
adding a missing EOS, or awarding credit for an incomplete branch.
"""
import argparse
import json
from pathlib import Path
import sys

from adr070_answers import first_difference, require
from adr070_profiles import VOCAB, digest, read
from adr070_retrieval import SEAL, render

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from adr070_recovery import signature, traces
finally:
    sys.path.pop(0)

EMPTY_THINK = [render.ROLE['assistant'], render.THINK, render.END]


def compare(gold, ids, finish, terminal):
    require(type(terminal) is int and all(type(x) is int and 0 <= x < VOCAB and x != render.EOS
                                          for x in ids), 'bad generated IDs')
    eos = terminal == render.EOS
    require((eos and finish in ('stop', 'tool_calls')) or
            (ids and terminal == ids[-1] and (finish in ('stop', 'length') or
                                               (finish == 'tool_calls' and terminal == render.END))),
            'terminal disagrees with generated IDs')
    selected = ids + [terminal] if eos else ids
    empty = ids[:3] == EMPTY_THINK
    body = selected[3:] if empty else selected
    # Keep the raw mismatch even when the forced label includes an unsampled EOS.
    only_eos = (not eos and finish == 'tool_calls' and len(gold) == len(body) + 1 and
                gold[-1] == render.EOS and gold[:-1] == body)
    return dict(finish=finish, terminal=terminal, terminal_in_generated=not eos,
                generated=len(ids), selected=len(selected), empty_think=empty,
                first_difference=first_difference(gold, selected),
                first_after_empty_think=first_difference(gold, body) if empty else None,
                only_forced_eos_after_framing=only_eos)


def review(item, pairs, count):
    require(count > 0 and len(pairs) == count, 'incomplete request set')
    cut = item['prompt']
    prompt, gold = item['ids'][:cut], item['ids'][cut:]
    require(prompt and gold and len(gold) == item['continuation'], 'missing reference continuation')
    results = []
    for key, pair in pairs.items():
        require(key and len(pair) == 2, 'missing or duplicate native records')
        actual, ids, finish, terminal = signature(pair)
        require(actual == prompt and pair[0]['terminal'] is None, 'wrong prompt')
        cached = pair[0]['cached']
        require(cached == pair[1]['cached'] and 0 <= cached < cut, 'inconsistent cache count')
        results.append(dict(id=key, cached=cached, **compare(gold, ids, finish, terminal)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('index', 'trace'):
        parser.add_argument('--' + key, type=Path, required=True)
        parser.add_argument('--' + key + '-sha256', required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    args = parser.parse_args()
    index = read(args.index, args.index_sha256)
    require(index['schema'] == 'hf2q.adr070.c3.index.v1' and index['gates_sha256'] == SEAL
            and index['vocabulary'] == VOCAB, 'wrong C3 index')
    item, = [row for row in index['cases'] if row['case'] == args.case]
    require(digest(args.trace) == args.trace_sha256, 'changed native trace')
    rows = review(item, traces(args.trace), args.count)
    print(json.dumps(dict(index_sha256=args.index_sha256, trace_sha256=args.trace_sha256,
                          request_sha256=item['request_sha256'], case=args.case,
                          forced=item['continuation'], requests=rows, qualified=False)))


if __name__ == '__main__':
    main()
