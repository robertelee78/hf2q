"""D4: match the served joint verifier's request-end counters to the audited client run."""
from collections import Counter
import hashlib
import re

from qwen38_n1_verdict import require

# This log predates the checkpoint rename; it attests to execution, not
# checkpoint identity. Q5 binds the actual split model separately.
MARKER = b'Flash-1017 joint DSpark target-draw matching '
REPORT = re.compile(rb'slot=([0-3]) prompt=(\d+) delivered=(\d+) predicted=(\d+) proposed=(\d+) '
                    rb'accepted=(\d+) copied=(\d+) copy_hits=(\d+) plain=(\d+)(?: incremental_stream=(\d+))?'
                    rb'(?: lengths=\[[\d, ]+\] proposed_at=\[[\d, ]+\] accepted_at=\[[\d, ]+\] draft_us=\d+ verify_us=\d+)?')
COUNTERS = ('predicted', 'proposed', 'accepted', 'copied', 'copy_hits', 'plain', 'incremental_stream')


def observe(path, mode, agents):
    """Join as a multiset: equal-length requests do not identify individual turns."""
    expected = Counter((t['usage']['prompt_tokens'], t['usage']['completion_tokens'])
                       for result in agents.values() for t in result['turns'])
    digest = hashlib.sha256()
    counts, observed = Counter(), Counter()
    with path.open('rb') as log:
        for line in log:
            digest.update(line)
            if MARKER not in line:
                continue
            match = REPORT.fullmatch(line.partition(MARKER)[2].strip())
            require(match is not None, 'malformed joint DSpark counters')
            _, prompt, delivered, *values = map(int, match.groups(b'0'))
            fields = dict(zip(COUNTERS, values, strict=True))
            require(fields['accepted'] <= fields['proposed'] and fields['incremental_stream'] <= fields['plain'],
                    'inconsistent joint DSpark counters')
            counts.update(fields)
            observed[prompt, delivered] += 1
    require(path.stat().st_size > 0, 'missing server diagnostics')
    if mode == 'off':
        require(not observed, 'unexpected DSpark during non-draft arm')
    else:
        require(mode == 'dspark' and observed == expected, 'joint DSpark reports differ from audited usage')
        require(counts['proposed'] > 0, 'DSpark enabled but no proposals')
    return {'mode': mode, 'server_stderr_sha256': digest.hexdigest(), 'reported_requests': observed.total(),
            'counts': dict(counts)}
