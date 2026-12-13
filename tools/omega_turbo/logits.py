"""Compare the first raw little-endian f32 vocabulary row from two adapters."""
import argparse
import json
import math
import struct
from pathlib import Path


def compare(a, b, k):
    if len(a) != len(b) or not a or not 1 <= k <= len(a):
        raise ValueError('expected equal nonempty vocabularies and valid top-k')
    if any(not math.isfinite(x) for x in (*a, *b)):
        raise ValueError('non-finite logit; not a parity result')
    top1, top2 = (sorted(range(len(row)), key=lambda i: (-row[i], i))[:k] for row in (a, b))
    def norm(v):
        m = max(v); scaled = [x - m for x in v]
        z = math.log(math.fsum(math.exp(x) for x in scaled))
        return [x - z for x in scaled]
    pa, pb = norm(a), norm(b)
    return {'reference_token': top1[0], 'candidate_token': top2[0],
            'top1_agrees': top1[0] == top2[0], 'top_k_overlap': len(set(top1) & set(top2)),
            'k': k, 'kl_reference_to_candidate': max(0, math.fsum(math.exp(x) * (x-y) for x,y in zip(pa,pb))),
            'max_abs_logit_delta': max(abs(x-y) for x,y in zip(a,b))}


def row(path, n):
    with path.open('rb') as f:
        data = f.read(n * 4)
        if len(data) != n * 4:
            raise ValueError(f'{path}: incomplete row')
        return struct.unpack(f'<{n}f', data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--vocab-size', type=int, required=True)
    p.add_argument('--top-k', type=int, default=10)
    a = p.parse_args()
    if not 1 <= a.top_k <= a.vocab_size <= 1_000_000:
        p.error('expected 1 <= top-k <= vocab-size <= 1000000')
    try:
        print(json.dumps(compare(row(a.reference, a.vocab_size), row(a.candidate, a.vocab_size), a.top_k), indent=2))
    except (OSError, ValueError) as exc:
        p.exit(1, f'Stopped: {exc}\n')


if __name__ == '__main__':
    main()
