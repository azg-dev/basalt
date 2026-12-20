#!/usr/bin/env python3
"""Local-only Glimmer context probe and independently reviewed promotion gate."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import random
import time

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / 'pins.json').read_text())
PROFILES = {'262k': (250_000, 262_144), '512k': (500_000, 524_288)}
ARMS = ('basalt', 'llama5090')
OUT = 256


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def put(path, body):
    with path.open('x', encoding='utf-8') as f:
        json.dump(body, f, indent=2, allow_nan=False)
        f.write('\n')


def get(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fixture(rows, seed):
    r = random.Random(seed)
    labels = ['EARLY', 'MIDDLE', 'LATE']
    at = dict(zip((rows // 10, rows // 2, rows * 9 // 10), labels))
    answers = {}
    lines = [f'Inventory archive {seed}. Read through all rows. Special dispatch records will be queried at the end.']
    for i in range(rows):
        if i in at:
            label = at[i]
            key = f'R{r.randrange(16**9):09X}'
            answers[label] = key
            lines.append(f'SPECIAL DISPATCH RECORD {label}: authorized dispatch key {key}.')
        else:
            lines.append(f'Row {i}: warehouse {r.randrange(100, 999)} logged '
                         f'{r.randrange(10, 999)} crates on shelf {r.randrange(100, 999)}.')
    lines.append('Return only a single JSON object with the keys EARLY, MIDDLE, LATE and their dispatch key strings. '
                 'Use the three special dispatch records above. Do not use regular inventory rows.')
    return '\n'.join(lines), answers


def sse_measure(lines, clock, start, model):
    first = visible = last = usage = finish = timing = None
    ended = False
    answer = []
    for raw in lines:
        if not raw.startswith(b'data:'):
            continue
        payload = raw[5:].strip()
        if payload == b'[DONE]':
            ended = True
            break
        event = json.loads(payload)
        if event.get('error') or event.get('model') not in (None, model):
            raise ValueError('error frame or wrong reply model')
        if isinstance(event.get('timings'), dict):
            timing = {k: event['timings'][k] for k in ('prompt_n', 'prompt_ms', 'prompt_per_second',
                      'predicted_n', 'predicted_ms', 'predicted_per_second', 'draft_n', 'draft_n_accepted')
                      if type(event['timings'].get(k)) in (int, float)}
        if event.get('usage'):
            usage = event['usage']
        for choice in event.get('choices', []):
            d = choice.get('delta', {})
            if d.get('tool_calls') or d.get('function_call'):
                raise ValueError('unexpected tool call')
            text = d.get('content')
            reasoning = d.get('reasoning_content')
            if text or reasoning:
                last = clock()
                first = last if first is None else first
                if text:
                    visible = last if visible is None else visible
                    answer.append(text)
            finish = choice.get('finish_reason') or finish
    if not ended or not usage or first is None or visible is None:
        raise ValueError('incomplete SSE stream, usage, or visible reply')
    return {'ttft_s': first - start, 'first_visible_s': visible - start, 'total_s': clock() - start,
            'client_decode_span_s': last - first, 'server_timings_if_exposed': timing,
            'usage': usage, 'finish': finish, 'answer': ''.join(answer)}


def basalt_config(profile, lane, pack):
    if pack.name != PINS['basalt']['pack_file']:
        raise ValueError('expected the pinned stock Basalt pack filename')
    return {'version': 2, 'models': [{'alias': 'glimmer-basalt-lab', 'model': str(pack.absolute()),
                                     'gpu': '0', 'max-context': PROFILES[profile][1], 'max-running': 1,
                                     'kv': 'int8', 'spec': 0 if lane == 'plain' else 16,
                                     'prompt-cache': 0, 'conversation-cache-disk-mib': 0}],
            'server': {'host': '127.0.0.1', 'port': 18162, 'max-loaded-models': 1}}


def check_fit(receipt, review):
    # Operator independently inspects device, logs and telemetry; these fields do not take measurements.
    fields = ('one_gpu', 'no_offload', 'no_oom_or_paging', 'correct_revision_and_packs',
              'ctx_and_draft_confirmed', 'complete_telemetry')
    mib = review.get('min_free_vram_mib')
    if (any(review.get(k) is not True for k in fields) or type(mib) is not int or mib < 1024
            or not isinstance(review.get('evidence_ref'), str) or not review['evidence_ref'].strip()
            or review.get('receipt_sha256') != digest(json.dumps(receipt, sort_keys=True))):
        raise ValueError('fit review missing, not bound to this receipt, or below 1 GiB minimum observed headroom')


def grade(receipt, expected):
    arm = receipt['arm']
    lo, cap = PROFILES[receipt['profile']]
    u = receipt['usage']
    if (receipt['commit'] != PINS[arm]['commit'] or receipt['pack_sha256'] != PINS[arm]['pack_sha256']
            or receipt['prompt_sha256'] != expected['prompt_sha256'] or receipt['finish'] != 'stop'
            or type(u.get('prompt_tokens')) is not int or not lo <= u['prompt_tokens'] <= cap - OUT
            or u.get('prompt_tokens_details', {}).get('cached_tokens') != 0
            or not 0 < u.get('completion_tokens', 0) <= OUT):
        raise ValueError(f'{arm}: wrong pin, fixture, finish, cold-cache state, or actual token occupancy')
    if json.loads(receipt['answer']) != expected['answers']:
        raise ValueError(f'{arm}: incorrect visible answer')


def compare(profile, lane, receipts, expected, reviews):
    if len(receipts) != 2 or len(reviews) != 2 or set(r['arm'] for r in receipts) != set(ARMS):
        raise ValueError('need one independent run per arm and matching fit reviews in order')
    for r, review in zip(receipts, reviews):
        if r['profile'] != profile or r['lane'] != lane:
            raise ValueError('profile and draft mode must match across arms')
        grade(r, expected)
        check_fit(r, review)
    rig_fields = ('gpu_uuid', 'driver', 'os_build', 'power_profile')
    if any(not isinstance(reviews[0].get(k), str) or not reviews[0][k].strip()
           or reviews[0][k] != reviews[1].get(k) for k in rig_fields):
        raise ValueError('requires matching GPU identity, driver, OS and power profile')
    inputs = [r['usage']['prompt_tokens'] for r in receipts]
    if abs(inputs[0] - inputs[1]) > 64:
        raise ValueError('rendered prompt counts differ by more than 64 tokens')


def probe(args):
    if args.profile == '512k':
        if not args.prior_262 or len(args.prior_262) != 5:
            raise ValueError('512K requires 262K receipt pair, oracle and both operator fit reviews')
        b, l, oracle, br, lr = [get(p) for p in args.prior_262]
        compare('262k', args.lane, [b, l], oracle, [br, lr])
    prompt = args.prompt.read_text(encoding='utf-8')
    key = args.key_file.read_text(encoding='utf-8').strip()
    if not key or '\n' in key or '\r' in key or not 1024 <= args.port <= 65535 or args.out.exists():
        raise ValueError('need lab-only key, valid loopback port and unused receipt destination')
    c = http.client.HTTPConnection('127.0.0.1', args.port, timeout=3600)
    h = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    alias = 'glimmer-' + args.arm + '-lab'
    body = {'model': alias, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
            'seed': 2026, 'max_tokens': OUT, 'stream': True, 'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': False}
    try:
        c.request('GET', '/v1/models', headers=h)
        r = c.getresponse()
        if r.status != 200 or {row['id'] for row in json.load(r)['data']} != {alias}:
            raise ValueError('wrong endpoint: requires the single isolated arm alias')
        c.request('POST', '/tokenize', json.dumps({'content': prompt, 'parse_special': False}), headers=h)
        tokens = c.getresponse()
        if tokens.status != 200:
            raise ValueError(f'lab tokenizer refused: HTTP {tokens.status}')
        raw_count = len(json.load(tokens)['tokens'])
        lo, cap = PROFILES[args.profile]
        if not lo <= raw_count <= cap - OUT - 256:
            raise ValueError(f'raw token count {raw_count}; adjust fixture into {lo}–{cap - OUT - 256} before inference')
        start = time.monotonic()
        c.request('POST', '/v1/chat/completions', json.dumps(body), headers=h)
        reply = c.getresponse()
        if reply.status != 200:
            raise ValueError(f'lab request refused: HTTP {reply.status}')
        values = sse_measure(reply, time.monotonic, start, alias)
    finally:
        c.close()
    pin = PINS[args.arm]
    put(args.out, {**values, 'profile': args.profile, 'lane': args.lane, 'arm': args.arm,
                   'raw_prompt_tokens': raw_count, 'prompt_sha256': digest(prompt), 'commit': pin['commit'], 'pack_sha256': pin['pack_sha256']})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    f = sub.add_parser('fixture')
    f.add_argument('--rows', type=int, required=True)
    f.add_argument('--seed', type=int, required=True)
    for n in ('prompt', 'oracle'):
        f.add_argument('--' + n, type=Path, required=True)
    for name in ('probe', 'gate'):
        s = sub.add_parser(name)
        s.add_argument('--profile', choices=PROFILES, required=True)
        s.add_argument('--lane', choices=('plain', 'draft'), required=True)
        if name == 'gate':
            for n in ('basalt', 'llama', 'oracle', 'basalt-review', 'llama-review'):
                s.add_argument('--' + n, type=Path, required=True)
        else:
            s.add_argument('--arm', choices=ARMS, required=True)
            s.add_argument('--port', type=int, required=True)
            for n in ('prompt', 'key-file', 'out'):
                s.add_argument('--' + n, type=Path, required=True)
            s.add_argument('--prior-262', nargs=5, type=Path,
                           metavar=('B_RECEIPT', 'L_RECEIPT', 'ORACLE', 'B_REVIEW', 'L_REVIEW'))
    b = sub.add_parser('basalt-config')
    b.add_argument('--profile', choices=PROFILES, required=True)
    b.add_argument('--lane', choices=('plain', 'draft'), required=True)
    for n in ('pack', 'out'):
        b.add_argument('--' + n, type=Path, required=True)
    h = sub.add_parser('review-id')
    h.add_argument('receipt', type=Path)
    a = p.parse_args()
    try:
        if a.mode == 'fixture':
            if not 100 <= a.rows <= 70_000 or a.prompt.exists() or a.oracle.exists() or a.prompt == a.oracle:
                raise ValueError('use 100–70000 rows and two new distinct paths')
            prompt, answers = fixture(a.rows, a.seed)
            with a.prompt.open('x', encoding='utf-8', newline='\n') as f_out:
                f_out.write(prompt)
            put(a.oracle, {'prompt_sha256': digest(prompt), 'answers': answers})
        elif a.mode == 'review-id':
            print(digest(json.dumps(get(a.receipt), sort_keys=True)))
        elif a.mode == 'basalt-config':
            put(a.out, basalt_config(a.profile, a.lane, a.pack))
        elif a.mode == 'probe':
            probe(a)
        else:
            compare(a.profile, a.lane, [get(a.basalt), get(a.llama)], get(a.oracle),
                    [get(a.basalt_review), get(a.llama_review)])
            print('Gate passed for these receipts; 512K fit is not implied.')
    except (ValueError, TypeError, KeyError, OSError, http.client.HTTPException) as error:
        p.exit(1, f'{a.mode}: {error}\n')


if __name__ == '__main__':
    main()
