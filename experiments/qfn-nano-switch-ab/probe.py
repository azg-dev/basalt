#!/usr/bin/env python3
"""Loopback-only, sequential text probe. No service, GPU, or tool control."""
import argparse
import hashlib
import http.client
import json
import re
import time
from pathlib import Path


def fixture(pair, rows):
    lines = []
    for n in range(rows):
        if n == rows // 2:
            lines.append('The dispatch key is ORCHID-417.')
        else:
            suffix = hashlib.sha256(f'{pair}/{n}'.encode()).hexdigest()[:10]
            lines.append(f'Record {n}: shipment marker {suffix}. The crate is recorded as checked and ready.')
    return [{'role': 'user', 'content': f'Trial identifier {pair}/{rows}.\n' + '\n'.join(lines) +
             '\nWhat is the dispatch key? Return only the key.'}]


def exchange(port, path, payload, timeout):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        start = time.monotonic()
        conn.request('GET' if payload is None else 'POST', path, body=None if payload is None else json.dumps(payload),
                     headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'{path}: HTTP {response.status}; see the selected server log')
        if payload is None:
            return json.load(response)
        if not response.getheader('Content-Type', '').startswith('text/event-stream'):
            raise ValueError('expected SSE stream')
        return read_stream(response, start)
    finally:
        conn.close()


def read_stream(response, start, clock=time.monotonic):
    first_any = first_answer = usage = finish = None
    output, done = [], False
    for raw in response:
        if not raw.startswith(b'data:'):
            continue
        text = raw[5:].strip()
        if text == b'[DONE]':
            done = True
            break
        event = json.loads(text)
        if 'error' in event:
            raise ValueError('server emitted a stream error; see its log')
        if isinstance(event.get('usage'), dict):
            usage = event['usage']
        for choice in event.get('choices') or []:
            delta = choice.get('delta') or {}
            if delta.get('tool_calls'):
                raise ValueError('unexpected tool call in text-only fixture; no action taken')
            elapsed = 1000 * (clock() - start)
            content = delta.get('content')
            if first_any is None and (content or delta.get('reasoning_content')):
                first_any = elapsed
            if isinstance(content, str) and content:
                if first_answer is None:
                    first_answer = elapsed
                output.append(content)
            if choice.get('finish_reason') is not None:
                finish = choice['finish_reason']
    if not done or finish is None:
        raise ValueError('incomplete SSE stream; row is not a benchmark')
    usage = usage or {}
    details = usage.get('prompt_tokens_details') or {}
    answer = ''.join(output).strip()
    return {'first_any_ms': first_any, 'first_answer_ms': first_answer,
            'wall_ms': 1000 * (clock() - start), 'finish': finish,
            'prompt_tokens': usage.get('prompt_tokens'), 'cached_tokens': details.get('cached_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
            'answer_exact': finish == 'stop' and answer == 'ORCHID-417',
            'answer_sha256': hashlib.sha256(answer.encode()).hexdigest()}


def run(a):
    expected_version = {'a': '0.6.2', 'b': '0.9.0'}[a.arm]
    live = exchange(a.port, '/v1/models', None, a.timeout)
    # Require one exact model so the caller cannot silently benchmark a fallback.
    if [model.get('id') for model in live.get('data', [])] != [a.model]:
        raise ValueError('expected exactly the specified served model; verify /v1/models')
    messages = fixture(a.pair, a.rows)
    payload = dict(model=a.model, messages=messages, stream=True, stream_options={'include_usage': True},
                   temperature=0, seed=1, max_tokens=a.max_tokens)
    if a.effort is not None:
        payload['reasoning_effort'] = a.effort
    results = []
    for trial in ('fresh_candidate', 'exact_replay'):
        result = exchange(a.port, '/v1/chat/completions', payload, a.timeout)
        result['trial'] = trial
        results.append(result)
    return {'arm': a.arm, 'pair': a.pair, 'expected_engine_version_not_server_attested': expected_version,
            'served_model': a.model, 'setup_label': a.setup_label, 'rows': a.rows,
            'effort_requested': a.effort, 'max_output_tokens': a.max_tokens,
            'prompt_sha256': hashlib.sha256(json.dumps(messages, ensure_ascii=True).encode()).hexdigest(),
            'results': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', required=True, choices=['a', 'b'])
    p.add_argument('--model', required=True, help='exact single model id from /v1/models')
    p.add_argument('--pair', required=True, help='same fresh short label on both arms; new label on every repeat')
    p.add_argument('--setup-label', required=True, help='identifier of separately logged binary, pack and flags')
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--rows', type=int, required=True, help='fixture lines, not tokenizer tokens')
    p.add_argument('--effort', choices=['low', 'high', 'max'], help='only if verified supported in both setups')
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{6,48}', a.pair) or not (2 <= a.rows <= 20000 and 1 <= a.port <= 65535 and
                                                            1 <= a.max_tokens <= 8192 and 1 <= a.timeout <= 3600):
        p.error('invalid pair label, port, output cap, input length or timeout')
    if a.out.exists():
        p.error('output file already exists; choose a new file')
    try:
        result = run(a)
        with a.out.open('x', encoding='utf-8') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    except (ValueError, OSError, http.client.HTTPException) as error:
        p.exit(1, f'Probe stopped: {error}\n')


if __name__ == '__main__':
    main()
