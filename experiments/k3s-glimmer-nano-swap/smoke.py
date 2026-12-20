#!/usr/bin/env python3
"""Check both loopback aliases in sequence; no tools, server controls, or guest writes."""
import argparse
import http.client
import json
from pathlib import Path
from time import monotonic


def request(port, key, route, payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
    try:
        conn.request('GET' if payload is None else 'POST', route,
                     body=None if payload is None else json.dumps(payload),
                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
        r = conn.getresponse()
        if r.status != 200:
            raise ValueError(f'{route}: HTTP {r.status}; see trial pod logs')
        return json.load(r)
    finally:
        conn.close()


def check(port, key):
    aliases = {m['id'] for m in request(port, key, '/v1/models')['data']}
    if aliases != {'glimmer', 'nano'}:
        raise ValueError('expected exactly glimmer and nano on the trial endpoint')
    for alias in ('glimmer', 'nano', 'glimmer'):
        start = monotonic()
        result = request(port, key, '/v1/chat/completions', {
            'model': alias, 'temperature': 0, 'reasoning_effort': 'low', 'max_tokens': 512,
            'messages': [{'role': 'user', 'content': 'Return only the dispatch key: ORCHID-417.'}],
        })
        elapsed_ms = round((monotonic() - start) * 1000, 1)
        choice, = result['choices']
        message = choice['message']
        exact = (not message.get('tool_calls') and choice.get('finish_reason') == 'stop'
                 and (message.get('content') or '').strip() == 'ORCHID-417')
        print(json.dumps({'alias_requested': alias, 'reply_model': result.get('model'), 'wall_ms': elapsed_ms,
                          'exact': exact, 'finish': choice.get('finish_reason')}), flush=True)
        if not exact or result.get('model') != alias:
            raise ValueError('wrong reply identity or fixture result; stop and inspect logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file', required=True, type=Path)
    parser.add_argument('--port', type=int, default=18091)
    args = parser.parse_args()
    key = args.key_file.read_text().strip()
    if not key or '\n' in key or not 1 <= args.port <= 65535:
        parser.error('need a nonempty single-line key and valid loopback port')
    try:
        check(args.port, key)
    except (ValueError, OSError, http.client.HTTPException, KeyError, TypeError) as error:
        parser.exit(1, f'Smoke stopped: {type(error).__name__}; verify endpoint, fixture and logs.\n')


if __name__ == '__main__':
    main()
