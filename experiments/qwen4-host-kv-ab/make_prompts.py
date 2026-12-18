#!/usr/bin/env python3
"""Make repeatable synthetic long prompts via the trial's loopback tokenizer."""
import argparse
import http.client
import json
from pathlib import Path
from ab import PORT


def post(path, payload):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=180)
    try:
        c.request('POST', path, json.dumps(payload), {'Content-Type':'application/json'})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f'{path}: HTTP {r.status}')
        return json.load(r)
    finally:
        c.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('context', type=int, choices=[32768,262144,524288])
    p.add_argument('clients', type=int, choices=[1,4,16,32])
    p.add_argument('output')
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    target = a.context - 1024
    text = ' Amber basalt tiles line each dry riverbank through late summer.'
    end = '\nWrite a new line containing the case marker, then a long numbered technical description of the scenery. Do not end after the marker.'
    def prompt(i, n):
        return f'Case marker {i:06d}. Read this synthetic log:' + text*n + end
    def n_tokens(s):
        r = post('/apply-template', {'messages':[{'role':'user','content':s}]})
        return len(post('/tokenize', {'content':r['prompt']})['tokens'])
    base = n_tokens(prompt(0,0)); step = (n_tokens(prompt(0,64))-base)/64
    if step <= 0:
        raise ValueError('tokenizer did not grow with repeating content')
    n = max(1, int((target-base)/step))
    prompts = []
    for i in range(a.clients):
        local = n
        for _ in range(5):
            s = prompt(i, local); actual = n_tokens(s)
            if target-64 <= actual <= target+64:
                break
            local = max(1, local + round((target-actual)/step))
        else:
            raise RuntimeError('calibration did not converge, no prompt bank written')
        prompts.append(s)
        print(f'client {i}: {actual} rendered tokens (actual usage is checked at run time)')
    with open(a.output,'x') as f:
        json.dump(prompts,f)


if __name__ == '__main__':
    main()
