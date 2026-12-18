#!/usr/bin/env python3
"""Fixed loopback A/B planner and streaming collector. Does not launch servers."""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import math
from pathlib import Path
import shlex
import statistics
import threading
import time

PIN = 'fc721dec25adfb0ea7fb1dcbc2bd05c6508599af'
PORT = 18087

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def p95(values):
    vals = sorted(values)
    return vals[math.ceil(.95 * len(vals))-1] if vals else None

def plan(a):
    if a.fixed_slots and a.clients == 1:
        raise ValueError('--fixed-slots requires at least four clients')
    binary, pack = [str(Path(x).resolve(strict=True)) for x in (a.binary, a.pack)]
    phase_flags = ['--spec', '0'] if a.phase == 'plain' else ['--spec', '8', '--drafter', 'dflash2']
    common = [binary, 'serve', pack, '--host', '127.0.0.1', '--port', str(PORT), '--gpu', str(a.gpu),
              '--kv', 'nvfp4', '--max-context', str(a.context), '--max-running', str(a.clients),
              '--ple-io', 'direct', '--vision', 'off', '--conversation-cache-mib', '0',
              '--conversation-cache-disk-mib', '0', *phase_flags, *(['--no-kv-pool'] if a.fixed_slots else []), '--kv-resident']
    commands = {'A': common+['0'], 'B': common+['20480']}
    manifest = {'upstream_source_pin': PIN, 'binary_sha256': sha(binary), 'pack_sha256': sha(pack),
                'phase': a.phase, 'fixed_slots': a.fixed_slots, 'client_count': a.clients, 'max_context': a.context, 'commands': commands}
    with open(a.output, 'x') as f:
        json.dump(manifest, f, indent=2)
    for arm, cmd in commands.items():
        print(arm + ': ' + shlex.join(cmd))

def request(prompt, model, barrier, new, timeout):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout)
    seen, gaps, timings, usage, finish, done = [], [], {}, {}, None, False
    h = hashlib.sha256()
    payload = {'model': model, 'messages':[{'role':'user','content':prompt}],
               'stream':True,'stream_options':{'include_usage':True},'temperature':0,'max_tokens':new}
    try:
        barrier.wait(timeout=timeout)
        t0 = time.monotonic()
        conn.request('POST','/v1/chat/completions',json.dumps(payload),{'Content-Type':'application/json'})
        r = conn.getresponse()
        if r.status != 200:
            raise ValueError(f'HTTP {r.status}')
        for line in r:
            if not line.startswith(b'data: '):
                continue
            v = line[6:].strip()
            if v == b'[DONE]':
                done = True
                break
            msg = json.loads(v)
            if msg.get('error'):
                raise ValueError('server emitted SSE error; inspect server log')
            choices = msg.get('choices') or []
            if choices:
                choice = choices[0]
                d = choice.get('delta') or {}
                text = (d.get('reasoning_content') or '') + (d.get('content') or '')
                if text:
                    t = time.monotonic()
                    if seen:
                        gaps.append((t-seen[-1])*1000)
                    seen.append(t)
                    h.update(text.encode())
                finish = choice.get('finish_reason') or finish
            timings = msg.get('timings') or timings
            usage = msg.get('usage') or usage
        if not (done and usage and finish and seen):
            raise ValueError('incomplete response')
        return {'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(), 'output_sha256':h.hexdigest(),
                'prompt_tokens':usage['prompt_tokens'],'completion_tokens':usage['completion_tokens'],
                'cached_tokens':(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                'finish':finish, 'ttft_ms':(seen[0]-t0)*1000, 'sse_gaps_ms':gaps,
                'wall_s':time.monotonic()-t0, 'engine_decode_tok_s':timings.get('predicted_per_second'),
                'engine_timings':timings}
    finally:
        conn.close()

def run(a):
    manifest = json.loads(Path(a.manifest).read_text())
    cmds = manifest['commands']
    if cmds['A'][:-1] != cmds['B'][:-1] or cmds['A'][-2:] != ['--kv-resident','0'] or cmds['B'][-2:] != ['--kv-resident','20480']:
        raise ValueError('arms differ outside --kv-resident')
    prompts = json.loads(Path(a.prompts).read_text())
    n = manifest['client_count']
    if len(prompts) < n or not all(isinstance(s,str) and s for s in prompts[:n]) or len(set(prompts[:n])) != n:
        raise ValueError('need one distinct nonempty prompt per client')
    out = Path(a.output)
    # Open before issuing any requests. Failure leaves an explicitly incomplete file.
    with out.open('x') as f:
        barrier = threading.Barrier(n)
        with cf.ThreadPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(request,p,a.model,barrier,a.new,a.timeout) for p in prompts[:n]]
            rows = []
            for i, job in enumerate(jobs):
                try:
                    rows.append(job.result() | {'client':i})
                except Exception as e:
                    rows.append({'client':i,'error':str(e)})
        good = [r for r in rows if 'error' not in r]
        gaps = [g for r in good for g in r['sse_gaps_ms']]
        rate = [r['engine_decode_tok_s'] for r in good if r['engine_decode_tok_s'] is not None]
        meta = {'manifest_sha256':sha(a.manifest),'prompts_sha256':sha(a.prompts),'arm':a.arm,'model':a.model,
                'new_tokens_budget':a.new,'actual_clients':n,'successful':len(good),
                'p95_ttft_ms':p95([r['ttft_ms'] for r in good]),'p95_sse_chunk_gap_ms':p95(gaps),
                'p95_token_itl_ms':None,'median_engine_decode_tok_s':statistics.median(rate) if rate else None}
        json.dump({'summary':meta,'requests':rows}, f, indent=2)
    print(json.dumps(meta, indent=2))
    return int(len(good) != n)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action',required=True)
    p = sub.add_parser('plan')
    p.add_argument('binary'); p.add_argument('pack'); p.add_argument('output')
    p.add_argument('--phase',choices=['plain','dflash2'],default='plain')
    p.add_argument('--context',type=int,choices=[32768,262144,524288],required=True)
    p.add_argument('--clients',type=int,choices=[1,4,16,32],required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--fixed-slots',action='store_true',help='allocate full context for each slot; high memory cost')
    s = sub.add_parser('run')
    s.add_argument('manifest'); s.add_argument('prompts'); s.add_argument('output')
    s.add_argument('--arm',choices=['A','B'],required=True); s.add_argument('--model',required=True)
    s.add_argument('--new',type=int,default=256); s.add_argument('--timeout',type=int,default=3600)
    a = ap.parse_args()
    return plan(a) if a.action == 'plan' else run(a)

if __name__ == '__main__':
    raise SystemExit(main())
