import http.server
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ab

class Fixture(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert data['stream_options']['include_usage']
        self.send_response(200)
        self.end_headers()
        for frame in [
            {'choices':[{'delta':{'role':'assistant'}}]},
            {'choices':[{'delta':{'reasoning_content':'first'}}]},
            {'choices':[{'delta':{'content':' second'}}]},
            {'choices':[{'delta':{},'finish_reason':'length'}], 'timings':{'predicted_per_second':123}},
            {'choices':[], 'usage':{'prompt_tokens':7,'completion_tokens':2,
                                   'prompt_tokens_details':{'cached_tokens':0}}}]:
            self.wfile.write(b'data: '+json.dumps(frame).encode()+b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')

class Test(unittest.TestCase):
    def test_plan_and_sse(self):
        with tempfile.TemporaryDirectory() as td, http.server.ThreadingHTTPServer(('127.0.0.1',0),Fixture) as serv:
            p = Path(td); binary = p/'bin'; pack = p/'pack'; manifest = p/'manifest.json'
            binary.write_bytes(b'fake'); pack.write_bytes(b'fake pack'); prompts=p/'prompts.json'; out=p/'out.json'
            prompts.write_text(json.dumps(list('ABCD')))
            ab.plan(SimpleNamespace(binary=binary,pack=pack,phase='dflash2',fixed_slots=False,gpu=0,context=32768,clients=4,output=manifest))
            t=threading.Thread(target=serv.serve_forever,daemon=True); t.start()
            try:
                with patch.object(ab,'PORT',serv.server_port):
                    self.assertEqual(ab.run(SimpleNamespace(manifest=manifest,prompts=prompts,output=out,arm='B',model='mock',new=2,timeout=3)), 0)
                r=json.loads(out.read_text()); s=r['summary']
                self.assertEqual((s['successful'],s['median_engine_decode_tok_s'],s['p95_token_itl_ms']),(4,123,None))
                self.assertTrue(all(len(x['sse_gaps_ms']) == 1 for x in r['requests']))
                m=json.loads(manifest.read_text()); m['commands']['B'][1]='unexpected_value'; manifest.write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    ab.run(SimpleNamespace(manifest=manifest))
            finally:
                serv.shutdown(); t.join()

    def test_percentile(self):
        self.assertEqual(ab.p95(range(1,101)),95)
        self.assertIsNone(ab.p95([]))

if __name__ == '__main__':
    unittest.main()
