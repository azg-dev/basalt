import argparse
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from probe import fixture, read_stream, run


def sse(event):
    return b'data: ' + json.dumps(event).encode() + b'\n\n'


class ProbeTest(unittest.TestCase):
    def test_timing_distinguishes_role_reasoning_and_answer(self):
        items = [sse({'choices': [{'delta': {'role': 'assistant'}}]}),
                 sse({'choices': [{'delta': {'reasoning_content': 'check'}}]}),
                 sse({'choices': [{'delta': {'content': 'ORCHID-417'}}]}),
                 sse({'choices': [{'finish_reason': 'stop'}]}), b'data: [DONE]\n']
        times = iter([101, 102, 103, 104, 105])
        r = read_stream(items, 100, lambda: next(times))
        self.assertEqual((r['first_any_ms'], r['first_answer_ms'], r['wall_ms']), (2000, 3000, 5000))
        self.assertTrue(r['answer_exact'])
        self.assertIsNone(r['cached_tokens'])

    def test_incomplete_and_tool_frames_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            read_stream([], 0)
        with self.assertRaisesRegex(ValueError, 'unexpected tool'):
            read_stream([sse({'choices': [{'delta': {'tool_calls': [{'type': 'function'}]}}]})], 0)

    def test_fixture_is_repeatable(self):
        self.assertEqual(fixture('pair01', 4), fixture('pair01', 4))
        self.assertNotEqual(fixture('pair01', 4), fixture('pair02', 4))
        self.assertEqual(fixture('pair01', 4)[0]['content'].count('ORCHID-417'), 1)

    def test_wrong_target_has_no_generation(self):
        args = argparse.Namespace(port=1, arm='a', model='expected', timeout=1)
        with patch('probe.exchange', return_value={'data': [{'id': 'other'}]}) as exchange:
            with self.assertRaisesRegex(ValueError, 'specified served model'):
                run(args)
            self.assertEqual(exchange.call_count, 1)

    def test_local_mock_http_two_identical_requests(self):
        bodies = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"model-one"}]}')

            def do_POST(self):
                bodies.append(self.rfile.read(int(self.headers['Content-Length'])))
                cached = 0 if len(bodies) == 1 else 125
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(sse({'choices': [{'delta': {'content': 'ORCHID-417'}, 'finish_reason': 'stop'}]}) +
                                 sse({'choices': [], 'usage': {'prompt_tokens': 125, 'completion_tokens': 5,
                                      'prompt_tokens_details': {'cached_tokens': cached}}}) + b'data: [DONE]\n')

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                args = argparse.Namespace(port=server.server_port, arm='b', model='model-one', timeout=5,
                          pair='fixture', rows=50, max_tokens=64, effort=None, setup_label='mock')
                result = run(args)['results']
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual([r['cached_tokens'] for r in result], [0, 125])
        self.assertTrue(all(r['answer_exact'] for r in result))
