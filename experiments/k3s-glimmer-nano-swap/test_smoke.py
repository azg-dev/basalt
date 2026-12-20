"""CPU-only: validate client request order and failure handling with synthetic replies."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from smoke import check


class SmokeTest(unittest.TestCase):
    def fake(self, route, payload, *, wrong_alias=False, wrong_answer=False):
        if route == '/v1/models':
            return {'data': [{'id': 'glimmer'}, {'id': 'nano'}]}
        return {'model': 'other' if wrong_alias else payload['model'], 'choices': [{
            'finish_reason': 'stop', 'message': {'content': 'ungraded' if wrong_answer else 'ORCHID-417'},
        }]}

    def run_fixture(self, route, wrong_alias=False, wrong_answer=False):
        return self.fake(route[2], route[3] if len(route) > 3 else None,
                         wrong_alias=wrong_alias, wrong_answer=wrong_answer)

    def test_sequence(self):
        out = io.StringIO()
        with patch('smoke.request', side_effect=lambda *args: self.run_fixture(args)) as call, redirect_stdout(out):
            check(18091, 'test-only')
        self.assertEqual(call.call_args_list[0].args[2], '/v1/models')
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r['alias_requested'] for r in rows], ['glimmer', 'nano', 'glimmer'])
        self.assertTrue(all(r['exact'] and r['wall_ms'] >= 0 for r in rows))

    def test_wrong_alias_stops(self):
        self.expect_stop(wrong_alias=True)

    def test_wrong_answer_stops(self):
        self.expect_stop(wrong_answer=True)

    def expect_stop(self, **kwargs):
        with patch('smoke.request', side_effect=lambda *args: self.run_fixture(args, **kwargs)) as call:
            with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                check(18091, 'test-only')
        self.assertEqual(call.call_count, 2)
