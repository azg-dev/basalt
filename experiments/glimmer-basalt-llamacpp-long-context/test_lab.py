import copy
import json
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import lab


class Gates(unittest.TestCase):
    def setUp(self):
        prompt, answers = lab.fixture(100, 7)
        self.oracle = {'prompt_sha256': lab.digest(prompt), 'answers': answers}
        self.receipts = [dict(arm=a, profile='262k', lane='plain', finish='stop',
                              commit=lab.PINS[a]['commit'], pack_sha256=lab.PINS[a]['pack_sha256'],
                              prompt_sha256=lab.digest(prompt), answer=json.dumps(answers),
                              usage={'prompt_tokens': 250010, 'prompt_tokens_details': {'cached_tokens': 0},
                                     'completion_tokens': 39}) for a in lab.ARMS]
        self.reviews = [dict(receipt_sha256=lab.digest(json.dumps(r, sort_keys=True)), min_free_vram_mib=2500,
                             one_gpu=True, no_offload=True, no_oom_or_paging=True,
                             correct_revision_and_packs=True, ctx_and_draft_confirmed=True, complete_telemetry=True,
                             gpu_uuid='fixture', driver='fixture', os_build='fixture', power_profile='fixture',
                             evidence_ref='synthetic') for r in self.receipts]

    def gate(self):
        lab.compare('262k', 'plain', self.receipts, self.oracle, self.reviews)

    def test_matched(self):
        self.gate()

    def test_wrong_visible_answer(self):
        self.receipts[0]['answer'] = '{}'
        with self.assertRaisesRegex(ValueError, 'incorrect visible'):
            self.gate()

    def test_cold_and_context_occupancy(self):
        for key, value in [('prompt_tokens', 249999), ('prompt_tokens', 262144),
                           ('prompt_tokens_details', {'cached_tokens': 100}), ('completion_tokens', 0)]:
            with self.subTest(key=key, val=value):
                original = copy.deepcopy(self.receipts[0])
                self.receipts[0]['usage'][key] = value
                with self.assertRaisesRegex(ValueError, 'occupancy'):
                    self.gate()
                self.receipts[0] = original

    def test_prompts_must_be_same(self):
        self.receipts[0]['prompt_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'fixture'):
            self.gate()

    def test_no_offload_and_headroom(self):
        for key, value in [('no_offload', False), ('min_free_vram_mib', 1023),
                           ('receipt_sha256', 'unbound')]:
            with self.subTest(field=key):
                original = self.reviews[0].copy()
                self.reviews[0][key] = value
                with self.assertRaisesRegex(ValueError, 'fit review'):
                    self.gate()
                self.reviews[0] = original

    def test_rig_and_profile(self):
        self.reviews[0]['gpu_uuid'] = 'other'
        with self.assertRaisesRegex(ValueError, 'GPU identity'):
            self.gate()
        self.receipts[0]['lane'] = 'draft'
        with self.assertRaisesRegex(ValueError, 'draft mode'):
            self.gate()

    def test_512_before_network(self):
        with patch('lab.http.client.HTTPConnection') as conn:
            with self.assertRaisesRegex(ValueError, '512K requires'):
                lab.probe(SimpleNamespace(profile='512k', prior_262=None))
            conn.assert_not_called()


class Stream(unittest.TestCase):
    def rows(self):
        yield b'data: {"model":"lab","choices":[{"delta":{"reasoning_content":"irrelevant"}}]}\n'
        yield b'data: {"model":"lab","choices":[{"delta":{"content":"{}"},"finish_reason":"stop"}]}\n'
        yield b'data: {"model":"lab","choices":[],"usage":{"prompt_tokens":250003}}\n'
        yield b'data: [DONE]\n'

    def test_stream_timing(self):
        r = lab.sse_measure(self.rows(), iter([2.0, 3.0, 4.0]).__next__, 1.0, 'lab')
        self.assertEqual((r['ttft_s'], r['first_visible_s'], r['total_s'], r['answer']), (1.0, 2.0, 3.0, '{}'))

    def test_reject_wrong_model_and_truncated_stream(self):
        with self.assertRaisesRegex(ValueError, 'wrong reply model'):
            lab.sse_measure(self.rows(), lambda: 2.0, 1, 'wrong')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            lab.sse_measure(list(self.rows())[:-1], lambda: 2.0, 1, 'lab')

    def test_probe_transport_order_and_budget(self):
        def response(data):
            r = io.BytesIO(data)
            r.status = 200
            return r
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'prompt').write_text('fixture')
            (root / 'key').write_text('fake')
            args = SimpleNamespace(profile='262k', lane='plain', arm='basalt', port=18162,
                                   key_file=root / 'key', prompt=root / 'prompt', out=root / 'receipt')
            model = b'glimmer-basalt-lab'
            models = b'{"data":[{"id":"' + model + b'"}]}'
            token_data = b'{"tokens":[' + b'1,' * 249999 + b'1]}'
            rows = b''.join(self.rows()).replace(b'"lab"', b'"' + model + b'"')
            with patch('lab.http.client.HTTPConnection') as conn:
                conn.return_value.getresponse.side_effect = map(response, (models, token_data, rows))
                lab.probe(args)
                routes = [c.args[1] for c in conn.return_value.request.call_args_list]
                self.assertEqual(routes, ['/v1/models', '/tokenize', '/v1/chat/completions'])
                kwargs = json.loads(conn.return_value.request.call_args.args[2])
                self.assertEqual(kwargs['max_tokens'], lab.OUT)
                self.assertFalse(kwargs['cache_prompt'])
                self.assertEqual(lab.get(args.out)['raw_prompt_tokens'], 250000)
            args.out.unlink()
            with patch('lab.http.client.HTTPConnection') as conn:
                conn.return_value.getresponse.side_effect = map(response, (models, b'{"tokens":[1]}'))
                with self.assertRaisesRegex(ValueError, 'raw token count'):
                    lab.probe(args)
                self.assertEqual(conn.return_value.request.call_count, 2)
                self.assertFalse(args.out.exists())

    def test_reject_tool_frames(self):
        rows = [b'data: {"model":"lab","choices":[{"delta":{"tool_calls":[{}]}}]}\n']
        with self.assertRaisesRegex(ValueError, 'tool call'):
            lab.sse_measure(rows, lambda: 2.0, 1, 'lab')


class Config(unittest.TestCase):
    def test_tagged_basalt_parser(self):
        from serve.config_check import problems
        with tempfile.TemporaryDirectory() as td:
            for profile in lab.PROFILES:
                for lane in ('plain', 'draft'):
                    p = Path(td) / (profile + lane + '.json')
                    doc = lab.basalt_config(profile, lane, Path(lab.PINS['basalt']['pack_file']))
                    self.assertEqual(doc['models'][0]['spec'], 0 if lane == 'plain' else 16)
                    self.assertEqual(doc['server']['host'], '127.0.0.1')
                    lab.put(p, doc)
                    self.assertEqual(problems(str(p)), [])
