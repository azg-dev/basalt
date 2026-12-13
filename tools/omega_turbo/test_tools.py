import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from tools.omega_turbo.logits import compare, row
from tools.omega_turbo.run import hashes, manifest


class Checks(unittest.TestCase):
    def test_manifests(self):
        for quant in ('Q2_K', 'Q4_K_M'):
            pairs = manifest(quant)
            self.assertEqual(len(pairs), 7)
            self.assertEqual(len(set(pairs)), 7)
            for digest, name in pairs:
                self.assertRegex(digest, r'^[0-9a-f]{64}$')
                self.assertIn(f'-{quant}-', name)

    def test_hash_match_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            payload = b'fixture'
            entry = hashlib.sha256(payload).hexdigest(), 'shard'
            p = root / entry[1]
            p.write_bytes(payload)
            hashes(root, [entry])
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                hashes(root, [entry])

    def test_comparison(self):
        r = compare((1.0, 2.0, 3.0), (101.0, 102.0, 103.0), 2)
        self.assertTrue(r['top1_agrees'])
        self.assertEqual(r['kl_reference_to_candidate'], 0)
        self.assertFalse(compare((1.0, 2.0), (3.0, 2.0), 1)['top1_agrees'])
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            compare((0.0, float('nan')), (0.0, 1.0), 1)

    def test_binary_row(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'first.f32'
            p.write_bytes(struct.pack('<4f', 1, 2, 3, 4))
            self.assertEqual(row(p, 2), (1, 2))
            with self.assertRaisesRegex(ValueError, 'incomplete row'):
                row(p, 5)
