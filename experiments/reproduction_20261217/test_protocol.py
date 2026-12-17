"""Small input checks for scoring semantics and split boundaries. No study data required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import baseline as b
import prepare
import rebuild


class ProtocolTests(unittest.TestCase):
    def test_table_outputs(self):
        self.assertEqual([row[2:] for row in rebuild.ranks()], [
            [1, 0.4, 0, 0, 0, 5, 0], [39, 16.9, 14, 8, 33, 43, 27],
            [12, 5.2, 4, 0, 10, 13, 8], [50, 21.6, 21, 10, 44, 55, 38]])
        self.assertEqual(rebuild.table3()["RMA"], "1.044 +/- 0.017")
        self.assertEqual(next(rebuild.retention())[-2], "-97.61 +/- 2.03")
        self.assertAlmostEqual(rebuild.bwtr([10, 90], [0, 90]), -50.0)

    def test_split(self):
        synthetic = iter(str(i) for i in range(60))
        spec = {k: [[next(synthetic) for _ in range(n)] for _ in range(3)]
                for k, n in (("train", 15), ("val", 2))}
        spec["test"] = list(synthetic)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "split.json"
            p.write_text(json.dumps(spec))
            self.assertEqual(prepare.read_split(p), spec)
            spec["val"][2][0] = spec["test"][1]
            p.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                prepare.read_split(p)

    def test_partial_labels(self):
        crop = np.ones((256, 256, 2))
        crop[0] = 0
        mask = np.zeros_like(crop)
        mask[0, :4, 0] = [205, 550, 600, 820]
        _, y = prepare.encode((crop, mask), 2, prepare.GROUPS[1])
        self.assertEqual(y[0, :4, 0].tolist(), [0, 1, 2, 0])

    def test_readout(self):
        logits = torch.zeros(1, 8, 1, 3)
        logits[0, 3, 0, 0] = 2
        logits[0, 4, 0, 1] = 2
        logits[0, 5, 0, 2] = 2
        logits[0, 7] = 3
        y = torch.tensor([[[3, 4, 7]]])
        p, _, n = b.readout(logits, y, task=1, stage=2)
        self.assertEqual((p.tolist(), n), ([[[0, 1, 2]]], 3))
        p, g, n = b.readout(logits, y, task=3, stage=1)
        self.assertEqual((p.tolist(), g.tolist(), n), ([[[3, 4, 5]]], [[[3, 4, 0]]], 6))

    def test_empty_slices(self):
        y = torch.zeros(2, 1, 8, dtype=torch.long)
        y[0, 0] = torch.arange(8)
        a = b.counts(y, y, 8).numpy()
        self.assertEqual(b.summarize(a, 2, False), 100)
        self.assertEqual(b.summarize(a, 2, True)["fg"], 100)
        # Predict only background. Seven double-empty matches on slice 2.
        pred = torch.zeros_like(y)
        fail = b.summarize(b.counts(pred, y, 8).numpy(), 2, True)
        self.assertAlmostEqual(fail["sfg"], 50, places=2)
        self.assertAlmostEqual(fail["nemp"], 0, places=2)
        self.assertEqual(fail["fg"], 0)
        # A false positive on an otherwise empty slice must be retained.
        pred = y.clone()
        pred[1, 0, 1] = 1
        fp = b.summarize(b.counts(pred, y, 8).numpy(), 2, True)
        self.assertAlmostEqual(fp["nemp"], 100 * 6.5 / 7, places=3)
        self.assertAlmostEqual(fp["fg"], 100 * (6 + 2 / 3) / 7, places=4)


if __name__ == "__main__":
    unittest.main()
