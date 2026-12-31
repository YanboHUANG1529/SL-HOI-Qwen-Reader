import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from slhoi_reader import Reader, expand, quantize, rerank, shortlist
from slhoi_reader.inference import Presence
from slhoi_reader.training import Questions, fit, sample_pairs


class TestReader(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.h = torch.randn(3, 2, 2, 2048)
        self.g = torch.randn(3, 2)
        self.cat = np.array([[71, 8], [71, 8], [71, -1]])
        self.labels = np.array([[1, 0], [0, 1], [1, 0]])

    def test_reader_and_permutation(self):
        m = Reader().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 262337)
        r = m(self.h, self.g)
        self.assertEqual(r.shape, self.g.shape)
        torch.testing.assert_close(r.flip(1), m(self.h.flip(1), self.g.flip(1)))
        r.sum().backward()
        self.assertTrue(torch.isfinite(m.proj[1].weight.grad).all())

    def test_ablation_inputs(self):
        for mode in ("token", "hidden", "last"):
            m = Reader(mode).eval()
            h, g = self.h.clone(), self.g.clone()
            if mode == "hidden":
                g.zero_()
            elif mode == "last":
                h[:, :, 0].zero_()
            else:
                h.zero_()
            torch.testing.assert_close(m(self.h, self.g), m(h, g))

    def test_quantization(self):
        h = self.h.clone()
        h[0] = 0
        q, s = quantize(h)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s.shape, (3, 2, 2, 32))
        err = (h - expand(q, s)).abs().unflatten(-1, (-1, 64))
        self.assertTrue((err <= s.float().unsqueeze(-1) * 0.6).all())

    def test_shortlist(self):
        q = shortlist(3, 5, [0, 0, 0, 0, 1], [4, 3, 4, 0, 0], [0.1, 0.5, 0.5, 0.2, 0.6], k=3)
        np.testing.assert_array_equal(q, [[3, 4, 0], [0, -1, -1], [-1, -1, -1]])
        with self.assertRaises(ValueError):
            shortlist(2, 3, [0], [-1], [0.2])

    def test_reweighting(self):
        args = ([0.25, 0.5, 0.9], [2, 2, 3], [2, -1], [8.0, np.nan], "swig")
        result = rerank(*args)
        np.testing.assert_allclose(result, [0.25 * np.exp(1.8), 0.5 * np.exp(1.8), 0.9])
        np.testing.assert_array_equal(rerank(*args, strength=0), args[0])
        with self.assertRaises(ValueError):
            rerank([1], [1], [1, 1], [2, 3], "hico")

    def test_pairs_and_mask(self):
        x = Questions.from_hidden(self.cat, self.h, self.g, self.labels)
        self.assertEqual(len(x.labels), 5)
        pairs = sample_pairs(x, np.random.default_rng(1))
        self.assertEqual(pairs.shape, (3, 2))
        np.testing.assert_array_equal(x.columns[pairs[:, 0]], x.columns[pairs[:, 1]])
        np.testing.assert_array_equal(x.labels[pairs], [[1, 0]] * 3)
        with self.assertRaises(ValueError):
            Questions.from_hidden(np.ones_like(self.cat), self.h, self.g, self.labels)

    def test_fit_and_load(self):
        x = Questions.from_hidden(self.cat, self.h, self.g, self.labels)
        y = Questions.from_hidden(self.cat, self.h + 1, self.g + 1, self.labels)
        m, record = fit(x, y, epochs=2, batch_size=4)
        self.assertEqual(record["epoch"], 1 + np.argmin(record["tune"]))
        torch.testing.assert_close(m.mean[-1], x.gap.mean())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reader.pt"
            torch.save(m.state_dict(), path)
            torch.testing.assert_close(Reader.load(path)(self.h, self.g), m(self.h, self.g))

    def test_no_available_negative(self):
        d = Questions.from_hidden(self.cat, self.h, self.g, np.ones_like(self.labels))
        _, record = fit(d, d, epochs=1)
        self.assertEqual(record["npairs"], 0)

    def test_detector_mapping_and_geometry(self):
        class Image:
            def convert(self, mode):
                return self

        class Fake:
            def get(self, images, cat):
                np.testing.assert_array_equal(cat, [[1, 0, 0]])
                q, s = quantize(torch.zeros(1, 3, 2, 2048))
                return dict(values=q, scale=s, score=torch.zeros(1, 3, 2))

        post = Presence("swig", [90, 201, 801], ["a", "b", "c"], Fake(), Reader())
        rows = np.array([[90, 0.4, *range(8)], [201, 0.8, *range(8)], [90, 0.3, *range(8)]])
        before = rows.copy()
        out, questions = post.adjust(Image(), rows)
        self.assertEqual([q["text"] for q in questions], ["b", "a"])
        np.testing.assert_array_equal(rows, before)
        np.testing.assert_array_equal(np.delete(rows, 1, 1), np.delete(out, 1, 1))
        self.assertAlmostEqual(out[0, 1] / out[2, 1], 4 / 3)
        self.assertEqual(post.adjust(Image(), [])[0].shape, (0, 10))
