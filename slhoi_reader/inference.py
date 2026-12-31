"""SL-HOI integration. A detector is only needed to produce the input rows."""

import numpy as np
import torch

from .model import expand
from .ranking import rerank, shortlist


class Presence:
    """Rescore [global HOI id, score, human xyxy, object xyxy] rows in their original order."""

    def __init__(self, dataset, vocab, texts, extractor, reader, calibration=None):
        if dataset not in ("hico", "swig"):
            raise ValueError("Unknown dataset")
        self.columns = {v: j for j, v in enumerate(vocab)}
        if len(vocab) != len(texts) or len(self.columns) != len(vocab):
            raise ValueError("Supply aligned unique class IDs and descriptions")
        self.dataset = dataset
        self.text = texts
        self.extractor = extractor
        self.reader = reader.eval()
        self.calibration = calibration

    @torch.inference_mode()
    def adjust(self, image, rows):
        out = np.array(rows, dtype=np.float64, copy=True)
        if out.size == 0:
            return out.reshape(0, 10), []
        if out.ndim != 2 or out.shape[1] != 10 or not np.isfinite(out).all():
            raise ValueError("Expected finite SL-HOI outputs [N, 10]")
        ids = np.array([self.columns[k] for k in out[:, 0]])
        q = shortlist(1, len(self.text), np.zeros(len(ids), int), ids, out[:, 1])
        state = self.extractor.get([image.convert("RGB")], q.clip(min=0))
        device = self.reader.mean.device
        x = expand(state["values"], state["scale"]).to(device)
        gap = state["score"][..., 0].to(device)
        r = self.reader(x, gap)[0].cpu().numpy()
        if self.calibration is not None:
            r = np.interp(r, self.calibration["both131"], self.calibration["token131"])
        out[:, 1] = rerank(out[:, 1], ids, q[0], r, self.dataset)
        checks = [dict(text=self.text[j], logit=float(x)) for j, x in zip(q[0], r) if j >= 0]
        return out, checks
