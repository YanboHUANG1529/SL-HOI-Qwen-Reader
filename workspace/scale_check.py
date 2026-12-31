"""Exploration motivated by the HICO replay. Global scalar quantiles, using only training-side tune scores."""

import sys

import numpy as np
import torch
from core import dump, load, read
from judgment_data import pull
from measure import inputs, rank
from read_sl import HERE

from slhoi_reader import Reader, expand, log_change


@torch.inference_mode()
def fit():
    _, v = pull("tune", "cpu")
    grid = np.linspace(0, 1, 257)
    result = {}
    for name in ["both131", "token131"]:
        model = Reader(read(HERE / (name + ".json"))["mode"])
        model.load_state_dict(load(HERE / (name + ".pt")))
        model.eval()
        out = []
        for i in range(0, len(v["values"]), 128):
            sl = slice(i, i + 128)
            h = expand(v["values"][sl], v["scale"][sl])
            out.append(model(h, v["score"][sl][..., 0]))
        result[name] = np.quantile(torch.cat(out).numpy(), grid)
        assert np.all(np.diff(result[name]) > 0)
    dump(HERE / "quantiles.json", result)


def score(ds):
    v = read(HERE / "quantiles.json")
    d = inputs(ds)
    with np.load(HERE / (ds + "_logits.npz")) as z:
        q = z["questions"][d["part"]]
        good = q >= 0
        h = z["both131"][d["part"]][good]
    g = np.interp(h, v["both131"], v["token131"])
    lookup = np.full((len(q), len(d["gt"])), 0.0, np.float64)
    idx = np.where(good)[0]
    lookup[idx, q[good]] = log_change(g, ds)
    s = d["raw"].astype(float) * np.exp(lookup[d["lookup"], d["cols"]])
    ap, _, _ = rank(d, s)
    stats = {k: float(ap[m].mean()) for k, m in d["groups"].items()}
    print(ds, stats)
    dump(HERE / (ds + "_scaled.json"), stats)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "fit":
            fit()
        else:
            score(name)
