"""Post-hoc diagnostic only. Rank and score distribution swaps use the whole unlabeled test stream."""

import sys

import numpy as np
from core import dump, read
from measure import inputs, rank
from read_sl import HERE

from slhoi_reader import log_change


def test(ds):
    d = inputs(ds)
    with np.load(HERE / (ds + "_logits.npz")) as z:
        q = z["questions"][d["part"]]
        good = q >= 0
        tt = z["token131"][d["part"]][good]
        hh = z["both131"][d["part"]][good]
    pos = np.full((len(q), len(d["gt"])), -1, np.int32)
    i, t = np.where(good)
    pos[i, q[good]] = np.arange(len(i))
    row = pos[d["lookup"], d["cols"]]
    active = row >= 0
    c = q[good]

    def swap(order, values):
        # Within each requested class reassign the sorted values in the other model's order.
        out = np.empty_like(values)
        out[np.lexsort((order, c))] = values[np.lexsort((values, c))]
        return out

    res = {}
    for label, values in [
        ("token_order_hidden_values", swap(tt, hh)),
        ("hidden_order_token_values", swap(hh, tt)),
    ]:
        s = d["raw"].astype(float)
        s[active] *= np.exp(log_change(values, ds)[row[active]])
        a, _, _ = rank(d, s)
        res[label] = {k: float(a[mask].mean()) for k, mask in d["groups"].items()}
    m = read(HERE / (ds + ".json"))["summary"]
    for key in ("Full", "Rare", "Nonrare"):
        base = m["token131"][key]
        order = res["hidden_order_token_values"][key] - base
        mid = res["token_order_hidden_values"][key] - base
        end = m["both131"][key] - base
        res[key] = dict(
            total=end, order=0.5 * (order + end - mid), values=0.5 * (mid + end - order)
        )
    print(ds, res)
    dump(HERE / (ds + "_exchange.json"), res)


if __name__ == "__main__":
    test(sys.argv[1])
