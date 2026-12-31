"""Diagnose action choice on independent hold queries. No test label selection here."""

import numpy as np
import torch
from core import NO, OBJ, VERB, dump, load, read
from judge_words import phrases, rows
from judgment_data import pull, truth
from judgment_metrics import Report
from read_sl import HERE

from slhoi_reader import Reader, expand


@torch.inference_mode()
def run():
    cat, v = pull("hold")
    y = np.take_along_axis(truth("hold"), cat, 1) > 0
    raw = v["score"][..., 0]
    preds = {"gap": raw.numpy()}
    for k in ["token131", "last131", "bce131", "hidden131", "both131"]:
        model = Reader(read(HERE / (k + ".json"))["mode"])
        model.load_state_dict(load(HERE / (k + ".pt")))
        model.eval()
        logits = []
        for begin in range(0, len(cat), 128):
            q = slice(begin, begin + 128)
            logits.append(model(expand(v["values"][q], v["scale"][q]), raw[q]))
        preds[k] = torch.cat(logits).numpy()
    report = Report(cat, y)
    scores = {k: report.score(x.astype(float)) for k, x in preds.items()}
    for k, d in scores.items():
        print(k, d)
    names = [a["name"] for a in rows("hold")]
    text = phrases()
    examples = []
    for i, c in enumerate(cat):
        for obj in np.unique(OBJ[c]):
            j = np.flatnonzero((OBJ[c] == obj) & (VERB[c] != NO))
            if not y[i, j].any() or y[i, j].all():
                continue
            a = preds["gap"][i, j].argmax()
            b = preds["both131"][i, j].argmax()
            if y[i, j[a]] == y[i, j[b]]:
                continue
            examples.append(
                dict(
                    file=names[i],
                    fixed=bool(y[i, j[b]]),
                    texts=[text[t] for t in c[j]],
                    annotated=y[i, j].tolist(),
                    gap=preds["gap"][i, j].tolist(),
                    readout=preds["both131"][i, j].tolist(),
                )
            )
    dump(
        HERE / "hold.json",
        dict(
            scores=scores,
            fixed=sum(x["fixed"] for x in examples),
            lost=sum(not x["fixed"] for x in examples),
            examples=examples,
        ),
    )


if __name__ == "__main__":
    run()
