"""Load the archived HOI-Sets training questions. No detector or Qwen gradients."""

import numpy as np
from core import dump, save, set_seed
from judgment_data import pull, truth
from read_sl import HERE

from slhoi_reader.training import Questions, evaluate, fit

JOBS = [
    ("both", 131, 0.15),
    ("token", 131, 0.15),
    ("last", 131, 0.15),
    ("both", 131, 0.0),
    ("both", 702, 0.15),
    ("both", 1307, 0.15),
    ("hidden", 131, 0.15),
]


def tensors(split):
    cat, x = pull(split, "cuda")
    labels = np.take_along_axis(truth(split), cat, 1) > 0
    print(split, labels.shape, labels.sum())
    return Questions.from_cache(cat, x["values"], x["scale"], x["score"][..., 0], labels, "cuda")


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    train, dev, hold = [tensors(s) for s in ("fit", "tune", "hold")]
    for mode, seed, weight in JOBS:
        set_seed(seed)
        name = mode + str(seed) if weight else "bce" + str(seed)
        model, record = fit(train, dev, mode=mode, seed=seed, weight=weight)
        record["hold_bce"] = evaluate(model, hold)
        save(HERE / (name + ".pt"), model.cpu().state_dict())
        dump(HERE / (name + ".json"), record)
        print(name, record)
