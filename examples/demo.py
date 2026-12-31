"""A CPU walkthrough on synthetic states. Run from the repository root."""

import numpy as np
import torch

from slhoi_reader import rerank, shortlist
from slhoi_reader.training import Questions, fit


def synthetic_fold(n, seed):
    rng = torch.Generator().manual_seed(seed)
    columns = np.tile([7, 3], (n, 1))
    hidden = torch.randn(n, 2, 2, 2048, generator=rng)
    gap = torch.randn(n, 2, generator=rng)
    labels = (hidden[..., 0, 0] + gap > 0).float()
    return Questions.from_hidden(columns, hidden, gap, labels)


def main():
    model, record = fit(synthetic_fold(32, 1), synthetic_fold(8, 2), epochs=2, batch_size=16)
    print("Reader parameters:", record["params"])
    classes = np.array([3, 7, 3, 9])
    scores = np.array([0.55, 0.9, 0.51, 0.34])
    q = shortlist(1, 10, np.zeros(4, int), classes, scores, k=2)[0]
    example = synthetic_fold(1, 3)
    np.testing.assert_array_equal(q, example.columns)
    with torch.inference_mode():
        logits = model(*example.features(slice(None))).numpy()
    new = rerank(scores, classes, q, logits, "hico")
    print("Selected classes:", q)
    print("Original scores:", scores)
    print("Adjusted scores:", new)
    np.testing.assert_allclose(new[0] / new[2], scores[0] / scores[2])
    assert new[-1] == scores[-1]


if __name__ == "__main__":
    main()
