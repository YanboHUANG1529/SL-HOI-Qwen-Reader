"""Question selection and score adjustment with fixed post-NMS candidates."""

import numpy as np

STRENGTH = {"hico": 0.04, "swig": 0.30}


def shortlist(n, c, images, cats, scores, k=12):
    """Take the top k distinct evaluation columns per image, padding with -1."""
    images, cats, scores = map(np.asarray, (images, cats, scores))
    if k <= 0 or c <= 0 or n < 0:
        raise ValueError("Expected k,c > 0 and n >= 0")
    if images.ndim != 1 or images.shape != cats.shape or scores.shape != cats.shape:
        raise ValueError("Pass aligned vectors of image indices, class columns and scores")
    for x, limit in [(images, n), (cats, c)]:
        if x.size and (x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= limit):
            raise ValueError("Invalid index. Map global IDs to vocabulary columns first.")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    best = np.full((n, c), -np.inf, np.float32)
    if scores.size:
        np.maximum.at(best, (images, cats), scores)
    # Stable sorting breaks ties by ascending class column.
    top = np.argsort(-best, axis=1, kind="stable")[:, :k]
    keep = np.isfinite(np.take_along_axis(best, top, axis=1))
    return np.where(keep, top, -1).astype(np.int32)


def log_change(logits, dataset, strength=1.0):
    """Return the log of a positive multiplier, never a new probability."""
    if dataset not in STRENGTH or not np.isfinite(strength) or strength < 0:
        raise ValueError("Expected hico or swig and a finite nonnegative strength")
    return STRENGTH[dataset] * strength * (np.clip(np.asarray(logits, dtype=np.float64), -4, 4) + 2)


def rerank(scores, classes, questions, logits, dataset, strength=1.0):
    """Rescore one image. Use the same class index space for classes and questions."""
    scores, classes, questions, logits = map(np.asarray, (scores, classes, questions, logits))
    if scores.ndim != 1 or scores.shape != classes.shape:
        raise ValueError("Expected one class column per detection")
    if questions.ndim != 1 or questions.shape != logits.shape:
        raise ValueError("Expected one logit per question")
    valid = questions >= 0
    q = questions[valid]
    if len(q) != len(np.unique(q)) or not np.isfinite(logits[valid]).all():
        raise ValueError("Need unique valid questions and finite logits")
    gain = dict(zip(q, np.exp(log_change(logits[valid], dataset, strength))))
    return scores.astype(np.float64) * np.asarray([gain.get(c, 1.0) for c in classes])
