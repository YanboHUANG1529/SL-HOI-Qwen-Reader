"""Run the original SL-HOI detector and apply the standalone readout to one image."""

import argparse
import json
from pathlib import Path

import numpy as np
from judge_cross import phrases, phrases_sw, vocab
from PIL import Image
from read_sl import HERE, QWEN
from slhoi_lab.common import seed_all
from slhoi_lab.inference import FIELDS, Detector

from slhoi_reader import Reader
from slhoi_reader.inference import Presence
from slhoi_reader.qwen import Snapshot


def run(dataset, image, arm):
    detector = Detector(dataset)
    text = phrases() if dataset == "hico" else phrases_sw()
    ids = list(range(600)) if dataset == "hico" else vocab()["ids"]
    if ids != detector.vocab:
        raise ValueError("Detector vocabulary is not aligned")
    extractor = Snapshot(QWEN, text)
    scale = None
    if arm == "scaled":
        scale = json.loads((HERE / "quantiles.json").read_text())
        arm = "both131"
    mode = json.loads((HERE / (arm + ".json")).read_text())["mode"]
    scorer = Presence(dataset, ids, text, extractor, Reader.load(HERE / (arm + ".pt"), mode), scale)
    base = detector([image])[0]
    rows, checks = scorer.adjust(image, base)
    np.testing.assert_array_equal(np.delete(base, 1, axis=1), np.delete(rows, 1, axis=1))
    return dict(
        fields=FIELDS, questions=checks, original_scores=base[:, 1].tolist(), rows=rows.tolist()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["hico", "swig"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--arm",
        choices=["both131", "token131", "last131", "hidden131", "bce131", "scaled"],
        default="both131",
    )
    args = parser.parse_args()
    seed_all(42)
    with Image.open(args.input) as im:
        result = run(args.dataset, im.convert("RGB"), args.arm)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(args.dataset, len(result["rows"]), "detections,", len(result["questions"]), "questions")
