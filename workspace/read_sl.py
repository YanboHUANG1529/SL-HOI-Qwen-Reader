"""Frozen Qwen on SL-HOI's own published predictions. Run from SL-HOI root after sourcing workspace/env.sh."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from core import OUT, ROOT, digest, image_path, read, save
from judge_cross import phrases, phrases_sw, picture, rows, sw_ann, sw_image, vocab

from slhoi_reader import shortlist
from slhoi_reader.qwen import Snapshot

HERE = Path(os.environ.get("READER_RUN", Path(__file__).resolve().parents[1] / "outputs"))
QWEN = Path(os.environ.get("QWEN_DIR", ROOT / "research/hoi_sets/scratch/qvl2"))
STEP = 240


def candidates(ds):
    path = ROOT / "slhoi_lab/runs/rank_inputs" / (ds + "_release/native")
    meta = read(path / "complete.json")
    if ds == "swig":
        text = phrases_sw()
        data = read(sw_ann("test"))
        names = [a["file_name"] for a in data]
        assert names == meta["names"] and vocab()["ids"] == meta["classes"]
        paths = [sw_image({"file_name": name}) for name in names]
        ids = np.array([a["img_id"] for a in data])
        perm = np.argsort(ids)
        f = path / "detections.npy"
        assert digest(f) == meta["sha256"]
        x = np.load(f, mmap_mode="r")
        images = perm[np.searchsorted(ids[perm], x[:, -1].astype(int))]
        assert np.array_equal(ids[images], x[:, -1])
        cc = np.asarray(meta["classes"])
        cats = np.searchsorted(cc, x[:, 0].astype(int))
        assert np.array_equal(cc[cats], x[:, 0])
        scores = x[:, 1]
    else:
        text = phrases()
        names = [t["name"] for t in rows("test")]
        assert len(names) == 9658 and meta["classes"] == list(range(600))
        paths = [image_path(name) for name in names]
        with np.load(OUT / "old_runs/hico_test.npz") as a:
            images, cats, scores = [a[k] for k in ["img", "cat", "score"]]
        f = path / "events.npy"
        assert digest(f) == meta["sha256"]
        x = np.load(f)
        lookup = {name: j for j, name in enumerate(names)}
        im = np.array([lookup[name] for name in meta["names"]])[x[:, 2].astype(int)]
        # Check that the 112 extra images do not change any native shortlist.
        sub = shortlist(len(names), len(text), im, x[:, 0].astype(int), x[:, 1])
        np.testing.assert_array_equal(
            shortlist(len(names), len(text), images, cats, scores)[im], sub[im]
        )
    return names, paths, text, shortlist(len(names), len(text), images, cats, scores)


def extract(ds, start=0):
    started = time.monotonic()
    names, paths, text, q = candidates(ds)
    folder = HERE / "states" / ds
    folder.mkdir(exist_ok=True, parents=True)
    revision = digest(QWEN / "model.safetensors")
    spec = dict(names=names, texts=text, cat=q.tolist(), model_sha256=revision)
    spec_file = folder / "inputs.json"
    if spec_file.exists():
        assert read(spec_file) == spec
    else:
        spec_file.write_text(json.dumps(spec))
    print("selected", ds, q.shape, (q >= 0).sum(), names[0], paths[0])
    torch.manual_seed(2906)
    engine = Snapshot(QWEN, text)
    with ThreadPoolExecutor(5) as pool:
        assert start >= 0 and start % STEP == 0
        for begin in range(start, len(q), STEP):
            path = folder / f"{begin:05d}.pt"
            if path.exists():
                continue
            end = min(begin + STEP, len(q))
            values = []
            # Prefetch the next images while the previous batch is being read.
            ims = iter(pool.map(picture, paths[begin:end]))
            for a in range(begin, end, 12):
                cats = np.maximum(q[a : min(a + 12, end)], 0)
                t = engine.get([next(ims) for _ in cats], cats, check=(a == 0))
                values.append({k: t[k] for k in ("score", "values", "scale")})
            data = {k: torch.cat([w[k] for w in values]) for k in values[0]}
            data["cat"] = torch.as_tensor(q[begin:end])
            save(path, data)
            print(
                ds,
                end,
                len(q),
                round(time.monotonic() - started, 2),
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )


if __name__ == "__main__":
    extract(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
