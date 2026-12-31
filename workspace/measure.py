"""Paired replay on native outputs. This file is the only stage that uses test targets."""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from core import NO, OUT, ROOT, VERB, S, digest, dump, load, npz, read
from datasets.swig_evaluator import calc_ap
from paired import boot_weights
from probe_scene import truth
from read_sl import HERE, STEP
from slhoi_lab.rank_score import ap_from_hits, layout
from sw_paired import recompute

from slhoi_reader import Reader, expand, log_change, rerank, shortlist

STATES = Path(os.environ.get("READER_STATES", HERE / "states"))
ARMS = ["both131", "token131", "last131", "bce131", "both702", "both1307", "hidden131"]
BOOT = ["base", "both131", "token131", "last131", "bce131"]


@torch.inference_mode()
def infer(ds):
    folder = STATES / ds
    spec = read(folder / "inputs.json")
    q = np.array(spec["cat"])
    models = {}
    for arm in ARMS:
        m = Reader(read(HERE / (arm + ".json"))["mode"])
        m.load_state_dict(load(HERE / (arm + ".pt")))
        models[arm] = m.eval()
    pred = {k: [] for k in models}
    for begin in range(0, len(q), STEP):
        t = load(folder / f"{begin:05d}.pt")
        np.testing.assert_array_equal(q[begin : begin + STEP], t["cat"].numpy())
        h = expand(t["values"], t["scale"])
        for k, net in models.items():
            pred[k].append(net(h, t["score"][..., 0]).numpy())
    logits = {k: np.concatenate(v) for k, v in pred.items()}
    assert all(np.isfinite(x).all() for x in logits.values())
    npz(HERE / (ds + "_logits.npz"), questions=q, **logits)
    return spec, logits


def inputs(ds, full=False):
    is_sw = ds == "swig"
    data = layout(ds + "_release", "native")
    m = data["meta"]
    assert digest(ROOT / "pretrained" / ds / "pytorch_model.bin") == m["model_sha256"]
    arrays = data["x"]
    names = read(STATES / ds / "inputs.json")["names"]
    idx = {v: i for i, v in enumerate(names)}
    part = np.array([idx[v] for v in m["names"]])
    if not is_sw:
        gt = truth("test")
        data["groups"].update(Action=VERB != NO, NoInteraction=VERB == NO)
        if full:
            p = np.load(OUT / "old_runs/hico_test.npz")
            seq = np.argsort(p["cat"], kind="stable")
            c = p["cat"][seq]
            bounds = np.r_[0, np.bincount(c, minlength=600).cumsum()]
            data.update(
                lookup=p["img"][seq],
                hit=np.where(p["tp"][seq], 1, -1),
                ranges=np.stack([bounds[:-1], bounds[1:]], axis=1),
                raw=p["score"][seq],
                ref=np.load(OUT / "old_runs/hico_classes.npz")["ap"],
            )
            part = np.arange(len(names))
        gt = gt[part]
        a, b = np.where(gt)
        gimg, gcat = [np.repeat(t, gt[a, b]) for t in (a, b)]
    else:
        assert m["names"] == names
        lookup = {k: i for i, k in enumerate(data["ids"])}
        gimg, gcat = [], []
        for j, k in enumerate(data["classes"]):
            for key, rows in data["raw_gt"][k].items():
                gimg.extend([lookup[key]] * len(rows))
                gcat.extend([j] * len(rows))
        gimg, gcat = map(np.asarray, (gimg, gcat))
    assert np.array_equal(np.bincount(gcat, minlength=len(data["classes"])), data["gt"])
    if not full:
        data.update(raw=arrays[:, 1], ref=np.asarray(data["parent"]["ap"]))
    cc = np.repeat(np.arange(len(data["classes"])), np.diff(data["ranges"], axis=1).ravel())
    data.update(cols=cc, part=part, gimg=gimg, gcat=gcat)
    return data


def rank(data, s, check=False):
    # Within an image-class group, the adjustment is constant. HICO assignments stay valid.
    # SWiG assigns the first detection per matched truth after sorting, capped at 19999.
    sw = data["swig"]
    aps, recall, counts, hits = [], [], [], []
    for j, (begin, r) in enumerate(data["ranges"]):
        v = s[begin:r]
        count = data["gt"][j]
        match = data["hit"][begin:r]
        ap, rec = ap_from_hits(v, match, count, sw)
        if check and sw:
            x = data["x"][begin:r]
            y = calc_ap(
                v,
                x[:, 2:-1].astype(float),
                x[:, -1].astype(int),
                data["raw_gt"][data["classes"][j]],
            )
            np.testing.assert_allclose([ap, rec], np.asarray(y) * 100, rtol=0, atol=1.0e-8)
        aps.append(ap)
        recall.append(rec)
        order = np.argsort(v)[::-1] if sw else np.argsort(-v)
        b = match[order]
        tp = np.flatnonzero(b >= 0)
        if sw and tp.size:
            tp = tp[np.unique(b[tp], return_index=True)[1]]
        end = int(tp.max() + 1) if len(tp) else 0
        counts.append(end)
        if end:
            z = -(data["lookup"][begin:r][order[:end]] + 1)
            z[tp] *= -1
            hits.append(z.astype(np.int16))
    return np.asarray(aps), np.asarray(recall), (np.asarray(counts), np.concatenate(hits))


def hico_boot(w, cls, img, records, groups):
    src = S / "recount.cpp"
    lib = HERE / ("hico_" + digest(src)[:12] + ".so")
    if not lib.exists():
        subprocess.run(
            ["g++", "-shared", "-std=c++17", "-O3", "-fopenmp", "-fPIC", str(src), "-o", str(lib)],
            check=True,
        )
    fn = ctypes.CDLL(str(lib)).evaluate_ap
    fn.restype = None
    subset = np.ascontiguousarray(np.stack(list(groups.values()), 1), np.uint8)
    off = np.r_[0, np.concatenate([v[0] for v in records]).cumsum()].astype(np.int32)
    vals = np.concatenate([v[1] for v in records]).astype(np.int16)
    assert off[-1] == len(vals) and np.abs(vals).max() <= w.shape[1] and 0 not in vals
    out = np.zeros((len(w), len(records), len(groups)), np.float64)
    args = (w, cls.astype(np.int16), img.astype(np.int16), off, vals, subset, out)
    assert all(a.flags.c_contiguous for a in args)
    fn(
        len(w),
        w.shape[1],
        len(records),
        12,
        len(img),
        len(groups),
        *[a.ctypes.data_as(ctypes.c_void_p) for a in args],
    )
    return {k: out[..., h] for h, k in enumerate(groups)}


def run(ds, full=False, dry=False):
    label = ds + ("_all" if full else "")
    d = inputs(ds, full)
    if not dry:
        if full:
            spec = read(STATES / ds / "inputs.json")
            with np.load(HERE / (ds + "_logits.npz")) as a:
                pred = {k: a[k] for k in ARMS}
        else:
            spec, pred = infer(ds)
    else:
        spec = read(STATES / ds / "inputs.json")
        pred = {}
    q = np.array(spec["cat"])[d["part"]]
    n, c = len(q), len(d["gt"])
    raw = d["raw"].astype(float)
    img, cat = d["lookup"], d["cols"]
    np.testing.assert_array_equal(shortlist(n, c, img, cat, raw), q)
    valid = q >= 0
    where = np.full((n, c), -1, np.int32)
    i, t = np.where(valid)
    where[i, q[i, t]] = i * q.shape[1] + t
    address = where[img, cat]
    change = address >= 0
    covered = where[d["gimg"], d["gcat"]] >= 0
    stats = dict(
        images=n,
        classes=c,
        detections=len(raw),
        selected=int(valid.sum()),
        scored=int(change.sum()),
        gt=len(covered),
        covered=int(covered.sum()),
        checkpoint=d["meta"]["model_sha256"],
        counts={k: int(a.sum()) for k, a in d["groups"].items()},
    )
    print(label, stats)
    effects = {}
    for k, v in pred.items():
        effects[k] = log_change(v[d["part"]], ds)
    if effects:
        effects["half"] = 0.5 * effects["both131"]
        effects["strong"] = 1.5 * effects["both131"]
        shuffled = effects["both131"].copy()
        rng = np.random.default_rng(4201)
        order = np.argsort(q[valid])
        for rows in np.split(order, np.cumsum(np.bincount(q[valid]))[:-1]):
            if len(rows) > 1:
                key = i[rows], t[rows]
                shuffled[key] = rng.permutation(shuffled[key])
        effects["shuffle"] = shuffled
    ap, rec, records, summary = {}, {}, {}, {}
    for name, delta in [("base", None), *effects.items()]:
        s = raw.copy()
        if delta is not None:
            s[change] *= np.exp(delta.ravel()[address[change]])
            assert np.all(np.isfinite(s)) and np.array_equal(s[~change], raw[~change])
            if name == "both131":
                for ii in [0, n // 2, n - 1]:
                    keep = img == ii
                    direct = rerank(raw[keep], cat[keep], q[ii], pred[name][d["part"][ii]], ds)
                    np.testing.assert_array_equal(s[keep], direct)
        ap[name], rec[name], records[name] = rank(d, s, check=(name == "both131"))
        if name == "base":
            np.testing.assert_allclose(ap[name], d["ref"], atol=1.0e-8, rtol=0)
        summary[name] = {k: float(ap[name][v].mean()) for k, v in d["groups"].items()}
        print(label, name, {k: round(x, 4) for k, x in summary[name].items()})
    if dry:
        return
    gap = ap["both131"] - ap["base"]
    stats.update(
        up=int((gap > 1.0e-8).sum()),
        down=int((gap < -1.0e-8).sum()),
        recall_change=float(np.mean(rec["both131"] - rec["base"])),
    )
    npz(HERE / (label + "_ap.npz"), **ap, **d["groups"])
    dump(HERE / (label + ".json"), dict(stats=stats, summary=summary))
    if full:
        return
    w = boot_weights(n, 2000, seed=131)
    fn = recompute if d["swig"] else hico_boot
    result = fn(w, d["gcat"], d["gimg"], [records[k] for k in BOOT], d["groups"])
    intervals = {}
    for k, x in result.items():
        np.testing.assert_allclose(x[0], [summary[b][k] for b in BOOT], atol=1.0e-8, rtol=0)
        intervals[k] = {}
        for j, b in enumerate(BOOT):
            if j == 1:
                continue
            vals = x[:, 1] - x[:, j]
            intervals[k][b] = [float(vals[0]), *np.percentile(vals[1:], [2.5, 97.5])]
    print("paired", label, intervals["Full"])
    npz(HERE / (label + "_boot.npz"), **result, arms=BOOT)
    dump(HERE / (label + ".json"), dict(stats=stats, summary=summary, paired=intervals))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["hico", "swig"])
    p.add_argument("--base-only", action="store_true")
    args = p.parse_args()
    run(args.dataset, dry=args.base_only)
    if args.dataset == "hico":
        run("hico", full=True, dry=args.base_only)
