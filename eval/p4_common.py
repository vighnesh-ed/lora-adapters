"""Shared helpers for the P4 experiments (eval/run_layer_split.py, eval/run_router_ft.py).

Both evaluation sets are loaded into one list of rows with the same fields, split into validation and test by
eval/splits.json (eval/make_splits.py). The loss is the same as in eval/run_eval.py and eval/run_heldout.py:
mean token NLL (nats) of the reference answer + EOS given the prompt.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from make_splits import load_splits  # noqa: E402
from run_eval import bootstrap_mean_ci, log, paired_bootstrap, tv  # noqa: E402,F401

SETS = ("ood", "heldout")
SET_LABEL = {"ood": "OOD, LLM-generated references", "heldout": "in-distribution held-out"}


def load_rows(domains: list[str]) -> list[dict]:
    """Rows of both evaluation sets. Fields: set, id, split (val/test), type (single/mixed), group (domain or
    pair), prompt, reference, gold (label vector over `domains`)."""
    splits = load_splits()
    di = {d: i for i, d in enumerate(domains)}
    rows = []
    for r in (json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8")):
        g = np.zeros(len(domains))
        for d, w in r["labels"].items():
            g[di[d]] = w
        rows.append(dict(set="ood", id=r["id"], type=r["type"], group=r["pair"] or list(r["labels"])[0],
                         prompt=r["query"], reference=r["reference"], gold=g))
    for r in (json.loads(l) for l in open(ROOT / "eval" / "heldout_set.jsonl", encoding="utf-8")):
        g = np.zeros(len(domains))
        g[di[r["domain"]]] = 1.0
        rows.append(dict(set="heldout", id=r["id"], type="single", group=r["domain"], prompt=r["instruction"],
                         reference=r["response"], gold=g))
    for r in rows:
        s = splits[r["set"]]
        r["split"] = "val" if r["id"] in set(s["val"]) else "test"
        assert r["id"] in set(s["val"]) | set(s["test"]), r["id"]
    return rows


def smoke_subset(rows: list[dict], per_group: int = 1) -> list[dict]:
    keep, seen = [], {}
    for r in rows:
        key = (r["set"], r["split"], r["group"])
        if seen.get(key, 0) < per_group:
            keep.append(r)
            seen[key] = seen.get(key, 0) + 1
    return keep


SUBSETS = {  # name -> predicate on a row
    "heldout": lambda r: r["set"] == "heldout",
    "ood_single": lambda r: r["set"] == "ood" and r["type"] == "single",
    "ood_mixed": lambda r: r["set"] == "ood" and r["type"] == "mixed",
    "ood_all": lambda r: r["set"] == "ood",
}


def mask(rows, subset: str, split: str | None) -> np.ndarray:
    return np.array([SUBSETS[subset](r) and (split is None or r["split"] == split) for r in rows])


def weight_dict(domains, w) -> dict:
    return {d: float(w[i]) for i, d in enumerate(domains) if w[i] > 0}


def run_losses(mixer, rows, configure_fn, name: str, every: int = 50) -> np.ndarray:
    """configure_fn(k, row) sets up the mixer for row k; returns per-row mean token NLL."""
    import torch
    vals, t0 = [], time.time()
    for k, r in enumerate(rows):
        configure_fn(k, r)
        nll, n = mixer.response_nll(r["prompt"], r["reference"])
        vals.append(nll / n)
        if torch.cuda.is_available() and (k + 1) % 25 == 0:
            # keep the caching allocator small: on a 6 GB laptop GPU, a grown cache spills into shared system
            # memory and slows every later forward pass several-fold
            torch.cuda.empty_cache()
        if (k + 1) % every == 0 or k + 1 == len(rows):
            mem = f", GPU reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB" if torch.cuda.is_available() else ""
            log(f"  {name}: {k + 1}/{len(rows)} rows ({time.time() - t0:.0f}s{mem})")
    return np.array(vals)


def summarize(L: np.ndarray, rows, split: str, n_boot: int) -> dict:
    out = {}
    for s in SUBSETS:
        m = mask(rows, s, split)
        if m.any():
            out[s] = dict(mean=float(L[m].mean()), ci95=bootstrap_mean_ci(L[m], n_boot), n=int(m.sum()))
    return out


def compare(La, Lb, rows, split: str, n_boot: int) -> dict:
    out = {}
    for s in SUBSETS:
        m = mask(rows, s, split)
        if m.any():
            out[s] = paired_bootstrap(La[m], Lb[m], n_boot)
    return out
