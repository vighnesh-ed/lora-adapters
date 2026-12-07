"""Deterministic validation/test split of both evaluation sets, used by the P4 experiments.

    python eval/make_splits.py          # writes eval/splits.json

Settings (split layer, router temperature, embedder epochs) are chosen on the validation half and every
reported P4 number is computed on the test half. Splits are stratified: by domain for single-domain queries and
by domain pair for mixed queries (out-of-distribution set), by domain for the held-out set. Within each group the
ids are sorted, shuffled with a fixed seed, and the first floor(n/2) go to validation, the rest to test.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "eval" / "splits.json"


def stratified(groups: dict[str, list[str]], seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    val, test = [], []
    for g in sorted(groups):
        ids = sorted(groups[g])
        ids = [ids[i] for i in rng.permutation(len(ids))]
        k = len(ids) // 2
        val += ids[:k]
        test += ids[k:]
    return dict(val=sorted(val), test=sorted(test))


def load_splits(path: str | Path = SPLITS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(SPLITS_PATH))
    args = ap.parse_args()

    ood = [json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8")]
    held = [json.loads(l) for l in open(ROOT / "eval" / "heldout_set.jsonl", encoding="utf-8")]
    g_ood, g_held = collections.defaultdict(list), collections.defaultdict(list)
    for r in ood:
        g_ood[r["pair"] or list(r["labels"])[0]].append(r["id"])
    for r in held:
        g_held[r["domain"]].append(r["id"])
    splits = dict(seed=args.seed, ood=stratified(g_ood, args.seed), heldout=stratified(g_held, args.seed + 1))
    for name, s in [("ood", splits["ood"]), ("heldout", splits["heldout"])]:
        assert not set(s["val"]) & set(s["test"])
        print(f"{name}: val {len(s['val'])}, test {len(s['test'])}")
    Path(args.out).write_text(json.dumps(splits, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
