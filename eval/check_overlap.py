"""Check that eval queries are not drawn from the training data.

For every eval query: exact and normalised match against all training instructions, the nearest training
instruction by MiniLM cosine similarity, and word 8-gram overlap of the query and of the reference answer
with all training text (instructions + responses). Writes eval/eval_set_overlap.json.

    python eval/check_overlap.py [--eval eval/eval_set.jsonl] [--extra data/backup/finance_backup.jsonl]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lora_core import domain_data_files, load_embedder, load_pairs  # noqa: E402

N = 8


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def ngrams(t, n=N):
    w = norm(t).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval/eval_set.jsonl")
    ap.add_argument("--extra", action="append", default=["data/backup/finance_backup.jsonl"])
    ap.add_argument("--out", default="eval/eval_set_overlap.json")
    ap.add_argument("--flag_cos", type=float, default=0.85)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    files = {d: str(p) for d, p in domain_data_files().items()}
    for x in args.extra:
        files[Path(x).stem] = x
    train = []  # (source, instruction, response)
    for src, path in files.items():
        train += [(src, p["instruction"], p["response"]) for p in load_pairs(path)]

    exact = {t[1].strip() for t in train}
    normed = {norm(t[1]) for t in train}
    grams = set()
    for _, i, r in train:
        grams |= ngrams(i) | ngrams(r)

    emb = load_embedder(device="cpu")
    T = emb.encode([t[1] for t in train], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    Q = emb.encode([r["query"] for r in rows], normalize_embeddings=True, show_progress_bar=False)
    sims = Q @ T.T

    report = []
    for k, r in enumerate(rows):
        j = int(np.argmax(sims[k]))
        qg, rg = ngrams(r["query"]), ngrams(r["reference"])
        report.append(dict(
            id=r["id"], query=r["query"],
            exact_match=r["query"].strip() in exact, normalised_match=norm(r["query"]) in normed,
            nearest_cos=round(float(sims[k, j]), 4), nearest_source=train[j][0], nearest_instruction=train[j][1][:200],
            query_8gram_hits=len(qg & grams), reference_8gram_hits=len(rg & grams),
            reference_8gram_frac=round(len(rg & grams) / max(1, len(rg)), 4),
        ))
    flagged = [x for x in report if x["exact_match"] or x["normalised_match"] or x["nearest_cos"] >= args.flag_cos
               or x["query_8gram_hits"] > 0]
    summary = dict(
        n_eval=len(rows), n_train_rows=len(train), sources=files,
        exact_matches=sum(x["exact_match"] for x in report),
        normalised_matches=sum(x["normalised_match"] for x in report),
        max_nearest_cos=max(x["nearest_cos"] for x in report),
        mean_nearest_cos=round(float(np.mean([x["nearest_cos"] for x in report])), 4),
        n_nearest_cos_ge_flag=sum(x["nearest_cos"] >= args.flag_cos for x in report), flag_cos=args.flag_cos,
        queries_with_8gram_hit=sum(x["query_8gram_hits"] > 0 for x in report),
        references_with_8gram_hit=sum(x["reference_8gram_hits"] > 0 for x in report),
        max_reference_8gram_frac=max(x["reference_8gram_frac"] for x in report),
        flagged_ids=[x["id"] for x in flagged],
    )
    Path(args.out).write_text(json.dumps(dict(summary=summary, rows=report), indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for x in sorted(report, key=lambda x: -x["nearest_cos"])[:8]:
        print(f"{x['nearest_cos']:.3f} {x['id']:9s} {x['query'][:60]!r} ~ [{x['nearest_source']}] {x['nearest_instruction'][:80]!r}")


if __name__ == "__main__":
    main()
