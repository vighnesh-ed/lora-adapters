"""In-distribution held-out evaluation (reference-answer loss only, no generation).

    python eval/run_heldout.py              # needs eval/heldout_set.jsonl (eval/build_heldout.py)

Same loss as eval/run_eval.py (mean token NLL of the reference response + EOS given the prompt), on unseen rows
of each domain's own source dataset. Systems: B0 base, B1:<d> each adapter alone (transfer matrix), B2 the
row's own-domain adapter, B3 uniform mix, R1 router softmax, R2 router sparsemax (T = 0.1, as in run_eval.py).
The router sees the prompt exactly as in training (e.g. with the programming prefix or the "Context:" line).

Also writes eval/results/eval_comparison.md: this evaluation next to the out-of-distribution one
(eval/eval_set.jsonl, author-written references; read from eval/results/per_query.csv).
"""
import argparse
import collections
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from lora_core import (DATA_DIR, AdapterMixer, Router, discover_adapters, load_centroids,  # noqa: E402
                       scores_to_weights)
from run_eval import bootstrap_mean_ci, log, paired_bootstrap  # noqa: E402

T = 0.1
SYSTEMS = ["B0", "B2", "B3", "R1", "R2"]
LABEL = {"B0": "B0 base", "B2": "B2 own-domain adapter (oracle)", "B3": "B3 uniform", "R1": "R1 router softmax",
         "R2": "R2 router sparsemax"}
COMPARISONS = [("B2", "B0"), ("B2", "B3"), ("R1", "B3"), ("R2", "B3"), ("R1", "B2"), ("R2", "B2"), ("R2", "R1"),
               ("R1", "B0"), ("R2", "B0")]


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def grams(s, n=8):
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", default=str(ROOT / "eval" / "heldout_set.jsonl"))
    ap.add_argument("--out_dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--n_boot", type=int, default=10_000)
    args = ap.parse_args()
    out = Path(args.out_dir)
    rows = [json.loads(l) for l in open(args.heldout, encoding="utf-8")]
    adapters = discover_adapters()
    centroids = load_centroids()
    D = sorted(set(adapters) & set(centroids))
    di = {d: i for i, d in enumerate(D)}
    gold = np.array([di[r["domain"]] for r in rows])

    # how close are held-out responses to the training responses of the same domain (8-gram containment)
    containment = []
    for d in D:
        train_g = [grams(json.loads(l)["response"]) for l in open(DATA_DIR / f"{d}.jsonl", encoding="utf-8")]
        idx = collections.defaultdict(set)
        for j, g in enumerate(train_g):
            for x in g:
                idx[x].add(j)
        for r in rows:
            if r["domain"] == d:
                g = grams(r["response"])
                hits = collections.Counter(j for x in g for j in idx.get(x, ()))
                containment.append(max(hits.values()) / len(g) if hits and g else 0.0)

    log(f"domains {D}; held-out rows {len(rows)}")
    router = Router({d: centroids[d] for d in D})
    _, S = router.similarities([r["instruction"] for r in rows], D)
    W = {"B3": np.stack([scores_to_weights(s, "uniform") for s in S]),
         "R1": np.stack([scores_to_weights(s, "softmax", T) for s in S]),
         "R2": np.stack([scores_to_weights(s, "sparsemax", T) for s in S])}
    top = S.argmax(1)

    mixer = AdapterMixer({d: adapters[d] for d in D})
    L = {}
    configs = [("B0", None)] + [(f"B1:{d}", {d: 1.0}) for d in D] + [(s, None) for s in ["B3", "R1", "R2"]]
    t0 = time.time()
    for name, fixed in configs:
        vals = []
        for k, r in enumerate(rows):
            if name == "B0":
                mixer.configure(None)
            elif fixed is not None:
                mixer.configure(fixed)
            else:
                mixer.configure({d: float(W[name][k, i]) for i, d in enumerate(D) if W[name][k, i] > 0})
            nll, n = mixer.response_nll(r["instruction"], r["response"])
            vals.append(nll / n)
        L[name] = np.array(vals)
        log(f"  loss {name:18s} {L[name].mean():.4f}   ({time.time() - t0:.0f}s)")
    mixer.configure(None)
    L["B2"] = np.array([L[f"B1:{r['domain']}"][k] for k, r in enumerate(rows)])

    per_domain = {s: {d: float(L[s][gold == di[d]].mean()) for d in D} for s in SYSTEMS}
    result = dict(
        meta=dict(n=len(rows), per_domain=int(len(rows) / len(D)), domains=D, temperature=T,
                  sources=sorted({(r["domain"], r["source"]) for r in rows}),
                  loss="mean token NLL (nats) of reference response + EOS given the prompt",
                  response_8gram_containment_vs_training=dict(
                      median=float(np.median(containment)), p90=float(np.percentile(containment, 90)),
                      max=float(np.max(containment)))),
        quality={s: dict(all=float(L[s].mean()), ci95=bootstrap_mean_ci(L[s], args.n_boot), per_domain=per_domain[s])
                 for s in SYSTEMS},
        transfer={d_q: {d_a: float(L[f"B1:{d_a}"][gold == di[d_q]].mean()) for d_a in D} for d_q in D},
        own_adapter_best_rate={d: float(np.mean([min(D, key=lambda a: L[f"B1:{a}"][k]) == d
                                                 for k in np.where(gold == di[d])[0]])) for d in D},
        routing=dict(top1_accuracy=float((top == gold).mean()),
                     top1_per_domain={d: float((top[gold == di[d]] == di[d]).mean()) for d in D},
                     r2_active_mean=float((W["R2"] > 0).sum(1).mean()),
                     r2_weight_on_gold=float(W["R2"][np.arange(len(rows)), gold].mean())),
        significance={f"{a}-{b}": paired_bootstrap(L[a], L[b], args.n_boot) for a, b in COMPARISONS},
        significance_per_domain={d: {f"{a}-{b}": paired_bootstrap(L[a][gold == di[d]], L[b][gold == di[d]], args.n_boot)
                                     for a, b in COMPARISONS} for d in D},
    )
    (out / "heldout_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "heldout_per_query.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        names = ["B0"] + [f"B1:{d}" for d in D] + ["B2", "B3", "R1", "R2"]
        wr.writerow(["id", "domain", "category"] + [f"sim_{d}" for d in D] + [f"R2_w_{d}" for d in D]
                    + [f"loss_{s}" for s in names])
        for k, r in enumerate(rows):
            wr.writerow([r["id"], r["domain"], r["category"]] + [f"{x:.4f}" for x in S[k]]
                        + [f"{x:.4f}" for x in W["R2"][k]] + [f"{L[s][k]:.4f}" for s in names])
    write_comparison(out, result, D, args.n_boot)
    log(f"wrote {out / 'heldout_results.json'} and {out / 'eval_comparison.md'}")


def ood_from_csv(out, D, n_boot):
    """Recompute the matching numbers for the out-of-distribution eval from its per-query file."""
    with open(out / "per_query.csv", encoding="utf-8") as f:
        pq = [r for r in csv.DictReader(f) if r["type"] == "single"]
    gold = np.array([D.index(r["gold"].split('"')[1]) for r in pq])
    L = {s: np.array([float(r[f"loss_{s}"]) for r in pq]) for s in ["B0", "B2", "B3", "R1", "R2"]}
    for d in D:
        L[f"B1:{d}"] = np.array([float(r[f"loss_B1:{d}"]) for r in pq])
    sims = np.array([[float(r[f"sim_{d}"]) for d in D] for r in pq])
    return dict(
        quality={s: dict(all=float(L[s].mean()), ci95=bootstrap_mean_ci(L[s], n_boot)) for s in L if not s.startswith("B1")},
        transfer={dq: {da: float(L[f"B1:{da}"][gold == D.index(dq)].mean()) for da in D} for dq in D},
        own_adapter_best_rate={d: float(np.mean([min(D, key=lambda a: L[f"B1:{a}"][k]) == d
                                                 for k in np.where(gold == D.index(d))[0]])) for d in D},
        significance={f"{a}-{b}": paired_bootstrap(L[a], L[b], n_boot) for a, b in COMPARISONS},
        top1=float((sims.argmax(1) == gold).mean()), n=len(pq))


def write_comparison(out, R, D, n_boot):
    O = ood_from_csv(out, D, n_boot)
    f3 = lambda x: f"{x:.3f}"
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    md = ["# Two evaluations side by side", "",
          "- **Out-of-distribution, LLM-generated references** (`eval/eval_set.jsonl`, `eval/run_eval.py`): 60 "
          "single-domain questions written for this project, with short, clean prose reference answers "
          "(about 410 characters) in one uniform style. Only the single-domain part is used here so the two "
          "evaluations ask the same question; mixed-domain results are in `results.md`.",
          f"- **In-distribution held-out** (`eval/heldout_set.jsonl`, `eval/run_heldout.py`): {R['meta']['n']} unseen "
          f"rows ({R['meta']['per_domain']} per domain) from each adapter's own source dataset, in the training "
          "prompt format and reference style. Built by `eval/build_heldout.py`; no row's instruction or response "
          "appears in any training file. Median 8-gram containment of a held-out response in its closest training "
          f"response: {R['meta']['response_8gram_containment_vs_training']['median']:.2f} "
          f"(90th percentile {R['meta']['response_8gram_containment_vs_training']['p90']:.2f}).", "",
          "Loss = mean token NLL (nats) of the reference answer + EOS; lower is better. Router T = 0.1 in both.", "",
          "## Loss by system", "",
          "| System | OOD, LLM-generated references (n=60) | in-distribution held-out (n=200) | " + " | ".join(f"held-out {d}" for d in D) + " |",
          "|---|---|---|" + "---|" * len(D)]
    for s in SYSTEMS:
        md.append(f"| {LABEL[s]} | {f3(O['quality'][s]['all'])} {ci(O['quality'][s]['ci95'])} | "
                  f"{f3(R['quality'][s]['all'])} {ci(R['quality'][s]['ci95'])} | "
                  + " | ".join(f3(R["quality"][s]["per_domain"][d]) for d in D) + " |")
    md += ["", "## Paired bootstrap (a - b, 95% CI; negative = a has lower loss)", "",
           "| comparison | OOD, LLM-generated references | sig. | in-distribution held-out | sig. |", "|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        k = f"{a}-{b}"
        o, h = O["significance"][k], R["significance"][k]
        md.append(f"| {k} | {o['mean_diff']:+.4f} {ci(o['ci95'])} | {'yes' if o['significant'] else 'no'} | "
                  f"{h['mean_diff']:+.4f} {ci(h['ci95'])} | {'yes' if h['significant'] else 'no'} |")
    md += ["", "## Each adapter alone (transfer matrix; rows = query domain, columns = adapter; bold = lowest in row)", ""]
    for title, M, best in [("OOD, LLM-generated references", O["transfer"], O["own_adapter_best_rate"]),
                           ("In-distribution held-out", R["transfer"], R["own_adapter_best_rate"])]:
        md += [f"**{title}**", "", "| queries | " + " | ".join(D) + " | own adapter best on (share of queries) |",
               "|---|" + "---|" * len(D) + "---|"]
        for dq in D:
            lo = min(M[dq].values())
            md.append(f"| {dq} | " + " | ".join(f"**{M[dq][da]:.3f}**" if M[dq][da] == lo else f"{M[dq][da]:.3f}"
                                                 for da in D) + f" | {best[dq]:.2f} |")
        md.append("")
    rt = R["routing"]
    md += ["## Routing", "",
           f"- OOD single-domain top-1 accuracy: {O['top1']:.3f} (n={O['n']}).",
           f"- In-distribution held-out top-1 accuracy: {rt['top1_accuracy']:.3f} ("
           + ", ".join(f"{d} {v:.2f}" for d, v in rt["top1_per_domain"].items())
           + f"); sparsemax uses {rt['r2_active_mean']:.2f} adapters on average and puts "
             f"{rt['r2_weight_on_gold']:.2f} of the weight on the correct domain.", ""]
    # keep sections maintained by hand below the marker (the P4 results)
    path, keep = out / "eval_comparison.md", ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if KEEP_MARKER in old:
            keep = "\n" + old[old.index(KEEP_MARKER):]
    path.write_text("\n".join(md) + "\n" + keep, encoding="utf-8")


KEEP_MARKER = "<!-- sections below are kept when this file is regenerated -->"


if __name__ == "__main__":
    main()
