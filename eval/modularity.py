"""Modularity cost: what happens to the existing domains when one more domain is added (no retraining).

    python eval/modularity.py                                   # leave-one-domain-out over the current domains
    python eval/modularity.py --new_domain astronomy --new_data data/astronomy.jsonl \
                              --new_adapter adapters/astronomy_adapter

Leave-one-domain-out: for every domain X, compare the router over the other domains (before X exists) with
the router over all domains (after X is added), on the eval queries whose labels do not involve X. Nothing is
retrained: adding X only adds one centroid and one adapter.

--new_domain: the same comparison for an actual extra domain (centroid built from --new_data). With
--new_adapter the loss of R2 (sparsemax, T=0.1) is also compared, since an added adapter can only change
answers through the routing weights.

Reports routing top-1 accuracy on single-domain queries, how many queries changed their top-1 domain, how many
were captured by the new domain, TV distance to the labels on mixed queries, and R2 reference-answer loss.
--embedder / --centroids: use another router embedder (e.g. one from train_router_embedder.py) with centroids
built by the same embedder; --tag names the result block; --out keeps the results in a separate file.

Writes eval/results/modularity.json and appends a markdown summary to eval/results/modularity.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import (CENTROIDS_PATH, AdapterMixer, Router, compute_centroid, discover_adapters,  # noqa: E402
                       load_centroids, load_embedder, load_pairs, scores_to_weights, strip_template_cues)


def evaluate(rows, sims_all, doms_all, subset, G_all, method, T):
    """Routing over `subset` of domains. Returns per-query top-1 and weights (full-length vectors)."""
    idx = [doms_all.index(d) for d in subset]
    tops, Ws = [], []
    for k in range(len(rows)):
        w_sub = scores_to_weights(sims_all[k, idx], method, T)
        w = np.zeros(len(doms_all)); w[idx] = w_sub
        Ws.append(w); tops.append(doms_all[idx[int(np.argmax(sims_all[k, idx]))]])
    return tops, np.stack(Ws)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default=str(ROOT / "eval" / "eval_set.jsonl"))
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--method", default="sparsemax")
    ap.add_argument("--new_domain")
    ap.add_argument("--new_data")
    ap.add_argument("--new_adapter")
    ap.add_argument("--no_loss", action="store_true", help="routing only (no model)")
    ap.add_argument("--embedder", default=None, help="router embedder (default all-MiniLM-L6-v2)")
    ap.add_argument("--centroids", default=str(CENTROIDS_PATH))
    ap.add_argument("--clean", action="store_true", help="new-domain centroid from cleaned instructions")
    ap.add_argument("--tag", default=None, help="name of the result block (default derived from the run)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "modularity.json"))
    args = ap.parse_args()
    T, method = args.temperature, args.method

    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    adapters = discover_adapters()
    centroids = load_centroids(args.centroids)
    base_domains = sorted(set(adapters) & set(centroids))
    if args.new_domain:
        base_domains = [d for d in base_domains if d != args.new_domain]
    router = Router({d: centroids[d] for d in base_domains}, embedder=load_embedder(device="cpu" if args.no_loss else None,
                                                                           model_name=args.embedder))
    if args.new_domain:
        router.add_centroid(args.new_domain, compute_centroid(router.embedder,
                                                              [strip_template_cues(p["instruction"]) if args.clean
                                                               else p["instruction"] for p in load_pairs(args.new_data)]))
    doms_all = router.domains
    _, sims = router.similarities([r["query"] for r in rows])
    G = np.zeros((len(rows), len(doms_all)))
    for k, r in enumerate(rows):
        for d, w in r["labels"].items():
            G[k, doms_all.index(d)] = w

    mixer = None
    if not args.no_loss:
        ad = {d: adapters[d] for d in base_domains}
        if args.new_domain and args.new_adapter:
            ad[args.new_domain] = Path(args.new_adapter)
        mixer = AdapterMixer(ad)

    def losses(W, keep):
        out = []
        for k in keep:
            mixer.configure({d: float(W[k, i]) for i, d in enumerate(doms_all) if W[k, i] > 0})
            nll, n = mixer.response_nll(rows[k]["query"], rows[k]["reference"])
            out.append(nll / n)
        return np.array(out)

    experiments = ([(args.new_domain, base_domains)] if args.new_domain
                   else [(x, [d for d in doms_all if d != x]) for x in doms_all])
    results = []
    for new, before in experiments:
        after = before + [new]
        keep_single = [k for k, r in enumerate(rows) if r["type"] == "single" and new not in r["labels"]]
        keep_mixed = [k for k, r in enumerate(rows) if r["type"] == "mixed" and new not in r["labels"]]
        tb, Wb = evaluate(rows, sims, doms_all, before, G, method, T)
        ta, Wa = evaluate(rows, sims, doms_all, after, G, method, T)
        gold = {k: list(rows[k]["labels"])[0] for k in keep_single}
        own = [k for k, r in enumerate(rows) if r["type"] == "single" and new in r["labels"]]
        res = dict(
            added_domain=new, existing_domains=before, n_single=len(keep_single), n_mixed=len(keep_mixed),
            acc_before=float(np.mean([tb[k] == gold[k] for k in keep_single])),
            acc_after=float(np.mean([ta[k] == gold[k] for k in keep_single])),
            single_top1_changed=int(sum(tb[k] != ta[k] for k in keep_single)),
            single_captured_by_new=int(sum(ta[k] == new for k in keep_single)),
            captured_queries=[rows[k]["id"] for k in keep_single if ta[k] == new],
            mixed_captured_by_new=int(sum(ta[k] == new for k in keep_mixed)),
            tv_mixed_before=float(np.mean([0.5 * np.abs(Wb[k] - G[k]).sum() for k in keep_mixed])) if keep_mixed else None,
            tv_mixed_after=float(np.mean([0.5 * np.abs(Wa[k] - G[k]).sum() for k in keep_mixed])) if keep_mixed else None,
            mean_weight_on_new_single=float(np.mean([Wa[k, doms_all.index(new)] for k in keep_single])),
            n_new_domain_single=len(own),
            new_domain_top1=float(np.mean([ta[k] == new for k in own])) if own else None,
        )
        if mixer is not None and (args.new_adapter or not args.new_domain):
            keep = keep_single + keep_mixed
            lb, la = losses(Wb, keep), losses(Wa, keep)
            ns = len(keep_single)
            res.update(loss_single_before=float(lb[:ns].mean()), loss_single_after=float(la[:ns].mean()),
                       loss_mixed_before=float(lb[ns:].mean()) if keep_mixed else None,
                       loss_mixed_after=float(la[ns:].mean()) if keep_mixed else None,
                       loss_queries_changed=int((np.abs(lb - la) > 1e-6).sum()))
        results.append(res)
        print(json.dumps(res))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else {}
    key = args.tag or (f"add_{args.new_domain}" if args.new_domain else "leave_one_domain_out")
    existing[key] = dict(method=method, temperature=T, embedder=args.embedder or "all-MiniLM-L6-v2",
                         centroids=Path(args.centroids).name, clean=args.clean, results=results)
    out.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    f = lambda x: "-" if x is None else f"{x:.3f}"
    md = ["# Modularity cost of adding a domain", "",
          "Nothing existing is retrained: adding a domain adds one centroid and one adapter. Rows compare the router "
          "over the existing domains (before) with the router after the new domain is added, on eval queries whose "
          "labels do not involve the new domain. Generated by `eval/modularity.py`.", ""]
    for name, block in existing.items():
        md += [f"## {name} (router {block['method']}, T={block['temperature']}, "
               f"embedder {block.get('embedder', 'all-MiniLM-L6-v2')})", "",
               "| added domain | single queries | top-1 acc before -> after | top-1 changed | captured by new | "
               "mixed TV before -> after | R2 loss single before -> after | R2 loss mixed before -> after | "
               "new domain's own queries: top-1 |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in block["results"]:
            md.append(f"| {r['added_domain']} | {r['n_single']} | {r['acc_before']:.3f} -> {r['acc_after']:.3f} | "
                      f"{r['single_top1_changed']} | {r['single_captured_by_new']} | {f(r['tv_mixed_before'])} -> "
                      f"{f(r['tv_mixed_after'])} | {f(r.get('loss_single_before'))} -> {f(r.get('loss_single_after'))} | "
                      f"{f(r.get('loss_mixed_before'))} -> {f(r.get('loss_mixed_after'))} | "
                      f"{f(r.get('new_domain_top1'))} |")
        md.append("")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
