"""I5: router v1 with a contrastively fine-tuned embedder (train_router_embedder.py) vs the original MiniLM.

    python eval/run_router_ft.py --smoke
    python eval/run_router_ft.py --candidate ft-e1=router_models/minilm-domain-ft-e1 \
                                 --candidate ft-e3=router_models/minilm-domain-ft-e3 \
                                 --candidate clean-centroids=orig,clean \
                                 --candidate clean-ft-e1=router_models/minilm-domain-ft-clean-e1,clean \
                                 --select orig --select clean-centroids --select clean-ft-e1

Routers: "orig" (all-MiniLM-L6-v2 with centroids.pkl, exactly the P1 router) and each --candidate
NAME=FOLDER[,clean]. FOLDER is a fine-tuned embedder (train_router_embedder.py) or "orig" for all-MiniLM-L6-v2;
the candidate's centroids are rebuilt from the TRAINING instructions in data/*.jsonl with that embedder, after
lora_core.strip_template_cues if ",clean" is given. Queries are always embedded as they are. The router is
otherwise unchanged (cosine to centroids, softmax / sparsemax over cos / T).

Selection, fixed before the run, on the VALIDATION split only:
  * temperature: for every embedder and method, T in {0.02, 0.05, 0.1, 0.2, 0.5, 1.0} minimising the mean
    total-variation distance between router weights and the labels, averaged over the two sets (OOD validation
    rows, single and mixed; held-out validation rows), each set weighted equally. Fine-tuning changes the scale
    of the cosine scores, so T = 0.1 cannot simply be carried over. The original embedder gets the same treatment
    (row "orig@T*") next to its fixed T = 0.1 (the existing R1/R2).
  * router: among the --select routers (default: all, including orig), the one with the lowest value of that
    criterion for sparsemax (the server's default method) at its chosen T.
Routing top-1 does not depend on T or on the method. Every router is reported on test with R1/R2 losses at its T*.

Reported on the TEST split: top-1 on OOD single-domain queries (primary; held-out accuracy is inflated by
format cues), held-out top-1, TV on OOD mixed queries, active adapters, R1/R2 reference-answer loss on both sets
with paired bootstrap vs the original router. Also on the 42 short generic queries of eval/bias_queries.json
(none are used for any choice), and OOD single-domain top-1 on all 60 queries for comparison with P1's 0.883.

Outputs (eval/results/): router_ft.json, router_ft.md, router_ft_per_query.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from lora_core import (CENTROIDS_PATH, AdapterMixer, Router, build_centroids, discover_adapters,  # noqa: E402
                       domain_data_files, file_sha256, load_centroids, load_embedder, scores_to_weights)
from p4_common import (compare, load_rows, log, mask, paired_bootstrap, run_losses, smoke_subset,  # noqa: E402
                       summarize, tv, weight_dict)

TEMPS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
METHODS = {"softmax": "R1", "sparsemax": "R2"}
P1_T = 0.1


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", action="append", default=[], metavar="NAME=FOLDER[,clean]")
    ap.add_argument("--select", action="append", default=[], metavar="NAME",
                    help="routers eligible for selection on validation (default: all)")
    ap.add_argument("--out_dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    adapters = discover_adapters()
    D = sorted(set(adapters) & set(load_centroids()))
    rows = load_rows(D)
    bias = json.loads((ROOT / "eval" / "bias_queries.json").read_text(encoding="utf-8"))["queries"]
    if args.smoke:
        rows = smoke_subset(rows)
        args.n_boot = 200
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    G = np.stack([r["gold"] for r in rows])
    gold_top = G.argmax(1)
    single = np.array([r["type"] == "single" for r in rows])
    ood_all_single = [json.loads(l) for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8")]
    ood_all_single = [r for r in ood_all_single if r["type"] == "single"]

    # ---------------- routing for every embedder ----------------
    embedders = {"orig": (None, False)}
    for c in args.candidate:
        name, spec = c.split("=", 1)
        folder, *opts = spec.split(",")
        embedders[name] = (None if folder == "orig" else folder, "clean" in opts)
    R = {}
    for name, (path, clean) in embedders.items():
        t0 = time.time()
        emb = load_embedder(model_name=path)
        if name == "orig":
            cents = load_centroids()
        else:
            cents = build_centroids(emb, domain_data_files(), clean=clean)
        cents = {d: cents[d] for d in D}
        router = Router(cents, embedder=emb)
        _, S = router.similarities([r["prompt"] for r in rows])
        _, SB = router.similarities([q["query"] for q in bias])
        _, S60 = router.similarities([r["query"] for r in ood_all_single])
        tv_rows = {m: {t: np.array([tv(scores_to_weights(S[k], m, t), G[k]) for k in range(len(rows))]) for t in TEMPS}
                   for m in METHODS}
        crit = {m: {t: 0.5 * (tv_rows[m][t][mask(rows, "ood_all", "val")].mean()
                              + tv_rows[m][t][mask(rows, "heldout", "val")].mean()) for t in TEMPS} for m in METHODS}
        T_star = {m: min(TEMPS, key=lambda t: crit[m][t]) for m in METHODS}
        R[name] = dict(path=path, clean=clean, centroids=cents, S=S, SB=SB, S60=S60, tv=tv_rows, crit=crit, T_star=T_star)
        log(f"{name}: T* softmax {T_star['softmax']} (crit {crit['softmax'][T_star['softmax']]:.4f}), "
            f"sparsemax {T_star['sparsemax']} (crit {crit['sparsemax'][T_star['sparsemax']]:.4f}); "
            f"val crit at T=0.1: softmax {crit['softmax'][0.1]:.4f}, sparsemax {crit['sparsemax'][0.1]:.4f} "
            f"({time.time() - t0:.0f}s)")
        sims_sd = S[mask(rows, "ood_all", None)]
        log(f"  {name}: OOD cosine to centroids: mean {sims_sd.mean():.3f}, mean max {sims_sd.max(1).mean():.3f}, "
            f"mean (max - 2nd) {np.mean(np.sort(sims_sd, 1)[:, -1] - np.sort(sims_sd, 1)[:, -2]):.3f}")

    eligible = args.select or list(embedders)
    chosen = min(eligible, key=lambda n: R[n]["crit"]["sparsemax"][R[n]["T_star"]["sparsemax"]])
    log(f"chosen router on validation (among {eligible}): {chosen}")

    # ---------------- router configurations to evaluate ----------------
    configs = {}  # label -> (embedder, method, T)
    for m in METHODS:
        configs[f"{METHODS[m]} orig T=0.1"] = ("orig", m, P1_T)
        for e in embedders:
            configs[f"{METHODS[m]} {e} T*={R[e]['T_star'][m]:g}"] = (e, m, R[e]["T_star"][m])
    seen, uniq = set(), {}
    for lbl, c in configs.items():
        if c not in seen:
            seen.add(c)
            uniq[lbl] = c
    configs = uniq
    label_of = {c: lbl for lbl, c in configs.items()}

    def star(e, m):
        """Label of router e with method m at its own T* (orig at T* = 0.1 is the same row as orig T=0.1)."""
        return label_of[(e, m, R[e]["T_star"][m])]
    W = {lbl: np.stack([scores_to_weights(R[e]["S"][k], m, t) for k in range(len(rows))]) for lbl, (e, m, t) in configs.items()}

    def routing_metrics(e, Wc, split):
        S = R[e]["S"]
        top = S.argmax(1)
        ms, mm, mh = (mask(rows, "ood_single", split), mask(rows, "ood_mixed", split), mask(rows, "heldout", split))
        out = dict(ood_single_top1=float((top[ms] == gold_top[ms]).mean()),
                   heldout_top1=float((top[mh] == gold_top[mh]).mean()),
                   ood_mixed_top1_in_pair=float(np.mean([G[k, top[k]] > 0 for k in np.where(mm)[0]])))
        if Wc is not None:
            for sub, mk in [("ood_mixed", mm), ("ood_single", ms), ("heldout", mh)]:
                out[f"tv_{sub}"] = float(np.mean([tv(Wc[k], G[k]) for k in np.where(mk)[0]]))
                out[f"active_{sub}"] = float((Wc[mk] > 0).sum(1).mean())
        return out

    def per_domain_top1(e, split):
        top = R[e]["S"].argmax(1)
        ms = mask(rows, "ood_single", split)
        return {d: float((top[ms & (gold_top == i)] == i).mean()) for i, d in enumerate(D)
                if (ms & (gold_top == i)).any()}

    def bias_metrics(e):
        top = R[e]["SB"].argmax(1)
        ok = [D[top[k]] == q["domain"] for k, q in enumerate(bias)]
        return dict(correct=int(sum(ok)), n=len(bias),
                    per_domain={d: [int(sum(o for o, q in zip(ok, bias) if q["domain"] == d)),
                                    int(sum(q["domain"] == d for q in bias))] for d in D},
                    misrouted=[dict(query=q["query"], true=q["domain"], top=D[top[k]]) for k, q in enumerate(bias) if not ok[k]])

    def all60(e):
        top = R[e]["S60"].argmax(1)
        gold = [list(r["labels"])[0] for r in ood_all_single]
        return float(np.mean([D[t] == g for t, g in zip(top, gold)]))

    # ---------------- losses ----------------
    log("loading model + adapters ...")
    mixer = AdapterMixer({d: adapters[d] for d in D})
    L = {}
    L["B3"] = run_losses(mixer, rows, lambda k, r: mixer.configure({d: 1 / len(D) for d in D}), "B3", every=100)
    L["B2"] = run_losses(mixer, rows, lambda k, r: mixer.configure(weight_dict(D, G[k])), "B2", every=100)
    for lbl in configs:
        L[lbl] = run_losses(mixer, rows, lambda k, r, lbl=lbl: mixer.configure(weight_dict(D, W[lbl][k])), lbl, every=100)
        log(f"loss {lbl}: " + "  ".join(f"{s} test {L[lbl][mask(rows, s, 'test')].mean():.4f}"
                                        for s in ("heldout", "ood_single", "ood_mixed")))
    mixer.configure(None)

    # ---------------- assemble ----------------
    emb_info = {}
    for n, x in R.items():
        info = None
        if x["path"] and (Path(x["path"]) / "router_training_info.json").exists():
            info = json.loads((Path(x["path"]) / "router_training_info.json").read_text())
        emb_info[n] = dict(path=x["path"], clean_centroids=x["clean"], T_star=x["T_star"], eligible=n in eligible,
                           val_criterion={m: {str(t): float(v) for t, v in c.items()} for m, c in x["crit"].items()},
                           routing_test=routing_metrics(n, None, "test"), routing_val=routing_metrics(n, None, "val"),
                           ood_single_top1_per_domain_test=per_domain_top1(n, "test"),
                           ood_single_top1_all60=all60(n), phrasing_bias=bias_metrics(n), training=info)
    cfg_out = {}
    for lbl, (e, m, t) in configs.items():
        cfg_out[lbl] = dict(embedder=e, method=m, temperature=t, routing_test=routing_metrics(e, W[lbl], "test"),
                            loss_test=summarize(L[lbl], rows, "test", args.n_boot))
    comparisons = {}
    for m in METHODS:
        ref = f"{METHODS[m]} orig T=0.1"
        for lbl, (e, mm, t) in configs.items():
            if mm == m and lbl != ref:
                comparisons[f"{lbl} - {ref}"] = compare(L[lbl], L[ref], rows, "test", args.n_boot)
        comparisons[f"{ref} - B3"] = compare(L[ref], L["B3"], rows, "test", args.n_boot)
        lbl = star(chosen, m)
        if lbl != ref:
            comparisons[f"{lbl} - B3"] = compare(L[lbl], L["B3"], rows, "test", args.n_boot)
        comparisons[f"{lbl} - B2"] = compare(L[lbl], L["B2"], rows, "test", args.n_boot)
    tv_cmp = {}
    mm = mask(rows, "ood_mixed", "test")
    for m in METHODS:
        b = f"{METHODS[m]} orig T=0.1"
        for e in embedders:
            a = star(e, m)
            if a != b:
                tv_cmp[f"{a} - {b}"] = paired_bootstrap([tv(W[a][k], G[k]) for k in np.where(mm)[0]],
                                                        [tv(W[b][k], G[k]) for k in np.where(mm)[0]], args.n_boot)
    result = dict(
        meta=dict(domains=D, temps=TEMPS, chosen=chosen, eligible=eligible, smoke=args.smoke,
                  n_test=dict(ood_single=int(mask(rows, "ood_single", "test").sum()),
                              ood_mixed=int(mask(rows, "ood_mixed", "test").sum()),
                              heldout=int(mask(rows, "heldout", "test").sum())),
                  splits_sha256=file_sha256(ROOT / "eval" / "splits.json"), centroids_sha256=file_sha256(CENTROIDS_PATH)),
        embedders=emb_info, configs=cfg_out, loss_comparisons_test=comparisons, tv_mixed_comparisons_test=tv_cmp,
        reference=dict(B3=summarize(L["B3"], rows, "test", args.n_boot), B2=summarize(L["B2"], rows, "test", args.n_boot)))
    (out / "router_ft.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "router_ft_per_query.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["set", "id", "split", "type", "group"] + [f"sim_{n}_{d}" for n in R for d in D]
                    + [f"w[{lbl}]_{d}" for lbl in configs for d in D] + [f"loss[{s}]" for s in L])
        for k, r in enumerate(rows):
            wr.writerow([r["set"], r["id"], r["split"], r["type"], r["group"]]
                        + [f"{R[n]['S'][k, i]:.4f}" for n in R for i in range(len(D))]
                        + [f"{W[lbl][k, i]:.4f}" for lbl in configs for i in range(len(D))]
                        + [f"{L[s][k]:.5f}" for s in L])
    write_markdown(out / "router_ft.md", result)
    log(f"wrote {out}")


def write_markdown(path, R):
    meta = R["meta"]
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    sig = lambda v: f"{v['mean_diff']:+.3f} {ci(v['ci95'])}{'' if v['significant'] else ' (n.s.)'}"
    n = meta["n_test"]
    md = ["# I5 contrastive router fine-tuning (validation/test split)", "",
          "Generated by `eval/run_router_ft.py`. Embedders: `orig` = all-MiniLM-L6-v2 with `centroids.pkl` (the P1 "
          "router); fine-tuned candidates from `train_router_embedder.py` (training instructions only, "
          "BatchHardTripletLoss), centroids rebuilt from the training instructions with the same embedder; `clean` "
          "= centroids (and, for a fine-tuned embedder, its training data) from instructions with the dataset template "
          "cues removed (`lora_core.strip_template_cues`). Queries are embedded unchanged. "
          f"Eligible for selection: {', '.join(meta['eligible'])}. Chosen on validation: **{meta['chosen']}**. "
          f"Test sizes: OOD single {n['ood_single']}, "
          f"OOD mixed {n['ood_mixed']}, held-out {n['heldout']}.", "",
          "## Routing (embedder only; top-1 does not depend on T or method)", "",
          "| router | OOD single top-1, test | OOD single top-1, all 60 (P1: 0.883) | held-out top-1, test | "
          "OOD mixed: top-1 in labelled pair, test | short generic queries (42) |", "|---|---|---|---|---|---|"]
    for name, e in R["embedders"].items():
        rt = e["routing_test"]
        md.append(f"| {name} | {rt['ood_single_top1']:.3f} | {e['ood_single_top1_all60']:.3f} | {rt['heldout_top1']:.3f} | "
                  f"{rt['ood_mixed_top1_in_pair']:.3f} | {e['phrasing_bias']['correct']}/{e['phrasing_bias']['n']} |")
    md += ["", "Per domain, OOD single top-1 on the test split: " + "; ".join(
        f"{name}: " + ", ".join(f"{d} {v:.2f}" for d, v in e["ood_single_top1_per_domain_test"].items())
        for name, e in R["embedders"].items()), "",
           "Short generic queries per domain (correct/total): " + "; ".join(
        f"{name}: " + ", ".join(f"{d} {v[0]}/{v[1]}" for d, v in e["phrasing_bias"]["per_domain"].items())
        for name, e in R["embedders"].items()), "",
           "Validation criterion (mean TV to labels, OOD and held-out validation rows weighted equally) by T:", "",
           "| router | method | " + " | ".join(f"T={t:g}" for t in meta["temps"]) + " | chosen T |",
           "|---|---|" + "---|" * len(meta["temps"]) + "---|"]
    for name, e in R["embedders"].items():
        for m, c in e["val_criterion"].items():
            md.append(f"| {name} | {m} | " + " | ".join(f"{c[str(t)]:.3f}" for t in meta["temps"]) + f" | {e['T_star'][m]:g} |")
    md += ["", "## Router configurations on the test split", "",
           "| configuration | TV OOD mixed | TV OOD single | active adapters OOD single / mixed / held-out | "
           "loss held-out | loss OOD single | loss OOD mixed |", "|---|---|---|---|---|---|---|"]
    for lbl, c in R["configs"].items():
        rt, lt = c["routing_test"], c["loss_test"]
        md.append(f"| {lbl} | {rt['tv_ood_mixed']:.3f} | {rt['tv_ood_single']:.3f} | {rt['active_ood_single']:.2f} / "
                  f"{rt['active_ood_mixed']:.2f} / {rt['active_heldout']:.2f} | {lt['heldout']['mean']:.3f} | "
                  f"{lt['ood_single']['mean']:.3f} | {lt['ood_mixed']['mean']:.3f} |")
    for s in ("B3", "B2"):
        lt = R["reference"][s]
        md.append(f"| {s} {'uniform' if s == 'B3' else 'oracle'} | - | - | - | {lt['heldout']['mean']:.3f} | "
                  f"{lt['ood_single']['mean']:.3f} | {lt['ood_mixed']['mean']:.3f} |")
    md += ["", "Paired bootstrap on test losses (a - b, 95% CI; negative = a better):", "",
           "| comparison | held-out | OOD single | OOD mixed |", "|---|---|---|---|"]
    for k, v in R["loss_comparisons_test"].items():
        md.append(f"| {k} | {sig(v['heldout'])} | {sig(v['ood_single'])} | {sig(v['ood_mixed'])} |")
    if R["tv_mixed_comparisons_test"]:
        md += ["", "TV on OOD mixed test queries, paired bootstrap: " + "; ".join(
            f"{k}: {sig(v)}" for k, v in R["tv_mixed_comparisons_test"].items())]
    md += ["", "## Short generic queries misrouted", ""]
    for name, e in R["embedders"].items():
        md.append(f"- {name}: " + ("; ".join(f"\"{x['query']}\" ({x['true']} -> {x['top']})"
                                             for x in e["phrasing_bias"]["misrouted"]) or "none"))
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
