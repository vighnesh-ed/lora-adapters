"""I4 layer-aware composition: uniform adapter weights in the lower blocks, router weights in the upper blocks.

    python eval/run_layer_split.py --smoke     # 1 row per group and split, 3 split values (checks the script)
    python eval/run_layer_split.py             # full run, loss only (no generation)

Both evaluation sets, split into validation and test by eval/splits.json. Router v1 as in P1 (original MiniLM,
centroids.pkl, T = 0.1). k below is the number of transformer blocks (of 24) that get uniform weights.

  B0, B2, B3, R1, R2   the existing systems, recomputed here on the same rows (and checked against the stored
                       per-query losses of eval/run_eval.py and eval/run_heldout.py)
  I4-<method>@k        blocks 0..k-1 uniform (1/4 each), blocks k..23 router weights  (the I4 proposal)
  REV-<method>@k       router weights in blocks 0..23-k, uniform in the top k blocks  (control: opposite side)
  GLB-<method>@k       every block gets (1 - k/24) * router + (k/24) * uniform          (control: same amount of
                       uniform weight, no layer structure)
method = softmax (R1 weights) or sparsemax (R2 weights). k = 0 is the router itself, k = 24 is B3 uniform.

Selection rule, fixed before the run, applied on the VALIDATION split only, separately per family and method:
among k in {0, 4, 8, 12, 16, 20, 24} (REV also 2), keep the values whose held-out loss is at most
loss(k=0) + 0.1 * (loss(B3) - loss(k=0)), i.e. that keep at least 90% of the router's held-out advantage over
uniform, and pick the one with the lowest loss on mixed OOD queries. The chosen k is then reported on TEST.

Outputs (eval/results/): layer_split.json, layer_split.md, layer_split_per_query.csv, fig_layer_split.png.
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
from lora_core import (CENTROIDS_PATH, AdapterMixer, Router, discover_adapters, file_sha256,  # noqa: E402
                       load_centroids, scores_to_weights)
from p4_common import (SUBSETS, compare, load_rows, log, mask, run_losses, smoke_subset,  # noqa: E402
                       summarize, weight_dict)

T = 0.1
METHODS = {"softmax": "R1", "sparsemax": "R2"}
KS = [4, 8, 12, 16, 20]
FAMILIES = {"I4": KS, "REV": [2] + KS, "GLB": KS}
FAMILY_LABEL = {"I4": "I4: uniform in the bottom k blocks", "REV": "control: uniform in the top k blocks",
                "GLB": "control: k/24 uniform share in every block"}
BASELINES = ["B0", "B2", "B3", "R1", "R2"]
KEEP_SHARE = 0.9


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    families = FAMILIES
    adapters = discover_adapters()
    centroids = load_centroids()
    D = sorted(set(adapters) & set(centroids))
    rows = load_rows(D)
    if args.smoke:
        rows = smoke_subset(rows)
        families = {f: ks[:3] for f, ks in FAMILIES.items()}
        args.n_boot = 200
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    log(f"domains {D}; rows {len(rows)} (val {sum(r['split'] == 'val' for r in rows)}, "
        f"test {sum(r['split'] == 'test' for r in rows)})")

    router = Router({d: centroids[d] for d in D})
    _, S = router.similarities([r["prompt"] for r in rows])
    uniform = np.full(len(D), 1.0 / len(D))
    RW = {m: np.stack([scores_to_weights(s, m, T) for s in S]) for m in METHODS}
    G = np.stack([r["gold"] for r in rows])

    mixer = AdapterMixer({d: adapters[d] for d in D})
    nL = mixer.n_layers
    log(f"model on {mixer.device}; {nL} blocks; adapters {mixer.adapter_names}")
    U = weight_dict(D, uniform)

    def cfg(system):
        if system == "B0":
            return lambda k, r: mixer.configure(None)
        if system == "B2":
            return lambda k, r: mixer.configure(weight_dict(D, G[k]))
        if system == "B3":
            return lambda k, r: mixer.configure(U)
        if system in ("R1", "R2"):
            m = "softmax" if system == "R1" else "sparsemax"
            return lambda k, r: mixer.configure(weight_dict(D, RW[m][k]))
        fam, rest = system.split("-", 1)
        m, kk = rest.split("@")
        kk = int(kk)
        if fam == "I4":
            return lambda k, r: mixer.configure(weight_dict(D, RW[m][k]), lower_weights=U, split_layer=kk)
        if fam == "REV":
            return lambda k, r: mixer.configure(U, lower_weights=weight_dict(D, RW[m][k]), split_layer=nL - kk)
        if fam == "GLB":
            a = kk / nL
            return lambda k, r: mixer.configure(weight_dict(D, (1 - a) * RW[m][k] + a * uniform))
        raise ValueError(system)

    # plumbing check: a split whose lower and upper weights are equal must give exactly the unsplit loss
    r0 = next(k for k, r in enumerate(rows) if r["set"] == "ood" and r["type"] == "mixed")
    w0 = weight_dict(D, RW["softmax"][r0])
    mixer.configure(w0)
    a = mixer.response_nll(rows[r0]["prompt"], rows[r0]["reference"])[0]
    mixer.configure(w0, lower_weights=w0, split_layer=12)
    b = mixer.response_nll(rows[r0]["prompt"], rows[r0]["reference"])[0]
    mixer.configure(w0, lower_weights=U, split_layer=12)
    c = mixer.response_nll(rows[r0]["prompt"], rows[r0]["reference"])[0]
    log(f"plumbing check on {rows[r0]['id']}: unsplit {a:.5f}, split with equal weights {b:.5f} "
        f"(must be equal), split with uniform below 12 {c:.5f} (should differ)")
    assert abs(a - b) < 1e-6, "split with identical lower/upper weights changed the loss"
    assert abs(a - c) > 1e-6, "split had no effect"

    systems = BASELINES + [f"{f}-{m}@{k}" for f, ks in families.items() for m in METHODS for k in ks]
    L = {}
    t0 = time.time()
    for j, s in enumerate(systems):
        L[s] = run_losses(mixer, rows, cfg(s), s, every=100)
        log(f"[{j + 1}/{len(systems)}] {s:20s} " + "  ".join(
            f"{sub} val {L[s][mask(rows, sub, 'val')].mean():.4f} test {L[s][mask(rows, sub, 'test')].mean():.4f}"
            for sub in ("heldout", "ood_single", "ood_mixed")) + f"  ({time.time() - t0:.0f}s)")
    mixer.configure(None)

    # cross-check the recomputed baselines against the stored per-query losses of the P1 runs
    check = {}
    if not args.smoke:
        stored = {}
        with open(ROOT / "eval" / "results" / "per_query.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                stored[("ood", r["id"])] = r
        with open(ROOT / "eval" / "results" / "heldout_per_query.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                stored[("heldout", r["id"])] = r
        for s in BASELINES:
            diffs = [abs(L[s][k] - float(stored[(r["set"], r["id"])][f"loss_{s}"])) for k, r in enumerate(rows)]
            check[s] = dict(max_abs_diff=float(max(diffs)), mean_abs_diff=float(np.mean(diffs)))
        log(f"recomputed vs stored per-query losses (stored values are rounded to 4 decimals): {check}")

    # curves indexed by k = number of uniform blocks (0 = router everywhere, 24 = uniform everywhere)
    def name(fam, m, k):
        if k == 0:
            return METHODS[m]
        if k == nL:
            return "B3"
        return f"{fam}-{m}@{k}"

    curves = {}
    for fam, ks in families.items():
        for m in METHODS:
            pts = [0] + ks + [nL]
            curves[f"{fam}-{m}"] = {
                split: {sub: [float(L[name(fam, m, k)][mask(rows, sub, split)].mean()) for k in pts]
                        for sub in SUBSETS} | {"k": pts, "systems": [name(fam, m, k) for k in pts]}
                for split in ("val", "test")}

    selection = {}
    for key, c in curves.items():
        v = c["val"]
        h0, hU = v["heldout"][0], v["heldout"][-1]
        limit = h0 + (1 - KEEP_SHARE) * (hU - h0)
        feasible = [i for i, h in enumerate(v["heldout"]) if h <= limit + 1e-12]
        best = min(feasible, key=lambda i: v["ood_mixed"][i])
        chosen = c["val"]["systems"][best]
        router_sys, k = METHODS[key.split("-")[1]], c["val"]["k"][best]
        sel = dict(k=k, system=chosen, heldout_limit_val=limit, feasible_k=[c["val"]["k"][i] for i in feasible],
                   test=dict(summary=summarize(L[chosen], rows, "test", args.n_boot),
                             vs_router=compare(L[chosen], L[router_sys], rows, "test", args.n_boot),
                             vs_uniform=compare(L[chosen], L["B3"], rows, "test", args.n_boot)))
        t = c["test"]
        gap = t["ood_mixed"][0] - t["ood_mixed"][-1]
        sel["test"]["ood_mixed_gap_to_uniform_closed"] = (
            float((t["ood_mixed"][0] - t["ood_mixed"][best]) / gap) if abs(gap) > 1e-9 else None)
        adv = t["heldout"][-1] - t["heldout"][0]
        sel["test"]["heldout_advantage_kept"] = (
            float((t["heldout"][-1] - t["heldout"][best]) / adv) if abs(adv) > 1e-9 else None)
        selection[key] = sel
        log(f"selection {key}: k={k} ({chosen}); feasible {sel['feasible_k']}; test mixed gap closed "
            f"{sel['test']['ood_mixed_gap_to_uniform_closed']}, held-out advantage kept {sel['test']['heldout_advantage_kept']}")

    baselines = {s: dict(test=summarize(L[s], rows, "test", args.n_boot), val=summarize(L[s], rows, "val", args.n_boot))
                 for s in BASELINES}
    base_cmp = {f"{a}-{b}": compare(L[a], L[b], rows, "test", args.n_boot)
                for a, b in [("R1", "B3"), ("R2", "B3"), ("R1", "B2"), ("R2", "B2"), ("R2", "R1"), ("R2", "B0")]}
    result = dict(
        meta=dict(temperature=T, domains=D, n_layers=nL, keep_share=KEEP_SHARE, families=FAMILY_LABEL,
                  n=dict(val={s: int(mask(rows, s, "val").sum()) for s in SUBSETS},
                         test={s: int(mask(rows, s, "test").sum()) for s in SUBSETS}),
                  splits_sha256=file_sha256(ROOT / "eval" / "splits.json"), centroids_sha256=file_sha256(CENTROIDS_PATH),
                  loss="mean token NLL (nats) of the reference answer + EOS given the prompt", smoke=args.smoke),
        plumbing_check=dict(row=rows[r0]["id"], unsplit=a, split_equal_weights=b, split_uniform_below_12=c),
        baseline_recompute_check=check, baselines=baselines, baseline_comparisons_test=base_cmp,
        curves=curves, selection=selection)
    (out / "layer_split.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "layer_split_per_query.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["set", "id", "split", "type", "group"] + [f"loss_{s}" for s in systems])
        for k, r in enumerate(rows):
            wr.writerow([r["set"], r["id"], r["split"], r["type"], r["group"]] + [f"{L[s][k]:.5f}" for s in systems])
    write_markdown(out / "layer_split.md", result)
    plot(out / "fig_layer_split.png", result)
    log(f"wrote {out}")


def write_markdown(path, R):
    meta, n = R["meta"], R["meta"]["n"]
    ci = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"
    md = ["# I4 layer-aware composition (validation/test split)", "",
          "Generated by `eval/run_layer_split.py`. Loss = " + meta["loss"] + "; lower is better. Router v1 "
          f"(original MiniLM, `centroids.pkl`, T = {meta['temperature']}). Settings are chosen on the validation "
          "split; numbers below are on the test split unless marked. Test sizes: "
          f"held-out {n['test']['heldout']}, OOD single {n['test']['ood_single']}, OOD mixed {n['test']['ood_mixed']} "
          f"(validation: {n['val']['heldout']}, {n['val']['ood_single']}, {n['val']['ood_mixed']}).", "",
          "## Existing systems recomputed on the test split", "",
          "| System | in-distribution held-out | OOD single | OOD mixed |", "|---|---|---|---|"]
    for s, x in R["baselines"].items():
        t = x["test"]
        md.append(f"| {s} | {t['heldout']['mean']:.3f} {ci(t['heldout']['ci95'])} | {t['ood_single']['mean']:.3f} "
                  f"{ci(t['ood_single']['ci95'])} | {t['ood_mixed']['mean']:.3f} {ci(t['ood_mixed']['ci95'])} |")
    if R["baseline_recompute_check"]:
        md += ["", "Recomputed per-query losses vs the stored P1 values (stored to 4 decimals): max abs difference "
               + ", ".join(f"{s} {v['max_abs_diff']:.4f}" for s, v in R["baseline_recompute_check"].items()) + "."]
    md += ["", "Paired bootstrap on the test split (a - b, 95% CI; negative = a better):", "",
           "| comparison | held-out | OOD single | OOD mixed |", "|---|---|---|---|"]
    for k, v in R["baseline_comparisons_test"].items():
        md.append(f"| {k} | " + " | ".join(
            f"{v[s]['mean_diff']:+.3f} {ci(v[s]['ci95'])}{'' if v[s]['significant'] else ' (n.s.)'}"
            for s in ("heldout", "ood_single", "ood_mixed")) + " |")
    md += ["", "## Sweep", "",
           "k = number of transformer blocks (of 24) on uniform weights; k = 0 is the router (R1 or R2), k = 24 is B3 "
           "uniform. " + "; ".join(f"**{f}** = {lbl}" for f, lbl in meta["families"].items()) + ".", ""]
    for key, c in R["curves"].items():
        md += [f"**{key}**", "", "| k | held-out val | held-out test | OOD single val | OOD single test | "
               "OOD mixed val | OOD mixed test |", "|---|---|---|---|---|---|---|"]
        for i, k in enumerate(c["val"]["k"]):
            md.append(f"| {k} | " + " | ".join(f"{c[sp][sub][i]:.3f}" for sub in ("heldout", "ood_single", "ood_mixed")
                                               for sp in ("val", "test")) + " |")
        md.append("")
    md += ["## Selected k (validation rule) and its test result", "",
           f"Rule: keep k whose validation held-out loss keeps at least {100 * meta['keep_share']:.0f}% of the router's "
           "advantage over uniform; among those, lowest validation loss on mixed OOD queries.", "",
           "| family | k | test held-out vs router | test OOD single vs router | test OOD mixed vs router | "
           "test OOD mixed vs uniform | mixed gap to uniform closed | held-out advantage kept |",
           "|---|---|---|---|---|---|---|---|"]
    pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    for key, s in R["selection"].items():
        vr, vu = s["test"]["vs_router"], s["test"]["vs_uniform"]
        f = lambda v: f"{v['mean_diff']:+.3f} {ci(v['ci95'])}{'' if v['significant'] else ' (n.s.)'}"
        md.append(f"| {key} | {s['k']} | {f(vr['heldout'])} | {f(vr['ood_single'])} | {f(vr['ood_mixed'])} | "
                  f"{f(vu['ood_mixed'])} | {pct(s['test']['ood_mixed_gap_to_uniform_closed'])} | "
                  f"{pct(s['test']['heldout_advantage_kept'])} |")
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")


def plot(path, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from run_eval import INK, INK2, PALETTE, SURFACE, _style
    _style(plt)
    subs = [("heldout", "In-distribution held-out"), ("ood_single", "OOD single-domain"), ("ood_mixed", "OOD mixed")]
    n = R["meta"]["n"]["test"]
    fams = list(R["meta"]["families"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    for row, m in enumerate(METHODS):
        for col, (sub, title) in enumerate(subs):
            ax = axes[row, col]
            for i, fam in enumerate(fams):
                c = R["curves"][f"{fam}-{m}"]["test"]
                ax.plot(c["k"], c[sub], color=PALETTE[i], linewidth=2, marker="o", markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=R["meta"]["families"][fam], zorder=3)
            sel = R["selection"][f"I4-{m}"]
            ci_ = R["curves"][f"I4-{m}"]["test"]
            j = ci_["k"].index(sel["k"])
            ax.scatter([sel["k"]], [ci_[sub][j]], s=110, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=4)
            ax.set_title(f"{title} (n={n[sub]}), {m}", loc="left")
            if col == 0:
                ax.set_ylabel("test loss, nats/token")
            if row == 1:
                ax.set_xlabel("blocks on uniform weights (0 = router, 24 = uniform)")
            ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("Layer-aware composition: test loss as more blocks get uniform weights (circle = I4 choice on validation)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
