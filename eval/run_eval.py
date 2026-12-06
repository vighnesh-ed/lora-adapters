"""P1 evaluation: base, oracle, uniform, router (softmax / sparsemax) and "linear" fusion on eval/eval_set.jsonl.

    python eval/run_eval.py                      # full run (losses, routing, latency, generations)
    python eval/run_eval.py --no_generate        # skip free-text generation (fast)

Systems (all use the same frozen base model and the same four adapters, exact output-space mixing):
  B0  base model, no adapter
  B1  each adapter alone on every query (transfer matrix; supplementary)
  B2  oracle: the author-assigned labels used as weights (single-domain query -> that domain's adapter only)
  B3  uniform: every adapter at 1/n
  R1  router v1: softmax(cos / T)
  R2  router v1 + sparsemax(cos / T)
  B5  PEFT add_weighted_adapter(combination_type="linear") with R1's weights (the old, incorrect fusion)

T = 0.1 is fixed in advance (the documented router setting); it is NOT tuned on this set. A temperature sweep is
reported separately as a sensitivity analysis.

Metrics: routing top-1 accuracy + confusion matrix (single-domain), total-variation distance to the soft labels
and top-1/top-2 agreement (mixed), reference-answer loss (mean token NLL of the reference answer given the
prompt), oracle gap, MRD vs oracle, average active adapters, latency (fixed-length generation), and, if
generation is on, a rule-based format-failure rate. Paired bootstrap 95% CIs on per-query loss differences.

Outputs in eval/results/: results.json, results.md, per_query.csv, generations.jsonl, fig_*.png.
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import (CENTROIDS_PATH, AdapterMixer, Router, discover_adapters, file_sha256,  # noqa: E402
                       load_centroids, scores_to_weights)

MAIN_SYSTEMS = ["B0", "B2", "B3", "R1", "R2", "B5"]
SYSTEM_LABEL = {"B0": "B0 base", "B2": "B2 oracle", "B3": "B3 uniform", "R1": "R1 router softmax",
                "R2": "R2 router sparsemax", "B5": "B5 linear fusion (R1 w)"}
COMPARISONS = [("R1", "B3"), ("R2", "B3"), ("R1", "B2"), ("R2", "B2"), ("R2", "R1"), ("R1", "B0"), ("R2", "B0"),
               ("B5", "R1")]


PROGRESS_EVERY = 15  # queries between progress lines
_T_START = time.time()


def log(msg: str) -> None:
    """Timestamped progress line, flushed immediately (stdout is block-buffered when redirected to a file)."""
    el = time.time() - _T_START
    print(f"[{time.strftime('%H:%M:%S')} +{el / 60:5.1f}m] {msg}", flush=True)


def progress(phase: str, system: str, k: int, n: int, t_sys: float) -> None:
    if (k + 1) % PROGRESS_EVERY == 0 or k + 1 == n:
        log(f"{phase} {system}: {k + 1}/{n} queries ({time.time() - t_sys:.0f}s)")


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------

def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """Mean of (a - b) over queries, 95% percentile CI, and P(bootstrap mean >= 0)."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(mean_diff=float(diff.mean()), ci95=[float(lo), float(hi)], p_ge_0=float((boot >= 0).mean()),
                n=int(len(diff)), significant=bool(hi < 0 or lo > 0))


def bootstrap_mean_ci(x, n_boot=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(v) for v in np.percentile(boot, [2.5, 97.5])]


def tv(w, g):
    return 0.5 * float(np.abs(np.asarray(w) - np.asarray(g)).sum())


def format_failure(text, hit_max):
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    repetitive = len(grams) >= 12 and len(set(grams)) / len(grams) < 0.5
    return dict(empty=len(text.strip()) < 5, repetitive=repetitive,
                prompt_leak="### Instruction" in text or "### Response" in text, hit_max_tokens=bool(hit_max))


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------

def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default=str(ROOT / "eval" / "eval_set.jsonl"))
    ap.add_argument("--centroids", default=str(CENTROIDS_PATH))
    ap.add_argument("--out_dir", default=str(ROOT / "eval" / "results"))
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--sweep", type=float, nargs="*", default=[0.02, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--no_generate", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--latency_queries", type=int, default=21)
    ap.add_argument("--latency_tokens", type=int, default=64)
    ap.add_argument("--smoke", action="store_true", help="tiny run (2 queries per group) to test the script")
    ap.add_argument("--replot", action="store_true",
                    help="rebuild results.md and the figures from results.json + per_query.csv (no model needed)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        replot(out)
        return
    T = args.temperature

    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    if args.smoke:
        keep, seen = [], {}
        for r in rows:
            g = r["pair"] or list(r["labels"])[0]
            if seen.get(g, 0) < 2:
                keep.append(r); seen[g] = seen.get(g, 0) + 1
        rows = keep
        args.n_boot, args.latency_queries, args.latency_tokens, args.max_new_tokens = 200, 3, 8, 16
        args.sweep = [0.05, 0.1]
        out = out / "smoke"; out.mkdir(parents=True, exist_ok=True)
    adapters = discover_adapters()
    centroids = load_centroids(args.centroids)
    D = sorted(set(adapters) & set(centroids))
    if set(D) != set(adapters) or set(D) != set(centroids):
        log(f"warning: adapters {sorted(adapters)} vs centroids {sorted(centroids)}; evaluating over {D}")
    di = {d: i for i, d in enumerate(D)}
    log(f"domains: {D}  queries: {len(rows)}  T={T}")

    router = Router({d: centroids[d] for d in D})
    _, S = router.similarities([r["query"] for r in rows])
    G = np.zeros((len(rows), len(D)))
    for k, r in enumerate(rows):
        for d, w in r["labels"].items():
            G[k, di[d]] = w

    def weights_for(system, k, temp=T):
        if system == "B0":
            return None
        if system.startswith("B1:"):
            w = np.zeros(len(D)); w[di[system[3:]]] = 1.0; return w
        if system == "B2":
            return G[k]
        if system == "B3":
            return scores_to_weights(S[k], "uniform")
        if system in ("R1", "B5"):
            return scores_to_weights(S[k], "softmax", temp)
        if system == "R2":
            return scores_to_weights(S[k], "sparsemax", temp)
        raise ValueError(system)

    W = {s: np.stack([weights_for(s, k) for k in range(len(rows))]) for s in ["B2", "B3", "R1", "R2"]}

    log("loading model + adapters ...")
    mixer = AdapterMixer({d: adapters[d] for d in D})
    dev = torch.cuda.get_device_name(0) if mixer.device.startswith("cuda") else "CPU"
    log(f"model on {mixer.device} ({dev}), dtype {next(mixer.base.parameters()).dtype}, adapters {mixer.adapter_names}")

    def configure(system, w):
        if w is None:
            return mixer.configure(None)
        wd = {d: float(w[i]) for i, d in enumerate(D)}
        return mixer.configure_linear_fusion(wd) if system == "B5" else mixer.configure(wd)

    # -------- reference-answer loss --------------------------------------------------------------
    loss_systems = MAIN_SYSTEMS + [f"B1:{d}" for d in D]
    sweep_systems = [(f"{m}@T={t:g}", m, t) for t in args.sweep if t != T for m in ("R1", "R2")]
    L = {}
    t0 = time.time()
    is_single = np.array([r["type"] == "single" for r in rows])
    log(f"phase 1/4: reference-answer loss, {len(loss_systems)} systems + {len(sweep_systems)} sweep settings")
    for s in loss_systems:
        vals, t_sys = [], time.time()
        for k, r in enumerate(rows):
            configure(s, weights_for(s, k))
            nll, n = mixer.response_nll(r["query"], r["reference"])
            vals.append(nll / n)
            progress("loss", s, k, len(rows), t_sys)
        L[s] = np.array(vals)
        log(f"loss {s:18s} single {L[s][is_single].mean():.4f}  mixed {L[s][~is_single].mean():.4f}")
    sweep_W = {}
    for name, m, t in sweep_systems:
        vals, ws, t_sys = [], [], time.time()
        for k, r in enumerate(rows):
            w = weights_for(m, k, t)
            ws.append(w)
            configure(m, w)
            nll, n = mixer.response_nll(r["query"], r["reference"])
            vals.append(nll / n)
        L[name], sweep_W[name] = np.array(vals), np.stack(ws)
        log(f"loss {name:18s} single {L[name][is_single].mean():.4f}  mixed {L[name][~is_single].mean():.4f}"
            f" ({time.time() - t_sys:.0f}s)")
    mixer.configure(None)
    log(f"losses done in {time.time() - t0:.0f}s")

    single = np.array([r["type"] == "single" for r in rows])
    mixed = ~single
    true_dom = [list(r["labels"])[0] if r["type"] == "single" else None for r in rows]
    pairs = sorted({r["pair"] for r in rows if r["pair"]})

    # -------- routing metrics -------------------------------------------------------------------
    top = S.argmax(1)
    routing = {}
    conf = np.zeros((len(D), len(D)), int)
    for k in np.where(single)[0]:
        conf[di[true_dom[k]], top[k]] += 1
    routing["single_top1_accuracy"] = float(np.trace(conf) / conf.sum())
    routing["single_top1_per_domain"] = {d: float(conf[i, i] / conf[i].sum()) for i, d in enumerate(D)}
    routing["confusion_rows_true_cols_pred"] = {"domains": D, "matrix": conf.tolist()}
    mk = np.where(mixed)[0]
    in_support = [G[k, top[k]] > 0 for k in mk]
    dominant = [k for k in mk if G[k].max() > 0.5]
    top2 = [set(np.argsort(-S[k])[:2]) == set(np.where(G[k] > 0)[0]) for k in mk]
    routing["mixed_top1_in_gold_pair"] = float(np.mean(in_support))
    routing["mixed_top1_equals_gold_dominant_(0.7/0.3 only)"] = float(np.mean([top[k] == G[k].argmax() for k in dominant]))
    routing["mixed_top2_equals_gold_pair"] = float(np.mean(top2))
    routing["mixed_top1_in_gold_pair_per_pair"] = {
        p: float(np.mean([G[k, top[k]] > 0 for k in mk if rows[k]["pair"] == p])) for p in pairs}
    routing["tv_to_labels"] = {}
    for s in ["B2", "B3", "R1", "R2"]:
        routing["tv_to_labels"][s] = dict(
            mixed=float(np.mean([tv(W[s][k], G[k]) for k in mk])),
            mixed_ci95=bootstrap_mean_ci([tv(W[s][k], G[k]) for k in mk], args.n_boot),
            single=float(np.mean([tv(W[s][k], G[k]) for k in np.where(single)[0]])),
            per_pair={p: float(np.mean([tv(W[s][k], G[k]) for k in mk if rows[k]["pair"] == p])) for p in pairs})
    routing["tv_paired_bootstrap_mixed"] = {
        f"{a}-{b}": paired_bootstrap([tv(W[a][k], G[k]) for k in mk], [tv(W[b][k], G[k]) for k in mk], args.n_boot)
        for a, b in [("R1", "B3"), ("R2", "B3"), ("R2", "R1")]}
    active = {}
    for s in ["B0", "B2", "B3", "R1", "R2", "B5"]:
        n_act = np.array([0 if s == "B0" else int((weights_for(s, k) > 0).sum()) for k in range(len(rows))])
        if s == "B5":
            n_act = np.ones(len(rows), int)  # one fused adapter
        active[s] = dict(single=float(n_act[single].mean()), mixed=float(n_act[mixed].mean()),
                         all=float(n_act.mean()))
    routing["avg_active_adapters"] = active
    routing["r2_active_distribution"] = {
        "single": np.bincount((W["R2"][single] > 0).sum(1), minlength=len(D) + 1).tolist(),
        "mixed": np.bincount((W["R2"][mixed] > 0).sum(1), minlength=len(D) + 1).tolist()}

    # -------- quality metrics -------------------------------------------------------------------
    quality = {}
    for s in loss_systems + [x[0] for x in sweep_systems]:
        q = dict(single=float(L[s][single].mean()), mixed=float(L[s][mixed].mean()), all=float(L[s].mean()),
                 single_ci95=bootstrap_mean_ci(L[s][single], args.n_boot),
                 mixed_ci95=bootstrap_mean_ci(L[s][mixed], args.n_boot))
        q["per_domain"] = {d: float(L[s][[t == d for t in true_dom]].mean()) for d in D}
        q["per_pair"] = {p: float(L[s][[r["pair"] == p for r in rows]].mean()) for p in pairs}
        quality[s] = q
    base_d = quality["B0"]["per_domain"]; orc_d = quality["B2"]["per_domain"]
    for s in quality:
        sd = quality[s]["per_domain"]
        quality[s]["oracle_gap_recovered"] = {
            d: (base_d[d] - sd[d]) / (base_d[d] - orc_d[d]) if abs(base_d[d] - orc_d[d]) > 1e-9 else None for d in D}
        bo, ob, sy = quality["B0"]["single"], quality["B2"]["single"], quality[s]["single"]
        quality[s]["oracle_gap_recovered_overall"] = (bo - sy) / (bo - ob) if abs(bo - ob) > 1e-9 else None
        quality[s]["mrd_vs_oracle"] = float(np.mean([(orc_d[d] - sd[d]) / orc_d[d] for d in D]))
    best_single = np.min(np.stack([L[f"B1:{d}"] for d in D]), axis=0)
    quality["best_single_adapter_in_hindsight"] = dict(single=float(best_single[single].mean()),
                                                       mixed=float(best_single[mixed].mean()))
    transfer = {d_true: {d_ad: float(L[f"B1:{d_ad}"][[t == d_true for t in true_dom]].mean()) for d_ad in D}
                for d_true in D}
    for p in pairs:
        transfer[p] = {d_ad: float(L[f"B1:{d_ad}"][[r["pair"] == p for r in rows]].mean()) for d_ad in D}

    significance = {}
    for subset, mask in [("single", single), ("mixed", mixed), ("all", np.ones(len(rows), bool))]:
        significance[subset] = {f"{a}-{b}": paired_bootstrap(L[a][mask], L[b][mask], args.n_boot) for a, b in COMPARISONS}
    for p in pairs:
        mask = np.array([r["pair"] == p for r in rows])
        significance[p] = {f"{a}-{b}": paired_bootstrap(L[a][mask], L[b][mask], args.n_boot)
                           for a, b in [("R1", "B3"), ("R2", "B3"), ("R2", "B2"), ("R2", "R1")]}

    sweep = {}
    for t in sorted(set(args.sweep) | {T}):
        for m in ("R1", "R2"):
            name = m if t == T else f"{m}@T={t:g}"
            Wm = W[m] if t == T else sweep_W[name]
            sweep[f"{m}@T={t:g}"] = dict(
                loss_single=float(L[name][single].mean()), loss_mixed=float(L[name][mixed].mean()),
                tv_mixed=float(np.mean([tv(Wm[k], G[k]) for k in mk])),
                active_single=float((Wm[single] > 0).sum(1).mean()), active_mixed=float((Wm[mixed] > 0).sum(1).mean()))

    # -------- latency (fixed-length generation) -------------------------------------------------
    K = args.latency_tokens
    lat_idx = list(np.linspace(0, len(rows) - 1, args.latency_queries).round().astype(int))
    latency = {}
    recs = {s: [] for s in MAIN_SYSTEMS}
    rng = np.random.default_rng(0)
    log(f"phase 2/4: latency, {len(lat_idx)} queries x {len(MAIN_SYSTEMS)} systems x {K} tokens (+ warm-up)")
    for _ in range(3):  # warm-up: GPU clocks, kernels, embedder
        for s in MAIN_SYSTEMS:
            configure(s, weights_for(s, 0)); mixer.generate(rows[0]["query"], max_new_tokens=K, min_new_tokens=K)
    # systems are interleaved per query (in random order) so that clock/thermal drift hits all of them equally
    t_lat = time.time()
    for j, k in enumerate(lat_idx):
        q = rows[k]["query"]
        for s in rng.permutation(MAIN_SYSTEMS):
            mixer._sync(); t_a = time.perf_counter()
            if s in ("R1", "R2", "B5"):
                router.route(q, method="softmax" if s != "R2" else "sparsemax", temperature=T)
            t_b = time.perf_counter()
            configure(s, weights_for(s, k))
            mixer._sync(); t_c = time.perf_counter()
            g = mixer.generate(q, max_new_tokens=K, min_new_tokens=K)
            recs[s].append(dict(route_ms=(t_b - t_a) * 1e3, configure_ms=(t_c - t_b) * 1e3,
                                gen_ms=g["gen_seconds"] * 1e3, ms_per_token=g["gen_seconds"] * 1e3 / g["n_new_tokens"]))
        if (j + 1) % 5 == 0 or j + 1 == len(lat_idx):
            log(f"latency: {j + 1}/{len(lat_idx)} queries ({time.time() - t_lat:.0f}s)")
    for s in MAIN_SYSTEMS:
        latency[s] = {key: float(np.median([r[key] for r in recs[s]])) for key in recs[s][0]}
        latency[s]["total_ms_median"] = float(np.median([r["route_ms"] + r["configure_ms"] + r["gen_ms"] for r in recs[s]]))
        log(f"latency {s}: {latency[s]['ms_per_token']:.1f} ms/token, configure {latency[s]['configure_ms']:.1f} ms, "
            f"routing {latency[s]['route_ms']:.1f} ms")
    latency["_setup"] = dict(queries=len(lat_idx), new_tokens=K, statistic="median",
                             device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor())

    # -------- generations + format failures -----------------------------------------------------
    gens, fmt = [], {}
    if not args.no_generate:
        t0 = time.time()
        log(f"phase 3/4: generation, {len(MAIN_SYSTEMS)} systems x {len(rows)} queries, max {args.max_new_tokens} tokens")
        for s in MAIN_SYSTEMS:
            fails, t_sys = [], time.time()
            for k, r in enumerate(rows):
                configure(s, weights_for(s, k))
                g = mixer.generate(r["query"], max_new_tokens=args.max_new_tokens)
                ff = format_failure(g["text"], g["hit_max_tokens"])
                fails.append(ff)
                gens.append(dict(id=r["id"], system=s, text=g["text"], new_tokens=g["n_new_tokens"],
                                 ms_per_token=g["gen_seconds"] * 1e3 / max(1, g["n_new_tokens"]), **ff))
                progress("generate", s, k, len(rows), t_sys)
            fmt[s] = {key: float(np.mean([f[key] for f in fails])) for key in fails[0]}
            fmt[s]["any_failure_excl_max_tokens"] = float(np.mean([f["empty"] or f["repetitive"] or f["prompt_leak"]
                                                                   for f in fails]))
            log(f"generated {s} ({time.time() - t_sys:.0f}s, total {time.time() - t0:.0f}s): {fmt[s]}")
        with open(out / "generations.jsonl", "w", encoding="utf-8") as f:
            for g in gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    mixer.configure(None)

    # -------- save --------------------------------------------------------------------------------
    def info(d):
        p = adapters[d] / "training_info.json"
        return json.loads(p.read_text())["seed"] if p.exists() else None

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip()
    except Exception:
        commit = None
    meta = dict(n_queries=len(rows), n_single=int(single.sum()), n_mixed=int(mixed.sum()), domains=D, temperature=T,
                eval_sha256=file_sha256(args.eval), centroids_sha256=file_sha256(args.centroids),
                adapter_seeds={d: info(d) for d in D}, git_head=commit, torch=torch.__version__,
                device=latency["_setup"]["device"], n_boot=args.n_boot, generation="greedy (do_sample=False)",
                loss="mean token NLL (nats) of reference answer + EOS given the prompt")
    result = dict(meta=meta, routing=routing, quality=quality, transfer_matrix=transfer, significance=significance,
                  temperature_sensitivity=sweep, latency=latency, format_failures=fmt)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "type", "pair", "query", "gold"] + [f"sim_{d}" for d in D] + [f"R1_w_{d}" for d in D]
                    + [f"R2_w_{d}" for d in D] + [f"loss_{s}" for s in loss_systems])
        for k, r in enumerate(rows):
            wr.writerow([r["id"], r["type"], r["pair"] or "", r["query"], json.dumps(r["labels"])]
                        + [f"{x:.4f}" for x in S[k]] + [f"{x:.4f}" for x in W["R1"][k]] + [f"{x:.4f}" for x in W["R2"][k]]
                        + [f"{L[s][k]:.4f}" for s in loss_systems])
    write_markdown(out, result, D, pairs)
    make_figures(out, result, L, S, G, W, rows, D, single, mixed, pairs)
    log(f"phase 4/4 done: wrote {out}")


# ------------------------------------------------------------------------------------------------
# reporting
# ------------------------------------------------------------------------------------------------

def replot(out):
    """Regenerate results.md and the figures from a finished run's results.json and per_query.csv."""
    R = json.loads((out / "results.json").read_text(encoding="utf-8"))
    with open(out / "per_query.csv", encoding="utf-8") as f:
        pq = list(csv.DictReader(f))
    D = R["routing"]["confusion_rows_true_cols_pred"]["domains"]
    rows = [dict(id=r["id"], type=r["type"], pair=r["pair"] or None) for r in pq]
    G = np.zeros((len(pq), len(D)))
    labels = {json.loads(l)["id"]: json.loads(l)["labels"] for l in open(ROOT / "eval" / "eval_set.jsonl", encoding="utf-8")}
    for k, r in enumerate(pq):
        for d, w in labels[r["id"]].items():
            G[k, D.index(d)] = w
    W = {s: np.array([[float(r[f"{s}_w_{d}"]) for d in D] for r in pq]) for s in ["R1", "R2"]}
    single = np.array([r["type"] == "single" for r in pq])
    pairs = sorted({r["pair"] for r in rows if r["pair"]})
    write_markdown(out, R, D, pairs)
    make_figures(out, R, None, None, G, W, rows, D, single, ~single, pairs)
    log(f"rebuilt results.md and figures in {out}")


def write_markdown(out, R, D, pairs):
    q, rt, sig, lat, fmt, meta = R["quality"], R["routing"], R["significance"], R["latency"], R["format_failures"], R["meta"]
    f2 = lambda x: "-" if x is None else f"{x:.3f}"
    pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    L = ["# P1 evaluation results", "",
         f"{meta['n_queries']} queries ({meta['n_single']} single-domain, {meta['n_mixed']} mixed). Domains: {', '.join(D)}. "
         f"Router temperature T={meta['temperature']} (fixed in advance, not tuned on this set). Loss = {meta['loss']}; "
         "lower is better. Greedy decoding. Generated by `eval/run_eval.py`.", "",
         "## Reference-answer loss", "",
         "| System | single (95% CI) | " + " | ".join(D) + " | mixed (95% CI) | " + " | ".join(pairs) + " | oracle gap recovered | MRD vs oracle |",
         "|---|---|" + "---|" * len(D) + "---|" + "---|" * len(pairs) + "---|---|"]
    for s in MAIN_SYSTEMS:
        x = q[s]
        L.append(f"| {SYSTEM_LABEL[s]} | {x['single']:.3f} ({x['single_ci95'][0]:.3f}-{x['single_ci95'][1]:.3f}) | "
                 + " | ".join(f"{x['per_domain'][d]:.3f}" for d in D)
                 + f" | {x['mixed']:.3f} ({x['mixed_ci95'][0]:.3f}-{x['mixed_ci95'][1]:.3f}) | "
                 + " | ".join(f"{x['per_pair'][p]:.3f}" for p in pairs)
                 + f" | {pct(x['oracle_gap_recovered_overall'])} | {100 * x['mrd_vs_oracle']:+.1f}% |")
    bs = q["best_single_adapter_in_hindsight"]
    L += ["", f"Best single adapter per query in hindsight (uses the reference answer; not a deployable system): "
              f"single {bs['single']:.3f}, mixed {bs['mixed']:.3f}.",
          "Oracle gap recovered = (base - system) / (base - oracle) on single-domain loss. MRD vs oracle = mean over "
          "domains of (oracle - system) / oracle; positive means lower loss than the oracle.", "",
          "## Paired bootstrap on per-query loss differences (a - b; negative = a better)", "",
          "| comparison | subset | mean diff | 95% CI | significant |", "|---|---|---|---|---|"]
    for subset in ["single", "mixed", "all"] + pairs:
        for k, v in sig[subset].items():
            L.append(f"| {k} | {subset} | {v['mean_diff']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                     f"{'yes' if v['significant'] else 'no'} |")
    L += ["", "## Routing", "",
          f"- Single-domain top-1 accuracy: **{rt['single_top1_accuracy']:.3f}** ("
          + ", ".join(f"{d} {v:.2f}" for d, v in rt["single_top1_per_domain"].items()) + "). Softmax and sparsemax share the argmax.",
          f"- Mixed: top-1 inside the gold pair {rt['mixed_top1_in_gold_pair']:.3f} ("
          + ", ".join(f"{p} {v:.2f}" for p, v in rt["mixed_top1_in_gold_pair_per_pair"].items())
          + f"); top-1 = gold dominant domain (0.7/0.3 queries) {rt['mixed_top1_equals_gold_dominant_(0.7/0.3 only)']:.3f}; "
            f"top-2 = gold pair {rt['mixed_top2_equals_gold_pair']:.3f}.", "",
          "| System | TV to labels, mixed (95% CI) | TV single | avg active adapters single / mixed |", "|---|---|---|---|"]
    for s in ["B2", "B3", "R1", "R2"]:
        t = rt["tv_to_labels"][s]; a = rt["avg_active_adapters"][s]
        L.append(f"| {SYSTEM_LABEL[s]} | {t['mixed']:.3f} ({t['mixed_ci95'][0]:.3f}-{t['mixed_ci95'][1]:.3f}) | "
                 f"{t['single']:.3f} | {a['single']:.2f} / {a['mixed']:.2f} |")
    L += ["", "TV paired bootstrap (mixed): " + "; ".join(
        f"{k} {v['mean_diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in rt["tv_paired_bootstrap_mixed"].items()),
          "", f"R2 number of active adapters (count of queries with 0/1/2/3/4 active): single {rt['r2_active_distribution']['single']}, "
              f"mixed {rt['r2_active_distribution']['mixed']}.", "",
          "Confusion matrix (rows = true domain, columns = router top-1): " + str(rt["confusion_rows_true_cols_pred"]), "",
          "## Cost", "",
          f"Median over {lat['_setup']['queries']} queries, {lat['_setup']['new_tokens']} generated tokens each, {lat['_setup']['device']}.", "",
          "| System | routing ms | configure ms | ms / token | total ms | format failures (excl. length) | hit max tokens |",
          "|---|---|---|---|---|---|---|"]
    for s in MAIN_SYSTEMS:
        x = lat[s]; ff = fmt.get(s, {})
        L.append(f"| {SYSTEM_LABEL[s]} | {x['route_ms']:.1f} | {x['configure_ms']:.1f} | {x['ms_per_token']:.1f} | "
                 f"{x['total_ms_median']:.0f} | {pct(ff.get('any_failure_excl_max_tokens'))} | {pct(ff.get('hit_max_tokens'))} |")
    L += ["", "## Temperature sensitivity (not used to choose T)", "",
          "| setting | loss single | loss mixed | TV mixed | active single / mixed |", "|---|---|---|---|---|"]
    for k, v in R["temperature_sensitivity"].items():
        L.append(f"| {k} | {v['loss_single']:.3f} | {v['loss_mixed']:.3f} | {v['tv_mixed']:.3f} | "
                 f"{v['active_single']:.2f} / {v['active_mixed']:.2f} |")
    L += ["", "## Transfer matrix: each adapter alone (rows = query set, columns = adapter)", "",
          "| queries | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for k, v in R["transfer_matrix"].items():
        L.append(f"| {k} | " + " | ".join(f"{v[d]:.3f}" for d in D) + " |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference categorical slots 1-4 (light)
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _style(plt):
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True})


def make_figures(out, R, L, S, G, W, rows, D, single, mixed, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    q = R["quality"]

    # 1. loss by system with CIs, single vs mixed (small multiples, shared x)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    systems = MAIN_SYSTEMS[::-1]
    for ax, subset, title in [(axes[0], "single", f"Single-domain queries (n={int(single.sum())})"), (axes[1], "mixed", f"Mixed queries (n={int(mixed.sum())})")]:
        means = [q[s][subset] for s in systems]
        ci = np.array([q[s][subset + "_ci95"] for s in systems])
        y = np.arange(len(systems))
        ax.barh(y, means, height=0.55, color=PALETTE[0], edgecolor=SURFACE, linewidth=2)
        ax.errorbar(means, y, xerr=[np.array(means) - ci[:, 0], ci[:, 1] - np.array(means)], fmt="none",
                    ecolor=INK, elinewidth=1.2, capsize=3)
        for yi, m in zip(y, means):
            ax.text(ci[yi, 1] + 0.01, yi, f"{m:.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [SYSTEM_LABEL[s] for s in systems])
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        lo = min(ci[:, 0].min() for _ in [0]) - 0.1
        ax.set_xlim(max(0, lo), ci[:, 1].max() + 0.15)
        ax.set_xlabel("reference-answer loss, nats/token (lower is better)")
    fig.suptitle("Reference-answer loss by system, mean with 95% bootstrap CI", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_loss_by_system.png", dpi=160)
    plt.close(fig)

    # 2. mixed queries: router weight on the pair's first domain vs the label
    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, p in zip(np.atleast_1d(axes), pairs):
        a, b = p.split("+")
        idx = [k for k, r in enumerate(rows) if r["pair"] == p]
        gold = np.array([G[k, D.index(a)] for k in idx])
        for j, (s, mk) in enumerate([("R1", "o"), ("R2", "s")]):
            wa = np.array([W[s][k, D.index(a)] for k in idx])
            jitter = rng.uniform(-0.025, 0.025, len(idx)) + (j - 0.5) * 0.05
            ax.scatter(gold + jitter, wa, s=34, marker=mk, color=PALETTE[j], edgecolor=SURFACE, linewidth=1.5,
                       label=SYSTEM_LABEL[s], zorder=3)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--", zorder=2)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0.3, 0.5, 0.7])
        ax.set_title(p, loc="left")
        ax.set_xlabel(f"label weight on {a}")
    np.atleast_1d(axes)[0].set_ylabel("router weight on first domain")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.suptitle("Mixed queries: router weight vs author label (dashed = perfect agreement)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout()
    fig.savefig(out / "fig_mixed_weights_vs_labels.png", dpi=160)
    plt.close(fig)

    # 3. routing confusion matrix (single-domain)
    conf = np.array(R["routing"]["confusion_rows_true_cols_pred"]["matrix"])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(conf, cmap=cmap, vmin=0, vmax=conf.max())
    for i in range(len(D)):
        for j in range(len(D)):
            ax.text(j, i, str(conf[i, j]), ha="center", va="center", fontsize=11,
                    color=SURFACE if conf[i, j] > conf.max() * 0.55 else INK)
    ax.set_xticks(range(len(D)), D, rotation=20)
    ax.set_yticks(range(len(D)), D)
    ax.set_xlabel("router top-1"); ax.set_ylabel("true domain")
    ax.grid(False)
    ax.set_title(f"Routing on single-domain queries\n(top-1 accuracy {R['routing']['single_top1_accuracy']:.2f}, n={int(conf.sum())})")
    fig.tight_layout()
    fig.savefig(out / "fig_routing_confusion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
