"""Re-test the router's phrasing bias with centroids built from the old vs the new finance data.

    python eval/phrasing_bias.py

Uses eval/bias_queries.json. For each query and each centroid set: cosine similarity to every centroid,
softmax(T=0.1) weights and the top domain. For misrouted queries, the nearest training instruction in the
winning domain and in the correct domain is listed as evidence of *why* the query was pulled there.
Content-free template probes ("What is it?") show which centroid sentence form alone is closest to.
Writes eval/phrasing_bias.json and eval/phrasing_bias.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import DEFAULT_TEMPERATURE, domain_data_files, load_embedder, load_pairs, softmax  # noqa: E402

OUT_JSON = ROOT / "eval" / "phrasing_bias.json"
OUT_MD = ROOT / "eval" / "phrasing_bias.md"


def main():
    spec = json.loads((ROOT / "eval" / "bias_queries.json").read_text(encoding="utf-8"))
    emb = load_embedder(device="cpu")
    files = {d: Path(p) for d, p in domain_data_files(ROOT / "data").items()}
    variants = {"old_finance": dict(files, finance=ROOT / "data/backup/finance_backup.jsonl"), "new_finance": files}

    # embed every training instruction once (normalised), per source file
    instr, E = {}, {}
    for v in variants.values():
        for d, p in v.items():
            key = str(p)
            if key not in E:
                instr[key] = [x["instruction"] for x in load_pairs(p)]
                E[key] = emb.encode(instr[key], batch_size=128, normalize_embeddings=True, show_progress_bar=False)

    stats = {}
    for name, v in variants.items():
        doms = sorted(v)
        C = np.stack([E[str(v[d])].mean(0) for d in doms])
        stats[name] = dict(domains=doms, C=C / np.linalg.norm(C, axis=1, keepdims=True),
                           centroid_norm={d: float(np.linalg.norm(E[str(v[d])].mean(0))) for d in doms},
                           mean_instr_chars={d: float(np.mean([len(s) for s in instr[str(v[d])]])) for d in doms})

    qs = spec["queries"]
    Q = emb.encode([q["query"] for q in qs], normalize_embeddings=True, show_progress_bar=False)
    P = emb.encode(spec["template_probes"], normalize_embeddings=True, show_progress_bar=False)

    results, probes = [], []
    for k, q in enumerate(qs):
        row = dict(query=q["query"], domain=q["domain"], known=q.get("known", False))
        for name, st in stats.items():
            sims = Q[k] @ st["C"].T
            w = softmax(sims, DEFAULT_TEMPERATURE)
            top = st["domains"][int(np.argmax(sims))]
            entry = dict(top=top, correct=top == q["domain"],
                         sims={d: round(float(s), 4) for d, s in zip(st["domains"], sims)},
                         weights={d: round(float(x), 4) for d, x in zip(st["domains"], w)})
            if top != q["domain"]:
                ev = {}
                for d in (top, q["domain"]):
                    key = str(variants[name][d])
                    s = E[key] @ Q[k]
                    j = np.argsort(-s)[:3]
                    ev[d] = [dict(cos=round(float(s[i]), 3), instruction=instr[key][i][:160]) for i in j]
                    ev[d + "_top20_mean_cos"] = round(float(np.sort(s)[-20:].mean()), 4)
                entry["evidence"] = ev
            row[name] = entry
        results.append(row)
    for k, p in enumerate(spec["template_probes"]):
        row = dict(probe=p)
        for name, st in stats.items():
            sims = P[k] @ st["C"].T
            row[name] = dict(top=st["domains"][int(np.argmax(sims))],
                             sims={d: round(float(s), 4) for d, s in zip(st["domains"], sims)})
        probes.append(row)

    def acc(name, dom=None):
        rows = [r for r in results if dom is None or r["domain"] == dom]
        return sum(r[name]["correct"] for r in rows), len(rows)

    summary = {}
    for name in stats:
        summary[name] = dict(
            overall=acc(name),
            per_domain={d: acc(name, d) for d in stats[name]["domains"]},
            misroute_targets={d: sum(1 for r in results if not r[name]["correct"] and r[name]["top"] == d)
                              for d in stats[name]["domains"]},
            template_probe_top={d: sum(1 for p in probes if p[name]["top"] == d) for d in stats[name]["domains"]},
            centroid_norm=stats[name]["centroid_norm"], mean_instr_chars=stats[name]["mean_instr_chars"])
    OUT_JSON.write_text(json.dumps(dict(temperature=DEFAULT_TEMPERATURE, summary=summary, queries=results,
                                        template_probes=probes), indent=2, ensure_ascii=False), encoding="utf-8")

    # markdown report
    L = ["# Router phrasing-bias re-test: old vs new finance centroids", "",
         f"Router v1 (MiniLM cosine to centroids, softmax T={DEFAULT_TEMPERATURE}). Only the finance centroid differs "
         "between the two columns; the other three centroids are identical.", "",
         "| | old finance data | new finance data (FinGPT) |", "|---|---|---|"]
    for lbl, key in [("overall top-1 correct", None)] + [(d, d) for d in stats["new_finance"]["domains"]]:
        a = acc("old_finance", key); b = acc("new_finance", key)
        L.append(f"| {lbl} | {a[0]}/{a[1]} | {b[0]}/{b[1]} |")
    L.append("| misroutes go to | " + ", ".join(f"{d} {n}" for d, n in summary["old_finance"]["misroute_targets"].items() if n)
             + " | " + ", ".join(f"{d} {n}" for d, n in summary["new_finance"]["misroute_targets"].items() if n) + " |")
    L.append("| content-free probes closest to | " + ", ".join(f"{d} {n}" for d, n in summary["old_finance"]["template_probe_top"].items() if n)
             + " | " + ", ".join(f"{d} {n}" for d, n in summary["new_finance"]["template_probe_top"].items() if n) + " |")
    L += ["", "Mean instruction length (chars): " + ", ".join(
        f"{d} {summary['new_finance']['mean_instr_chars'][d]:.0f}" for d in stats["new_finance"]["domains"])
          + f"; old finance {summary['old_finance']['mean_instr_chars']['finance']:.0f}.", "",
          "## Per query (top domain, weight of the correct domain)", "",
          "| query | true | old: top (w_true) | new: top (w_true) |", "|---|---|---|---|"]
    for r in results:
        o, n = r["old_finance"], r["new_finance"]
        mark = lambda e: ("" if e["correct"] else "**") + e["top"] + ("" if e["correct"] else "**")
        L.append(f"| {r['query']}{' (known)' if r['known'] else ''} | {r['domain']} | {mark(o)} ({o['weights'][r['domain']]:.2f}) "
                 f"| {mark(n)} ({n['weights'][r['domain']]:.2f}) |")
    L += ["", "## Content-free template probes (top domain)", "", "| probe | old | new |", "|---|---|---|"]
    for p in probes:
        L.append(f"| {p['probe']} | {p['old_finance']['top']} | {p['new_finance']['top']} |")
    L += ["", "## Evidence for misroutes with the new finance data", ""]
    for r in results:
        n = r["new_finance"]
        if n["correct"]:
            continue
        ev = n["evidence"]
        L.append(f"- **{r['query']}** ({r['domain']} -> {n['top']}): nearest {n['top']} instruction "
                 f"(cos {ev[n['top']][0]['cos']}): \"{ev[n['top']][0]['instruction'][:110]}\"; nearest {r['domain']} "
                 f"instruction (cos {ev[r['domain']][0]['cos']}): \"{ev[r['domain']][0]['instruction'][:110]}\"")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
