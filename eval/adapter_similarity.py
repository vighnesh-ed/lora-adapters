"""Per-layer similarity between the domain adapters (IDEAS.md I4, step 1). Reads the saved adapter weights only;
no model or GPU is needed.

    python eval/adapter_similarity.py

For every LoRA module (layer x {q_proj, v_proj}) and every pair of adapters:
  dW_cos      cosine similarity of the full updates dW = B @ A (flattened). 0 = unrelated, 1 = same direction.
  A_subspace  overlap of the row spaces of the two A matrices: ||Q_a^T Q_b||_F^2 / r, 1 = same subspace,
              about r/d_in for random subspaces. Meaningful here because the adapters were initialised
              independently (PROJECT_PLAN.md, seed check of Dec 6).
  B_subspace  the same for the column spaces of B (output side); about r/d_out for random subspaces.
Per adapter and module, ||dW||_F * alpha/r (the size of the update the adapter actually applies) is also saved.

Writes eval/results/adapter_similarity.csv, adapter_similarity.json and fig_adapter_similarity.png.
"""
import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from lora_core import discover_adapters  # noqa: E402
from run_eval import GRID, INK, INK2, PALETTE, SURFACE, _style  # noqa: E402

KEY_RE = re.compile(r"layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.weight$")


def load_lora(path: Path) -> tuple[dict, float]:
    cfg = json.loads((path / "adapter_config.json").read_text())
    W = {}
    for k, v in load_file(str(path / "adapter_model.safetensors")).items():
        m = KEY_RE.search(k)
        if m:
            W.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v.double()
    return W, cfg["lora_alpha"] / cfg["r"]


def orth(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.qr(x).Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    adapters = discover_adapters()
    names = sorted(adapters)
    lora = {a: load_lora(p) for a, p in adapters.items()}
    keys = sorted(lora[names[0]][0])
    rows, norms = [], []
    for layer, mod in keys:
        dW, QA, QB = {}, {}, {}
        for a in names:
            W, s = lora[a]
            A, B = W[(layer, mod)]["A"], W[(layer, mod)]["B"]
            dW[a] = B @ A
            QA[a], QB[a] = orth(A.T), orth(B)
            norms.append(dict(layer=layer, module=mod, adapter=a, dW_fro_scaled=float(s * dW[a].norm())))
        r, d_out, d_in = QA[names[0]].shape[1], dW[names[0]].shape[0], dW[names[0]].shape[1]
        for a, b in itertools.combinations(names, 2):
            rows.append(dict(
                layer=layer, module=mod, pair=f"{a}-{b}",
                dW_cos=float(torch.nn.functional.cosine_similarity(dW[a].flatten(), dW[b].flatten(), dim=0)),
                A_subspace=float((QA[a].T @ QA[b]).pow(2).sum() / r),
                B_subspace=float((QB[a].T @ QB[b]).pow(2).sum() / r),
                A_random=r / d_in, B_random=r / d_out))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "adapter_similarity.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    layers = sorted({r["layer"] for r in rows})
    mods = sorted({r["module"] for r in rows})

    def per_layer(metric, mod=None, stat=np.mean):
        return [float(stat([r[metric] for r in rows if r["layer"] == l and (mod is None or r["module"] == mod)]))
                for l in layers]

    norm_layer = {m: [float(np.mean([n["dW_fro_scaled"] for n in norms if n["layer"] == l and n["module"] == m]))
                      for l in layers] for m in mods}
    summary = dict(
        adapters=names, layers=layers, modules=mods,
        per_layer={m: dict(dW_cos=per_layer("dW_cos", m), dW_cos_min=per_layer("dW_cos", m, np.min),
                           dW_cos_max=per_layer("dW_cos", m, np.max), A_subspace=per_layer("A_subspace", m),
                           B_subspace=per_layer("B_subspace", m), dW_fro_scaled=norm_layer[m],
                           A_random=rows[[r["module"] for r in rows].index(m)]["A_random"],
                           B_random=rows[[r["module"] for r in rows].index(m)]["B_random"]) for m in mods},
        per_layer_all=dict(dW_cos=per_layer("dW_cos"), A_subspace=per_layer("A_subspace")),
        per_pair={p: dict(dW_cos=float(np.mean([r["dW_cos"] for r in rows if r["pair"] == p])),
                          A_subspace=float(np.mean([r["A_subspace"] for r in rows if r["pair"] == p])))
                  for p in sorted({r["pair"] for r in rows})},
        thirds={f"layers {a}-{b - 1}": dict(
            dW_cos=float(np.mean([r["dW_cos"] for r in rows if a <= r["layer"] < b])),
            A_subspace=float(np.mean([r["A_subspace"] for r in rows if a <= r["layer"] < b])))
            for a, b in [(0, 8), (8, 16), (16, 24)]},
    )
    (out / "adapter_similarity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(out / "fig_adapter_similarity.png", summary)
    for k, v in summary["thirds"].items():
        print(f"{k}: dW_cos {v['dW_cos']:.4f}  A_subspace {v['A_subspace']:.4f}")
    for m in mods:
        pl = summary["per_layer"][m]
        print(m, "dW_cos by layer:", " ".join(f"{x:.3f}" for x in pl["dW_cos"]))
        print(m, "A_sub  by layer:", " ".join(f"{x:.3f}" for x in pl["A_subspace"]), f"(random {pl['A_random']:.4f})")
        print(m, "|dW|   by layer:", " ".join(f"{x:.2f}" for x in pl["dW_fro_scaled"]))


def plot(path, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    L = S["layers"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    panels = [("dW_cos", "Update similarity: cosine(dW_a, dW_b)", "mean over the 6 adapter pairs", None),
              ("A_subspace", "Input-side overlap: A row spaces", "1 = same subspace", "A_random"),
              ("dW_fro_scaled", "Update size: ||(alpha/r) B A||_F", "mean over the 4 adapters", None)]
    for ax, (metric, title, ylabel, rnd) in zip(axes, panels):
        for i, m in enumerate(S["modules"]):
            pl = S["per_layer"][m]
            ax.plot(L, pl[metric], color=PALETTE[i], linewidth=2, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=m, zorder=3)
            if metric == "dW_cos":
                ax.fill_between(L, pl["dW_cos_min"], pl["dW_cos_max"], color=PALETTE[i], alpha=0.12, linewidth=0)
            ax.annotate(m, (L[-1], pl[metric][-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
            if rnd:
                ax.axhline(pl[rnd], color=INK2, linewidth=1, linestyle="--", zorder=2)
        if metric == "dW_cos":
            ax.axhline(0, color=INK2, linewidth=1, zorder=2)
            ax.text(L[0], ax.get_ylim()[1], "band = min-max over pairs", fontsize=8, color=INK2, va="top")
        if rnd:
            ax.set_ylim(0, None)
            ax.text(L[0], S["per_layer"]["q_proj"][rnd] * 0.85, "dashed = random subspaces (r/d)", fontsize=8,
                    color=INK2, va="top")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("transformer block")
        ax.set_xticks(range(0, L[-1] + 1, 4))
        ax.set_xlim(-0.5, L[-1] + 3.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("How similar are the four domain adapters, block by block?", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
