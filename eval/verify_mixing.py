"""Verify that AdapterMixer computes exactly sum_i w_i * s_i * B_i A_i.

    python eval/verify_mixing.py

Checks
 1. One-hot weights reproduce each adapter loaded on its own (a separate PeftModel): logits and greedy text.
 2. Weight space (fp32, per LoRA module): the effective update of the mixer equals sum_i w_i s_i B_i A_i, and
    equals the update of PEFT add_weighted_adapter(combination_type="cat"); "linear" is shown for contrast.
 3. Logits of the mixer vs a "cat" adapter (same weights) vs "linear" fusion.
 4. Adapters with weight 0 are not active.
Writes eval/results/mixing_check.json and exits non-zero if a check fails.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import AdapterMixer, discover_adapters, format_prompt, load_base_model  # noqa: E402

PROMPTS = ["How do I reverse a linked list in Python?", "What are the symptoms of anemia?",
           "Should I pay off my car loan early or invest?", "What is lateral movement in an intrusion?"]


def effective_delta(m, adapters):
    """sum_a scaling[a] * B_a @ A_a for the given adapters (scaling as currently set on the module)."""
    return sum(m.scaling[a] * (m.lora_B[a].weight.float() @ m.lora_A[a].weight.float()) for a in adapters)


def main():
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    adapters = discover_adapters()
    names = sorted(adapters)
    mixer = AdapterMixer(adapters)
    tok = mixer.tokenizer
    out = {"adapters": names, "checks": {}}
    ok = True

    # 1. one-hot == adapter alone ------------------------------------------------------------------
    base2, _ = load_base_model(mixer.device)
    one_hot = {}
    for a in names:
        single = PeftModel.from_pretrained(base2, str(adapters[a]), adapter_name=a).eval()
        max_diff, same_text = 0.0, True
        for p in PROMPTS:
            ids = tok(format_prompt(p), return_tensors="pt").to(mixer.device)
            mixer.configure({a: 1.0})
            with torch.inference_mode():
                l_mix = mixer.model(**ids).logits.float()
                l_single = single(**ids).logits.float()
                g_mix = mixer.model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
                g_single = single.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
            max_diff = max(max_diff, (l_mix - l_single).abs().max().item())
            same_text &= torch.equal(g_mix, g_single)
        one_hot[a] = dict(max_abs_logit_diff=max_diff, identical_greedy_tokens=bool(same_text))
        ok &= max_diff == 0.0 and same_text
        base2 = single.unload()  # strip LoRA layers, reuse the clean base for the next adapter
    out["checks"]["one_hot_equals_single_adapter"] = one_hot
    del base2
    torch.cuda.empty_cache()

    # 2. weight-space check -------------------------------------------------------------------------
    w = {n: x for n, x in zip(names, torch.tensor([0.4, 0.3, 0.2, 0.1][: len(names)]).tolist())}
    mixer.configure(w)
    mods = [(n, m) for n, m in mixer.model.named_modules() if isinstance(m, LoraLayer)]
    mixer_deltas = {n: effective_delta(m, [a for a in names if w[a] > 0]) for n, m in mods}
    mixer._restore_scaling()
    expected = {n: sum(w[a] * m.scaling[a] * (m.lora_B[a].weight.float() @ m.lora_A[a].weight.float()) for a in names)
                for n, m in mods}
    rel = max(((mixer_deltas[n] - expected[n]).norm() / expected[n].norm()).item() for n, _ in mods)

    def fused_delta(kind):
        mixer.model.add_weighted_adapter(adapters=names, weights=[w[a] for a in names], adapter_name=kind,
                                         combination_type=kind)
        mixer.model.eval()  # new LoRA modules start in training mode (active dropout)
        d = {n: m.scaling[kind] * (m.lora_B[kind].weight.float() @ m.lora_A[kind].weight.float()) for n, m in mods}
        return d

    cat_d = fused_delta("cat")
    lin_d = fused_delta("linear")
    rel_cat = max(((cat_d[n] - expected[n]).norm() / expected[n].norm()).item() for n, _ in mods)
    rel_lin = max(((lin_d[n] - expected[n]).norm() / expected[n].norm()).item() for n, _ in mods)
    mean_rel_lin = sum(((lin_d[n] - expected[n]).norm() / expected[n].norm()).item() for n, _ in mods) / len(mods)
    out["checks"]["weight_space"] = dict(
        weights=w, n_lora_modules=len(mods),
        mixer_vs_sum_wsBA_max_rel_err=rel, cat_vs_sum_wsBA_max_rel_err=rel_cat,
        linear_vs_sum_wsBA_max_rel_err=rel_lin, linear_vs_sum_wsBA_mean_rel_err=mean_rel_lin)
    ok &= rel < 1e-6 and rel_cat < 1e-3  # the cat adapter is stored in fp16

    # 3. logit-level comparison ---------------------------------------------------------------------
    def logit_diffs():
        d = {"mixer_vs_cat": 0.0, "mixer_vs_linear": 0.0, "argmax_agree_cat": [], "argmax_agree_linear": []}
        for p in PROMPTS:
            ids = tok(format_prompt(p), return_tensors="pt").to(mixer.device)
            with torch.inference_mode():
                mixer.configure(w)
                l_mix = mixer.model(**ids).logits.float()
                for kind in ("cat", "linear"):
                    mixer.model.base_model.set_adapter(kind, inference_mode=True)
                    l_k = mixer.model(**ids).logits.float()
                    d["mixer_vs_" + kind] = max(d["mixer_vs_" + kind], (l_mix - l_k).abs().max().item())
                    d["argmax_agree_" + kind].append((l_mix.argmax(-1) == l_k.argmax(-1)).float().mean().item())
        for kind in ("cat", "linear"):
            d["argmax_agree_" + kind] = sum(d["argmax_agree_" + kind]) / len(PROMPTS)
        return d

    fp16 = logit_diffs()
    # exactness in fp32: recreate the fused adapters from a full-precision model
    mixer.model.float()
    mixer.model.base_model.set_adapter(names[0])
    for kind in ("cat", "linear"):
        mixer.model.delete_adapter(kind)
    mixer._restore_scaling()
    fused_delta("cat")
    fused_delta("linear")
    fp32 = logit_diffs()
    mixer.model.half()
    out["checks"]["logits_max_abs_diff_fp16_model"] = fp16
    out["checks"]["logits_max_abs_diff_fp32_model"] = fp32
    ok &= fp32["mixer_vs_cat"] < 1e-3  # exact up to float summation order
    for kind in ("cat", "linear"):
        mixer.model.base_model.set_adapter(names[0])
        mixer.model.delete_adapter(kind)

    # 4. zero weights are inactive ------------------------------------------------------------------
    active = mixer.configure({names[0]: 0.7, names[1]: 0.3, **{a: 0.0 for a in names[2:]}})
    layer = mods[0][1]
    out["checks"]["zero_weight_inactive"] = dict(configured_active=active, layer_active=list(layer.active_adapters))
    ok &= sorted(layer.active_adapters) == sorted(names[:2])

    out["passed"] = bool(ok)
    dest = ROOT / "eval" / "results" / "mixing_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
