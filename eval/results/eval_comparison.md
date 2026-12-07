# Two evaluations side by side

- **Out-of-distribution, LLM-generated references** (`eval/eval_set.jsonl`, `eval/run_eval.py`): 60 single-domain questions written for this project, with short, clean prose reference answers (about 410 characters) in one uniform style. Only the single-domain part is used here so the two evaluations ask the same question; mixed-domain results are in `results.md`.
- **In-distribution held-out** (`eval/heldout_set.jsonl`, `eval/run_heldout.py`): 200 unseen rows (50 per domain) from each adapter's own source dataset, in the training prompt format and reference style. Built by `eval/build_heldout.py`; no row's instruction or response appears in any training file. Median 8-gram containment of a held-out response in its closest training response: 0.00 (90th percentile 0.24).

Loss = mean token NLL (nats) of the reference answer + EOS; lower is better. Router T = 0.1 in both.

## Loss by system

| System | OOD, LLM-generated references (n=60) | in-distribution held-out (n=200) | held-out cybersecurity | held-out finance | held-out healthcare | held-out programming |
|---|---|---|---|---|---|---|
| B0 base | 2.243 [2.102, 2.392] | 2.188 [2.022, 2.366] | 2.928 | 3.287 | 2.011 | 0.527 |
| B2 own-domain adapter (oracle) | 2.142 [2.003, 2.290] | 1.821 [1.671, 1.978] | 2.276 | 3.043 | 1.560 | 0.407 |
| B3 uniform | 2.036 [1.901, 2.180] | 2.042 [1.887, 2.209] | 2.699 | 3.158 | 1.853 | 0.459 |
| R1 router softmax | 2.073 [1.941, 2.213] | 1.828 [1.679, 1.986] | 2.290 | 3.049 | 1.565 | 0.408 |
| R2 router sparsemax | 2.118 [1.980, 2.265] | 1.824 [1.674, 1.981] | 2.276 | 3.043 | 1.570 | 0.407 |

## Paired bootstrap (a - b, 95% CI; negative = a has lower loss)

| comparison | OOD, LLM-generated references | sig. | in-distribution held-out | sig. |
|---|---|---|---|---|
| B2-B0 | -0.1014 [-0.126, -0.078] | yes | -0.3669 [-0.425, -0.314] | yes |
| B2-B3 | +0.1053 [0.081, 0.130] | yes | -0.2209 [-0.261, -0.184] | yes |
| R1-B3 | +0.0368 [0.018, 0.056] | yes | -0.2140 [-0.254, -0.178] | yes |
| R2-B3 | +0.0816 [0.058, 0.107] | yes | -0.2184 [-0.259, -0.182] | yes |
| R1-B2 | -0.0685 [-0.086, -0.051] | yes | +0.0069 [0.004, 0.011] | yes |
| R2-B2 | -0.0237 [-0.039, -0.010] | yes | +0.0025 [-0.001, 0.008] | no |
| R2-R1 | +0.0448 [0.033, 0.058] | yes | -0.0044 [-0.008, -0.000] | yes |
| R1-B0 | -0.1700 [-0.193, -0.148] | yes | -0.3600 [-0.417, -0.308] | yes |
| R2-B0 | -0.1251 [-0.150, -0.101] | yes | -0.3644 [-0.422, -0.311] | yes |

## Each adapter alone (transfer matrix; rows = query domain, columns = adapter; bold = lowest in row)

**OOD, LLM-generated references**

| queries | cybersecurity | finance | healthcare | programming | own adapter best on (share of queries) |
|---|---|---|---|---|---|
| cybersecurity | 2.894 | 2.851 | **2.834** | 2.994 | 0.27 |
| finance | 2.287 | 2.099 | **2.082** | 2.252 | 0.40 |
| healthcare | 1.938 | 1.742 | **1.689** | 1.812 | 0.73 |
| programming | 1.857 | 1.790 | **1.785** | 1.885 | 0.00 |

**In-distribution held-out**

| queries | cybersecurity | finance | healthcare | programming | own adapter best on (share of queries) |
|---|---|---|---|---|---|
| cybersecurity | **2.276** | 2.961 | 2.957 | 2.921 | 1.00 |
| finance | 3.545 | **3.043** | 3.211 | 3.309 | 1.00 |
| healthcare | 2.233 | 1.949 | **1.560** | 2.024 | 0.98 |
| programming | 0.637 | 0.533 | 0.487 | **0.407** | 1.00 |

## Routing

- OOD single-domain top-1 accuracy: 0.883 (n=60).
- In-distribution held-out top-1 accuracy: 0.995 (cybersecurity 1.00, finance 1.00, healthcare 0.98, programming 1.00); sparsemax uses 1.02 adapters on average and puts 0.99 of the weight on the correct domain.


<!-- sections below are kept when this file is regenerated -->
## P4 (Dec 7): test-split comparison, I4 layer-aware composition, I5 router variants

Both sets are split deterministically into validation and test (`eval/make_splits.py`, `eval/splits.json`;
stratified by domain, and by pair for mixed queries). Every setting below was chosen on validation; all numbers are
on test: held-out 100 rows, OOD single 32, OOD mixed 24. Loss only, no generation. Full tables:
`layer_split.md` (I4) and `router_ft.md` (I5).

**Existing systems recomputed on the test split** (B0, B2, B3 identical to the stored per-query losses; R1/R2
within 0.002, from re-embedding the prompts in one batch):

| System | held-out (test) | OOD single (test) | OOD mixed (test) |
|---|---|---|---|
| B0 base | 2.193 | 2.245 | 2.479 |
| B2 oracle | 1.826 | 2.146 | 2.325 |
| B3 uniform | 2.053 | **2.030** | **2.278** |
| R1 router softmax | 1.831 | 2.076 | 2.314 |
| R2 router sparsemax | **1.826** | 2.124 | 2.354 |

The P1 picture holds on the test split: the routers beat uniform by 0.22-0.23 on held-out and lose to it by
0.04-0.09 on OOD queries.

### I4: uniform weights in the bottom k blocks, router weights above (no gain)

- Adapter similarity per block (`adapter_similarity.json`, `fig_adapter_similarity.png`): in blocks 0-21 the
  updates of different adapters are nearly unrelated (dW cosine below 0.06 everywhere except v_proj in block 1,
  0.14; A-subspace overlap 0.009-0.036 against 0.009 for random subspaces). Only the last two blocks are similar (v_proj dW cosine 0.56 and 0.40, A overlap 0.08). The
  "shared lower layers" premise of I4 does not hold for these adapters.
- Sweep k = 0, 4, ..., 24 (`fig_layer_split.png`): held-out loss rises and OOD loss falls steadily toward uniform
  as k grows. The validation rule (keep at least 90% of the router's held-out advantage over uniform, then lowest
  mixed-OOD loss) picks **k = 0, the plain router, for both softmax and sparsemax**. Already k = 4 costs 0.031
  (softmax) on held-out for a 0.016 gain on mixed queries.
- Controls on the same grid: the same uniform share applied in every block (global blend) has equal or lower
  held-out loss than I4 at every k, for similar OOD loss, so the layer split adds nothing beyond smoothing the
  weights. Uniform weights only in the top 2 blocks change OOD loss by < 0.002 and cost 0.014 on held-out.
- Not adopted. A global 1/6 uniform share with softmax passed the same validation rule and on test closes 35% of
  the mixed gap to uniform (-0.012 vs R1, significant) while keeping 93% of the held-out advantage; that is router
  smoothing, not I4, and was not pursued further.

### I5: router variants (contrastive fine-tuning is negative)

Contrastive fine-tuning of MiniLM on the training instructions (BatchHardTripletLoss) teaches the embedder the
datasets' template cues (the fixed programming prefix, the cybersecurity "Context:" line), so short natural
questions lose the programming and cybersecurity cues and drift to finance and healthcare, whose training
instructions are short questions. One variant strips those cues (`lora_core.strip_template_cues`) before building
centroids (original embedder, no training) and before fine-tuning (1 epoch).

| router | OOD single top-1 | held-out top-1 | OOD mixed: top-1 in labelled pair | short generic queries (42) | R2 loss held-out / OOD single / OOD mixed (T*) |
|---|---|---|---|---|---|
| original MiniLM + `centroids.pkl` | 0.906 | 1.000 | 0.958 | 37 | 1.826 / 2.124 / 2.354 (0.1) |
| fine-tuned, 1 epoch | 0.719 | 0.990 | 0.875 | 25 | 1.826 / 2.074 / 2.324 (0.5) |
| fine-tuned, 3 epochs | 0.500 | 0.980 | 0.667 | 20 | 1.827 / 2.096 / 2.339 (1.0) |
| **cue-stripped centroids** (chosen on validation) | 0.938 | 1.000 | 0.958 | 39 | 1.826 / 2.127 / 2.358 (0.1) |
| cue-stripped fine-tune, 1 epoch | 0.812 | 1.000 | 0.958 | 32 | 1.826 / 2.088 / 2.332 (0.5) |

T* is each router's sparsemax temperature chosen on validation (mean TV to the labels); top-1 does not depend on
it. Eligible for selection: original, cue-stripped centroids, cue-stripped fine-tune (validation criterion 0.118,
0.113, 0.114).

- The chosen cue-stripped centroids route 1 more of 32 OOD test queries correctly (prog-02) and break none; on the
  short generic queries they fix 3 programming questions and break 1 cybersecurity question ("What is a password
  manager?"). Loss and mixed-query TV are unchanged (R2 +0.003 / +0.004, not significant). A small routing gain
  with no quality gain: **not a significant improvement over the original router**.
- The fine-tuned embedders route worse on every OOD measure, and more training is worse. The cue-stripped
  fine-tune at sparsemax T = 0.5 has lower OOD loss than R2 at T = 0.1 (-0.036 single, -0.022 mixed), but it
  activates 1.84 instead of 1.31 adapters per single-domain query; the original router at a similarly soft setting
  (R2 at T = 0.2, 1.85 adapters, `results.md` sensitivity table) also lowers OOD loss by about 0.02, so this is
  mostly extra blending, not better routing.
- Add-a-domain (`modularity_router_variants.md`; finance removed and added back, no retraining): original router
  0.867 -> 0.844 on the other domains' OOD queries (5 captured); cue-stripped centroids 0.933 -> 0.889 (5 captured);
  cue-stripped fine-tune trained without finance 0.844 -> 0.733 (9 captured) and only 13/15 of finance's own
  queries reach finance. A fine-tuned embedder is less modular for a domain it has not seen.
- Everything is opt-in; no default changed (README, "Router variants").
