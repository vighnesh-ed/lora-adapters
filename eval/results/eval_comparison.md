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

