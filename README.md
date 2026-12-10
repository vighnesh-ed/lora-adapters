# Adaptive Context-Aware LoRA Routing for Multi-Domain Small Language Models

One frozen small language model (Qwen2.5-0.5B-Instruct) with a separate LoRA adapter per knowledge domain. For
each query, a router decides which adapters are relevant and how much each should contribute, and the adapters
are mixed at inference time. Adding a new domain means training one new adapter and adding one centroid;
nothing that already exists is retrained.

Domains: **programming**, **cybersecurity**, **healthcare**, **finance** (1,500 instruction/response pairs each).

```
Query
  -> prompt formatting ("### Instruction: ... ### Response:")
  -> sentence embedding (all-MiniLM-L6-v2)
  -> router: cosine similarity to each domain centroid -> weights (softmax / sparsemax / top-1)
  -> exact weighted mixing of the selected adapters: sum_i w_i * B_i A_i
  -> frozen base model (Qwen2.5-0.5B-Instruct, fp16)
  -> answer
```

## How it works

**Adapters.** One LoRA adapter per domain, all with the same recipe: rank 8, alpha 16, dropout 0.05, on
`q_proj` and `v_proj`, 3 epochs, effective batch 8, learning rate 2e-4, fp16. About 0.54M trainable parameters
per adapter (0.11% of the base model). Each training run records its seed, data hash, losses and wall-clock time
in `adapters/<domain>_adapter/training_info.json`.

**Router (v1).** Each domain has a centroid: the mean MiniLM embedding of its training instructions
(`centroids.pkl`). A query is embedded and compared with every centroid by cosine similarity. The similarities
are divided by a temperature (T = 0.1) and turned into weights by one of:

| Method | Behaviour |
|---|---|
| `softmax` | every adapter gets a non-zero weight |
| `sparsemax` | same input, but weak domains get exactly 0; usually one adapter, two when a query sits between domains |
| `sparsegen` | sparsemax with an extra sparsity knob `lam` |
| `top1` | only the most similar domain |
| `uniform` | all adapters equally (baseline) |

A top-1 fallback replaces a blend with the top adapter when one weight already dominates (>= 0.9), and if
mixing fails for any reason the top adapter, then the base model, answers instead.

**Mixing.** The mixed model applies `sum_i w_i * s * B_i A_i`, the weighted sum of each adapter's own update,
by activating the selected adapters together and scaling each one's LoRA output by its weight. Weights of 0
deactivate an adapter entirely, so a one-hot weight vector reproduces that single adapter exactly. PEFT's
`add_weighted_adapter(combination_type="linear")` is not used: it averages the A and B matrices separately,
which creates cross-terms (B_i A_j) that no adapter learned. `eval/verify_mixing.py` checks this
(`eval/results/mixing_check.json`): one-hot mixing gives a logit difference of 0.0 against the single adapter;
the mixer matches PEFT's exact `cat` combination to 1e-4 in fp32; `linear` differs by up to 11.5 logits.

## Results

Two evaluations, because they answer different questions. Both use reference-answer loss: the mean token
negative log-likelihood of a reference answer (+ end-of-sequence token) given the prompt, lower is better. Both
use greedy decoding and fixed seeds, and the router temperature is fixed at 0.1 in advance. Side-by-side tables:
`eval/results/eval_comparison.md`.

- **In-distribution held-out** (`eval/heldout_set.jsonl`): 200 unseen rows, 50 per domain, from the public
  dataset each training file was taken from (Magicoder-OSS-Instruct-75K, a MITRE ATT&CK-grounded
  threat-intelligence set, MedQuAD, FinGPT FiQA), in the training prompt format. No row's question or answer
  appears in any training file (`eval/build_heldout.py`). Loss only.
- **Out-of-distribution, LLM-generated references** (`eval/eval_set.jsonl`): 105 questions written for this
  project (60 single-domain, 45 mixing two domains), with short prose reference answers (about 410 characters)
  in one uniform style, author-assigned soft domain labels (`eval/LABELING_RULE.md`) and no overlap with the
  training files (`eval/check_overlap.py`). Loss, routing, generation and latency (`eval/results/results.md`).

Systems: B0 base model; B2 oracle (the correct domain's adapter, or the labelled weights for mixed questions);
B3 uniform mix of all four adapters; R1 router with softmax; R2 router with sparsemax; B5 PEFT `linear` fusion
with R1's weights.

| System | In-distribution held-out (200) | OOD single-domain (60) | OOD mixed (45) | Active adapters (OOD single / mixed) | ms / token |
|---|---|---|---|---|---|
| B0 base | 2.188 | 2.243 | 2.552 | 0 / 0 | 28.2 |
| B2 oracle | 1.821 | 2.142 | 2.405 | 1 / 2 | 38.1 |
| B3 uniform | 2.042 | **2.036** | **2.351** | 4 / 4 | 54.9 |
| R1 router, softmax | 1.828 | 2.073 | 2.390 | 4 / 4 | 54.1 |
| R2 router, sparsemax | **1.824** | 2.118 | 2.427 | 1.28 / 1.56 | 41.9 |
| B5 `linear` fusion (R1 weights) | - | 2.090 | 2.405 | 4 / 4 | 37.0 |

Paired bootstrap, 95% CI of the loss difference (negative = first system better):

| Comparison | In-distribution held-out | OOD single-domain | OOD mixed |
|---|---|---|---|
| R2 sparsemax - B3 uniform | -0.218 [-0.259, -0.182] | +0.082 [+0.058, +0.107] | +0.076 [+0.050, +0.102] |
| R1 softmax - B3 uniform | -0.214 [-0.254, -0.178] | +0.037 [+0.018, +0.056] | +0.038 [+0.018, +0.059] |
| R2 sparsemax - B2 oracle | +0.003 [-0.001, +0.008] | -0.024 [-0.040, -0.010] | +0.022 [+0.001, +0.043] |
| R2 sparsemax - B0 base | -0.364 [-0.422, -0.311] | -0.125 [-0.150, -0.101] | -0.125 [-0.155, -0.096] |
| B5 `linear` - R1 (same weights) | - | +0.017 [+0.010, +0.024] | +0.015 [+0.007, +0.023] |

What this shows:

- **On data like their training data, the adapters are domain experts and routing works.** Each domain's own
  adapter is the best single adapter on 98-100% of held-out rows. The router picks the right domain for 199
  of 200 rows. Sparsemax uses 1.02 adapters on average and is within 0.003 nats of the oracle (not
  significant). Both routers beat uniform mixing by about 0.21 nats and the base model by about 0.36 nats.
- **On differently styled questions, mixing everything is safest.** On the project-written questions,
  uniform mixing has the lowest loss. The own-domain adapter is the best single adapter on only 0-73% of
  queries per domain, and never on programming. The references there share one short prose style that is
  closer to the healthcare and finance training answers than to code or ATT&CK reports. At this model size the
  adapters change style more than knowledge, so this set mostly rewards style. All adapter systems still beat
  the base model and fix its output format: 93% of base answers run to the token limit and 10% start a new
  "### Instruction" block. The adapter systems' rates are 37-50% and 0-2% (69% and 1% for `linear` fusion).
- **Mixed questions** have been tested only out of distribution. There, the routers' weights are closer to
  the labels than uniform weights are (TV distance: softmax 0.284, sparsemax 0.349, uniform 0.500), but uniform
  still has the lowest loss.
- **Routing (OOD):** single-domain top-1 accuracy 0.883 (finance and healthcare 1.00, cybersecurity 0.80,
  programming 0.73). On mixed questions, the router's top domain is one of the two labelled domains 98% of the time.
- **Exact mixing matters:** PEFT `linear` fusion with the same weights has higher loss and runs to the token limit
  much more often (69% vs 42%).
- **Cost:** sparsemax activates 1.3-1.6 adapters and runs at 41.9 ms/token, versus 54.1 ms/token when all four
  adapters are active (softmax or uniform) and 28.2 ms/token for the base model. Routing itself takes about 6 ms
  (median of 21 queries, 64 tokens each, RTX 4050 Laptop GPU).

Figures (OOD evaluation): `eval/results/fig_loss_by_system.png`, `eval/results/fig_mixed_weights_vs_labels.png`,
`eval/results/fig_routing_confusion.png`.

**Modularity cost** (`eval/modularity.py`, `eval/results/modularity.md`): adding a domain adds one centroid and one
adapter and retrains nothing, so existing domains can only be affected through routing. Leaving each of the four
domains out and adding it back changes OOD single-domain routing accuracy on the other three by 0 to -0.022 (at
most 5 of 45 queries captured, by finance) and changes R2 loss by less than 0.011. A real extra domain uploaded
through the API (astronomy, 40 rows, trained in 2.3 minutes) captured 10 of 60 OOD queries (6 of them already
misrouted) and lowered accuracy from 0.883 to 0.817, while R2 loss was unchanged (2.118 -> 2.116). A small
centroid built from short generic questions attracts short conceptual questions from other domains.

**Router phrasing bias** (`eval/phrasing_bias.py`, `eval/phrasing_bias.md`): on 42 short generic
questions the router gets 37/42 right with the current finance data (34/42 with the previous finance data). All five
misses are short conceptual programming questions ("difference between a stack and a queue", "Big O
notation"). The programming centroid is built from long coding-problem prompts (average 1,278 characters versus
51-191 for the other domains), so a short conceptual programming question is almost equally far from every
centroid, and the low temperature turns that noise into a confident wrong choice. Fixing this needs a trained
router (planned v2), not re-tuning the centroids or temperature.

**Extra experiments, Dec 7** (summary in `eval/results/eval_comparison.md`, P4 section). Both evaluation sets were
split into validation and test halves (`eval/make_splits.py`); every setting was chosen on validation and every
number is on test. Neither experiment beat the current router, and no default was changed.

- *Layer-aware mixing* (IDEAS.md I4; `eval/run_layer_split.py`, `eval/results/layer_split.md`): uniform weights in
  the lower k transformer blocks and router weights above. The four adapters' updates are nearly unrelated in
  blocks 0-21 and similar only in the last two blocks (`eval/results/fig_adapter_similarity.png`), so there is no
  shared lower part to blend. Raising k only moves the system from the router toward uniform mixing (held-out loss
  up, OOD loss down), and the validation rule picks k = 0, the plain router. Blending the same share of uniform
  weight into every block does at least as well as the layer split at every k.
- *Router embedder variants* (IDEAS.md I5; `eval/run_router_ft.py`, `eval/results/router_ft.md`). Contrastive
  fine-tuning of MiniLM on the training instructions makes OOD routing worse (single-domain top-1 on test 0.906 ->
  0.719 after 1 epoch, 0.500 after 3): the embedder learns the datasets' template cues (the coding-problem prefix,
  the "Context:" line) instead of their topics. Building the centroids from instructions with those cues removed
  (`centroids_clean.pkl`, no training) routes 1 more of 32 test queries and 2 more of the 42 short generic
  questions correctly, with unchanged loss; a small, not significant gain. A fine-tuned embedder also makes adding
  a domain it has not seen less clean (9 vs 5 of 45 other-domain queries captured,
  `eval/results/modularity_router_variants.md`).

## Data

Each training file is a 1,500-row subset of a public dataset (identified by exact text matches; see
`eval/build_heldout.py`). Check each dataset's licence before redistributing the data or adapters.

| Domain | File | Source |
|---|---|---|
| programming | `data/programming.jsonl` | `ise-uiuc/Magicoder-OSS-Instruct-75K` (problem / solution; prefix "Write a solution to the following coding problem:" added) |
| cybersecurity | `data/cybersecurity.jsonl` | `ChipHolmes/threat-intelligence-dataset-archive` (instruction + "Context:" input / output; MITRE ATT&CK-grounded, template-generated) |
| healthcare | `data/healthcare.jsonl` | `keivalya/MedQuad-MedicalQnADataset` (MedQuAD) |
| finance | `data/finance.jsonl` | `FinGPT/fingpt-fiqa_qa` (FiQA); the earlier finance data is kept in `data/backup/` and is not used |

## Setup

```bash
python -m venv venv
# activate it, then install torch for your CUDA version (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```

Tested on Windows 11 with an RTX 4050 Laptop GPU (6 GB), torch 2.14.1 + CUDA 12.6. Everything also runs on CPU,
only slower.

## Usage

Ask questions from the command line (loads every adapter in `adapters/*_adapter`):

```bash
python infer.py                                   # interactive
python infer.py --query "How do I store passwords securely in a Flask app?" --method sparsemax
```

`--method` is one of `softmax`, `sparsemax`, `sparsegen`, `top1`, `uniform`; `--temperature` (default 0.1) and
`--fallback_threshold` (default 0.9, negative to disable) are also available. Each answer prints the
similarities, the routing weights and which adapters were active.

### API server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

The model is loaded once at startup. `POST /ask` answers a question and returns the routing weights, active
adapters and latency; `GET /domains` lists the domains; `POST /domains` uploads a dataset and trains a new
adapter in the background while `/ask` keeps working; `GET /jobs/{id}` reports training progress. A new domain
becomes routable as soon as its job finishes, without restarting the server. Full reference with request and
response examples: [API.md](API.md). Interactive docs: `http://127.0.0.1:8000/docs`.

The server routes with sparsemax by default: on in-distribution data it matches the oracle, it usually activates
one or two adapters (so the answer shows a clear routing decision), and it is about 23% faster per token than
softmax with all four adapters active. Set `LORA_ROUTING_METHOD=uniform` (or pass `"method"` in a request) to use
the setting with the lowest loss on the project-written questions instead. On a laptop GPU the first answer
after a pause can be several times slower while the GPU clocks up; see the latency note in API.md.

### Website

The same server also serves the project website from `static/`. Start it as above (with the project's virtual
environment active), wait until `GET /health` answers, then open http://127.0.0.1:8000/ in a browser.

| Page | URL | What it shows |
|---|---|---|
| Home | `/` | overview, pipeline, domains and key results |
| Playground | `/playground.html` | ask a question, see the answer, the routing weights per domain, active adapters, routing path and latency |
| Domains | `/domains.html` | built-in and uploaded domains; upload a JSONL/JSON/CSV dataset, follow its training, delete uploaded domains |
| Results | `/results.html` | both evaluations side by side, routing accuracy, cost, exact vs linear mixing, modularity, limitations |
| Developers | `/developers.html` | endpoint reference with request and response examples |
| About | `/about.html` | project, team and guide |

The site is plain HTML, CSS and JavaScript (one stylesheet, `static/site.css`, and one script, `static/site.js`)
with no build step. Fonts and figures are stored locally, so it works without an internet connection; only the
generated `/docs` page loads its scripts from a CDN. The site uses only the API endpoints described in API.md.

Before a demonstration, ask one question first: the first answer after the server starts or after a pause is slower
while the GPU warms up. A domain added through the Domains page changes `centroids.pkl`, `adapters/` and `data/`;
deleting it on the same page removes all three changes again (the job's working copy in `jobs/`, which git
ignores, stays until it is removed by hand).

### Router variants (opt-in)

The variants from the Dec 7 experiments are available but off by default:

```bash
python build_centroids.py --clean --out centroids_clean.pkl          # centroids from cue-stripped instructions
python infer.py --centroids centroids_clean.pkl --method sparsemax
LORA_CENTROIDS=centroids_clean.pkl LORA_CLEAN_CENTROIDS=1 uvicorn server:app --port 8000

python train_router_embedder.py --out router_models/minilm-domain-ft-clean-e1 --clean --epochs 1   # ~2 min
python build_centroids.py --embedder router_models/minilm-domain-ft-clean-e1 --clean --out centroids_ft_clean.pkl
python infer.py --embedder router_models/minilm-domain-ft-clean-e1 --centroids centroids_ft_clean.pkl
```

With `LORA_CLEAN_CENTROIDS=1` the server also builds an uploaded domain's centroid from cue-stripped instructions;
`LORA_EMBEDDER` selects a fine-tuned embedder. Centroids only make sense with the embedder (and cleaning) they were
built with. `router_models/` is not tracked in git (88 MB per embedder). The layer split from the I4 experiment is
available in code only: `AdapterMixer.configure(weights, lower_weights=..., split_layer=k)`.

### Adding a domain

Through the API (no restart):

```bash
curl -X POST http://127.0.0.1:8000/domains -F "name=astronomy" -F "file=@astronomy.csv"
curl http://127.0.0.1:8000/jobs/<job_id>
```

From the command line:

```bash
# 1. data/<name>.jsonl with one {"instruction": ..., "response": ...} per line
#    (question/prompt and output/answer are accepted as field names too)
python train_adapter.py --domain astronomy --data data/astronomy.jsonl
#    on a 6 GB GPU: add --batch_size 2 --grad_accum 4 (same effective batch of 8)
# 2. refresh the router centroids
python build_centroids.py
```

`infer.py`, `server.py` and the evaluation scripts discover adapters from `adapters/*_adapter`, so nothing else
needs changing. Training time depends on the dataset size: on the RTX 4050, a 40-row dataset uploaded through the
website took about 3.1 minutes from upload to routable, and 1,500 rows take about 40 minutes.

### Evaluation

```bash
python eval/verify_mixing.py      # mixing correctness checks
python eval/check_overlap.py      # eval set vs training data overlap
python eval/run_eval.py           # OOD evaluation (about 3 h on the RTX 4050, mostly generation); --smoke, --no_generate, --replot
python eval/build_heldout.py      # in-distribution held-out set (downloads the four source datasets)
python eval/run_heldout.py        # held-out loss evaluation + eval/results/eval_comparison.md (about 2 min)
python eval/phrasing_bias.py      # router bias on short generic questions
python eval/modularity.py         # leave-one-domain-out modularity cost
python eval/make_splits.py        # validation/test split of both sets (eval/splits.json)
python eval/adapter_similarity.py # per-block similarity of the adapters (no GPU needed)
python eval/run_layer_split.py    # I4 layer-aware mixing sweep, loss only (--smoke first; ~10-45 min)
python eval/run_router_ft.py --candidate NAME=FOLDER[,clean] ...   # I5 router variants (see the script's docstring)
```

## Repository structure

```
adapters/<domain>_adapter/   trained LoRA adapters (+ training_info.json)
data/<domain>.jsonl          training data, one file per domain (data/backup/ holds the replaced finance data)
centroids.pkl                router centroids
centroids_clean.pkl          optional: centroids from cue-stripped instructions (not used by default)
lora_core.py                 shared code: prompt format, data loading, router, adapter mixing
train_adapter.py             train one domain adapter
train_router_embedder.py     optional: contrastive fine-tuning of the router embedder (into router_models/)
build_centroids.py           rebuild centroids.pkl from data/*.jsonl
infer.py                     command-line question answering
server.py                    FastAPI backend (API.md) and website server
static/                      project website: HTML pages, site.css, site.js, local fonts and figures
eval/                        evaluation set, scripts and results (eval/results/)
```

`eval/evaluation_pipeline.ipynb`, `eval/midsem_10_queries.json`, `eval/my_eval_results.json` and the two PNGs
next to them are from the mid-semester evaluation. That evaluation used the wrong adapter as its static
baseline for most queries and had no base-model baseline, so its numbers are superseded by `eval/results/`.

## Limitations

- A 0.5B model: outside their own data distribution the adapters mostly change answer style and length (for
  example, finance answers stop cleanly instead of running to the token limit) rather than adding reliable
  knowledge; factual errors remain common.
- Reference-answer loss measures how well a system matches the reference answers, including their style; it is
  not a direct measure of correctness. This is why the two evaluations disagree on uniform mixing.
- The in-distribution held-out set has single-domain rows only, and its prompts carry strong format cues (the
  programming prefix, the "Context:" line), which makes routing easy there (0.995). Mixed-domain behaviour is
  measured only on the project-written set.
- The project-written questions and their soft labels come from one author; 105 queries, one training seed.
- Router v1 is weak on short conceptual programming questions (see above), and a newly added domain built from
  short generic questions can attract such questions from other domains.

## Background

Semester 5 undergraduate group project. Plan and status: `PROJECT_PLAN.md`; literature review: `LIT_REVIEW.md`;
method notes: `IDEAS.md`. Centroid-based routing over LoRA adapters is prior work (e.g. LoraRetriever); this
project's focus is an empirical study at sub-1B scale, training-free sparse routing over separately trained
domain adapters, exact weighted mixing, and the measured cost of adding a domain.
