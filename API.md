# API reference

HTTP API for the routed multi-adapter model. One frozen base model (Qwen2.5-0.5B-Instruct) is loaded once at
startup together with every trained domain adapter. Each question is routed to the most relevant domain
adapter(s) and answered. New domains can be uploaded and trained while the server keeps answering questions.

Base URL in the examples: `http://127.0.0.1:8000`. All request and response bodies are JSON, except the
upload in `POST /domains`, which is `multipart/form-data`.

Interactive docs generated from the code are also available at `/docs` (Swagger UI) and `/redoc` once the
server is running.

## Running the server

```bash
# from the repository root, with the project's virtual environment active
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000
# or: python server.py --port 8000
```

Startup takes about 10-30 s (loading the base model, the adapters and the embedding model). The server is
ready when `GET /health` answers. It needs a CUDA GPU for reasonable speed; on CPU it works but answers take
much longer.

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `LORA_ROUTING_METHOD` | `sparsemax` | default routing method for `/ask` |
| `LORA_TEMPERATURE` | `0.1` | default router temperature |
| `LORA_FALLBACK` | `0.9` | default top-1 fallback threshold (negative = off) |
| `LORA_TRAIN_BATCH` / `LORA_TRAIN_ACCUM` | `1` / `8` | batch size and gradient accumulation for uploaded domains (effective batch 8, same as the built-in adapters) |
| `LORA_MIN_ROWS` | `20` | minimum usable rows in an uploaded dataset |
| `LORA_MAX_UPLOAD_MB` | `50` | maximum upload size |
| `LORA_CORS_ORIGINS` | `*` | comma-separated origins allowed by CORS (set this to the frontend's origin in production) |
| `LORA_CENTROIDS` | `centroids.pkl` | router centroid file, e.g. `centroids_clean.pkl` (see README, "Router variants") |
| `LORA_EMBEDDER` | `all-MiniLM-L6-v2` | router embedder: a model name or a folder from `train_router_embedder.py`; must match the centroids |
| `LORA_CLEAN_CENTROIDS` | `0` | `1` = build an uploaded domain's centroid from instructions with dataset template cues removed (use with `centroids_clean.pkl`) |

Only one request is processed by the model at a time; concurrent `/ask` calls wait in line
(`latency_ms.queue_wait` shows how long). Training runs in a separate process, so it does not block `/ask`,
although answers are slower while a training job is using the GPU.

Latency. On the RTX 4050 laptop GPU a warm answer takes about 28-55 ms per generated token (more when the router
activates more adapters: about 42 ms/token for sparsemax, 54 for softmax with all four adapters active), so a
100-token answer takes 3-6 s. Two things make individual requests slower:
- The first request after startup loads the embedding model onto the GPU and warms up the kernels (in the
  test run: 1.1 s routing, 15 s generation for 169 tokens).
- When the server has been idle for a few seconds, a laptop GPU drops to its idle clock, and the next answer can
  run at 130-200 ms/token until the clock ramps up again. This is the driver's power management, not the server.
  For a demo, plug the laptop in, set Windows to the "Best performance" power mode and set "Power management
  mode: Prefer maximum performance" for python.exe in the NVIDIA Control Panel, then send one warm-up question.
- While a training job runs, answers share the GPU with it (3-9 s for 80 tokens in the test run).

## Endpoints at a glance

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | server status, loaded domains, running jobs |
| `POST` | `/ask` | answer a question; returns the answer, routing weights, active adapters and latency |
| `GET` | `/domains` | list domains and whether each is routable |
| `POST` | `/domains` | upload a dataset for a new domain and start training it in the background |
| `DELETE` | `/domains/{name}` | remove a domain that was added through the API |
| `GET` | `/jobs/{job_id}` | status and progress of one training job |
| `GET` | `/jobs` | all training jobs since the server started |

Errors use standard status codes with a JSON body `{"detail": ...}`: `404` unknown domain/job, `409` domain
name already used, `413` upload too large, `422` invalid input (the `detail` explains what is wrong).

## `GET /health`

Use it to check that the server is up (for example, poll it after starting the server).

Response `200`:

```json
{
  "status": "ok",
  "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
  "device": "cuda",
  "domains": [
    "cybersecurity",
    "finance",
    "healthcare",
    "programming"
  ],
  "routing_methods": [
    "softmax",
    "sparsemax",
    "sparsegen",
    "top1",
    "uniform"
  ],
  "default_method": "sparsemax",
  "active_jobs": [],
  "started_at": "2026-12-06T12:04:54+00:00"
}
```

| Field | Type | Meaning |
|---|---|---|
| `status` | string | always `"ok"` when the server answers |
| `base_model` | string | Hugging Face id of the frozen base model |
| `device` | string | `"cuda"` or `"cpu"` |
| `domains` | string[] | domains the router currently knows |
| `routing_methods` | string[] | accepted values for `method` in `/ask` |
| `default_method` | string | method used when `/ask` does not specify one |
| `active_jobs` | string[] | ids of training jobs that are queued, training or registering |
| `started_at` | string | server start time (UTC, ISO 8601) |

## `POST /ask`

Answer one question. The query is embedded, compared with every domain's centroid, turned into adapter weights,
and answered by the base model with those adapters mixed in.

Request body (only `query` is required):

| Field | Type | Default | Meaning |
|---|---|---|---|
| `query` | string, 1-4000 chars | - | the question |
| `method` | `"softmax"` \| `"sparsemax"` \| `"sparsegen"` \| `"top1"` \| `"uniform"` | server default | how similarities become weights. `softmax`: every adapter gets some weight. `sparsemax`/`sparsegen`: weak adapters get exactly 0 (usually 1-2 active). `top1`: only the best adapter. `uniform`: all adapters equally |
| `temperature` | number > 0 | `0.1` | router temperature (lower = sharper) |
| `lam` | number in [0, 1) | `0` | Sparsegen sparsity (only for `sparsegen`; higher = sparser) |
| `fallback_threshold` | number | `0.9` | if the router would blend several adapters but the top weight is at least this, use only the top adapter. Negative disables it |
| `max_new_tokens` | integer 1-1024 | `256` | maximum answer length in tokens |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"query": "Write a Python script that detects port scans in a firewall log.", "max_new_tokens": 200}'
```

Response `200`:

(`answer` shortened here; real output from a test run on the RTX 4050. This was the first request after startup, which is why `routing` and `generation` are slow; see the latency note near the top.)

```json
{
  "query": "Write a Python script that detects port scans in a firewall log.",
  "answer": "```python\nimport re\n\ndef detect_port_scans(log_file):\n    # Regular expression to match port scan patterns\n    pattern = r'(\\d{1,3}:\\d{1,5})\\s+\\w+\\s+(\\d+)\\s+tcp\\s+.*'\n    \n    # Open the log file for reading\n    with open(log_file, 'r') as f:\n        # Read th ...",
  "path": "mixed",
  "routing_method": "sparsemax",
  "temperature": 0.1,
  "similarities": {
    "cybersecurity": 0.2245,
    "finance": -0.0765,
    "healthcare": 0.0363,
    "programming": 0.2262
  },
  "routing_weights": {
    "cybersecurity": 0.4919,
    "finance": 0.0,
    "healthcare": 0.0,
    "programming": 0.5081
  },
  "applied_weights": {
    "cybersecurity": 0.4919,
    "programming": 0.5081
  },
  "active_adapters": [
    "cybersecurity",
    "programming"
  ],
  "latency_ms": {
    "routing": 1097.52,
    "generation": 15129.46,
    "total": 16226.98,
    "queue_wait": 0.0
  },
  "new_tokens": 169,
  "truncated": false,
  "note": "",
  "id": "c0e7593da5b0"
}
```

| Field | Type | Meaning |
|---|---|---|
| `id` | string | id of this answer (for logging on the frontend) |
| `query` | string | the question as received (trimmed) |
| `answer` | string | the generated answer |
| `path` | string | what was used: `single` (router chose one adapter), `mixed` (several adapters blended), `top1` (`method: "top1"`), `top1-fallback` (blend replaced by the top adapter, see `note`), `base` (no domain available), `base-fallback` (mixing failed, base model answered) |
| `routing_method`, `temperature` | string, number | settings actually used |
| `similarities` | object | cosine similarity between the query and each domain (-1 to 1) |
| `routing_weights` | object | router weight per domain (sum to 1) |
| `applied_weights` | object | weights actually applied (differs from `routing_weights` after a fallback); only adapters with weight > 0 |
| `active_adapters` | string[] | adapters that took part in generating the answer |
| `latency_ms` | object | `routing`, `generation`, `total` (routing + generation) and `queue_wait` (time spent waiting for another request to finish) |
| `new_tokens` | integer | number of generated tokens |
| `truncated` | boolean | `true` if the answer stopped at `max_new_tokens` rather than finishing on its own |
| `note` | string | explanation when a fallback happened, otherwise empty |

Suggested UI: show `answer`; show `routing_weights` as a bar per domain and highlight `active_adapters`; show
`latency_ms.total`; if `truncated` is true, indicate that the answer was cut off.

## `GET /domains`

Response `200`:

(after the `astronomy` example domain was uploaded and trained)

```json
{
  "domains": [
    {
      "name": "astronomy",
      "has_adapter": true,
      "has_centroid": true,
      "routable": true,
      "added_via_api": true,
      "n_train_rows": 40,
      "seed": 1613976597,
      "trained_at": "2026-12-06T12:08:41+00:00",
      "train_wall_clock_s": 138.4
    },
    {
      "name": "cybersecurity",
      "has_adapter": true,
      "has_centroid": true,
      "routable": true,
      "added_via_api": false,
      "n_train_rows": 1500,
      "seed": null,
      "trained_at": null,
      "train_wall_clock_s": null
    },
    {
      "name": "finance",
      "has_adapter": true,
      "has_centroid": true,
      "routable": true,
      "added_via_api": false,
      "n_train_rows": 1500,
      "seed": 33,
      "trained_at": "2026-12-06T09:01:05+00:00",
      "train_wall_clock_s": 2412.6
    },
    {
      "name": "healthcare",
      "has_adapter": true,
      "has_centroid": true,
      "routable": true,
      "added_via_api": false,
      "n_train_rows": 1500,
      "seed": null,
      "trained_at": null,
      "train_wall_clock_s": null
    },
    {
      "name": "programming",
      "has_adapter": true,
      "has_centroid": true,
      "routable": true,
      "added_via_api": false,
      "n_train_rows": 1500,
      "seed": null,
      "trained_at": null,
      "train_wall_clock_s": null
    }
  ],
  "pending_jobs": [],
  "routing": {
    "default_method": "sparsemax",
    "temperature": 0.1,
    "fallback_threshold": 0.9,
    "centroids": "centroids.pkl",
    "embedder": "all-MiniLM-L6-v2",
    "clean_centroids": false
  }
}
```

`domains[]` fields:

| Field | Type | Meaning |
|---|---|---|
| `name` | string | domain name |
| `has_adapter`, `has_centroid` | boolean | whether the adapter / router centroid is loaded |
| `routable` | boolean | `true` when both are loaded, i.e. `/ask` can route to it |
| `added_via_api` | boolean | `true` for domains uploaded through `POST /domains` (only these can be deleted) |
| `n_train_rows` | integer or null | training examples used for the adapter |
| `seed`, `trained_at`, `train_wall_clock_s` | | training record, when available |

`pending_jobs` lists training jobs that have not finished; `routing` shows the server's default routing settings.

## `POST /domains`

Upload a dataset and train a new domain adapter in the background. The request returns as soon as the file has
been validated; training then takes minutes, depending on the dataset size: in a test run through the website, a
40-row dataset took 3.1 minutes from upload to routable (`percent` is `null` while the training process loads the
model); the 1,500-row built-in domains took about 40 minutes each. Poll `GET /jobs/{job_id}` for progress.

Request: `multipart/form-data`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | - | new domain name: 2-32 characters, lowercase letters, digits and `_`, starting with a letter; not `test`, `default`, `combined` |
| `file` | file | - | `.jsonl` (one JSON object per line), `.json` (a list of objects) or `.csv` (header row) |
| `epochs` | number in (0, 10] | `3` | training epochs (the built-in domains used 3) |
| `seed` | integer | derived from the name | random seed for training |

Each record needs an instruction field (`instruction`, `question` or `prompt`) and a response field
(`response`, `output` or `answer`). Rows with an empty instruction or response and exact duplicate rows are
dropped; at least 20 usable rows are required (`LORA_MIN_ROWS`).

Example:

```bash
curl -X POST http://127.0.0.1:8000/domains -F "name=astronomy" -F "file=@astronomy.csv"
```

Response `202`:

The uploaded CSV had 42 rows, one with an empty answer and one exact duplicate:

```json
{
  "job_id": "3c319c2a346a",
  "domain": "astronomy",
  "state": "queued",
  "validation": {
    "n_rows": 42,
    "n_empty": 1,
    "n_duplicates": 1,
    "n_kept": 40,
    "ok": true,
    "errors": [],
    "warnings": [
      "dropped 1 rows with an empty instruction or response",
      "dropped 1 exact duplicate rows"
    ]
  },
  "status_url": "/jobs/3c319c2a346a"
}
```

Errors: `409` the name is already used (or being trained); `413` file too large; `422` bad name, bad `epochs`,
unsupported file type, unreadable file, or failed validation. A validation failure returns the same
`validation` object under `detail`, for example:

```json
{
  "detail": {
    "error": "validation failed",
    "validation": {
      "n_rows": 3,
      "n_empty": 1,
      "n_duplicates": 1,
      "n_kept": 1,
      "ok": false,
      "errors": [
        "only 1 usable rows after cleaning; at least 20 are required"
      ],
      "warnings": [
        "dropped 1 rows with an empty instruction or response",
        "dropped 1 exact duplicate rows"
      ]
    }
  }
}
```

## `GET /jobs/{job_id}`

Response `200` while training:

```json
{
  "id": "3c319c2a346a",
  "domain": "astronomy",
  "state": "training",
  "created_at": "2026-12-06T12:06:10+00:00",
  "started_at": "2026-12-06T12:06:10+00:00",
  "finished_at": null,
  "validation": {
    "n_rows": 42,
    "n_empty": 1,
    "n_duplicates": 1,
    "n_kept": 40,
    "ok": true,
    "errors": [],
    "warnings": [
      "dropped 1 rows with an empty instruction or response",
      "dropped 1 exact duplicate rows"
    ]
  },
  "epochs": 3.0,
  "seed": null,
  "progress": {
    "stage": "training",
    "step": 10,
    "max_steps": 15,
    "epoch": 2.0,
    "loss": 2.3182,
    "elapsed_s": 92.8
  },
  "error": null,
  "original_filename": "astronomy.csv",
  "percent": 66.7
}
```

and when finished:

```json
{
  "id": "3c319c2a346a",
  "domain": "astronomy",
  "state": "done",
  "created_at": "2026-12-06T12:06:10+00:00",
  "started_at": "2026-12-06T12:06:10+00:00",
  "finished_at": "2026-12-06T12:08:46+00:00",
  "validation": {
    "n_rows": 42,
    "n_empty": 1,
    "n_duplicates": 1,
    "n_kept": 40,
    "ok": true,
    "errors": [],
    "warnings": [
      "dropped 1 rows with an empty instruction or response",
      "dropped 1 exact duplicate rows"
    ]
  },
  "epochs": 3.0,
  "seed": null,
  "progress": {
    "stage": "saved",
    "step": 15,
    "max_steps": 15,
    "loss": 2.3182,
    "elapsed_s": 138.4
  },
  "error": null,
  "original_filename": "astronomy.csv",
  "result": {
    "adapter": "adapters\\astronomy_adapter",
    "wall_clock_s": 138.4,
    "mean_train_loss": 2.2327,
    "final_logged_loss": 2.3182,
    "seed": 1613976597,
    "steps": 15
  },
  "percent": 100.0
}
```

| Field | Meaning |
|---|---|
| `state` | `queued` -> `training` -> `registering` -> `done`, or `failed` |
| `progress` | while training: `stage`, `step`, `max_steps`, `epoch`, `loss` (latest training loss), `elapsed_s` |
| `percent` | `step / max_steps` x 100, when known |
| `validation` | the upload's validation report |
| `seed` | the seed sent with the upload (`null` = derived from the domain name; the seed actually used is in `result.seed`) |
| `result` | when `done`: adapter path, training time, losses, seed, steps |
| `error`, `log_tail` | when `failed`: the reason and the last 20 lines of the training log |

When `state` is `done`, the domain already appears in `GET /domains` as `routable: true` and `/ask` uses it.
Jobs are kept in memory (and in `jobs/<id>/job.json`); after a server restart `GET /jobs` starts empty, but
trained domains are loaded again from disk.

## `GET /jobs`

All jobs since the server started, newest first: `{"jobs": [<job>, ...]}` with the same fields as above.

## `DELETE /domains/{name}`

Removes a domain that was added through `POST /domains`: unloads its adapter, removes its centroid from the
router and `centroids.pkl`, and deletes `adapters/<name>_adapter/` and `data/<name>.jsonl`. The built-in
domains return `403`.

Response `200`:

```json
{
  "deleted": "astronomy",
  "domains": [
    "cybersecurity",
    "finance",
    "healthcare",
    "programming"
  ]
}
```
