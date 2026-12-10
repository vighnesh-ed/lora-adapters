"""HTTP API for routed multi-adapter question answering and "bring your own domain" training.

    uvicorn server:app --host 127.0.0.1 --port 8000
    python server.py --port 8000

See API.md for endpoints and examples. The project website (static/) is served at http://127.0.0.1:8000/.
The base model and all adapters are loaded once at startup. Training a
new domain runs as a separate process (train_adapter.py) from a single background worker, so /ask keeps
answering while it trains; when training finishes, the adapter is loaded into the running model and its
centroid is added, so the domain becomes routable without a restart.

Environment variables (all optional):
  LORA_ROUTING_METHOD   default routing method for /ask            (default: sparsemax)
  LORA_TEMPERATURE      default router temperature                 (default: 0.1)
  LORA_FALLBACK         default top-1 fallback threshold, <0 = off (default: 0.9)
  LORA_TRAIN_BATCH      per-device batch size for uploaded domains (default: 1)
  LORA_TRAIN_ACCUM      gradient accumulation for uploaded domains (default: 8; effective batch 8 as for the
                        built-in adapters)
  LORA_MIN_ROWS         minimum usable rows in an upload           (default: 20)
  LORA_MAX_UPLOAD_MB    maximum upload size                        (default: 50)
  LORA_CORS_ORIGINS     comma-separated allowed origins            (default: *)
  LORA_CENTROIDS        router centroid file                       (default: centroids.pkl)
  LORA_EMBEDDER         router embedder, model name or folder      (default: all-MiniLM-L6-v2)
  LORA_CLEAN_CENTROIDS  1 = build centroids for new domains from instructions with dataset template cues
                        removed (lora_core.strip_template_cues)    (default: 0)
The last three select the router variants of eval/results/router_ft.md, e.g. LORA_CENTROIDS=centroids_clean.pkl
LORA_CLEAN_CENTROIDS=1. Centroids, embedder and cleaning must match: centroids_clean.pkl was built with
`build_centroids.py --clean`, a fine-tuned embedder needs centroids built with `--embedder` (and `--clean` if it
was trained with --clean).
"""
from __future__ import annotations

import json
import mimetypes
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lora_core import (ADAPTERS_DIR, BASE_MODEL_NAME, CENTROIDS_PATH, DATA_DIR, ROOT, ROUTING_METHODS, AdapterMixer,
                       Router, answer_query, clean_and_validate, compute_centroid, discover_adapters,
                       domain_data_files, load_centroids, load_embedder, load_pairs, save_centroids,
                       strip_template_cues, validate_domain_name, write_jsonl)

ROUTING_METHOD = os.environ.get("LORA_ROUTING_METHOD", "sparsemax")
TEMPERATURE = float(os.environ.get("LORA_TEMPERATURE", "0.1"))
_fb = float(os.environ.get("LORA_FALLBACK", "0.9"))
FALLBACK = None if _fb < 0 else _fb
TRAIN_BATCH = int(os.environ.get("LORA_TRAIN_BATCH", "1"))
TRAIN_ACCUM = int(os.environ.get("LORA_TRAIN_ACCUM", "8"))
MIN_ROWS = int(os.environ.get("LORA_MIN_ROWS", "20"))
MAX_UPLOAD_MB = float(os.environ.get("LORA_MAX_UPLOAD_MB", "50"))
CENTROIDS_FILE = Path(os.environ.get("LORA_CENTROIDS", str(CENTROIDS_PATH)))
if not CENTROIDS_FILE.is_absolute():
    CENTROIDS_FILE = ROOT / CENTROIDS_FILE
EMBEDDER = os.environ.get("LORA_EMBEDDER") or None
CLEAN_CENTROIDS = os.environ.get("LORA_CLEAN_CENTROIDS", "0").strip().lower() in {"1", "true", "yes"}
JOBS_DIR = ROOT / "jobs"
UPLOAD_SUFFIXES = {".jsonl", ".json", ".csv"}


def router_instructions(pairs: list[dict]) -> list[str]:
    """Instructions a new domain's centroid is built from (cue-stripped if LORA_CLEAN_CENTROIDS=1)."""
    return [strip_template_cues(p["instruction"]) if CLEAN_CENTROIDS else p["instruction"] for p in pairs]


def read_centroids() -> dict:
    return load_centroids(CENTROIDS_FILE) if CENTROIDS_FILE.exists() else {}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------------

class State:
    def __init__(self):
        self.model_lock = threading.Lock()   # one forward/generate/configure at a time
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.Lock()
        self.reserved: set[str] = set()        # domain names claimed by an upload that is being processed
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.mixer: AdapterMixer | None = None
        self.router: Router | None = None
        self.started_at = now()

    def load(self):
        adapters = discover_adapters()
        centroids = read_centroids()
        self.mixer = AdapterMixer(adapters)
        self.router = Router({d: c for d, c in centroids.items() if d in adapters}, method=ROUTING_METHOD,
                             temperature=TEMPERATURE, embedder=load_embedder(model_name=EMBEDDER))
        # an adapter without a centroid gets one from its data file, if there is one
        data = domain_data_files()
        added = False
        for d in adapters:
            if d not in self.router.domains and d in data:
                self.router.add_centroid(d, compute_centroid(self.router.embedder, router_instructions(load_pairs(data[d]))))
                added = True
        if added:
            save_centroids({**centroids, **self.router.centroids}, CENTROIDS_FILE)


S = State()


@asynccontextmanager
async def lifespan(_app):
    S.load()
    JOBS_DIR.mkdir(exist_ok=True)
    threading.Thread(target=_worker, name="train-worker", daemon=True).start()
    yield


app = FastAPI(title="LoRA domain routing API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("LORA_CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------------------------
# /ask
# --------------------------------------------------------------------------------------------

class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    method: Optional[Literal["softmax", "sparsemax", "sparsegen", "top1", "uniform"]] = None
    temperature: Optional[float] = Field(None, gt=0, le=10)
    lam: Optional[float] = Field(None, ge=0, lt=1, description="Sparsegen lambda")
    fallback_threshold: Optional[float] = Field(None, description="top-1 fallback threshold; negative disables")
    max_new_tokens: int = Field(256, ge=1, le=1024)


@app.post("/ask")
def ask(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(422, "query is empty")
    if req.fallback_threshold is None:
        fb = FALLBACK
    else:
        fb = None if req.fallback_threshold < 0 else req.fallback_threshold
    t0 = time.perf_counter()
    with S.model_lock:
        wait_ms = (time.perf_counter() - t0) * 1000
        ans = answer_query(S.mixer, S.router, query, method=req.method, temperature=req.temperature, lam=req.lam,
                           fallback_threshold=fb, max_new_tokens=req.max_new_tokens)
    out = ans.to_dict()
    out["latency_ms"]["queue_wait"] = round(wait_ms, 2)
    out["id"] = uuid.uuid4().hex[:12]
    return out


# --------------------------------------------------------------------------------------------
# /domains
# --------------------------------------------------------------------------------------------

def _training_info(name: str) -> dict:
    p = ADAPTERS_DIR / f"{name}_adapter" / "training_info.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _domain_entry(name: str) -> dict:
    info = _training_info(name)
    data = DATA_DIR / f"{name}.jsonl"
    return dict(
        name=name,
        has_adapter=name in S.mixer.adapter_names,
        has_centroid=name in S.router.domains,
        routable=name in S.mixer.adapter_names and name in S.router.domains,
        added_via_api=bool(info.get("added_via_api")),
        n_train_rows=info.get("n_rows") or (sum(1 for _ in open(data, encoding="utf-8")) if data.exists() else None),
        seed=info.get("seed"),
        trained_at=info.get("finished_at"),
        train_wall_clock_s=info.get("wall_clock_s"),
    )


@app.get("/domains")
def list_domains():
    names = sorted(set(S.mixer.adapter_names) | set(S.router.domains))
    with S.jobs_lock:
        pending = [dict(job_id=j["id"], domain=j["domain"], state=j["state"]) for j in S.jobs.values()
                   if j["state"] not in ("done", "failed")]
    return dict(domains=[_domain_entry(n) for n in names], pending_jobs=pending,
                routing=dict(default_method=ROUTING_METHOD, temperature=TEMPERATURE, fallback_threshold=FALLBACK,
                             centroids=CENTROIDS_FILE.name, embedder=EMBEDDER or "all-MiniLM-L6-v2",
                             clean_centroids=CLEAN_CENTROIDS))


def _name_in_use(name: str) -> bool:
    if name in S.mixer.adapter_names or name in S.router.domains:
        return True
    if (ADAPTERS_DIR / f"{name}_adapter").exists() or (DATA_DIR / f"{name}.jsonl").exists():
        return True
    return any(j["domain"] == name and j["state"] not in ("done", "failed") for j in S.jobs.values())


def _reserve(name: str) -> bool:
    """Atomically claim a new domain name (False if it is taken or claimed by another upload)."""
    with S.jobs_lock:
        if name in S.reserved or _name_in_use(name):
            return False
        S.reserved.add(name)
        return True


def _release(name: str) -> None:
    with S.jobs_lock:
        S.reserved.discard(name)


@app.post("/domains", status_code=202)
def add_domain(name: str = Form(...), file: UploadFile = File(...), epochs: float = Form(3.0),
               seed: Optional[int] = Form(None)):
    name = name.strip().lower()
    try:
        validate_domain_name(name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not 0 < epochs <= 10:
        raise HTTPException(422, "epochs must be in (0, 10]")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise HTTPException(422, f"unsupported file type '{suffix}'; use .jsonl, .json or .csv")
    if not _reserve(name):
        raise HTTPException(409, f"domain '{name}' already exists or is being trained")
    try:
        return _accept_upload(name, file, suffix, epochs, seed)
    finally:
        _release(name)  # once queued, the job itself marks the name as in use


def _accept_upload(name: str, file: UploadFile, suffix: str, epochs: float, seed: Optional[int]) -> dict:
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    raw = job_dir / f"upload{suffix}"
    size = 0
    with open(raw, "wb") as f:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * (1 << 20):
                f.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    try:
        pairs, report = clean_and_validate(load_pairs(raw), min_rows=MIN_ROWS)
    except (ValueError, UnicodeDecodeError) as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(422, dict(error="could not read the file", detail=str(e)))
    if not report.ok:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(422, dict(error="validation failed", validation=report.to_dict()))
    write_jsonl(pairs, job_dir / f"{name}.jsonl")

    job = dict(id=job_id, domain=name, state="queued", created_at=now(), started_at=None, finished_at=None,
               validation=report.to_dict(), epochs=epochs, seed=seed, progress=None, error=None,
               original_filename=file.filename)
    with S.jobs_lock:
        S.jobs[job_id] = job
    _save_job(job)
    S.queue.put(job_id)
    return dict(job_id=job_id, domain=name, state="queued", validation=report.to_dict(),
                status_url=f"/jobs/{job_id}")


@app.delete("/domains/{name}")
def delete_domain(name: str):
    """Remove a domain that was added through this API (built-in domains are protected)."""
    if name not in S.mixer.adapter_names and name not in S.router.domains:
        raise HTTPException(404, f"no domain '{name}'")
    if not _training_info(name).get("added_via_api"):
        raise HTTPException(403, f"'{name}' was not added through the API and cannot be deleted here")
    with S.model_lock:
        if name in S.mixer.adapter_names:
            S.mixer.remove_adapter(name)
        S.router.remove_centroid(name)
        centroids = read_centroids()
        centroids.pop(name, None)
        save_centroids(centroids, CENTROIDS_FILE)
    shutil.rmtree(ADAPTERS_DIR / f"{name}_adapter", ignore_errors=True)
    (DATA_DIR / f"{name}.jsonl").unlink(missing_ok=True)
    return dict(deleted=name, domains=sorted(S.router.domains))


# --------------------------------------------------------------------------------------------
# /jobs
# --------------------------------------------------------------------------------------------

def _save_job(job: dict) -> None:
    (JOBS_DIR / job["id"] / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")


def _update(job_id: str, **fields) -> dict:
    with S.jobs_lock:
        job = S.jobs[job_id]
        job.update(fields)
        snapshot = dict(job)
    _save_job(snapshot)
    return snapshot


def _job_view(job: dict) -> dict:
    view = dict(job)
    status = JOBS_DIR / job["id"] / "status.json"
    if job["state"] == "training" and status.exists():
        try:
            view["progress"] = json.loads(status.read_text(encoding="utf-8"))
        except Exception:
            pass
    p = view.get("progress") or {}
    if p.get("max_steps"):
        view["percent"] = round(100 * p.get("step", 0) / p["max_steps"], 1)
    log = JOBS_DIR / job["id"] / "train.log"
    if job["state"] == "failed" and log.exists():
        view["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    return view


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with S.jobs_lock:
        job = S.jobs.get(job_id)
        job = dict(job) if job else None
    if job is None:
        raise HTTPException(404, f"no job '{job_id}'")
    return _job_view(job)


@app.get("/jobs")
def list_jobs():
    with S.jobs_lock:
        jobs = [dict(j) for j in S.jobs.values()]
    return dict(jobs=[_job_view(j) for j in sorted(jobs, key=lambda j: j["created_at"], reverse=True)])


# --------------------------------------------------------------------------------------------
# background training worker (one job at a time)
# --------------------------------------------------------------------------------------------

def _worker():
    while True:
        job_id = S.queue.get()
        try:
            _run_job(job_id)
        except Exception as e:  # never let the worker thread die
            _update(job_id, state="failed", error=f"{type(e).__name__}: {e}", finished_at=now())
        finally:
            S.queue.task_done()


def _run_job(job_id: str) -> None:
    job = _update(job_id, state="training", started_at=now())
    name, job_dir = job["domain"], JOBS_DIR / job_id
    staged = job_dir / f"{name}.jsonl"
    cmd = [sys.executable, str(ROOT / "train_adapter.py"), "--domain", name, "--data", str(staged),
           "--epochs", str(job["epochs"]), "--batch_size", str(TRAIN_BATCH), "--grad_accum", str(TRAIN_ACCUM),
           "--status_file", str(job_dir / "status.json"), "--runs_dir", str(job_dir / "runs"), "--no_checkpoints",
           "--output_dir", str(job_dir / "adapter_out")]
    if job["seed"] is not None:
        cmd += ["--seed", str(job["seed"])]
    with open(job_dir / "train.log", "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if proc.returncode != 0:
        _update(job_id, state="failed", error=f"training exited with code {proc.returncode}", finished_at=now())
        return
    try:
        progress = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    except Exception:
        progress = None
    _update(job_id, state="registering", progress=progress)

    # move the trained adapter and the cleaned data into place, then make the domain routable
    built = job_dir / "adapter_out" / f"{name}_adapter"
    info_path = built / "training_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(added_via_api=True, job_id=job_id, data=f"data/{name}.jsonl")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    target = ADAPTERS_DIR / f"{name}_adapter"
    if target.exists() or (DATA_DIR / f"{name}.jsonl").exists():
        raise RuntimeError(f"'{name}' appeared on disk while training; not overwriting it")
    shutil.move(str(built), str(target))
    shutil.copyfile(staged, DATA_DIR / f"{name}.jsonl")
    pairs = load_pairs(staged)
    with S.model_lock:
        centroid = compute_centroid(S.router.embedder, router_instructions(pairs))
        S.mixer.add_adapter(name, target)
        S.router.add_centroid(name, centroid)
        centroids = read_centroids()
        centroids[name] = centroid
        save_centroids(centroids, CENTROIDS_FILE)
    _update(job_id, state="done", finished_at=now(),
            result=dict(adapter=str(target.relative_to(ROOT)), wall_clock_s=info.get("wall_clock_s"),
                        mean_train_loss=info.get("mean_train_loss"), final_logged_loss=info.get("final_logged_loss"),
                        seed=info.get("seed"), steps=info.get("steps")))


# --------------------------------------------------------------------------------------------
# /health
# --------------------------------------------------------------------------------------------

@app.get("/health")
def health():
    with S.jobs_lock:
        running = [j["id"] for j in S.jobs.values() if j["state"] in ("queued", "training", "registering")]
    return dict(status="ok", base_model=BASE_MODEL_NAME, device=S.mixer.device if S.mixer else None,
                domains=sorted(S.router.domains) if S.router else [], routing_methods=list(ROUTING_METHODS),
                default_method=ROUTING_METHOD, active_jobs=running, started_at=S.started_at)


# --------------------------------------------------------------------------------------------
# project website: static/ is served under /static, its pages at / and /<page>.html
# (new paths only; the API endpoints above are unchanged)
# --------------------------------------------------------------------------------------------

STATIC_DIR = ROOT / "static"
mimetypes.add_type("font/woff2", ".woff2")
SITE_PAGES = {"index", "playground", "domains", "results", "developers", "about"}

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def site_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/{page}.html", include_in_schema=False)
def site_page(page: str):
    if page not in SITE_PAGES:
        raise HTTPException(404, f"no page '{page}'")
    return FileResponse(STATIC_DIR / f"{page}.html")


if __name__ == "__main__":
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)
