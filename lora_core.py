"""Shared pipeline code used by training, inference, evaluation and the API server.

Everything that must stay identical across scripts lives here:
  * the prompt format used for training and generation,
  * the LoRA recipe,
  * dataset loading / validation,
  * adapter discovery,
  * the embedding router (centroids, softmax / sparsemax / Sparsegen / top-1),
  * exact weighted-sum adapter mixing on one frozen base model.

Mixing: each LoRA layer computes  W0 x + sum_i w_i * s_i * B_i A_i x,  where s_i = alpha_i / r_i is the
adapter's own scaling. This is done by activating all adapters with a non-zero weight and rescaling each
adapter's `scaling` entry in place. It is NOT PEFT's add_weighted_adapter(combination_type="linear"),
which averages the A and B matrices separately and creates cross-terms B_i A_j that no adapter learned.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

LORA_KWARGS = dict(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

DEFAULT_TEMPERATURE = 0.1
ROUTING_METHODS = ("softmax", "sparsemax", "sparsegen", "top1", "uniform")

# Name used internally for the add_weighted_adapter("linear") baseline; never a domain name.
LINEAR_FUSION_NAME = "linear_fusion_tmp"
RESERVED_NAMES = {"test", "default", "combined", LINEAR_FUSION_NAME}
DOMAIN_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")

ROOT = Path(__file__).resolve().parent
ADAPTERS_DIR = ROOT / "adapters"
DATA_DIR = ROOT / "data"
CENTROIDS_PATH = ROOT / "centroids.pkl"


# --------------------------------------------------------------------------------------------
# Prompt format
# --------------------------------------------------------------------------------------------

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def format_prompt(instruction: str) -> str:
    """Prompt used at generation time (ends right after '### Response:\\n')."""
    return PROMPT_TEMPLATE.format(instruction=instruction)


def format_example(instruction: str, response: str) -> str:
    """Full training text: '### Instruction:\\n{instruction}\\n\\n### Response:\\n{response}'."""
    return format_prompt(instruction) + response


# --------------------------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------------------------

INSTRUCTION_KEYS = ("instruction", "question", "prompt")
RESPONSE_KEYS = ("response", "output", "answer")


def _pick_key(keys, candidates, what, path):
    for c in candidates:
        if c in keys:
            return c
    raise ValueError(f"{path}: no {what} field found. Expected one of {list(candidates)}, got {sorted(keys)}")


def read_records(path: str | Path) -> list[dict]:
    """Read raw records from a .jsonl, .json (list of objects) or .csv file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}: line {i} is not valid JSON ({e.msg})") from None
                if not isinstance(rec, dict):
                    raise ValueError(f"{path}: line {i} is not a JSON object")
                records.append(rec)
        return records
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
            raise ValueError(f"{path}: expected a JSON list of objects")
        return data
    if suffix == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"{path}: unsupported file type '{suffix}' (use .jsonl, .json or .csv)")


def load_pairs(path: str | Path) -> list[dict]:
    """Load instruction/response pairs, normalising the field names to 'instruction' and 'response'.

    Accepted field names: instruction|question|prompt and response|output|answer. The choice is made
    once per file from the keys of the first record, and every record must have both fields.
    """
    records = read_records(path)
    if not records:
        raise ValueError(f"{path}: file contains no records")
    keys = set(records[0].keys())
    ik = _pick_key(keys, INSTRUCTION_KEYS, "instruction", path)
    rk = _pick_key(keys, RESPONSE_KEYS, "response", path)
    pairs = []
    for i, rec in enumerate(records, 1):
        if ik not in rec or rk not in rec:
            raise ValueError(f"{path}: record {i} is missing '{ik}' or '{rk}'")
        pairs.append({"instruction": "" if rec[ik] is None else str(rec[ik]),
                      "response": "" if rec[rk] is None else str(rec[rk])})
    return pairs


@dataclass
class ValidationReport:
    n_rows: int
    n_empty: int
    n_duplicates: int
    n_kept: int
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return dict(n_rows=self.n_rows, n_empty=self.n_empty, n_duplicates=self.n_duplicates,
                    n_kept=self.n_kept, ok=self.ok, errors=self.errors, warnings=self.warnings)


def clean_and_validate(pairs: list[dict], min_rows: int = 20) -> tuple[list[dict], ValidationReport]:
    """Drop rows with an empty instruction/response and exact duplicate pairs; report what was dropped."""
    kept, seen = [], set()
    n_empty = n_dup = 0
    for p in pairs:
        ins, resp = p["instruction"].strip(), p["response"].strip()
        if not ins or not resp:
            n_empty += 1
            continue
        key = (ins, resp)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        kept.append({"instruction": ins, "response": resp})
    rep = ValidationReport(n_rows=len(pairs), n_empty=n_empty, n_duplicates=n_dup, n_kept=len(kept))
    if len(kept) < min_rows:
        rep.errors.append(f"only {len(kept)} usable rows after cleaning; at least {min_rows} are required")
    if n_empty:
        rep.warnings.append(f"dropped {n_empty} rows with an empty instruction or response")
    if n_dup:
        rep.warnings.append(f"dropped {n_dup} exact duplicate rows")
    dup_instr = len(kept) - len({k["instruction"] for k in kept})
    if dup_instr:
        rep.warnings.append(f"{dup_instr} instructions appear more than once with different responses")
    return kept, rep


def write_jsonl(pairs: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps({"instruction": p["instruction"], "response": p["response"]}, ensure_ascii=False) + "\n")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_domain_name(name: str) -> None:
    if not DOMAIN_NAME_RE.match(name or ""):
        raise ValueError("domain name must be 2-32 chars: lowercase letters, digits and '_', starting with a letter")
    if name in RESERVED_NAMES:
        raise ValueError(f"'{name}' is a reserved name")


def default_seed(domain: str) -> int:
    """Deterministic per-domain seed. Different domains get different seeds, so their LoRA A matrices are
    initialised independently (a single shared seed would give every adapter the same initial A)."""
    return int(hashlib.sha256(domain.encode()).hexdigest()[:8], 16) % (2**31 - 1)


# --------------------------------------------------------------------------------------------
# Adapter discovery
# --------------------------------------------------------------------------------------------

def discover_adapters(adapters_dir: str | Path = ADAPTERS_DIR) -> dict[str, Path]:
    """Return {domain: path} for every adapters/<domain>_adapter directory with a saved PEFT adapter.
    'test_adapter' is skipped."""
    found = {}
    for p in sorted(Path(adapters_dir).glob("*_adapter")):
        if not p.is_dir():
            continue
        name = p.name[: -len("_adapter")]
        if name == "test":
            continue
        if (p / "adapter_config.json").exists() and (p / "adapter_model.safetensors").exists():
            found[name] = p
    return found


# --------------------------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------------------------

def softmax(u, temperature: float = 1.0) -> np.ndarray:
    u = np.asarray(u, dtype=float) / temperature
    e = np.exp(u - np.max(u))
    return e / e.sum()


def sparsegen(u, lam: float = 0.0) -> np.ndarray:
    """Closed-form Sparsegen projection onto the simplex (lam=0 is sparsemax). LD-MoLE, Prop. 1.

    u: router scores (cosine similarity / temperature). lam < 1; larger lam gives sparser output.
    Always keeps at least one non-zero entry and the result sums to 1."""
    if not lam < 1:
        raise ValueError("Sparsegen requires lam < 1")
    u = np.asarray(u, dtype=float)
    z = np.sort(u)[::-1]
    cum = np.cumsum(z)
    k = np.arange(1, len(u) + 1)
    k_star = k[(1 - lam + k * z) > cum].max()
    tau = (cum[k_star - 1] - 1 + lam) / k_star
    w = np.maximum((u - tau) / (1 - lam), 0.0)
    return w / w.sum()  # exact in theory; renormalise only to remove float drift


def scores_to_weights(sims, method: str = "softmax", temperature: float = DEFAULT_TEMPERATURE,
                      lam: float = 0.0) -> np.ndarray:
    """Convert cosine similarities (one per domain) into adapter weights that sum to 1."""
    sims = np.asarray(sims, dtype=float)
    if method == "softmax":
        return softmax(sims, temperature)
    if method == "sparsemax":
        return sparsegen(sims / temperature, 0.0)
    if method == "sparsegen":
        return sparsegen(sims / temperature, lam)
    if method == "top1":
        w = np.zeros_like(sims)
        w[int(np.argmax(sims))] = 1.0
        return w
    if method == "uniform":
        return np.full_like(sims, 1.0 / len(sims))
    raise ValueError(f"unknown routing method '{method}', choose from {ROUTING_METHODS}")


def load_embedder(device: str | None = None, model_name: str | Path | None = None):
    """The router's sentence embedder: all-MiniLM-L6-v2 by default, or a fine-tuned copy saved by
    train_router_embedder.py (pass its folder). Centroids must come from the same embedder."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(model_name or EMBED_MODEL_NAME), device=device)


def compute_centroid(embedder, instructions: list[str], batch_size: int = 64) -> np.ndarray:
    """Mean MiniLM embedding of a domain's training instructions."""
    emb = embedder.encode(instructions, batch_size=batch_size, show_progress_bar=False)
    return np.mean(emb, axis=0)


_TEMPLATE_PREFIX_RE = re.compile(r"^\s*Write a solution to the following coding problem:\s*\n", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```.*?(```|$)", re.DOTALL)
_CONTEXT_LINE_RE = re.compile(r"^\s*(Context|Input)\s*:.*$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def strip_template_cues(text: str, max_sentences: int = 3) -> str:
    """Reduce a training instruction to its natural-language question, for router use only (IDEAS.md I5).

    Removes dataset template cues that let a router separate domains by format instead of content: the fixed
    "Write a solution to the following coding problem:" prefix, "Context:"/"Input:" lines, and fenced code blocks;
    inline backticks are unwrapped. Keeps the first remaining paragraph, at most `max_sentences` sentences.
    Short plain questions pass through unchanged. Never used for adapter training or generation prompts."""
    t = _TEMPLATE_PREFIX_RE.sub("", text)
    t = _CODE_BLOCK_RE.sub("\n\n", t)
    t = _CONTEXT_LINE_RE.sub("", t)
    t = t.replace("`", "")
    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    if not paras:
        return text.strip()
    first = " ".join(paras[0].split())
    return " ".join(_SENTENCE_RE.split(first)[:max_sentences])


def build_centroids(embedder, data_files: dict[str, str | Path], clean: bool = False) -> dict[str, np.ndarray]:
    """clean=True builds each centroid from strip_template_cues(instruction) instead of the raw instruction."""
    prep = strip_template_cues if clean else (lambda s: s)
    return {d: compute_centroid(embedder, [prep(p["instruction"]) for p in load_pairs(path)])
            for d, path in sorted(data_files.items())}


def domain_data_files(data_dir: str | Path = DATA_DIR) -> dict[str, Path]:
    """data/<domain>.jsonl files (non-recursive, so data/backup/ is ignored)."""
    return {p.stem: p for p in sorted(Path(data_dir).glob("*.jsonl"))}


def save_centroids(centroids: dict, path: str | Path = CENTROIDS_PATH) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({d: np.asarray(c) for d, c in centroids.items()}, f)
    tmp.replace(path)


def load_centroids(path: str | Path = CENTROIDS_PATH) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        return pickle.load(f)


@dataclass
class RouteResult:
    domains: list
    similarities: np.ndarray
    weights: np.ndarray
    method: str
    temperature: float

    def weight_dict(self) -> dict:
        return {d: float(w) for d, w in zip(self.domains, self.weights)}

    def similarity_dict(self) -> dict:
        return {d: float(s) for d, s in zip(self.domains, self.similarities)}

    @property
    def top(self) -> str:
        return self.domains[int(np.argmax(self.weights))]

    def active(self) -> list:
        return [d for d, w in zip(self.domains, self.weights) if w > 0]


class Router:
    """Router v1: cosine similarity between the query embedding and per-domain centroids, mapped to
    weights by softmax(sim / T), sparsemax(sim / T), Sparsegen(sim / T, lam), top-1 or uniform."""

    def __init__(self, centroids: dict[str, np.ndarray], embedder=None,
                 method: str = "softmax", temperature: float = DEFAULT_TEMPERATURE, lam: float = 0.0):
        if method not in ROUTING_METHODS:
            raise ValueError(f"unknown routing method '{method}'")
        self.embedder = embedder if embedder is not None else load_embedder()
        self.method, self.temperature, self.lam = method, temperature, lam
        self.set_centroids(centroids)

    def set_centroids(self, centroids: dict[str, np.ndarray]) -> None:
        self.domains = sorted(centroids)
        C = np.stack([np.asarray(centroids[d], dtype=float) for d in self.domains]) if self.domains else np.zeros((0, 384))
        self._C = C / np.linalg.norm(C, axis=1, keepdims=True) if len(C) else C
        self.centroids = {d: np.asarray(centroids[d]) for d in self.domains}

    def add_centroid(self, domain: str, centroid: np.ndarray) -> None:
        c = dict(self.centroids)
        c[domain] = centroid
        self.set_centroids(c)

    def remove_centroid(self, domain: str) -> None:
        c = dict(self.centroids)
        c.pop(domain, None)
        self.set_centroids(c)

    def embed(self, queries: list[str]) -> np.ndarray:
        e = np.asarray(self.embedder.encode(queries, show_progress_bar=False), dtype=float)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def similarities(self, queries: list[str], domains: list[str] | None = None) -> tuple[list, np.ndarray]:
        domains = list(self.domains) if domains is None else [d for d in self.domains if d in set(domains)]
        idx = [self.domains.index(d) for d in domains]
        return domains, self.embed(queries) @ self._C[idx].T

    def route(self, query: str, method: str | None = None, temperature: float | None = None,
              lam: float | None = None, domains: list[str] | None = None) -> RouteResult:
        method = method or self.method
        temperature = self.temperature if temperature is None else temperature
        lam = self.lam if lam is None else lam
        doms, sims = self.similarities([query], domains)
        if not doms:
            raise RuntimeError("no domains available to route over")
        w = scores_to_weights(sims[0], method, temperature, lam)
        return RouteResult(doms, sims[0], w, method, temperature)


# --------------------------------------------------------------------------------------------
# Base model + adapters with exact weighted-sum mixing
# --------------------------------------------------------------------------------------------

def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_base_model(device: str | None = None, model_name: str = BASE_MODEL_NAME):
    """Frozen base model + tokenizer. fp16 on GPU (fp32 on CPU, where fp16 matmuls are slow or unsupported).
    Loaded without device_map='auto' and moved explicitly, so no parameter is left on the 'meta' device."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or default_device()
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


class AdapterMixer:
    """One frozen base model with every domain adapter loaded side by side.

    configure(None)              -> base model, all adapters disabled
    configure({"a": 1.0})        -> single adapter (identical to loading that adapter alone)
    configure({"a": .7, "b": .3}) -> sum_i w_i * s_i * B_i A_i (exact output-space mixture)
    configure_linear_fusion(w)   -> PEFT add_weighted_adapter(combination_type="linear"), kept only as the
                                    B5 baseline to show why it should not be used.
    """

    def __init__(self, adapters: dict[str, str | Path] | None = None, device: str | None = None,
                 model_name: str = BASE_MODEL_NAME):
        self.device = device or default_device()
        self.base, self.tokenizer = load_base_model(self.device, model_name)
        self.model = None  # PeftModel once the first adapter is loaded
        self._base_scaling: dict[str, dict[str, float]] = {}
        self._registered: list[str] = []
        self._layer_of: dict[str, int | None] = {}  # LoRA module name -> transformer block index
        self._mode = "base"
        self._weights: dict[str, float] = {}
        self._lower_weights: dict[str, float] = {}
        self._split_layer = 0
        for name, path in (adapters or {}).items():
            self.add_adapter(name, path)

    # ---- adapter management -----------------------------------------------------------------
    @property
    def adapter_names(self) -> list[str]:
        return sorted(self._registered)

    def _lora_modules(self):
        from peft.tuners.lora import LoraLayer
        for name, m in self.model.named_modules():
            if isinstance(m, LoraLayer):
                yield name, m

    def add_adapter(self, name: str, path: str | Path) -> None:
        from peft import PeftModel
        if self.model is not None and name in self.model.peft_config:
            raise ValueError(f"adapter '{name}' is already loaded")
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.base, str(path), adapter_name=name)
            self.model.eval()
        else:
            self.model.load_adapter(str(path), adapter_name=name)
        self.model.eval()  # newly created LoRA modules start in training mode (active dropout)
        for mod_name, m in self._lora_modules():
            if name in m.scaling:
                self._base_scaling.setdefault(mod_name, {})[name] = float(m.scaling[name])
            if mod_name not in self._layer_of:
                hit = re.search(r"\blayers\.(\d+)\.", mod_name)
                self._layer_of[mod_name] = int(hit.group(1)) if hit else None
        self._registered.append(name)
        self._restore_scaling()
        self._mode = "base"

    def remove_adapter(self, name: str) -> None:
        if self.model is None or name not in self.model.peft_config:
            raise KeyError(name)
        others = [a for a in self.model.peft_config if a != name]
        if not others:
            raise ValueError("cannot remove the last loaded adapter")
        self.model.base_model.set_adapter(others[0], inference_mode=True)
        self.model.delete_adapter(name)
        for s in self._base_scaling.values():
            s.pop(name, None)
        self._registered.remove(name)
        self._mode = "base"

    def _restore_scaling(self) -> None:
        for mod_name, m in self._lora_modules():
            for a, s in self._base_scaling.get(mod_name, {}).items():
                m.scaling[a] = s

    def _drop_linear_fusion(self) -> None:
        if self.model is not None and LINEAR_FUSION_NAME in self.model.peft_config:
            keep = [a for a in self.model.peft_config if a != LINEAR_FUSION_NAME]
            self.model.base_model.set_adapter(keep[0], inference_mode=True)
            self.model.delete_adapter(LINEAR_FUSION_NAME)

    @property
    def n_layers(self) -> int:
        return int(self.base.config.num_hidden_layers)

    # ---- configuration -----------------------------------------------------------------------
    def configure(self, weights: dict[str, float] | None, lower_weights: dict[str, float] | None = None,
                  split_layer: int = 0) -> list[str]:
        """Set adapter weights for the next forward passes. Returns the list of active adapters.
        Adapters with weight 0 are not activated at all (no compute).

        Layer-aware composition (IDEAS.md I4): with split_layer=L > 0, transformer blocks 0..L-1 use
        `lower_weights` (default: uniform 1/n over the loaded adapters) and blocks L and above use `weights`.
        L=0 is plain routing; L >= n_layers puts every block on `lower_weights`. An adapter is activated if it
        has a non-zero weight in either part; where its weight is 0 its scaling is 0, so it adds exactly nothing.
        """
        self._drop_linear_fusion()
        if not weights or self.model is None:
            self._mode, self._weights, self._lower_weights, self._split_layer = "base", {}, {}, 0
            return []
        if split_layer > 0 and lower_weights is None:
            lower_weights = {a: 1.0 / len(self.adapter_names) for a in self.adapter_names}
        if split_layer <= 0 or not lower_weights:
            split_layer, lower_weights = 0, {}
        elif split_layer >= self.n_layers:  # every block is below the split
            weights, lower_weights, split_layer = lower_weights, {}, 0
        unknown = (set(weights) | set(lower_weights)) - set(self.adapter_names)
        if unknown:
            raise KeyError(f"unknown adapters: {sorted(unknown)}")
        active = sorted({a for w in (weights, lower_weights) for a in w if w[a] > 0})
        if not active:
            raise ValueError("all adapter weights are zero")
        self.model.base_model.set_adapter(active, inference_mode=True)
        for mod_name, m in self._lora_modules():
            layer = self._layer_of.get(mod_name)
            w = lower_weights if (split_layer and layer is not None and layer < split_layer) else weights
            for a, s in self._base_scaling[mod_name].items():
                m.scaling[a] = s * float(w.get(a, 0.0))
        self._mode = "mix"
        self._weights = {a: float(weights.get(a, 0.0)) for a in active}
        self._lower_weights = {a: float(lower_weights.get(a, 0.0)) for a in active} if split_layer else {}
        self._split_layer = split_layer
        return active

    def configure_linear_fusion(self, weights: dict[str, float]) -> list[str]:
        """B5 baseline: PEFT add_weighted_adapter(combination_type='linear') with the given weights."""
        self._drop_linear_fusion()
        self._restore_scaling()  # add_weighted_adapter reads each adapter's current scaling
        names = [a for a in sorted(weights) if weights[a] > 0]
        self.model.add_weighted_adapter(adapters=names, weights=[float(weights[a]) for a in names],
                                        adapter_name=LINEAR_FUSION_NAME, combination_type="linear")
        self.model.eval()  # the fused adapter's new dropout modules would otherwise be in training mode
        self.model.base_model.set_adapter(LINEAR_FUSION_NAME, inference_mode=True)
        self._mode, self._weights = "linear", {a: float(weights[a]) for a in names}
        return names

    def _ctx(self):
        if self._mode == "base" and self.model is not None:
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    @property
    def _net(self):
        return self.model if self.model is not None else self.base

    # ---- inference ---------------------------------------------------------------------------
    @torch.inference_mode()
    def generate(self, instruction: str, max_new_tokens: int = 256, do_sample: bool = False, **gen_kwargs) -> dict:
        prompt = format_prompt(instruction)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        n_in = inputs["input_ids"].shape[1]
        self._sync()
        t0 = time.perf_counter()
        with self._ctx():
            out = self._net.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                     pad_token_id=self.tokenizer.pad_token_id, **gen_kwargs)
        self._sync()
        dt = time.perf_counter() - t0
        new = out[0, n_in:]
        eos = set(self._eos_ids())
        stopped = len(new) > 0 and int(new[-1]) in eos
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        return dict(text=text.strip(), n_new_tokens=int(len(new)), gen_seconds=dt, hit_max_tokens=not stopped)

    @torch.inference_mode()
    def response_nll(self, instruction: str, response: str) -> tuple[float, int]:
        """Sum of token negative log-likelihoods of `response` (+ EOS) given the prompt, and the token count."""
        p_ids = self.tokenizer(format_prompt(instruction), add_special_tokens=False)["input_ids"]
        r_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"] + [self.tokenizer.eos_token_id]
        ids = torch.tensor([p_ids + r_ids], device=self.device)
        start = len(p_ids) - 1  # logits at position j predict token j + 1; only response tokens are scored
        with self._ctx():
            # slice before the fp32 cast: full-sequence fp32 logits over a 152k vocabulary take several GB on long rows
            logits = self._net(input_ids=ids).logits[0, start:-1].float()
        targets = ids[0, start + 1:]
        nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        return float(nll.sum()), len(r_ids)

    @torch.inference_mode()
    def logits(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt").to(self.device)
        with self._ctx():
            return self._net(**ids).logits.float()

    def _eos_ids(self):
        ids = self.base.generation_config.eos_token_id
        ids = ids if isinstance(ids, (list, tuple)) else [ids]
        return [i for i in ids if i is not None] + [self.tokenizer.eos_token_id]

    def _sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()


# --------------------------------------------------------------------------------------------
# End-to-end: route a query, apply the weights (with top-1 fallback), generate
# --------------------------------------------------------------------------------------------

@dataclass
class Answer:
    query: str
    text: str
    route: RouteResult | None
    path: str                 # "single", "mixed", "top1", "top1-fallback", "base", "base-fallback"
    active_adapters: list
    applied_weights: dict
    route_ms: float
    generate_ms: float
    n_new_tokens: int
    hit_max_tokens: bool
    note: str = ""

    def to_dict(self) -> dict:
        return dict(
            query=self.query, answer=self.text, path=self.path,
            routing_method=self.route.method if self.route else None,
            temperature=self.route.temperature if self.route else None,
            similarities=self.route.similarity_dict() if self.route else {},
            routing_weights=self.route.weight_dict() if self.route else {},
            applied_weights=self.applied_weights, active_adapters=self.active_adapters,
            latency_ms=dict(routing=round(self.route_ms, 2), generation=round(self.generate_ms, 2),
                            total=round(self.route_ms + self.generate_ms, 2)),
            new_tokens=self.n_new_tokens, truncated=self.hit_max_tokens, note=self.note,
        )


def answer_query(mixer: AdapterMixer, router: Router, query: str, method: str | None = None,
                 temperature: float | None = None, lam: float | None = None,
                 fallback_threshold: float | None = 0.9, max_new_tokens: int = 256) -> Answer:
    """Route `query` over the adapters that have both a centroid and a loaded adapter, mix them, generate.

    Top-1 fallback: if the router would blend several adapters but the largest weight is >= fallback_threshold,
    only the top adapter is used (blending in near-zero weights only adds compute). If mixing raises, the top adapter alone is used; if
    that also fails, the base model answers. Every path taken is reported in Answer.path / Answer.note.
    """
    routable = [d for d in router.domains if d in set(mixer.adapter_names)]
    t0 = time.perf_counter()
    route = router.route(query, method=method, temperature=temperature, lam=lam, domains=routable) if routable else None
    route_ms = (time.perf_counter() - t0) * 1000
    note = ""
    if route is None:
        mixer.configure(None)
        path, applied = "base", {}
    else:
        w = route.weight_dict()
        if route.method == "top1":
            path, applied = "top1", {route.top: 1.0}
        elif (fallback_threshold is not None and sum(x > 0 for x in w.values()) > 1
              and max(w.values()) >= fallback_threshold):
            path, applied = "top1-fallback", {route.top: 1.0}
            note = f"top weight {max(w.values()):.3f} >= fallback threshold {fallback_threshold}"
        else:
            applied = {d: x for d, x in w.items() if x > 0}
            path = "mixed" if len(applied) > 1 else "single"
        try:
            mixer.configure(applied)
        except Exception as e:  # pragma: no cover - defensive path
            note = f"mixing failed ({type(e).__name__}: {e}); "
            try:
                applied = {route.top: 1.0}
                mixer.configure(applied)
                path = "top1-fallback"
            except Exception as e2:
                note += f"top-1 failed ({type(e2).__name__}: {e2}); using base model"
                applied, path = {}, "base-fallback"
                mixer.configure(None)
    out = mixer.generate(query, max_new_tokens=max_new_tokens)
    active = sorted(a for a, x in applied.items() if x > 0)
    return Answer(query, out["text"], route, path, active, applied, route_ms,
                  out["gen_seconds"] * 1000, out["n_new_tokens"], out["hit_max_tokens"], note)
