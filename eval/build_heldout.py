"""Build an in-distribution held-out set: unseen rows from each domain's source dataset.

    python eval/build_heldout.py            # writes eval/heldout_set.jsonl and eval/heldout_set_info.json

Each training file in data/ is a 1,500-row subset of a public dataset (identified by exact text matches):

    programming    ise-uiuc/Magicoder-OSS-Instruct-75K   problem / solution, with the prefix
                   "Write a solution to the following coding problem:\\n" added to the problem
    cybersecurity  ChipHolmes/threat-intelligence-dataset-archive   "{instruction}\\n\\nContext: {input}" / output
    healthcare     keivalya/MedQuad-MedicalQnADataset (MedQuAD)       Question / Answer
    finance        FinGPT/fingpt-fiqa_qa (FiQA)                      input / output

For every domain, rows that are not in the training file are sampled (fixed seed) with weights that reproduce
the training file's mix of categories (Magicoder `lang`, threat-intel `category/task_type`, MedQuAD `qtype`;
FiQA has none). Rows are dropped if their normalised instruction or response appears in any data/*.jsonl file,
if their response is a near-copy of a training response (>= 80% of its word 8-grams appear in one training
response), or if the formatted example is longer than the 1,024 tokens used in training.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import BASE_MODEL_NAME, DATA_DIR, format_example  # noqa: E402

PROG_PREFIX = "Write a solution to the following coding problem:\n"
SOURCES = {
    "programming": "ise-uiuc/Magicoder-OSS-Instruct-75K",
    "cybersecurity": "ChipHolmes/threat-intelligence-dataset-archive",
    "healthcare": "keivalya/MedQuad-MedicalQnADataset",
    "finance": "FinGPT/fingpt-fiqa_qa",
}


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def grams(s, n=8):
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def source_rows(domain):
    """(instruction, response, category) for every row of the domain's source dataset, in our prompt format."""
    from datasets import load_dataset
    ds = load_dataset(SOURCES[domain], split="train")
    if domain == "programming":
        return [(PROG_PREFIX + r["problem"], r["solution"], r["lang"]) for r in ds]
    if domain == "cybersecurity":
        out = []
        for r in ds:
            md = r["metadata"] if isinstance(r["metadata"], dict) else {}
            out.append((f"{r['instruction']}\n\nContext: {r['input']}", r["output"],
                        f"{md.get('category')}/{md.get('task_type')}"))
        return out
    if domain == "healthcare":
        return [(r["Question"], r["Answer"], r["qtype"]) for r in ds]
    if domain == "finance":
        return [(r["input"], r["output"], "-") for r in ds]
    raise ValueError(domain)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per_domain", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--out", default=str(ROOT / "eval" / "heldout_set.jsonl"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    train = {}
    for f in sorted(DATA_DIR.glob("*.jsonl")) + sorted((DATA_DIR / "backup").glob("*.jsonl")):
        train[f.stem] = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    all_instr = {norm(r["instruction"]) for rows in train.values() for r in rows}
    all_resp = {norm(r["response"]) for rows in train.values() for r in rows}

    rng = np.random.default_rng(args.seed)
    out_rows, info = [], {"sources": SOURCES, "seed": args.seed, "per_domain": args.per_domain, "domains": {}}
    for domain in SOURCES:
        src = source_rows(domain)
        ours = train[domain]
        # category mix of the training file (rows located in the source by their response text)
        by_resp = {norm(r[1]): r[2] for r in src}
        train_cats = collections.Counter(by_resp.get(norm(r["response"]), "?") for r in ours)
        located = sum(v for k, v in train_cats.items() if k != "?")
        own_grams = [grams(r["response"]) for r in ours]
        index = collections.defaultdict(set)  # 8-gram -> training rows that contain it
        for j, g in enumerate(own_grams):
            for x in g:
                index[x].add(j)

        reasons = collections.Counter()
        pool = []
        seen = set()
        for i, (ins, resp, cat) in enumerate(src):
            if not ins.strip() or not resp.strip():
                reasons["empty"] += 1; continue
            if norm(ins) in all_instr or norm(resp) in all_resp:
                reasons["in training data"] += 1; continue
            if train_cats.get(cat, 0) == 0:
                reasons["category not in training mix"] += 1; continue
            key = (norm(ins), norm(resp))
            if key in seen or norm(ins) in seen:
                reasons["duplicate in source"] += 1; continue
            seen.add(key); seen.add(norm(ins))
            pool.append((i, ins, resp, cat))
        pool_cats = collections.Counter(p[3] for p in pool)
        w = np.array([train_cats[p[3]] / pool_cats[p[3]] for p in pool], float)
        order = rng.choice(len(pool), size=len(pool), replace=False, p=w / w.sum())

        picked = []
        for o in order:
            i, ins, resp, cat = pool[o]
            g = grams(resp)
            if g:
                hits = collections.Counter(j for x in g for j in index.get(x, ()))
                if hits and max(hits.values()) / len(g) >= 0.8:
                    reasons["near-copy of a training response"] += 1; continue
            n_tok = len(tok(format_example(ins, resp))["input_ids"]) + 1
            if n_tok > args.max_tokens:
                reasons["longer than max_tokens"] += 1; continue
            picked.append(dict(id=f"{domain[:4]}-h{len(picked) + 1:02d}", domain=domain, source=SOURCES[domain],
                               source_index=int(i), category=cat, instruction=ins, response=resp, n_tokens=n_tok))
            if len(picked) == args.per_domain:
                break
        out_rows += picked
        info["domains"][domain] = dict(
            source_rows=len(src), training_rows=len(ours), training_rows_located_in_source=located,
            candidate_pool=len(pool), excluded=dict(reasons), picked=len(picked),
            picked_categories=dict(collections.Counter(p["category"] for p in picked).most_common()),
            mean_instruction_chars=float(np.mean([len(p["instruction"]) for p in picked])),
            mean_response_chars=float(np.mean([len(p["response"]) for p in picked])),
            mean_tokens=float(np.mean([p["n_tokens"] for p in picked])))
        print(domain, json.dumps(info["domains"][domain]))

    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out.with_name(out.stem + "_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {len(out_rows)} rows to {out}")


if __name__ == "__main__":
    main()
