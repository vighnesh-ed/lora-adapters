"""Contrastive fine-tuning of the router's sentence embedder (IDEAS.md I5, LoraRetriever-style).

    python train_router_embedder.py --out router_models/minilm-domain-ft --epochs 1
    python train_router_embedder.py --out router_models/minilm-ft-no-finance --exclude finance
    python train_router_embedder.py --out router_models/minilm-domain-ft-clean --clean
    python build_centroids.py --embedder router_models/minilm-domain-ft --out centroids_ft.pkl

Trains all-MiniLM-L6-v2 on the TRAINING instructions in data/<domain>.jsonl only (never on evaluation rows),
labelled by domain, with BatchHardTripletLoss: for every instruction in a batch, the farthest same-domain
instruction is pulled closer and the nearest other-domain instruction is pushed away. A triplet loss with domain
labels is used instead of in-batch negatives because with only a handful of domains most in-batch "negatives"
would come from the same domain.

--clean trains on lora_core.strip_template_cues(instruction): the dataset template cues (the fixed programming
prefix, "Context:" lines, code blocks) are removed so the embedder cannot separate domains by format alone. Build
the centroids for such an embedder with build_centroids.py --clean as well.

The router itself is unchanged: centroids are rebuilt with the new embedder and routing works exactly as before.
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from lora_core import EMBED_MODEL_NAME, domain_data_files, file_sha256, load_pairs, strip_template_cues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--exclude", action="append", default=[], metavar="DOMAIN",
                    help="leave a domain out of training (used for the add-a-domain check)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true", help="train on instructions with template cues removed")
    ap.add_argument("--max_per_domain", type=int, default=None, help="cap rows per domain (smoke tests)")
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    files = {d: p for d, p in domain_data_files(args.data_dir).items() if d not in set(args.exclude)}
    domains = sorted(files)
    texts, labels = [], []
    for i, d in enumerate(domains):
        instr = [strip_template_cues(p["instruction"]) if args.clean else p["instruction"] for p in load_pairs(files[d])]
        if args.max_per_domain:
            instr = instr[: args.max_per_domain]
        texts += instr
        labels += [i] * len(instr)
    print(f"domains {domains}; {len(texts)} training instructions", flush=True)
    train = Dataset.from_dict({"text": texts, "label": labels})

    model = SentenceTransformer(EMBED_MODEL_NAME)
    loss = losses.BatchHardTripletLoss(model)
    out = Path(args.out)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(out / "_checkpoints"), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr, warmup_steps=args.warmup_steps, seed=args.seed, data_seed=args.seed,
        fp16=torch.cuda.is_available(), save_strategy="no", logging_steps=10, report_to="none")
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=train, loss=loss)
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    model.save(str(out))
    shutil.rmtree(out / "_checkpoints", ignore_errors=True)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    info = dict(base_model=EMBED_MODEL_NAME, loss="BatchHardTripletLoss (euclidean, margin 5)", domains=domains,
                excluded=args.exclude, clean_instructions=args.clean, n_train=len(texts), epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                warmup_steps=args.warmup_steps, seed=args.seed, max_per_domain=args.max_per_domain,
                train_seconds=round(seconds, 1), steps=trainer.state.global_step,
                first_logged_loss=logs[0]["loss"] if logs else None, last_logged_loss=logs[-1]["loss"] if logs else None,
                data_sha256={d: file_sha256(files[d]) for d in domains})
    (out / "router_training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
