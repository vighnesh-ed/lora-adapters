"""Train one domain LoRA adapter on top of the frozen base model.

    python train_adapter.py --domain finance --data data/finance.jsonl --seed 33 --batch_size 2 --grad_accum 4

The adapter is saved to adapters/<domain>_adapter/ together with training_info.json (seed, data hash,
runtime, losses). If --seed is not given, a deterministic per-domain seed is used so that different domains
never start from the same LoRA A initialisation.
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback, set_seed
from trl import SFTConfig, SFTTrainer

from lora_core import (ADAPTERS_DIR, BASE_MODEL_NAME, LORA_KWARGS, ROOT, clean_and_validate, default_seed,
                       file_sha256, format_example, load_base_model, load_pairs, validate_domain_name)


class StatusFileCallback(TrainerCallback):
    """Writes training progress to a JSON file (used by the API server to report job progress)."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.t0 = time.time()

    def write(self, **fields):
        if not self.path:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fields), encoding="utf-8")
        tmp.replace(self.path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        self.write(stage="training", step=state.global_step, max_steps=state.max_steps,
                   epoch=round(state.epoch or 0, 3), loss=loss, elapsed_s=round(time.time() - self.t0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--data", required=True, help=".jsonl/.json/.csv with instruction/response pairs")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: derived from the domain name)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--output_dir", default=str(ADAPTERS_DIR), help="adapter is saved to <output_dir>/<domain>_adapter")
    parser.add_argument("--runs_dir", default=str(ROOT / "runs"))
    parser.add_argument("--status_file", default=None, help="optional JSON file updated with progress")
    parser.add_argument("--no_checkpoints", action="store_true", help="do not save per-epoch checkpoints")
    args = parser.parse_args()

    validate_domain_name(args.domain)
    seed = args.seed if args.seed is not None else default_seed(args.domain)
    status = StatusFileCallback(args.status_file)
    status.write(stage="loading", step=0, max_steps=None)

    pairs, report = clean_and_validate(load_pairs(args.data), min_rows=1)
    for w in report.warnings:
        print("warning:", w)
    if not report.ok:
        sys.exit("; ".join(report.errors))
    print(f"{args.domain}: {report.n_kept} training pairs from {args.data}, seed={seed}")

    # Seed BEFORE the LoRA layers are created: their A matrices are initialised from the global RNG.
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_base_model(device)
    model = get_peft_model(model, LoraConfig(**LORA_KWARGS))
    model.print_trainable_parameters()

    dataset = Dataset.from_list([{"text": format_example(p["instruction"], p["response"])} for p in pairs])

    training_args = SFTConfig(
        output_dir=str(Path(args.runs_dir) / args.domain),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="no" if args.no_checkpoints else "epoch",
        fp16=device == "cuda",
        max_length=args.max_length,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )
    trainer = SFTTrainer(model=model, train_dataset=dataset, args=training_args,
                         processing_class=tokenizer, callbacks=[status])

    t0 = time.time()
    result = trainer.train()
    wall = time.time() - t0

    out_dir = Path(args.output_dir) / f"{args.domain}_adapter"
    model.save_pretrained(str(out_dir))
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    info = dict(
        domain=args.domain, data=str(args.data), data_sha256=file_sha256(args.data), n_rows=report.n_kept,
        seed=seed, base_model=BASE_MODEL_NAME, lora=LORA_KWARGS,
        epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
        max_length=args.max_length, steps=trainer.state.global_step,
        wall_clock_s=round(wall, 1), train_runtime_s=round(result.metrics.get("train_runtime", wall), 1),
        mean_train_loss=result.training_loss, final_logged_loss=losses[-1] if losses else None,
        log_history=trainer.state.log_history,
        device=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        torch=torch.__version__, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    (out_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    status.write(stage="saved", step=trainer.state.global_step, max_steps=trainer.state.max_steps,
                 loss=info["final_logged_loss"], elapsed_s=round(wall, 1))
    print(f"Saved {out_dir}")
    print(f"wall-clock {wall:.0f}s | mean train loss {result.training_loss:.4f} | "
          f"final logged loss {info['final_logged_loss']}")


if __name__ == "__main__":
    main()
