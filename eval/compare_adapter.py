"""Side-by-side answers of the base model and one domain adapter (greedy decoding).

    python eval/compare_adapter.py --domain finance --query "Is it better to lease or buy a car?" [--query ...]
                                   [--out eval/results/finance_sanity.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lora_core import AdapterMixer, discover_adapters  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--query", action="append", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--out")
    args = ap.parse_args()
    adapters = discover_adapters()
    mixer = AdapterMixer({args.domain: adapters[args.domain]})
    results = []
    for q in args.query:
        row = dict(query=q)
        for label, w in [("base", None), (args.domain, {args.domain: 1.0})]:
            mixer.configure(w)
            g = mixer.generate(q, max_new_tokens=args.max_new_tokens)
            row[label] = dict(text=g["text"], new_tokens=g["n_new_tokens"], truncated=g["hit_max_tokens"])
        results.append(row)
        print(f"\n=== {q}")
        for label in ("base", args.domain):
            r = row[label]
            print(f"--- {label} ({r['new_tokens']} tokens{', truncated' if r['truncated'] else ''})\n{r['text']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
