"""Rebuild centroids.pkl: one mean MiniLM embedding of the training instructions per domain.

    python build_centroids.py                         # every data/<domain>.jsonl -> centroids.pkl
    python build_centroids.py --use finance=data/backup/finance_backup.jsonl --out other.pkl
    python build_centroids.py --embedder router_models/minilm-domain-ft --out centroids_ft.pkl

--use DOMAIN=PATH replaces (or adds) the data file used for one domain; handy for comparisons.
--exclude DOMAIN leaves a domain out.
--clean builds the centroids from lora_core.strip_template_cues(instruction) (dataset template cues removed).
--embedder uses a fine-tuned embedder (train_router_embedder.py) instead of all-MiniLM-L6-v2. Its centroids
must go to a separate file (--out), because centroids from different embedders are not comparable.
"""
import argparse

from lora_core import CENTROIDS_PATH, DATA_DIR, build_centroids, domain_data_files, load_embedder, save_centroids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=str(DATA_DIR))
    parser.add_argument("--out", default=str(CENTROIDS_PATH))
    parser.add_argument("--use", action="append", default=[], metavar="DOMAIN=PATH")
    parser.add_argument("--exclude", action="append", default=[], metavar="DOMAIN")
    parser.add_argument("--clean", action="store_true", help="centroids from instructions with template cues removed")
    parser.add_argument("--embedder", default=None, help="sentence-transformers model name or folder")
    args = parser.parse_args()
    if (args.embedder or args.clean) and str(args.out) == str(CENTROIDS_PATH):
        parser.error("--embedder/--clean need --out: centroids.pkl belongs to the default router")

    files = domain_data_files(args.data_dir)
    for item in args.use:
        domain, path = item.split("=", 1)
        files[domain] = path
    for d in args.exclude:
        files.pop(d, None)
    centroids = build_centroids(load_embedder(model_name=args.embedder), files, clean=args.clean)
    save_centroids(centroids, args.out)
    for d, path in files.items():
        print(f"  {d:15s} <- {path}")
    print(f"Saved {args.out} ({len(centroids)} domains, embedder {args.embedder or 'all-MiniLM-L6-v2'}"
          f"{', cleaned instructions' if args.clean else ''})")


if __name__ == "__main__":
    main()
