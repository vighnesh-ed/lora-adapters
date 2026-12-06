"""Rebuild centroids.pkl: one mean MiniLM embedding of the training instructions per domain.

    python build_centroids.py                         # every data/<domain>.jsonl -> centroids.pkl
    python build_centroids.py --use finance=data/backup/finance_backup.jsonl --out other.pkl

--use DOMAIN=PATH replaces (or adds) the data file used for one domain; handy for comparisons.
"""
import argparse

from lora_core import CENTROIDS_PATH, DATA_DIR, build_centroids, domain_data_files, load_embedder, save_centroids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=str(DATA_DIR))
    parser.add_argument("--out", default=str(CENTROIDS_PATH))
    parser.add_argument("--use", action="append", default=[], metavar="DOMAIN=PATH")
    args = parser.parse_args()

    files = domain_data_files(args.data_dir)
    for item in args.use:
        domain, path = item.split("=", 1)
        files[domain] = path
    centroids = build_centroids(load_embedder(), files)
    save_centroids(centroids, args.out)
    for d, path in files.items():
        print(f"  {d:15s} <- {path}")
    print(f"Saved {args.out} ({len(centroids)} domains)")


if __name__ == "__main__":
    main()
