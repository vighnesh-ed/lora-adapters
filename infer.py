"""Route a query over every trained domain adapter, mix them, and generate an answer.

    python infer.py                                   # interactive loop
    python infer.py --query "How do I hedge currency risk?"
    python infer.py --method sparsemax --temperature 0.1
    python infer.py --method top1                     # always use only the best-matching adapter

Adapters are discovered from adapters/*_adapter (test_adapter is skipped). Routing uses the domains that
have both an adapter and a centroid in centroids.pkl (or --centroids).

Router variants (eval/results/router_ft.md), all off by default:
    python infer.py --centroids centroids_clean.pkl                        # centroids from cue-stripped instructions
    python infer.py --embedder router_models/minilm-domain-ft-clean-e1 --centroids <centroids built with it>
"""
import argparse

from lora_core import (CENTROIDS_PATH, DEFAULT_TEMPERATURE, ROUTING_METHODS, AdapterMixer, Router, answer_query,
                       discover_adapters, load_centroids, load_embedder)


def show(ans):
    r = ans.route
    if r is not None:
        print("  similarity:", "  ".join(f"{d}={s:.3f}" for d, s in r.similarity_dict().items()))
        print(f"  weights ({r.method}, T={r.temperature}):",
              "  ".join(f"{d}={w:.3f}" for d, w in r.weight_dict().items()))
    print(f"  path: {ans.path}   active adapters: {', '.join(ans.active_adapters) or 'none (base model)'}"
          + (f"   [{ans.note}]" if ans.note else ""))
    print(f"  latency: routing {ans.route_ms:.1f} ms, generation {ans.generate_ms:.0f} ms, "
          f"{ans.n_new_tokens} tokens{' (hit max_new_tokens)' if ans.hit_max_tokens else ''}")
    print("\n" + ans.text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", action="append", help="answer this query and exit (repeatable)")
    parser.add_argument("--method", default="softmax", choices=ROUTING_METHODS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--lam", type=float, default=0.0, help="Sparsegen lambda (only for --method sparsegen)")
    parser.add_argument("--fallback_threshold", type=float, default=0.9,
                        help="use only the top adapter when its weight is >= this value; negative disables")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--centroids", default=str(CENTROIDS_PATH))
    parser.add_argument("--embedder", default=None,
                        help="router embedder (default all-MiniLM-L6-v2); centroids must be built with the same one")
    args = parser.parse_args()

    adapters = discover_adapters()
    centroids = load_centroids(args.centroids)
    missing_c = sorted(set(adapters) - set(centroids))
    missing_a = sorted(set(centroids) - set(adapters))
    if missing_c:
        print(f"warning: no centroid for {missing_c}; run build_centroids.py. These adapters will not be routed to.")
    if missing_a:
        print(f"warning: centroids without an adapter are ignored: {missing_a}")
    print(f"Loading base model + adapters: {', '.join(adapters)}")
    mixer = AdapterMixer(adapters)
    router = Router(centroids, embedder=load_embedder(model_name=args.embedder), method=args.method,
                    temperature=args.temperature, lam=args.lam)
    threshold = None if args.fallback_threshold < 0 else args.fallback_threshold

    def run(q):
        show(answer_query(mixer, router, q, fallback_threshold=threshold, max_new_tokens=args.max_new_tokens))

    if args.query:
        for q in args.query:
            print(f"\n=== {q}")
            run(q)
        return
    while True:
        q = input("\nEnter query (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            run(q)


if __name__ == "__main__":
    main()
