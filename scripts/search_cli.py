"""Phase 2: try a search from the terminal and see both ranks for every result.

    uv run python scripts/search_cli.py "non-compete" --mode hybrid
    uv run python scripts/search_cli.py "governing law" --mode keyword --contract "LIMEENERGYCO..."
"""
import argparse
import textwrap

from rag.config import load_config
from rag.search import Searcher
from rag.tracing import setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", choices=["keyword", "semantic", "hybrid", "bm25", "hybrid_bm25"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--contract", default=None, help="limit to one contract id")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    overrides = args.set + (["rerank.enabled=true"] if args.rerank else [])
    cfg = load_config(overrides)
    setup(cfg)
    hits = Searcher(cfg).search(args.query, top_k=args.k, contract_id=args.contract, mode=args.mode)
    for i, h in enumerate(hits, start=1):
        print(f"\n#{i}  score={h.score:.4f}  keyword_rank={h.keyword_rank}  semantic_rank={h.semantic_rank}")
        print(f"    {h.contract_id}  |  {h.section or '-'}  |  chars {h.char_start}-{h.char_end}")
        print(textwrap.indent(textwrap.shorten(h.content, 300), "    "))


if __name__ == "__main__":
    main()