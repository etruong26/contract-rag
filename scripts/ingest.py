"""Phase 1: load contracts, chunk them, embed the chunks, write everything to Postgres.

    uv run python scripts/ingest.py                                   # baseline settings
    uv run python scripts/ingest.py --set chunking.size_chars=500     # another chunk set, stored alongside

Re-running with the same settings replaces that chunk set; other chunk sets are untouched.
"""
import argparse
import time

from rag.chunking import chunk_text
from rag.config import chunk_tag, load_config
from rag.data import load_contracts
from rag.db import connect
from rag.embed import Embedder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], help="override, e.g. chunking.size_chars=500")
    args = ap.parse_args()
    cfg = load_config(args.set)
    tag = chunk_tag(cfg)
    c = cfg["chunking"]

    contracts = load_contracts(cfg["data"]["subset"])
    print(f"Loaded {len(contracts)} contracts. Chunk set: {tag}")
    embedder = Embedder(cfg)
    t0 = time.time()

    with connect() as conn:
        # Contracts table: insert or update the basic fields.
        for ct in contracts:
            conn.execute(
                """insert into contracts (id, title, agreement_type, char_count) values (%s, %s, %s, %s)
                   on conflict (id) do update set agreement_type = excluded.agreement_type,
                                                  char_count = excluded.char_count""",
                (ct.id, ct.title, ct.agreement_type, len(ct.text)))
        conn.execute("delete from chunks where config_tag = %s", (tag,))

        total = 0
        for i, ct in enumerate(contracts, start=1):
            chunks = chunk_text(ct.text, c["strategy"], c["size_chars"], c["overlap_chars"])
            vectors = embedder.embed_documents([ch.text for ch in chunks])
            with conn.cursor() as cur:
                cur.executemany(
                    """insert into chunks (contract_id, config_tag, chunk_index, char_start, char_end,
                                           section, content, embedding)
                       values (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    [(ct.id, tag, ch.index, ch.start, ch.end, ch.section, ch.text, v)
                     for ch, v in zip(chunks, vectors)])
            total += len(chunks)
            if i % 10 == 0 or i == len(contracts):
                print(f"  {i}/{len(contracts)} contracts, {total} chunks, {time.time() - t0:.0f}s")

    print(f"Done: {total} chunks in {time.time() - t0:.0f}s "
          f"(avg {total / max(len(contracts), 1):.0f} chunks per contract)")


if __name__ == "__main__":
    main()