"""Load config.yaml, apply command-line overrides, and expose it as a nested dict.

Overrides use dotted keys so one experiment changes one value:
    load_config(["retrieval.semantic_weight=0.5", "rerank.enabled=true"])
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # puts DATABASE_URL and ANTHROPIC_API_KEY into os.environ


def _parse_value(raw: str):
    # yaml.safe_load turns "true" into True, "0.5" into 0.5, "hybrid" into "hybrid".
    return yaml.safe_load(raw)


def load_config(overrides: list[str] | None = None, path: Path | None = None) -> dict:
    cfg = yaml.safe_load((path or ROOT / "config.yaml").read_text())
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(raw)
    return cfg


def chunk_tag(cfg: dict) -> str:
    """A short name for the chunking + embedding settings, e.g. 'recursive-1000-150-bge-small'.

    Chunks are stored under this tag, so changing chunk size creates a new set of rows
    instead of overwriting the old ones, and searches always use matching chunks.
    """
    c, e = cfg["chunking"], cfg["embedding"]
    model = e["model"].split("/")[-1].replace("-en-v1.5", "")
    if e["backend"] != "local":
        model = e["backend"]
    return f"{c['strategy']}-{c['size_chars']}-{c['overlap_chars']}-{model}"


def config_hash(cfg: dict) -> str:
    """Fingerprint of the whole config, stored with every experiment result."""
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:8]


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)