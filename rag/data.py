"""Read the CUAD dataset (downloaded by scripts/download_data.py).

CUADv1.json uses the SQuAD question-answering format:
    data -> one entry per contract
         -> paragraphs[0].context = the full contract text
         -> paragraphs[0].qas     = 41 questions, one per clause category,
                                    each with the exact spans lawyers highlighted (or none)

We turn that into two simple things:
    Contract: id, title, agreement type, text
    Label:    contract id, category, list of (start, end) character spans
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CUAD_JSON = DATA_DIR / "CUADv1.json"


@dataclass
class Label:
    category: str                 # e.g. "Non-Compete"
    description: str              # CUAD's plain-English definition of the category
    spans: list[tuple[int, int]] = field(default_factory=list)  # empty = clause not present

    @property
    def present(self) -> bool:
        return bool(self.spans)


@dataclass
class Contract:
    id: str
    title: str
    agreement_type: str
    text: str
    labels: dict[str, Label]


def slug(category: str) -> str:
    """'Rofr/Rofo/Rofn' -> 'rofr_rofo_rofn'. Used as keys in the contracts.clauses column."""
    return re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_")


def _agreement_type(title: str) -> str:
    """'LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT' -> 'distributor agreement'.

    Titles come in a few formats, so we take the last phrase ending in AGREEMENT (or CONTRACT).
    """
    found = re.findall(r"([A-Za-z][A-Za-z &,]*?(?:AGREEMENT|Agreement|CONTRACT|Contract))", title.replace("_", " "))
    return re.sub(r"\s+", " ", found[-1]).strip(" -").lower() if found else "other"


def load_contracts(subset: int = 0, seed: int = 42) -> list[Contract]:
    """Load contracts with their labels. subset > 0 picks a fixed random sample (same every run)."""
    if not CUAD_JSON.exists():
        raise FileNotFoundError(f"{CUAD_JSON} not found. Run: uv run python scripts/download_data.py")
    raw = json.loads(CUAD_JSON.read_text())["data"]
    contracts = []
    for entry in raw:
        para = entry["paragraphs"][0]
        text = para["context"]
        labels = {}
        for qa in para["qas"]:
            category = qa["id"].split("__")[-1]
            description = qa["question"].split("Details:", 1)[-1].strip()
            spans = sorted({(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]})
            labels[category] = Label(category, description, spans)
        title = entry["title"]
        contracts.append(Contract(title, title, _agreement_type(title), text, labels))
    if subset:
        contracts = random.Random(seed).sample(contracts, subset)
    return contracts


def split_contracts(contracts: list[Contract], test_fraction: float, seed: int = 42):
    """Split by contract, so no contract's questions appear in both tune and test sets."""
    ids = sorted(c.id for c in contracts)
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids) * test_fraction)
    test = set(ids[:n_test])
    return [c for c in contracts if c.id not in test], [c for c in contracts if c.id in test]