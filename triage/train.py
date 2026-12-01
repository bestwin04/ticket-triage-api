"""CLI: python -m triage.train [--out models] [--per-class 60]"""
from __future__ import annotations

import argparse
import csv

from .data import generate_tickets
from .model import save, train


def read_csv(path: str) -> tuple[list[str], list[str]]:
    """Read a CSV with `text` and `label` columns."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "text" not in rows[0] or "label" not in rows[0]:
        raise ValueError("CSV must have 'text' and 'label' columns and at least one row")
    rows = [r for r in rows if r["text"].strip() and r["label"].strip()]
    return [r["text"] for r in rows], [r["label"] for r in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv", help="train on your own CSV (columns: text,label) instead of synthetic data")
    a = ap.parse_args(argv)
    texts, labels = read_csv(a.csv) if a.csv else generate_tickets(a.per_class, a.seed)
    res = train(texts, labels)
    save(res, a.out)
    print(f"accuracy={res.metrics['accuracy']} saved to {a.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
