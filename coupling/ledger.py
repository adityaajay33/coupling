"""Append-only experiment ledger for the auto-research loop."""

from __future__ import annotations

import csv
from pathlib import Path

COLUMNS = [
    "exp_id",
    "track",
    "scene",
    "variant",
    "eager_ms",
    "graph_ms",
    "coupling_ms",
    "subsolver_ms",
    "speedup",
    "vram_mb",
    "pos_rmse",
    "invariant_err",
    "status",
    "notes",
]


def log_result(path: str | Path, row: dict) -> None:
    path = Path(path)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in COLUMNS})
