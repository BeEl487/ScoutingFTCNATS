"""Parquet-backed raw data store for one match."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class MatchStore:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._rows: dict[str, list] = {}

    def add(self, table: str, row: dict):
        self._rows.setdefault(table, []).append(row)

    def add_many(self, table: str, rows):
        self._rows.setdefault(table, []).extend(rows)

    def save_npy(self, name: str, arr):
        if not name.endswith(".npy"):
            name += ".npy"
        np.save(self.out_dir / name, np.asarray(arr))

    def flush(self):
        """Write all tables to <table>.parquet (overwrites)."""
        for table, rows in self._rows.items():
            df = pd.DataFrame(rows)
            for c in df.columns:
                if df[c].dtype == object and len(df) and all(v is None for v in df[c]):
                    df[c] = pd.Series([None] * len(df), dtype="object")
            df.to_parquet(self.out_dir / f"{table}.parquet", index=False)


def load_match(out_dir) -> dict:
    out = {}
    for p in sorted(Path(out_dir).glob("*.parquet")):
        out[p.stem] = pd.read_parquet(p)
    return out
