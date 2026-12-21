"""Product catalog + item embeddings, loaded once."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Catalog:
    items: list[dict]
    emb: np.ndarray            # (n_items, d) L2-normalised
    by_id: dict[int, dict]
    index: dict[int, int]      # product id -> row

    @classmethod
    def load(cls, data_dir: Path) -> "Catalog":
        items = json.loads((data_dir / "catalog.json").read_text(encoding="utf-8"))
        emb = np.load(data_dir / "item_embeddings.npy").astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        return cls(items, emb, {p["id"]: p for p in items}, {p["id"]: i for i, p in enumerate(items)})

    @property
    def n(self) -> int:
        return len(self.items)

    def ids(self, rows) -> list[int]:
        return [self.items[r]["id"] for r in rows]

    def categories(self) -> list[tuple[str, str]]:
        seen: dict[str, str] = {}
        for p in self.items:
            seen.setdefault(p["category"], p["category_ar"])
        return list(seen.items())
