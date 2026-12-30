"""Where things live. Everything is relative to one data directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def default(cls) -> Paths:
        return cls(Path(os.environ.get("LIMBLIGHT_DATA", "data")).resolve())

    @property
    def raw(self):
        return self.root / "raw"

    @property
    def exo_transmit(self):
        """Exo-Transmit checkout; set LIMBLIGHT_EXO_TRANSMIT to reuse one you already have."""
        return Path(os.environ.get("LIMBLIGHT_EXO_TRANSMIT", self.raw / "Exo_Transmit"))

    @property
    def catalogue_xml(self):
        return self.raw / "systems.xml.gz"

    @property
    def bronze(self):
        return self.root / "bronze"

    @property
    def gold(self):
        return self.root / "gold"

    @property
    def warehouse(self):
        return self.root / "limblight.duckdb"

    @property
    def opacity_cache(self):
        return self.root / "cache" / "opacities.npz"

    @property
    def sims(self):
        return self.root / "sims"

    @property
    def model(self):
        """Your own training run if there is one, else the network shipped with the repository."""
        own = self.root / "model" / "retrieval.pt"
        shipped = Path(__file__).resolve().parents[2] / "models" / "retrieval.pt"
        return own if own.exists() or not shipped.exists() else shipped

    @property
    def web(self):
        return self.root / "web"
