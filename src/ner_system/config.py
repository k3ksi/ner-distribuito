"""Configurazione del sistema, serializzabile in JSON.

Il coordinatore scrive il config risolto dentro la cartella della run;
i worker (processi locali o container Docker) lo rileggono da li,
cosi tutti i processi usano gli stessi iperparametri e lo stesso seed.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Config:
    dataset: str = "wnut_17"
    model_id: str = "distilbert-base-uncased"
    max_length: int = 160
    epochs: int = 4
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    n_workers: int = 3
    rounds: int = 2
    mode: str = "docker"          # "docker" | "local"
    torch_threads: int = 4        # thread torch per worker (16 core / 3-4 worker)

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(dataclasses.asdict(self), fh, indent=2)
        tmp.replace(path)  # scrittura atomica

    @staticmethod
    def from_json(path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            return Config(**json.load(fh))
