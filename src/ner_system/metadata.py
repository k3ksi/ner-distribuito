"""Pattern METADATA.

Ogni evento significativo della pipeline (download, sharding, avvio worker,
training, push di un update, aggregazione, valutazione finale) viene
tracciato con timestamp in un log JSONL, e al termine viene scritto un
summary JSON complessivo. Il metadata è ciò che rende il run auditabile:
chi scarica il repository può capire quale worker ha prodotto quale
modello, con quali metriche, in quale round.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class RunMetadata:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "metadata.jsonl"
        self.summary_path = self.run_dir / "summary.json"

    def log(self, event: str, **data) -> None:
        """Appende un evento (JSON su una riga) al log della run."""
        record = {"ts": time.time(), "event": event, **data}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_summary(self, summary: dict) -> None:
        tmp = self.summary_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        tmp.replace(self.summary_path)
