"""Pattern FAN-OUT.

Il coordinatore suddivide lo split train in N shard (granularità adattiva:
la dimensione di ogni shard dipende da quantità di dati e numero di
worker, tutti gli shard sono bilanciati) e li distribuisce a N processi
worker coordinati. La suddivisione è deterministica (seed fisso), quindi
replicabile.

Mode "local": i worker girano come processi Python multipli (multiprocessing).
Mode "docker": i worker girano in container Docker (vedi main.py), gli shard
sono file nella cartella della run condivisa nel volume.
"""

from __future__ import annotations

import json
import multiprocessing
import random
from pathlib import Path


def make_shards(train_examples: list[dict], n_workers: int, seed: int,
                run_dir: str | Path) -> list[int]:
    """Shuffle deterministico + partizione bilanciata; scrive shard_k.json."""
    examples = list(train_examples)
    random.Random(seed).shuffle(examples)
    shards = [examples[i::n_workers] for i in range(n_workers)]
    shard_dir = Path(run_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    sizes = []
    for k, shard in enumerate(shards):
        path = shard_dir / f"shard{k}.json"
        path.write_text(json.dumps(
            {"shard": k, "num_rows": len(shard), "rows": shard}, ensure_ascii=False),
            encoding="utf-8")
        sizes.append(len(shard))
    return sizes


def _local_worker_entry(run_dir: str, shard_id: int, round_r: int) -> None:
    # Import locale per evitare import di torch nel processo padre
    from .worker import train_shard
    train_shard(run_dir, shard_id, round_r)


def spawn_local_workers(run_dir: str | Path, n_workers: int, round_r: int) -> None:
    """Fan-out locale: N processi worker paralleli, join alla fine del round."""
    processes = [
        multiprocessing.Process(target=_local_worker_entry,
                                args=(str(run_dir), k, round_r))
        for k in range(n_workers)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
    codes = [p.exitcode for p in processes]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"worker fallati nel round {round_r}: exit codes {codes}")
