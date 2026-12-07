"""Worker di training distribuito (ESECUZIONE MULTIPROCESSO).

Ogni worker è un processo separato (locale con multiprocessing, oppure
container Docker via docker-compose) che:
  1. ritira dal parameter server il modello globale del round corrente;
  2. recupera il proprio shard già tokenizzato dalla cache di memoization;
  3. fine-tuna il modello sul suo shard (AdamW + linear warmup, seed fisso);
  4. valuta sullo split validation;
  5. spinge modello+metriche al parameter server e termina.

Eseguibile via CLI:  python -m ner_system.worker --run-dir RUN --shard-id K --round R
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from .config import Config
from .evaluate import evaluate
from .memoization import tokenize_split
from .metadata import RunMetadata
from .parameter_server import ParameterServer

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def set_seed(seed: int) -> None:
    """Seed casuali FISSATI: repliche deterministiche del run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collate(batch: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padding dinamico al max della batch: pad id=0, mask=0, label=-100."""
    length = max(len(ids) for ids, _ in batch)
    ids, mask, labels = [], [], []
    for sample_ids, sample_labels in batch:
        pad = length - len(sample_ids)
        ids.append(sample_ids + [0] * pad)
        mask.append([1] * len(sample_ids) + [0] * pad)
        labels.append(sample_labels + [-100] * pad)
    return (torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long))


def train_shard(run_dir: str | Path, shard_id: int, round_r: int) -> dict:
    """Ciclo completo del worker per il round corrente. Ritorna le metriche."""
    run_dir = Path(run_dir)
    cfg = Config.from_json(run_dir / "config.json")
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    id2label = {i: name for i, name in enumerate(labels)}

    set_seed(cfg.seed)
    torch.set_num_threads(cfg.torch_threads)
    md = RunMetadata(run_dir)
    ps = ParameterServer(run_dir)

    shard_path = run_dir / "shards" / f"shard{shard_id}.json"
    shard_examples = json.loads(shard_path.read_text(encoding="utf-8"))["rows"]
    global_dir = ps.get_global(round_r)
    tokenizer = AutoTokenizer.from_pretrained(str(global_dir))
    items = tokenize_split(f"shard{shard_id}", shard_examples, tokenizer, cfg,
                           labels, run_dir)
    val_items = tokenize_split("validation",
                               json.loads((DATA_DIR / "wnut_17_validation.json")
                                          .read_text(encoding="utf-8"))["rows"],
                               tokenizer, cfg, labels, run_dir)

    md.log("worker_start", worker=shard_id, round=round_r,
           n_examples=len(items), global_model=str(global_dir))
    print(f"[worker{shard_id}] round {round_r}: {len(items)} esempi, modello globale {global_dir}")

    model = AutoModelForTokenClassification.from_pretrained(str(global_dir))
    loader = torch.utils.data.DataLoader(
        [(it["input_ids"], it["labels"]) for it in items],
        batch_size=cfg.batch_size, shuffle=True, collate_fn=collate, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    total_steps = len(loader) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg.warmup_fraction * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)

    t0 = time.time()
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        for ids, mask, gold in loader:
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.view(-1, len(labels)), gold.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            running += loss.item()
            if step % 25 == 0:
                print(f"[worker{shard_id}] step {step}/{total_steps} loss {running/25:.4f}")
                running = 0.0

    metrics = evaluate(model, val_items, id2label, cfg.torch_threads)
    metrics.update({
        "n_examples": len(items),
        "worker": shard_id,
        "round": round_r,
        "seed": cfg.seed,
        "seconds": round(time.time() - t0, 1),
    })
    print(f"[worker{shard_id}] val P={metrics['precision']:.4f} "
          f"R={metrics['recall']:.4f} F1={metrics['f1']:.4f}")

    out_dir = run_dir / "staging" / f"w{shard_id}r{round_r}"
    model.save_pretrained(out_dir)
    ps.push_update(round_r, shard_id, out_dir, metrics)
    md.log("worker_done", worker=shard_id, round=round_r,
           precision=metrics["precision"], recall=metrics["recall"],
           f1=metrics["f1"], seconds=metrics["seconds"])
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Worker NER distribuito")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    args = ap.parse_args()
    train_shard(args.run_dir, args.shard_id, args.round)


if __name__ == "__main__":
    main()
