"""Coordinatore del sistema (PROCESSO PRINCIPALE).

Orchestrazione a granularità adattiva: il coordinatore decide la
dimensione degli shard in base alla quantità di dati e al numero di
worker disponibili, e pilota l'intero workflow distribuito:

  1. scarica il dataset reale wnut_17 (API HTTP Hugging Face)
  2. FAN-OUT: partizione train in N shard deterministici
  3. MEMOIZATION: tokenizza tutto UNA sola volta, cache per i worker
  4. PARAMETER SERVER: pubblica il modello globale, ritira gli update,
     aggrega con FedAvg, pubblica il globale del round successivo
  5. ESECUZIONE MULTIPROCESSO: worker come processi locali O container
     Docker (docker-compose), coordinati da questo processo
  6. METADATA: ogni evento è tracciato; al termine summary.json con
     le metriche entity-level (precision/recall/F1) su validation e test

Uso:
  python -m ner_system.main --mode docker --workers 3 --rounds 2
  python -m ner_system.main --mode local  --workers 2 --rounds 1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .config import Config
from .data import ensure_dataset, load_split
from .evaluate import evaluate
from .fanout import make_shards, spawn_local_workers
from .memoization import tokenize_split
from .metadata import RunMetadata
from .parameter_server import ParameterServer
from .worker import set_seed

# Identificativo della pipeline, richiesto dalle specifiche dell'elaborato.
IAS_PIPELINE_TAG = "quercia-7"

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_TEMPLATE = """# Generato dal coordinatore ({n} worker). Ogni worker è un container
# Docker dedicato: ritira il modello globale dal parameter server,
# addestra sul proprio shard, spinge l'update. Round e run passati via .env.
services:
{services}
"""

SERVICE_TEMPLATE = """  worker{k}:
    build:
      context: .
      dockerfile: Dockerfile.worker
    image: ias-ner-worker:1.0
    working_dir: /work
    volumes:
      - .:/work
    environment:
      PYTHONPATH: /work/src
      OMP_NUM_THREADS: "4"
    command: ["python", "-m", "ner_system.worker",
              "--run-dir", "/work/runs/${{RUN}}",
              "--shard-id", "{k}",
              "--round", "${{ROUND}}"]
    cpus: 4
    mem_limit: 3g
    restart: "no"
"""


def generate_compose(n_workers: int) -> None:
    services = "".join(SERVICE_TEMPLATE.format(k=k) for k in range(n_workers))
    (REPO_ROOT / "docker-compose.yml").write_text(
        COMPOSE_TEMPLATE.format(n=n_workers, services=services), encoding="utf-8")


def run_docker_round(run_name: str, run_dir: Path, n_workers: int,
                     round_r: int, md: RunMetadata, timeout_s: int = 14400) -> None:
    """Avvia i container worker per il round, attende gli update, li spegne."""
    (REPO_ROOT / ".env").write_text(f"RUN={run_name}\nROUND={round_r}\n", encoding="utf-8")
    md.log("compose_up", round=round_r, workers=n_workers)
    subprocess.run(["docker", "compose", "up", "-d"], cwd=REPO_ROOT, check=True)
    updates = run_dir / "ps" / "updates" / f"round{round_r}"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if all((updates / f"worker{k}.metrics.json").exists() for k in range(n_workers)):
            break
        time.sleep(15)
    else:
        raise TimeoutError(f"round {round_r}: update mancanti dopo {timeout_s}s")
    subprocess.run(["docker", "compose", "down"], cwd=REPO_ROOT, check=True)
    md.log("compose_down", round=round_r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Coordinatore NER distribuito")
    ap.add_argument("--mode", choices=["docker", "local"], default="docker")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--run-name", default="run1")
    args = ap.parse_args()

    run_dir = REPO_ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config(n_workers=args.workers, rounds=args.rounds,
                 epochs=args.epochs, mode=args.mode)
    cfg.to_json(run_dir / "config.json")
    md = RunMetadata(run_dir)
    md.log("run_start", tag=IAS_PIPELINE_TAG, mode=cfg.mode,
           workers=cfg.n_workers, rounds=cfg.rounds, seed=cfg.seed)

    set_seed(cfg.seed)
    torch.set_num_threads(4)
    t_start = time.time()

    # --- dataset reale + labels ------------------------------------------
    labels = ensure_dataset(REPO_ROOT / "data", cfg.dataset)
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}
    splits = {s: load_split(REPO_ROOT / "data", cfg.dataset, s)
              for s in ("train", "validation", "test")}
    md.log("dataset_ready", **{s: len(v) for s, v in splits.items()},
           n_labels=len(labels))

    # --- fan-out: shard bilanciati a granularità adattiva ---------------
    sizes = make_shards(splits["train"], cfg.n_workers, cfg.seed, run_dir)
    md.log("fanout", shard_sizes=sizes)

    # --- memoization: tokenizzazione unica per tutta la run --------------
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    for k in range(cfg.n_workers):
        shard_rows = json.loads((run_dir / "shards" / f"shard{k}.json")
                                .read_text(encoding="utf-8"))["rows"]
        tokenize_split(f"shard{k}", shard_rows, tokenizer, cfg, labels, run_dir)
    tokenize_split("validation", splits["validation"], tokenizer, cfg, labels, run_dir)
    tokenize_split("test", splits["test"], tokenizer, cfg, labels, run_dir)

    # --- parameter server: modello globale round 1 ------------------------
    base_dir = run_dir / "staging" / "base"
    AutoModelForTokenClassification.from_pretrained(
        cfg.model_id, num_labels=len(labels),
        id2label=id2label, label2id=label2id).save_pretrained(base_dir)
    tokenizer.save_pretrained(base_dir)
    ps = ParameterServer(run_dir)
    ps.publish_base(1, base_dir)

    # --- cicli di training distribuito + aggregazione FedAvg -------------
    if cfg.mode == "docker":
        generate_compose(cfg.n_workers)
    per_round: dict[int, list[dict]] = {}
    for r in range(1, cfg.rounds + 1):
        md.log("round_start", round=r)
        if cfg.mode == "docker":
            run_docker_round(args.run_name, run_dir, cfg.n_workers, r, md)
        else:
            spawn_local_workers(run_dir, cfg.n_workers, r)
        updates = ps.list_updates(r)
        if len(updates) != cfg.n_workers:
            raise RuntimeError(f"round {r}: attesi {cfg.n_workers} update, "
                               f"ricevuti {len(updates)}")
        per_round[r] = [{"worker": u["worker"], **{k: v for k, v in u["metrics"].items()
                                                   if k not in ("worker",)}} for u in updates]
        new_global = ps.aggregate(r, template=ps.get_global(1))
        md.log("aggregated", round=r, global_dir=str(new_global),
               weights=[u["metrics"]["n_examples"] for u in updates])

    # --- valutazione finale sugli split oficiali --------------------------
    final_dir = ps.get_global(cfg.rounds + 1)
    model = AutoModelForTokenClassification.from_pretrained(str(final_dir))
    val_items = tokenize_split("validation", splits["validation"], tokenizer,
                               cfg, labels, run_dir)
    test_items = tokenize_split("test", splits["test"], tokenizer, cfg, labels, run_dir)
    val_metrics = evaluate(model, val_items, id2label, cfg.torch_threads)
    test_metrics = evaluate(model, test_items, id2label, cfg.torch_threads)

    summary = {
        "pipeline_tag": IAS_PIPELINE_TAG,
        "mode": cfg.mode,
        "seed": cfg.seed,
        "dataset": cfg.dataset,
        "model": cfg.model_id,
        "split_sizes": {s: len(v) for s, v in splits.items()},
        "shard_sizes": sizes,
        "workers": cfg.n_workers,
        "rounds": cfg.rounds,
        "epochs": cfg.epochs,
        "per_round_worker_val_metrics": per_round,
        "final_model_dir": str(final_dir),
        "validation_metrics": {k: v for k, v in val_metrics.items() if k != "report"},
        "test_metrics": {k: v for k, v in test_metrics.items() if k != "report"},
        "test_report_per_entity": test_metrics["report"],
        "total_seconds": round(time.time() - t_start, 1),
    }
    md.write_summary(summary)
    md.log("run_end", test_f1=test_metrics["f1"], total_seconds=summary["total_seconds"])

    print("\n===== RISULTATI FINALI =====")
    print(f"pipeline tag: {IAS_PIPELINE_TAG} | seed: {cfg.seed} | mode: {cfg.mode}")
    print(f"split: {summary['split_sizes']} | shard: {sizes}")
    for split_name, m in (("validation", val_metrics), ("test", test_metrics)):
        print(f"{split_name:11s} precision={m['precision']:.4f} "
              f"recall={m['recall']:.4f} F1={m['f1']:.4f}")
    print(f"summary: {md.summary_path}")


if __name__ == "__main__":
    main()
