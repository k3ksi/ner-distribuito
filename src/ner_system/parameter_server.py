"""Pattern PARAMETER SERVER.

Il coordinatore è il server dei parametri: pubblica il modello globale
( round 1 = distilbert-base-uncased pre-addestrato; round >1 = modello
aggregato ) in <run>/ps/global/round{r}/. Ogni worker ritira il globale,
lo fine-tuna sul proprio shard e spinge l'update in
<run>/ps/updates/round{r}/worker{k}.safetensors insieme alle metriche.
Il coordinatore aggrega gli update con media pesata FedAvg (peso = numero
di esempi dello shard) e pubblica il nuovo globale.

La comunicazione avviene su filesystem condiviso (volume della run, montato
identico dentro i container Docker), con scritture atomiche tmp+replace per
evitare letture parziali.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
               "added_tokens.json", "merges.txt", "chat_template.jinja")


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


class ParameterServer:
    def __init__(self, run_dir: str | Path):
        self.root = Path(run_dir) / "ps"
        self.root.mkdir(parents=True, exist_ok=True)

    # --- lato server (coordinatore) ------------------------------------
    def publish_base(self, round_r: int, model_dir: str | Path) -> Path:
        """Pubblica il modello iniziale (base pre-addestrato + tokenizer)."""
        model_dir = Path(model_dir)
        dst = self.root / "global" / f"round{round_r}"
        for name in MODEL_FILES:
            src = model_dir / name
            if src.exists():
                _atomic_copy(src, dst / name)
        return dst

    def publish_global(self, round_r: int, state: dict[str, torch.Tensor],
                       template: str | Path) -> Path:
        """Pubblica il modello globale aggregato del round r."""
        dst = self.root / "global" / f"round{round_r}"
        dst.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous().clone() for k, v in state.items()},
                  dst / "model.safetensors")
        for name in MODEL_FILES:
            src = Path(template) / name
            if src.exists() and not (dst / name).exists():
                _atomic_copy(src, dst / name)
        return dst

    def get_global(self, round_r: int) -> Path:
        path = self.root / "global" / f"round{round_r}"
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"modello globale round{round_r} non pubblicato")
        return path

    def push_update(self, round_r: int, worker_id: int, model_dir: str | Path,
                    metrics: dict) -> None:
        """Il worker spinge il proprio modello fine-tunato + metriche."""
        dst = self.root / "updates" / f"round{round_r}"
        dst.mkdir(parents=True, exist_ok=True)
        _atomic_copy(Path(model_dir) / "model.safetensors",
                     dst / f"worker{worker_id}.safetensors")
        (dst / f"worker{worker_id}.metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8")

    def list_updates(self, round_r: int) -> list[dict]:
        d = self.root / "updates" / f"round{round_r}"
        out = []
        for f in sorted(d.glob("worker*.safetensors")):
            wid = int(f.stem.replace("worker", ""))
            metrics = json.loads((d / f"worker{wid}.metrics.json").read_text(encoding="utf-8"))
            out.append({"worker": wid, "path": f, "metrics": metrics})
        return out

    def aggregate(self, round_r: int, template: str | Path) -> Path:
        """FedAvg: media pesata (pesi = n_shard) di tutti gli update del round.

        Carica UN modello alla volta e accumula in fp32: picco di memoria
        contenuto (un modello + accumulatore), essenziale su host con
        limiti di cgroup.
        """
        updates = self.list_updates(round_r)
        if not updates:
            raise RuntimeError(f"nessun update nel round {round_r}")
        weights = [u["metrics"]["n_examples"] for u in updates]
        total = float(sum(weights))
        acc: dict[str, torch.Tensor] | None = None
        for u, w in zip(updates, weights):
            state = load_file(u["path"])
            frac = w / total
            if acc is None:
                acc = {k: v.mul(frac) for k, v in state.items()}
            else:
                for k in acc:
                    acc[k].add_(state[k], alpha=frac)
            del state
        assert acc is not None
        dst = self.publish_global(round_r + 1, acc, template)
        del acc
        return dst
