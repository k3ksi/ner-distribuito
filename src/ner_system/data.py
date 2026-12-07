"""Accesso al dataset reale wnut_17 (Hugging Face Datasets).

Il download usa i parquet ufficiali della conversione automatica del
repository leondz/wnut_17 (branch refs/convert/parquet), che contengono
gli split pubblichi train/validation/test con le etichette intere
ClassLabel ufficiali. Le liste di etichette sono prese dallo script del
builder HF (WNUT_17). I dati grezzi vengono salvati localmente in data/
perché sono la sorgente immutabile da cui si generano gli shard.

wnut_17: tweet crowdsourced annotati per NER su entitaà emergenti e rare
(11 classi ufficiali, formato CoNLL).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import requests
import pyarrow.parquet as pq

PARQUET_URL = ("https://huggingface.co/datasets/leondz/wnut_17/resolve/"
               "refs%2Fconvert%2Fparquet/wnut_17/{split}/0000.parquet")

# Etichette ufficiali ClassLabel (ordine = id interi), dallo script del
# builder HF leondz/wnut_17.
OFFICIAL_LABELS = [
    "O",
    "B-corporation", "I-corporation",
    "B-creative-work", "I-creative-work",
    "B-group", "I-group",
    "B-location", "I-location",
    "B-person", "I-person",
    "B-product", "I-product",
]

SPLITS = ("train", "validation", "test")


def fetch_labels(dataset: str, cache_path: str | Path) -> list[str]:
    """Etichette NER ufficiali del dataset (ordine = id interi dei ner_tags)."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(OFFICIAL_LABELS, ensure_ascii=False),
                          encoding="utf-8")
    return list(OFFICIAL_LABELS)


def fetch_split(dataset: str, split: str, out_path: str | Path) -> dict:
    """Scarica lo split ufficiale come parquet e lo converte in JSON locale."""
    out_path = Path(out_path)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    resp = requests.get(PARQUET_URL.format(split=split), timeout=180)
    resp.raise_for_status()
    table = pq.read_table(io.BytesIO(resp.content))
    cols = table.to_pydict()
    rows = [{"id": str(cid), "tokens": toks, "ner_tags": tags}
            for cid, toks, tags in zip(cols["id"], cols["tokens"], cols["ner_tags"])]
    record = {"dataset": dataset, "split": split, "num_rows": len(rows), "rows": rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    print(f"  [data] {split}: {len(rows)} esempi")
    return record


def ensure_dataset(data_dir: str | Path, dataset: str) -> list[str]:
    """Scarica tutti gli split (se mancanti) e restituisce le etichette."""
    data_dir = Path(data_dir)
    labels = fetch_labels(dataset, data_dir / "labels.json")
    for split in SPLITS:
        fetch_split(dataset, split, data_dir / f"{dataset}_{split}.json")
    return labels


def load_split(data_dir: str | Path, dataset: str, split: str) -> list[dict]:
    path = Path(data_dir) / f"{dataset}_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))["rows"]
