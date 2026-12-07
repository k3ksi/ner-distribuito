"""Pattern MEMOIZATION (step memoization).

La tokenizzazione di un intero split è pura e costosa: stesso tokenizer,
stessi parametri, stessi token in ingresso -> stesso output. Per questo il
coordinatore la calcola UNA sola volta per run, la indicizza con un hash
sha256 del contenuto e la salva in <run>/tokenized/. Worker e valutazione
finale, anche in container Docker separati e su round diversi, riutilizzano
il file: se la chiave di cache coincide, la tokenizzazione NON viene
ricalcolata. Senza memoization ogni worker ripeterebbe la stessa
tokenizzazione dello shard a ogni round.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def _content_key(model_id: str, max_length: int, labels: list[str],
                 examples: list[dict]) -> str:
    """Chiave di cache deterministica sul contenuto (modello+parametri+dati)."""
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    h.update(str(max_length).encode("utf-8"))
    h.update(json.dumps(labels, ensure_ascii=False).encode("utf-8"))
    for ex in examples:
        h.update(json.dumps([ex["tokens"], ex["ner_tags"]], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def tokenize_example(tokenizer, tokens: list[str], ner_tags: list[int],
                     max_length: int) -> dict:
    """Allineamento token->etichetta con is_split_into_words.

    I sotto-token di WordPiece ereditano -100 (vengono ignorati dalla loss e
    dal matching); ogni parola corrisponde al PRIMO sotto-token con id parola
    valido. Labels e input_ids hanno stessa lunghezza.
    """
    enc = tokenizer(tokens, is_split_into_words=True, truncation=True,
                    max_length=max_length, add_special_tokens=True)
    word_ids = enc.word_ids()
    labels, prev = [], None
    for wid in word_ids:
        if wid is None:
            labels.append(-100)               # CLS/SEP/padding
        elif wid == prev:
            labels.append(-100)               # sotto-token ridondante
        else:
            labels.append(ner_tags[wid] if wid < len(ner_tags) else -100)
        prev = wid
    return {"input_ids": enc["input_ids"], "labels": labels}


def tokenize_split(name: str, examples: list[dict], tokenizer, cfg,
                   labels: list[str], run_dir: str | Path) -> list[dict]:
    """Tokenizza (o recupera dalla cache) uno split/shard. Ritorna la lista
    di dict {input_ids, labels} allineati parola per parola."""
    run_dir = Path(run_dir)
    out_path = run_dir / "tokenized" / f"{name}.json.gz"
    key = _content_key(cfg.model_id, cfg.max_length, labels, examples)
    if out_path.exists():
        with gzip.open(out_path, "rt", encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached.get("key") == key:
            print(f"  [memo] {name}: tokenizzazione recuperata dalla cache ({len(cached['items'])} esempi)")
            return cached["items"]
    items = [tokenize_example(tokenizer, ex["tokens"], ex["ner_tags"], cfg.max_length)
             for ex in examples]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump({"key": key, "name": name, "items": items}, fh, ensure_ascii=False)
    tmp.replace(out_path)
    print(f"  [memo] {name}: tokenizzazione calcolata e memorizzata ({len(items)} esempi)")
    return items
