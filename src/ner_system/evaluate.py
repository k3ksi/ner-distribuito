"""Valutazione entity-level: precision, recall, F1 (metriche per entitaà).

Implementazione propria (nessuna dipendenza): estrae le entitaà complete
(dalla sequenza BIO/IOP) da gold e predizioni e conta la corrispondenza
STRETTA span+tipo, esattamente la semantica usata dallo standard seqeval
per le metriche micro NER. Le predizioni sono allineate alle PAROLE (i
sotto-token con label -100 non partecipano).
"""

from __future__ import annotations

import torch


def _extract_entities(seq: list[str]) -> set[tuple[int, int, str]]:
    """Entitaà = span contiguo non-O con tipo B-<X>/I-<X>/IOP-<X> coerente."""
    entities: set[tuple[int, int, str]] = set()
    start = None
    etype = None
    for i, lab in enumerate(seq + ["O"]):
        if lab == "O":
            if start is not None:
                entities.add((start, i, etype))
                start = None
            continue
        pfx, _, typ = lab.partition("-")
        if pfx == "B" or start is None:
            if start is not None:
                entities.add((start, i, etype))
            start, etype = i, typ
        elif typ != etype:  # tipo incoerente: chiudi e riparti
            entities.add((start, i, etype))
            start, etype = i, typ
    return entities


def _micro(y_true: list[list[str]], y_pred: list[list[str]]) -> tuple[float, float, float]:
    tp = n_true = n_pred = 0
    for t, p in zip(y_true, y_pred):
        et, ep = _extract_entities(t), _extract_entities(p)
        tp += len(et & ep)
        n_true += len(et)
        n_pred += len(ep)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _per_type_report(y_true: list[list[str]], y_pred: list[list[str]]) -> dict:
    types = sorted({e[2] for s in y_true for e in _extract_entities(s)} |
                   {e[2] for s in y_pred for e in _extract_entities(s)})
    report: dict[str, dict[str, float]] = {}
    for typ in types:
        tp = n_true = n_pred = 0
        for t, p in zip(y_true, y_pred):
            et = {e for e in _extract_entities(t) if e[2] == typ}
            ep = {e for e in _extract_entities(p) if e[2] == typ}
            tp += len(et & ep)
            n_true += len(et)
            n_pred += len(ep)
        pr = tp / n_pred if n_pred else 0.0
        rc = tp / n_true if n_true else 0.0
        report[typ] = {"precision": pr, "recall": rc,
                       "f1": 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0,
                       "support": n_true}
    return report


def predict_word_labels(model, tokenized_items: list[dict],
                        id2label: dict[int, str], torch_threads: int = 4) -> list[list[str]]:
    """Restituisce, per ogni esempio, la sequenza di etichette predette
    sulle parole (posizioni con label != -100)."""
    torch.set_num_threads(torch_threads)
    model.eval()
    device = next(model.parameters()).device
    out_labels: list[list[str]] = []
    with torch.no_grad():
        for item in tokenized_items:
            ids = torch.tensor([item["input_ids"]], device=device)
            mask = torch.tensor([[1] * len(item["input_ids"])], device=device)
            logits = model(input_ids=ids, attention_mask=mask).logits[0]
            preds = []
            for pos, lab in enumerate(item["labels"]):
                if lab == -100:
                    continue
                preds.append(id2label[int(logits[pos].argmax())])
            out_labels.append(preds)
    return out_labels


def gold_word_labels(tokenized_items: list[dict],
                     id2label: dict[int, str]) -> list[list[str]]:
    """Etichette gold sulle stesse posizioni delle predizioni."""
    return [[id2label[lab] for lab in item["labels"] if lab != -100]
            for item in tokenized_items]


def evaluate(model, tokenized_items: list[dict], id2label: dict[int, str],
             torch_threads: int = 4) -> dict:
    """Metriche entity-level micro + report per tipo di entitaà."""
    y_true = gold_word_labels(tokenized_items, id2label)
    y_pred = predict_word_labels(model, tokenized_items, id2label, torch_threads)
    precision, recall, f1 = _micro(y_true, y_pred)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": _per_type_report(y_true, y_pred),
    }
