# NER distribuito su wnut_17 (Intelligenza artificiale scalabile, UniRoma5)

Sistema di machine learning distribuito che addestra, con fine-tuning
proprio, un modello transformer (DistilBERT) per il task di Named Entity
Recognition sul dataset reale **wnut_17**, guidato da un'
**orchestrazione a granularità adattiva**: il coordinatore partiziona i
dati in shard la cui dimensione si adatta alla quantità di dati e al
numero di worker disponibili, e pilota il training parallelo dei worker
containerizzati.

Modalità: elaborato individuale di implementazione. Pipeline tag: `quercia-7`
(costante `IAS_PIPELINE_TAG` in `src/ner_system/main.py`).

## Componenti di complessità realizzate

| Componente | Come è realizzata nel sistema |
|---|---|
| Task complesso | NER su 13 classi di entità (CoNLL), non semplice classificazione |
| Dati reali | wnut_17 da Hugging Face Datasets, split ufficiali train/validation/test |
| Esecuzione multiprocesso | 1 coordinatore + N processi worker paralleli, coordinati per round |
| Containerizzazione | worker eseguiti in container Docker via `docker-compose` |
| Pattern architetturali | fan-out, parameter server, metadata, memoization (descritti sotto) |

## Pattern implementati

| Pattern | Modulo | Ruolo nel sistema |
|---|---|---|
| Fan-out (fan-in/fan-out pattern) | `ner_system/fanout.py` | il coordinatore suddivide il train in N shard bilanciati e li distribuisce a N worker che addestrano in parallelo; nel fan-in il coordinatore raccoglie gli N modelli aggiornati |
| Parameter server | `ner_system/parameter_server.py` | il coordinatore custodisce il modello globale: ogni worker lo scarica, lo addestra sul proprio shard e riconsegna la versione aggiornata insieme alle proprie metriche; il coordinatore aggrega gli N modelli con FedAvg, pesato per numero di esempi dello shard |
| Metadata | `ner_system/metadata.py` | ogni evento della pipeline (i nomi degli eventi nel JSONL sono in inglese: download, sharding, avvio worker, metriche, aggregazioni) è tracciato con timestamp in `metadata.jsonl`; `summary.json` riassume il run completo, rendendo auditabile quale worker ha prodotto quale modello |
| Step memoization | `ner_system/memoization.py` | la tokenizzazione, funzione pura di (tokenizer, parametri, dati), è calcolata una sola volta per run e memorizzata con chiave sha256 del contenuto; worker e valutazione la recuperano dalla cache senza ricalcolarla |

## Architettura

```text
coordinatore (host)                        worker 0..N-1 (container Docker)
  1. scarica il dataset (API HF)             . scaricano il modello globale
  2. fan-out: divide il train in shard       . lo addestrano sul proprio shard
  3. memoization: tokenizza una volta        . lo valutano su validation
  4. pubblica il modello globale             . riconsegnano modello
                                               aggiornato e metriche
  5. per round: avvia i worker, poi
     aggrega i contributi con FedAvg
  6. valutazione finale su validation/test
```

## Requisiti

* Linux x86_64, Python **3.14** (lo sviluppo usa 3.14.9; nella copia locale i
  wheel in `wheels/` sono cp314)
* Docker con `docker compose` v2 (per la modalità di consegna ufficiale)
* ~12 GB di RAM liberi, 4+ core CPU (GPU non necessaria: torch CPU)
* Accesso alla rete per il download del dataset (API HTTP `datasets-server.huggingface.co`)
  e del modello base `distilbert-base-uncased` da huggingface.co

## Installazione

```bash
cd ner-distribuito
python3.14 -m venv .venv
.venv/bin/pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
# in alternativa tutto dal wheelhouse locale, offline: prima
# scripts/make_wheelhouse.sh (i wheel non sono nel repo pubblico per il
# limite di 100 MB/file di GitHub), poi
.venv/bin/pip install --no-index --find-links=wheels -r requirements.txt
```

## Esecuzione (riproducibilità)

Dalla radice del repository:

```bash
scripts/run_docker.sh      # modalità di consegna: 2 worker in container Docker, 2 round
```

Cosa fa, in ordine:

1. scarica dataset ed etichette in `data/` (se già presenti, li riusa)
2. costruisce l'immagine worker: `docker compose build`
3. partiziona il train in shard deterministici (seed 42)
4. tokenizza tutto una volta (cache di memoization in `runs/<run>/tokenized/`)
5. per ogni round: `docker compose up -d` (i worker addestrano in parallelo),
   ritira i modelli aggiornati dei worker, li aggrega con FedAvg,
   `docker compose down`
6. valuta il modello globale finale su validation e **test split**
7. scrive `runs/<run>/summary.json` con tutte le metriche

A ogni round il coordinatore scrive nel file `.env` il nome della run e il
numero del round, e il compose li passa ai container. I container montano il
repository in `/work`: il codice che gira nei worker è esattamente quello
consegnato.

Versione senza Docker (stessi worker come processi Python multipli,
per verifiche rapide): `scripts/run_local.sh`.

### Riproduzione su Windows

Prerequisiti: Docker Desktop con backend WSL2, Python 3.14 (python.org).
I wheel in `wheels/` sono per Linux (manylinux), quindi su Windows le
dipendenze si installano via pip: la `torch==2.15.0+cpu` richiesta ha il wheel
Windows/cp314 sull'indice CPU di PyTorch. Dentro i container i worker usano
comunque il wheelhouse offline, quindi l'immagine Docker costruita è identica
a quella della copia Linux.

PowerShell, dalla radice del repository:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m ner_system.main --mode docker --workers 2 --rounds 2 --epochs 4 --run-name run1
```

In alternativa, con WSL2 (Ubuntu) valgono le istruzioni Linux alla lettera
(`scripts/run_docker.sh` è bash): tieni il repository nel filesystem ext4 di
WSL, perché su /mnt/c (NTFS) i molti piccoli file della run sono molto lenti.
Nota: `scripts/run_local.sh` richiede bash (Git Bash o WSL).

### Parametri

`python -m ner_system.main --mode docker --workers 2 --rounds 2 --epochs 4 --run-name run1`

* seed: **42**, fissato nel codice (`Config.seed`), applicato a random,
  numpy e torch nei ruoli di coordinatore e worker
* iperparametri di fine-tuning: AdamW lr 2e-5, weight decay 0.01,
  linear warmup 10%, gradient clipping 1.0, batch 16, max length 160
* modello: DistilBERT + head di token classification (13 etichette),
  fine-tuning completo: il modello base non viene usato così com'è

## Output attesi

* `data/wnut_17_*.json`, `data/labels.json`: dataset scaricato (5.690 tweet:
  3.394 train, 1.009 validation, 1.287 test)
* `runs/<run>/shards/`: shard del fan-out
* `runs/<run>/ps/`: parameter server (modelli globali per round, contributi
  per worker)
* `runs/<run>/metadata.jsonl` + `runs/<run>/summary.json`: audit e metriche
* Metrica finale: **precision, recall, F1 entity-level** su validation e
  test, più il breakdown per tipo di entità

## Limiti noti

* Esecuzione CPU-only (DistilBERT su 3.394 esempi train divisi in shard da
  ~1.697: circa 15 minuti per round di worker su CPU moderna); per training
  più veloci aumentare `--epochs`/`--rounds` (costo lineare)
* Il run di consegna (2 round da 4 epoche, 2 worker) ha prodotto F1
  entity-level 0,579 su validation e 0,454 su test: il test di wnut_17
  contiene entità emergenti fuori dominio e un encoder piccolo addestrato
  su 3.4k esempi con due round federativi brevi è in linea con i risultati
  pubblicati per configurazioni comparabili

## Struttura del repository

```text
Dockerfile.worker          immagine dei worker (offline se wheels/ esiste,
                           altrimenti PyPI + indice CPU PyTorch)
docker-compose.yml         N servizi worker, generato dal coordinatore
requirements.txt           pin esatti (Python 3.14, torch CPU)
wheels/                    wheelhouse locale per build offline deterministico
                           (non nel repo pubblico; lo rigenera
                           scripts/make_wheelhouse.sh)
src/ner_system/            modulo principale (main.py = coordinatore)
scripts/run_docker.sh      esecuzione di consegna
scripts/run_local.sh       modalità multiprocesso senza Docker
scripts/make_wheelhouse.sh generazione del wheelhouse
```

Il report PDF dell'elaborato (una pagina, generato localmente) va consegnato
tramite la piattaforma di ateneo e non fa parte del repository.

## Uso di strumenti LLM

L'elaborato è stato sviluppato con l'assistenza di strumenti basati su
LLM (Claude/Hermes Agent per scaffolding del codice e stesura della
documentazione), in conformità alle regole del corso e con dichiarazione
esplicita nel report. Tutto il codice è stato eseguito, verificato e
compreso nelle sue parti principali; le scelte architetturali sono
descritte e giustificate nel report.
