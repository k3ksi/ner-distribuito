# Guida all'esecuzione dell'elaborato (NER distribuito wnut_17)

Macchina di riferimento: Arch Linux, 16 core, ~46 GB RAM, Python 3.14,
Docker con docker compose v2. Tutte le operazioni si svolgono nel tuo
terminale (nessun comando richiede sudo dopo l'installazione di Docker).

## 0. Prerequisiti (una sola volta)

Docker (già installato sulla tua macchina):

    sudo pacman -S docker docker-compose
    sudo systemctl enable --now docker
    sudo usermod -aG docker andrea

Poi servono logout e login (il gruppo docker vale solo per le sessioni
nuove). Verifica:

    docker ps

Deve elencare i container in esecuzione (nessuno, al primo avvio) senza
errori di permesso. Se non vuoi fare logout, alternativa temporanea
(fino al riavvio del daemon):

    sudo chmod 666 /var/run/docker.sock

Controlli prima del run:

    free -h          # servono almeno ~12 GB "available"
    df -h /home      # servono ~3 GB liberi
    nproc            # core disponibili

## 1. Ambiente Python (una sola volta)

    cd ~/Desktop/ner-distribuito
    python3.14 -m venv .venv
    .venv/bin/pip install "torch==2.15.0+cpu" \
        --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/pip install -r requirements.txt

Verifica:

    .venv/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"

Nota: se PyPI è filtrato dalla rete, installa tutto dal wheelhouse locale
(`scripts/make_wheelhouse.sh` lo genera, `wheels/` è nella copia locale):

    .venv/bin/pip install --no-index --find-links=wheels -r requirements.txt

## 2. Immagine Docker dei worker (una sola volta, ~2-4 minuti)

    cd ~/Desktop/ner-distribuito
    docker compose build

Verifica (deve stampare "uid=1000(iasworker)"):

    docker run --rm -v "$PWD:/work" -w /work ias-ner-worker:1.0 id

## 3. Esecuzione ufficiale (quella di consegna)

Apri un terminale dedicato e lancia:

    cd ~/Desktop/ner-distribuito
    bash scripts/run_docker.sh

Cosa succede, in ordine:

1. Scarica dataset ed etichette in `data/` (se mancanti, ~1 minuto,
   servono huggingface.co e il CDN jsDelivr)
2. Tokenizza e partiziona i dati (memoization + fan-out, ~2 minuti)
3. Pubblica il modello globale iniziale nel parameter server
4. Round 1: `docker compose up -d` (2 worker containerizzati, ~15 min)
5. Il coordinatore aggrega i modelli aggiornati (FedAvg) e pubblica il nuovo
   modello globale
6. Round 2: stessa procedura, ~10 min
7. Valutazione finale su validation e test split (~5-10 min)
8. Stampa i risultati e scrive `runs/run1/summary.json`

Tempo totale atteso: sui 30 minuti (il run di consegna è durato 25 minuti
e mezzo). Il terminale resta aperto con tutti i log; per fermare: Ctrl+C e
poi `docker compose down`.

## 3b. Esecuzione su Windows

Prerequisiti: Docker Desktop (backend WSL2) e Python 3.14 da python.org.
PowerShell, dalla cartella del repository:

    py -3.14 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    $env:PYTHONPATH = "src"
    python -m ner_system.main --mode docker --workers 2 --rounds 2 --epochs 4 --run-name run1

Nota: `wheels/` contiene wheel manylinux (Linux), quindi su Windows torch e
le dipendenze si installano via pip; dentro i container la build resta offline
dal wheelhouse, perché l'immagine è Linux a tutti gli effetti. Verifica che
Docker Desktop sia attivo con `docker compose version`. Alternativa: WSL2 con
le istruzioni identiche al punto 3 (tieni il repository sul filesystem ext4 di
WSL, non su /mnt/c: i molti piccoli file su NTFS sono molto lenti).

## 4. Monitoraggio (da un secondo terminale)

    cd ~/Desktop/ner-distribuito
    docker compose ps                                   # stato container
    docker compose logs -f worker0                      # log worker
    tail -f runs/run1/metadata.jsonl                    # eventi pipeline

## 5. Fine del run: risultati attesi

Output finale a schermo:

    ===== RISULTATI FINALI =====
    pipeline tag: quercia-7 | seed: 42 | mode: docker
    split: {'train': 3394, 'validation': 1009, 'test': 1287} | shard: [...]
    validation  precision=...  recall=...  F1=...
    test        precision=...  recall=...  F1=...

Sul run di consegna (2 worker, 2 round da 4 epoche) i valori misurati sono:
F1 entity-level dei worker su validation 0,51-0,52 al round 1 e 0,56-0,57 al
round 2 (il round 2 parte dal modello aggregato FedAvg); modello finale
validation F1=0,579 e test F1=0,454.

File prodotti:

    runs/run1/summary.json      metriche complete (serve per il report)
    runs/run1/metadata.jsonl    audit completo degli eventi
    runs/run1/ps/               modelli globali e contributi dei worker

Genera il report PDF:

    .venv/bin/python report/make_report.py --run-name run1

## 6. Ripartire da zero (run pulita)

    cd ~/Desktop/ner-distribuito
    rm -rf runs/run1
    bash scripts/run_docker.sh

Se un run precedente usava la vecchia immagine (i worker scrivevano come
root), per la pulizia serve un container con utente root:

    docker run --rm -v "$PWD:/work" python:3.14-slim \
        sh -c "rm -rf /work/runs/run1"

Nota: con l'immagine attuale (utente iasworker, uid 1000) il problema non si
presenta più e il `rm -rf` normale funziona.

## 7. Problemi già visti e soluzioni

| Problema | Causa | Soluzione |
|---|---|---|
| Il training muore dopo pochi minuti con exit 143 | Processo avviato sotto un limite di memoria (es. uno strumento che impone un tetto di memoria al processo) | Lancia il run in un terminale normale, oppure con `nohup bash scripts/run_docker.sh > run.log 2>&1 &` |
| `rm -rf runs/run1` dà "Permission denied" su model.safetensors | File scritti nei container come root (immagine vecchia) | Pulizia con il contenitore root (punto 6) e ricostruzione immagine (punto 2) |
| `permission denied ... docker.sock` | Utente non nel gruppo docker nella sessione corrente | Logout/login dopo usermod, oppure `sudo chmod 666 /var/run/docker.sock` |
| Aggregazione FedAvg OOM | Versione vecchia del codice | Aggiornata: ora carica un modello alla volta in fp32 |

## 8. Comandi utili di verifica rapida

    # dataset presente e integro
    ls -la data/

    # shard e tokenization della run corrente
    ls runs/run1/shards runs/run1/tokenized

    # versioni riconsegnate dai worker nel round corrente
    ls runs/run1/ps/updates/round*

    # metriche per worker (già durante il run)
    cat runs/run1/ps/updates/round1/worker0.metrics.json
