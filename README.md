# NewsBot Intelligence System 2.0 | v1.7

Local AI news analysis and multilingual research workspace. ITAI 2373 capstone by Stuart Fairchild.

## Quick start (Docker)

1. Install Docker Desktop (Windows: WSL2 backend) or Docker Engine with Compose v2. Start Docker.
2. Extract this release and open a terminal in the folder containing `docker-compose.yml`.
3. Choose one startup command:

CPU (default):

```sh
docker compose up -d --build
```

NVIDIA GPU (compatible drivers and Docker GPU support required):

```sh
docker compose -f docker-compose.yml -f compose.gpu.yml up -d --build
```

4. Watch initial model download and service status:

```sh
docker compose logs -f model-init ollama
docker compose ps -a
```

5. Open <http://localhost:9000>. The initializer should exit successfully; the web and trend worker services should remain running. First analysis trains the classifier and may download additional NLP models. Internet access is needed for initial downloads and live news retrieval. No separate Ollama installation is required.

## Everyday operation

```sh
docker compose logs -f newsbot trend-worker
docker compose stop
docker compose start
docker compose down
```

Use the same Compose flags for GPU deployments when recreating services. To update, stop the stack, replace files in the same project directory, and rerun the chosen startup command. Keep the Compose project name unchanged to retain volumes. Never use `down -v` unless intentionally deleting data.

## Configuration

Copy `.env.example` to `.env` and set `OLLAMA_MODEL=qwen2.5:7b` (default). Recreate with the chosen startup command plus `--force-recreate` after changing the model. The internal API is `http://ollama:11434`; no host Ollama port is exposed. The web port is 9000 (container 8080); edit the Compose mapping to change it. For local-only access use `127.0.0.1:9000:8080` instead of `9000:8080`. The shipped mapping binds all interfaces; do not expose the unauthenticated app publicly.

The browser system-language selector supports English (default), Spanish, Japanese, French and German. It controls new AI analysis and chat output, not every UI label. Trend labels remain English. Reanalyze to change cached output language.

Persistent volumes: `ollama_models` (weights), `models` (Hugging Face cache), `articles` (SQLite databases). Back up volumes before upgrades. Model weights are downloaded, not included in the ZIP.

## Features

- Eight RSS publisher tiles with three headlines each; analyze a URL or pasted text.
- TF-IDF/logistic regression classification, VADER sentiment, spaCy entities, keyword and KeyBERT extraction.
- Qwen article themes, abstractive summary and insights; extractive fallback.
- Multilingual detection and Helsinki-NLP translation; article-grounded conversational queries.
- Semantic search over manually analyzed articles using multilingual MiniLM embeddings.
- Background collection and LDA/NMF trending topics with Qwen labels; no BERTopic dependency in the web build.

## Trending Topics

The separate `trend-worker` fetches up to 20 feed entries per publisher per cycle, waits 15 minutes between cycles, deduplicates URLs and normalized text, and retains 30 days. At least 50 usable documents per selected window are required. The worker evaluates candidate topic counts using coherence, diversity and stability, matches LDA/NMF topics, and saves 7/30-day snapshots. Retraining is attempted at startup and after six hours when the count changes by at least ten; insufficient corpora retry. Combined prevalence can overlap. Background articles are separate from the manually analyzed search library.

## Troubleshooting

| Symptom | Action |
|---|---|
| Web not ready | `docker compose ps -a`; inspect `model-init` and `newsbot` logs. |
| AI unavailable | `docker compose exec ollama ollama list`; inspect Ollama logs; check memory and model compatibility. |
| Publisher 403 / timeout | Retry or paste full article text; access is not guaranteed. |
| No trending topics | Check `docker compose logs -f trend-worker`; wait for 50 usable articles. |
| Database locked | Use v1.7; stop duplicate stacks sharing the database; retain volumes. |
| Slow first analysis | Allow classifier training and model downloads to finish. |

## Academic notebook and tests

Open `notebooks/00_NewsBot2_Complete.ipynb` in Jupyter or Colab. Run setup first, provide `data/raw/BBC News Train.csv` when needed, and execute sections in order. The standalone notebook does not require Flask or the web interface. Guidance and midterm notebooks are retained.

Run tests in the built container:

```sh
docker compose exec newsbot python -m pytest -q tests
```

## Project layout

- `src/`: analysis, language models, multilingual processing, conversation and evaluation.
- `web/`: Flask API, dashboard, ingestion, headlines, AI integration and trend worker.
- `config/`: core settings; `data/`: training data and runtime databases.
- `notebooks/`: standalone academic workflow; `tests/`: automated checks.
- `docs/`: assignment and documentation; `CHANGELOG.md`: complete release history.

## Limitations

Classification uses five historical BBC categories; confidence is not factual certainty. Sentiment is lexical, entities can be mislabeled, and AI outputs need review. Search is local, not internet search. Translation and extraction can fail; long text may be truncated. Live feeds, GPU inference and deployment depend on the environment. No independent fact verification or production authentication is provided.
