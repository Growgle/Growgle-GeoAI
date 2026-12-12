# Gemma Server Deployment

This repo contains a Flask service (`server.py`) that queries BigQuery, enriches the query via Vertex AI/Gemma, and returns an answer using Gemini.

Secrets belong in `.env` or Google Application Default Credentials (ADC). Copy `.env.example` to `.env` and fill in values. Never commit API keys or service-account JSON.

> [!NOTE]
> **Model compatibility.** Google has retired `gemini-2.0-flash`, used for answer generation, and `embedding-001`, used for hybrid search. Before running the AI endpoints again, update the model calls in [`server.py`](server.py) to supported models. [Gemini API model lifecycle](https://ai.google.dev/gemini-api/docs/deprecations) · [Google Cloud model lifecycle](https://docs.cloud.google.com/gemini/platform/models/model-versions)
>
> When replacing the hybrid-search embedding model, update both the server and [`ingest_vertex_index.py`](ingest_vertex_index.py). Re-embed the corpus and rebuild the Vertex index so document and query vectors use the same model and dimension. If you also replace the separate BigQuery embedding model, regenerate the embeddings in the BigQuery table.

## Local run (localhost only)

### 1. Create and activate a virtual environment (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set required environment variables

Copy `.env.example` to `.env`, or export variables in your shell:

```bash
export GENAI_API_KEY="<gemma-or-google-genai-key>"        # Used by Gemma enrichment
export GEMINI_API_KEY="<gemini-api-key>"                  # Used for final answer & RAG
export BQ_PROJECT_ID="<bigquery-project-id>"              # Project that owns embedding table
export DISCOVERY_ENGINE_ID="<discovery-engine-id>"        # For /discovery/search route
export VERTEX_INDEX_ENDPOINT="<vertex-index-endpoint>"    # e.g. projects/123/locations/us-central1/indexEndpoints/456
export VERTEX_DEPLOYED_INDEX_ID="<deployed-index-id>"     # e.g. 7890123456789012345
# Optional / tuning
export CORS_ORIGINS="http://localhost:3000"               # Comma-separated list; defaults to *
export VERTEX_API_ENDPOINT="us-central1-aiplatform.googleapis.com"  # Override if needed
export PORT=8080
export FLASK_DEBUG=0

# Optional
export GDELT_CONTEXT_URL="https://api.gdeltproject.org/api/v2/context/context"  # Override GDELT endpoint if needed
```

Data/key files (if you use them) expected by the hybrid search:

* `gemini_cleaned_text.json` – local corpus for TF-IDF (place in repo root or same dir as `server.py`).
* `vertexmanager-key.json` – service account key (optional; prefer ADC). If omitted, Application Default Credentials are used.

### 3. Run the server

```bash
python3 server.py
```

The app listens on `http://0.0.0.0:8080` (or `$PORT`). Debug mode is off unless `FLASK_DEBUG=1`.

For a production-style local process (same as Docker):

```bash
gunicorn -w 2 -k gthread --threads 8 -b 0.0.0.0:8080 --timeout 120 server:app
```

### 4. Available endpoints (all POST except /health)

| Endpoint | Purpose | Sample Payload |
|----------|---------|----------------|
| `GET /health` | Liveness check | n/a |
| `POST /query` | BigQuery + enrichment + Gemini answer | `{ "question": "What are the cybersecurity risks for AI adoption in Indian cities?" }` |
| `POST /discovery/search` | Discovery Engine search passthrough | `{ "query": "renewable energy" }` |
| `POST /hybrid_search` | Dense + sparse (TF-IDF) + Vertex neighbors + RAG | `{ "question": "Impact of AI on transport safety", "neighbor_count": 8, "alpha": 0.5 }` |
| `POST /gdelt/news` | Fetch recent news from GDELT Context API | `{ "query": "OpenAI", "timespan": "1d", "max_records": 10 }` |

Field notes:
* `neighbor_count` (int) – how many neighbors to request from Vertex (defaults inside code if omitted).
* `alpha` (float 0–1) – balancing parameter for sparse vs dense retrieval (RRF style); optional.

### 5. Sample curl commands (localhost)

Health:
```bash
curl -s http://localhost:8080/health | jq
```

Query:
```bash
curl -s -X POST http://localhost:8080/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What are the cybersecurity risks for AI adoption in Indian cities?"}' | jq
```

Discovery search:
```bash
curl -s -X POST http://localhost:8080/discovery/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "renewable energy"}' | jq
```

Hybrid search (dense + sparse + RAG):
```bash
curl -s -X POST http://localhost:8080/hybrid_search \
  -H 'Content-Type: application/json' \
  -d '{"question": "Impact of AI on transport safety", "neighbor_count": 8, "alpha": 0.55}' | jq
```

GDELT news (no API keys required):
```bash
curl -s -X POST http://localhost:8080/gdelt/news \
  -H 'Content-Type: application/json' \
  -d '{"query": "OpenAI", "timespan": "24h", "max_records": 10}' | jq
```

GDELT news with filters:
```bash
curl -s -X POST http://localhost:8080/gdelt/news \
  -H 'Content-Type: application/json' \
  -d '{"query": "semiconductor supply chain", "timespan": "6h", "max_records": 25, "source_country": "IN", "source_language": "eng"}' | jq
```

If you do not have `jq` installed, you can omit the final pipe or install it:

```bash
brew install jq
```

## Docker build & run

Do not bake API keys or `vertexmanager-key.json` into the image. Pass env vars at runtime (and mount a key only if you are not using ADC):

```bash
# Build image
docker build -t gemma-server:latest .

# Run container (map port 8080)
docker run --rm -p 8080:8080 --env-file .env \
  gemma-server:latest
```

Cloud Run sets `$PORT`; the image honors it.

## Credentials & IAM

- Prefer environment variables and Google ADC (or Cloud Run's runtime service account).
- For BigQuery, ensure the runtime identity (user or service account) has `roles/bigquery.jobUser` (or `roles/bigquery.user`) on the target project.

## Ingest scripts

- `ingest_vertex_index.py` – embed the local corpus and write JSONL (batch) or stream-upsert datapoints.
- `trigger_vertex_batch_update.py` – start a Vertex index rebuild from a GCS directory (`CONTENTS_DELTA_URI`).
