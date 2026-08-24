"""Build Vertex Vector Search datapoints from the local corpus.

INGEST_MODE:
  - batch  : write JSONL for Vertex Vector Search batch import
  - stream : call upsert_datapoints (requires StreamUpdate on the index)
"""

from __future__ import annotations

import json
import os
import sys

import google.auth
from dotenv import load_dotenv
from google import genai
from google.cloud import aiplatform_v1
from google.oauth2 import service_account

from geodata_utils import (
    CORPUS_FILENAME,
    SERVICE_ACCOUNT_FILENAME,
    env_bool,
    env_int,
    env_str,
    load_corpus_map,
    make_tfidf_vectorizer,
    resolve_existing_path,
)


def _extract_embedding_values(embed_response, idx: int) -> list[float]:
    if hasattr(embed_response, "embeddings") and embed_response.embeddings:
        values = embed_response.embeddings[idx].values
    elif hasattr(embed_response, "embedding"):
        values = embed_response.embedding.values
    else:
        raise RuntimeError("Unexpected embed response shape; could not find embeddings values")
    return [float(v) for v in values]


def _to_vertex_json_dict(*, datapoint_id: str, feature_vector, sparse_values, sparse_dimensions):
    # Vertex Vector Search batch import expects newline-delimited JSON objects.
    # See: https://docs.cloud.google.com/vertex-ai/docs/vector-search/format-structure
    return {
        "id": str(datapoint_id),
        "embedding": feature_vector,
        "sparse_embedding": {
            "values": sparse_values,
            "dimensions": sparse_dimensions,
        },
    }


def _load_credentials(vertex_sa_path: str | None):
    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    if vertex_sa_path and os.path.isfile(vertex_sa_path):
        return service_account.Credentials.from_service_account_file(vertex_sa_path, scopes=scopes)
    credentials, _adc_project = google.auth.default(scopes=scopes)
    return credentials


def main() -> int:
    load_dotenv()

    project_id = env_str("PROJECT_ID", "1010849458554")
    region = env_str("REGION", "us-central1")
    index_id = env_str("INDEX_ID", "6537302513593352192")
    embed_batch_size = env_int("EMBED_BATCH_SIZE", 16)
    upsert_batch_size = env_int("UPSERT_BATCH_SIZE", 200)
    debug_auth = env_bool("DEBUG_AUTH", "0")
    ingest_mode = env_str("INGEST_MODE", "batch").lower()
    export_jsonl_path = env_str("EXPORT_JSONL_PATH", "vertex_datapoints_batch.json")
    vertex_sa_path = resolve_existing_path(
        SERVICE_ACCOUNT_FILENAME, env_str("VERTEX_SA_PATH") or SERVICE_ACCOUNT_FILENAME
    )

    gemini_api_key = env_str("GEMINI_API_KEY")
    if not gemini_api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Set it in your shell or in a .env file (this script loads .env)."
        )
    if embed_batch_size < 1 or upsert_batch_size < 1:
        raise RuntimeError("EMBED_BATCH_SIZE and UPSERT_BATCH_SIZE must be >= 1")

    corpus_path = resolve_existing_path(CORPUS_FILENAME)
    corpus = load_corpus_map(corpus_path)
    ids = list(corpus.keys())
    texts = list(corpus.values())
    print(f"Loaded {len(texts)} documents from {corpus_path}")

    vectorizer = make_tfidf_vectorizer()
    tfidf = vectorizer.fit_transform(texts)
    print("TF-IDF fitted")

    genai_client = genai.Client(api_key=gemini_api_key)
    creds = _load_credentials(vertex_sa_path)

    if debug_auth:
        sa_email = getattr(creds, "service_account_email", None)
        print("Auth: using project:", project_id)
        print("Auth: using service account:", sa_email or "(not a service account; likely user ADC)")

    index_client = aiplatform_v1.IndexServiceClient(
        credentials=creds,
        client_options={"api_endpoint": f"{region}-aiplatform.googleapis.com"},
    )
    index_resource = f"projects/{project_id}/locations/{region}/indexes/{index_id}"

    if ingest_mode == "batch":
        print(f"Batch mode: exporting datapoints to {export_jsonl_path}")
    elif ingest_mode == "stream":
        print("Stream mode: upserting datapoints via upsert_datapoints (StreamUpdate must be enabled)")
    else:
        raise RuntimeError(f"Invalid INGEST_MODE={ingest_mode}. Use 'batch' or 'stream'.")

    total = len(texts)
    upserted = 0
    jsonl_handle = open(export_jsonl_path, "w", encoding="utf-8") if ingest_mode == "batch" else None
    try:
        for start in range(0, total, embed_batch_size):
            end = min(start + embed_batch_size, total)
            text_batch = texts[start:end]

            embed_response = genai_client.models.embed_content(
                model="models/embedding-001",
                contents=text_batch,
                config={
                    "task_type": "RETRIEVAL_DOCUMENT",
                    "output_dimensionality": 768,
                },
            )

            batch_datapoints = []
            for local_i in range(end - start):
                global_i = start + local_i
                feature_vector = _extract_embedding_values(embed_response, local_i)
                sparse_values = [float(v) for v in tfidf[global_i].data.tolist()]
                sparse_dimensions = [int(i) for i in tfidf[global_i].indices.tolist()]

                if ingest_mode == "batch":
                    rec = _to_vertex_json_dict(
                        datapoint_id=ids[global_i],
                        feature_vector=feature_vector,
                        sparse_values=sparse_values,
                        sparse_dimensions=sparse_dimensions,
                    )
                    jsonl_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    upserted += 1
                else:
                    batch_datapoints.append(
                        aiplatform_v1.IndexDatapoint(
                            datapoint_id=ids[global_i],
                            feature_vector=feature_vector,
                            sparse_embedding=aiplatform_v1.IndexDatapoint.SparseEmbedding(
                                values=sparse_values,
                                dimensions=sparse_dimensions,
                            ),
                        )
                    )

            if ingest_mode == "batch":
                if upserted % 200 == 0 or upserted == total:
                    print(f"Exported {upserted}/{total} datapoints")
            else:
                for up_start in range(0, len(batch_datapoints), upsert_batch_size):
                    up_end = min(up_start + upsert_batch_size, len(batch_datapoints))
                    req = aiplatform_v1.UpsertDatapointsRequest(
                        index=index_resource,
                        datapoints=batch_datapoints[up_start:up_end],
                    )
                    index_client.upsert_datapoints(request=req)
                    upserted += up_end - up_start
                    print(f"Upserted {upserted}/{total} datapoints")
    finally:
        if jsonl_handle:
            jsonl_handle.close()
            print(f"Wrote {upserted} JSONL records to {export_jsonl_path}")

    print("DATA INGESTION COMPLETE")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
