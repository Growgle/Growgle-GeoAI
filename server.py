"""Flask service: BigQuery RAG, Discovery Engine, Vertex hybrid search, GDELT news."""

from __future__ import annotations

import csv
import logging
import os
import threading
from io import StringIO

import google.auth
import google.auth.transport.requests as google_auth_requests
import requests
import vertexai
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
from google import genai
from google.cloud import aiplatform_v1, bigquery
from google.oauth2 import service_account
from vertexai.preview.language_models import TextEmbeddingModel

from geodata_utils import (
    CORPUS_FILENAME,
    SERVICE_ACCOUNT_FILENAME,
    as_float,
    as_int,
    env_bool,
    env_str,
    load_corpus_map,
    make_tfidf_vectorizer,
    resolve_existing_path,
    validate_bq_table_id,
)

load_dotenv()

logging.basicConfig(
    level=env_str("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# --- Config ---
GENAI_API_KEY = env_str("GENAI_API_KEY")
GEMINI_API_KEY = env_str("GEMINI_API_KEY")
BQ_PROJECT_ID = env_str("BQ_PROJECT_ID")
BQ_TABLE = validate_bq_table_id(
    env_str("BQ_TABLE", "genai-knowledge-graph.content_pipeline.raw_documents_direct")
)
VERTEX_LOCATION = env_str("VERTEX_LOCATION", "us-central1")
HTTP_TIMEOUT_SECONDS = as_int(env_str("HTTP_TIMEOUT_SECONDS", "60"), field="HTTP_TIMEOUT_SECONDS", default=60)
BQ_QUERY_TIMEOUT_SECONDS = as_int(
    env_str("BQ_QUERY_TIMEOUT_SECONDS", "120"), field="BQ_QUERY_TIMEOUT_SECONDS", default=120
)

DISCOVERY_PROJECT_ID = env_str("DISCOVERY_PROJECT_ID")
DISCOVERY_ENGINE_ID = env_str("DISCOVERY_ENGINE_ID")
DISCOVERY_LOCATION = env_str("DISCOVERY_LOCATION", "global")
DISCOVERY_COLLECTION = env_str("DISCOVERY_COLLECTION", "default_collection")
DISCOVERY_SERVING_CONFIG = env_str("DISCOVERY_SERVING_CONFIG", "default_search")
DISCOVERY_SA_PATH = resolve_existing_path(
    SERVICE_ACCOUNT_FILENAME, env_str("DISCOVERY_SA_PATH") or None
)

GDELT_CONTEXT_URL = env_str(
    "GDELT_CONTEXT_URL", "https://api.gdeltproject.org/api/v2/context/context"
)

VERTEX_API_ENDPOINT = env_str("VERTEX_API_ENDPOINT")
VERTEX_INDEX_ENDPOINT = env_str("VERTEX_INDEX_ENDPOINT")
VERTEX_DEPLOYED_INDEX_ID = env_str("VERTEX_DEPLOYED_INDEX_ID")
SERVICE_ACCOUNT_KEY_PATH = resolve_existing_path(
    SERVICE_ACCOUNT_FILENAME, env_str("VERTEX_SA_PATH") or None
)

GEMINI_REST_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

http = requests.Session()

_client_lock = threading.Lock()
_bq_client: bigquery.Client | None = None
_embedding_model: TextEmbeddingModel | None = None
_gemma_client: genai.Client | None = None
_gemini_sdk_client: genai.Client | None = None
_match_client: aiplatform_v1.MatchServiceClient | None = None

_tfidf_lock = threading.RLock()
vectorizer = make_tfidf_vectorizer()
_tfidf_fitted = False
_corpus_data: dict[str, str] | None = None


QUERY_ENRICHMENT_PROMPT = """
You are an advanced research analyst AI with expertise in geopolitics, economics, technology, cybersecurity, defense, urban development, and industry-specific domains.

Available datasets for reference:
- Bharat Matters
- Bilateral Ties
- DRDO
- Geopolitics
- Google Products
- India in Business
- IndiaAI reports (National Intelligence strategies for AI)
- Industry Developments (Agriculture/Fishery, AI_development, biology, economics, fashion, military, finance, health, mining, pharmaceuticals, trade, semiconductors, culture, hardware, cybersecurity, tourism)
- Ministry of External Affairs (Annual Reports, Other publications)
- MeiTy
- Ministry of Defence reports
- NASSCOM
- Niti Aayog
- Work Culture in other nations

Task:
1. Take the naive user query below.
2. Expand and enrich it into a **comprehensive multi-dimensional research query** of around **700 words**.
3. Look into the provided user prompt and select certain categories which align with the user request query:
   - **Urban development & regional dynamics** (cities like Chennai, Kolkata, Bengaluru, Delhi, etc.)
   - **Technology & AI** (IndiaAI, semiconductors, Google Products, NASSCOM, Niti Aayog)
   - **Cybersecurity & ransomware** (Industry Developments: cybersecurity, MeiTy, DRDO reports)
   - **Company portfolio analysis**
   
    Once a category is decided, start embedding more words related to that category. For example, if AI is selected,
   embed words like LLM, compute, mistral, deepseek, etc.
   
   It is compulsory for you to include embedding words from all three of the below categories in the answer as well
   
   - **Economics & trade** (India in Business, agriculture, pharmaceuticals, finance)
   - **Geopolitics & bilateral ties** (Bharat Matters, Bilateral Ties, Ministry of External Affairs, Niti Aayog)
   - **Defense & strategic considerations** (DRDO, Ministry of Defence reports)
   
  
   
4. Reference multiple datasets when building the enriched version.
5. The final enriched query should resemble a **professional research problem statement or policy question**, not just keywords.

Constraints:
- Ensure ~100 words with well-structured paragraphs.
- Keep the tone analytical, policy-oriented, and grounded in the datasets.
- Highlight interconnections: e.g., how urban vulnerabilities (Chennai floods, Kolkata port trade routes) intersect with AI deployment, ransomware risks, and global economic dependencies.

Naive User Query: {query_text}

Output:
Provide the **100-word enriched query** integrating cities, AI, cybersecurity, ransomware, economics, geopolitics, and datasets, ready for downstream BigQuery knowledge analysis.
"""

FINAL_ANSWER_PROMPT = """
Context: You have access to a set of high-quality resources, including top-level government reports, defence analyses, think tank studies, research papers, and other authoritative sources.

Role: You are an expert in the field relevant to the question, capable of analyzing complex data and synthesizing it into a clear, comprehensive, and professional answer.

Audience: The answer should be suitable for policymakers, researchers, university students or professionals who require in-depth, evidence-based insights to plan their career paths.

Task: Carefully read and understand all the provided resources. Extract every relevant fact, statistic, research finding, report analysis, bibliographic reference, and perspective from the data. Use this information to craft a detailed, authoritative, and well-structured response to the given question. Ensure all statements are precise, factual, and supported by the sources.

Format:
- Present your answer in coherent, professional sentences.
- Include citations, percentages, and future projections wherever mentioned in the resources.
- Maintain proper grammar and readability.
- Organize the answer logically with sections or bullet points if necessary to convey clarity.
-Ensure to give priority to statistics

Question: {query_text}

Resources: {total_data}

You must use the provided resources as much as possible to give an in-depth answer that not only answers user request, but also goes
deeper than what they had expected. If it is impossible to use, quietly ignore them
We are on a professional platform and must not hint at any irrelavance of underlying data. Avoid any data that damages
India's reputation like "covert Indian operations targeting government critics".

After this, add in your own background knowledge to answer the question effectively

Instruction: Generate a comprehensive, expert-level answer to the above question based entirely on the provided resources, demonstrating deep understanding and thorough analysis.

Further notes: Avoid statements in the final answer like :

*(Avoid direct mentions in the provided text. However, the .... original prompt would be relevant here, if accessible.)

Instead, fill those gaps with your own knowledge
"""

BQ_SIMILARITY_SQL = """
WITH query_vector AS (
  SELECT @q_embedding AS q_embedding
)
SELECT
  t.chunk_text,
  (SELECT SUM(q_val * t_val)
   FROM UNNEST(q.q_embedding) AS q_val WITH OFFSET
   JOIN UNNEST(t.embedding) AS t_val WITH OFFSET USING(OFFSET))
  /
  (SQRT((SELECT SUM(POW(q_val,2)) FROM UNNEST(q.q_embedding) AS q_val)) *
   SQRT((SELECT SUM(POW(t_val,2)) FROM UNNEST(t.embedding) AS t_val))) AS cosine_similarity
FROM `{table}` AS t
CROSS JOIN query_vector AS q
ORDER BY cosine_similarity DESC
LIMIT 5
"""


def _json_body():
    data = request.get_json(silent=True)
    if data is None:
        return {}
    if not isinstance(data, dict):
        return None
    return data


def _genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def get_gemma_client() -> genai.Client:
    global _gemma_client
    if not GENAI_API_KEY:
        raise RuntimeError("Missing GENAI_API_KEY in environment/.env")
    if _gemma_client is None:
        with _client_lock:
            if _gemma_client is None:
                _gemma_client = _genai_client(GENAI_API_KEY)
    return _gemma_client


def get_gemini_sdk_client() -> genai.Client:
    global _gemini_sdk_client
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY in environment/.env")
    if _gemini_sdk_client is None:
        with _client_lock:
            if _gemini_sdk_client is None:
                _gemini_sdk_client = _genai_client(GEMINI_API_KEY)
    return _gemini_sdk_client


def get_bq_client() -> bigquery.Client:
    global _bq_client
    if _bq_client is None:
        with _client_lock:
            if _bq_client is None:
                _bq_client = (
                    bigquery.Client(project=BQ_PROJECT_ID) if BQ_PROJECT_ID else bigquery.Client()
                )
    return _bq_client


def get_embedding_model() -> TextEmbeddingModel:
    global _embedding_model
    if _embedding_model is None:
        with _client_lock:
            if _embedding_model is None:
                init_kwargs = {"location": VERTEX_LOCATION}
                if BQ_PROJECT_ID:
                    init_kwargs["project"] = BQ_PROJECT_ID
                vertexai.init(**init_kwargs)
                _embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    return _embedding_model


def getGemmaResponse(prompt: str) -> str:
    response = get_gemma_client().models.generate_content(
        model="gemma-3-27b-it",
        contents=prompt,
    )
    return response.text


def getGeminiResponse(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY in environment/.env")
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": GEMINI_API_KEY,
    }
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = http.post(GEMINI_REST_URL, headers=headers, json=payload, timeout=HTTP_TIMEOUT_SECONDS)
    if response.status_code == 200:
        result = response.json()
        try:
            return result["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError):
            return "No text found in response."
    return f"Error {response.status_code}: {response.text}"


def _load_corpus() -> dict[str, str]:
    global _corpus_data
    if _corpus_data is not None:
        return _corpus_data
    with _tfidf_lock:
        if _corpus_data is not None:
            return _corpus_data
        _corpus_data = load_corpus_map()
        return _corpus_data


def _fit_tfidf_if_needed() -> None:
    global _tfidf_fitted
    if _tfidf_fitted:
        return
    with _tfidf_lock:
        if _tfidf_fitted:
            return
        texts = list(_load_corpus().values())
        if not texts:
            raise RuntimeError(
                "Corpus file gemini_cleaned_text.json not found or unreadable in expected "
                "locations (cwd, app dir, parent). Set absolute path if needed."
            )
        vectorizer.fit(texts)
        _tfidf_fitted = True


def _sparse_embedding(text: str) -> dict[str, list]:
    if not _tfidf_fitted:
        raise RuntimeError("TF-IDF not fitted yet.")
    tfidf_vector = vectorizer.transform([text])
    values = [float(v) for v in tfidf_vector.data]
    dims = [int(i) for i in tfidf_vector.indices]
    return {"values": values, "dimensions": dims}


def _dense_query_embedding(text: str) -> list[float]:
    response = get_gemini_sdk_client().models.embed_content(
        model="models/embedding-001",
        contents=[text],
        config={"task_type": "RETRIEVAL_QUERY", "output_dimensionality": 768},
    )
    if hasattr(response, "embeddings") and response.embeddings:
        values = response.embeddings[0].values
    else:
        values = response.embedding.values
    return [float(v) for v in values]


def _load_credentials(path: str | None):
    scopes = [CLOUD_PLATFORM_SCOPE]
    if path and os.path.isfile(path):
        return service_account.Credentials.from_service_account_file(path, scopes=scopes)
    credentials, _project = google.auth.default(scopes=scopes)
    return credentials


def _vertex_match_client() -> aiplatform_v1.MatchServiceClient:
    global _match_client
    if _match_client is None:
        with _client_lock:
            if _match_client is None:
                creds = _load_credentials(SERVICE_ACCOUNT_KEY_PATH)
                client_options = {}
                if VERTEX_API_ENDPOINT:
                    client_options["api_endpoint"] = VERTEX_API_ENDPOINT
                _match_client = aiplatform_v1.MatchServiceClient(
                    client_options=client_options, credentials=creds
                )
    return _match_client


def _fill_template(template: str, **values: str) -> str:
    """Replace {placeholders} without interpreting braces inside the values."""
    filled = template
    for key, value in values.items():
        filled = filled.replace("{" + key + "}", value)
    return filled


def _discovery_access_token():
    """Return (token, project_id_from_sa_or_adc)."""
    scopes = [CLOUD_PLATFORM_SCOPE]
    sa_project = None
    if DISCOVERY_SA_PATH and os.path.isfile(DISCOVERY_SA_PATH):
        creds = service_account.Credentials.from_service_account_file(
            DISCOVERY_SA_PATH, scopes=scopes
        )
        sa_project = getattr(creds, "project_id", None)
    else:
        creds, adc_project = google.auth.default(scopes=scopes)
        sa_project = adc_project
    auth_req = google_auth_requests.Request()
    creds.refresh(auth_req)
    if not creds.token:
        raise RuntimeError("Failed to obtain Google access token")
    return creds.token, sa_project


def create_app() -> Flask:
    application = Flask(__name__)
    application.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    cors_origins = env_str("CORS_ORIGINS", "*")
    origins_list = [origin.strip() for origin in cors_origins.split(",") if origin.strip()] or ["*"]
    CORS(application, resources={r"/*": {"origins": origins_list}}, supports_credentials=False)

    @application.get("/health")
    def health():
        return {"status": "ok"}, 200

    @application.post("/gdelt/news")
    def gdelt_news():
        """Fetch recent news from the GDELT Context API.

        Body JSON fields:
        - query: string (required)  [also accepts 'question']
        - timespan: string (optional, default '24h') e.g. '6h', '1d'
        - max_records: int (optional, default 50)
        - source_country: string (optional) e.g. 'IN'
        - source_language: string (optional) e.g. 'eng'
        """
        data = _json_body()
        if data is None:
            return jsonify(error="Invalid JSON body"), 400

        query_text = (data.get("query") or data.get("question") or "").strip()
        if not query_text:
            return jsonify(error="'query' is required in body"), 400

        timespan = str(data.get("timespan") or "24h").strip()
        try:
            max_records = as_int(data.get("max_records"), field="max_records", default=50)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        max_records = max(1, min(max_records, 250))

        params = {
            "QUERY": query_text,
            "TIMESPAN": timespan,
            "MAXRECORDS": max_records,
            "FORMAT": "CSV",
        }
        if data.get("source_country"):
            params["SOURCECOUNTRY"] = str(data["source_country"]).strip()
        if data.get("source_language"):
            params["SOURCELANG"] = str(data["source_language"]).strip()

        try:
            resp = http.get(GDELT_CONTEXT_URL, params=params, timeout=30)
        except requests.RequestException as exc:
            logger.warning("GDELT network error: %s", exc)
            return jsonify(error="Network error calling GDELT", detail=str(exc)), 502

        if resp.status_code != 200:
            return jsonify(
                error="GDELT returned error",
                status=resp.status_code,
                detail=(resp.text[:2000] if resp.text else ""),
            ), 502

        try:
            reader = csv.DictReader(StringIO(resp.text))
            articles = []
            for row in reader:
                if not row:
                    continue
                # GDELT CSV sometimes includes a UTF-8 BOM on the first header (e.g., "\ufeffDate").
                date_val = row.get("Date") or row.get("\ufeffDate") or ""
                articles.append(
                    {
                        "date": date_val.strip(),
                        "url": (row.get("URL") or "").strip(),
                        "title": (row.get("Title") or "").strip(),
                        "image": (row.get("SharingImage") or "").strip(),
                        "sentence": (row.get("Sentence") or "").strip(),
                        "context": (row.get("Context") or "").strip(),
                    }
                )
        except (csv.Error, UnicodeDecodeError, ValueError) as exc:
            logger.exception("Failed to parse GDELT CSV")
            return jsonify(error="Failed to parse GDELT CSV", detail=str(exc)), 500

        return jsonify(
            query=query_text,
            gdelt_params=params,
            count=len(articles),
            articles=articles,
        ), 200

    @application.post("/discovery/search")
    def discovery_search():
        """Proxy route to Google Discovery Engine Search API.

        Body JSON fields:
        - query: string (required)
        - Optional overrides: project_id, engine_id, discovery_location, collection, serving_config
        - Any other fields will be forwarded to the Discovery Engine search payload.
        Auth:
        - Uses vertexmanager-key.json / DISCOVERY_SA_PATH if present; otherwise ADC.
        """
        data = _json_body()
        if data is None:
            return jsonify(error="Invalid JSON body"), 400

        if not data.get("query"):
            return jsonify(error="'query' is required in body"), 400

        try:
            token, sa_project = _discovery_access_token()
        except Exception as exc:
            logger.exception("Discovery auth failed")
            return jsonify(
                error="Failed to load Discovery service account or obtain token",
                detail=str(exc),
            ), 500

        project_id = data.get("project_id") or DISCOVERY_PROJECT_ID or sa_project
        engine_id = data.get("engine_id") or DISCOVERY_ENGINE_ID
        location = data.get("discovery_location") or DISCOVERY_LOCATION
        collection = data.get("collection") or DISCOVERY_COLLECTION
        serving_config = data.get("serving_config") or DISCOVERY_SERVING_CONFIG

        missing = []
        if not project_id:
            missing.append("project_id")
        if not engine_id:
            missing.append("engine_id")
        if missing:
            hint = (
                "Set env (e.g., DISCOVERY_ENGINE_ID) or pass in request body."
                if "engine_id" in missing
                else "Provide required identifier(s)."
            )
            return jsonify(
                error=f"Missing required field(s): {', '.join(missing)}",
                hint=hint,
                resolved={
                    "project_id": project_id,
                    "engine_id": engine_id,
                    "location": location,
                    "collection": collection,
                    "serving_config": serving_config,
                    "sa_path": DISCOVERY_SA_PATH,
                },
            ), 400

        url = (
            f"https://discoveryengine.googleapis.com/v1alpha/projects/{project_id}/"
            f"locations/{location}/collections/{collection}/engines/{engine_id}/"
            f"servingConfigs/{serving_config}:search"
        )

        exclude_keys = {"project_id", "engine_id", "discovery_location", "collection", "serving_config"}
        payload = {key: value for key, value in data.items() if key not in exclude_keys}
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        try:
            resp = http.post(url, headers=headers, json=payload, timeout=HTTP_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            logger.warning("Discovery Engine network error: %s", exc)
            return jsonify(error="Network error calling Discovery Engine", detail=str(exc)), 502

        try:
            body = resp.json()
        except ValueError:
            body = resp.text
        return jsonify(status=resp.status_code, url=url, request=payload, response=body), resp.status_code

    @application.post("/query")
    def query():
        data = _json_body()
        if data is None:
            return jsonify(error="Invalid JSON body"), 400

        query_text = (data.get("question") or data.get("query") or "").strip()
        if not query_text:
            return jsonify(error="Provide 'question' in JSON body."), 400

        wrapper_prompt = _fill_template(QUERY_ENRICHMENT_PROMPT, query_text=query_text)
        try:
            enriched_query = getGemmaResponse(wrapper_prompt)

            query_embedding = get_embedding_model().get_embeddings([enriched_query])[0].values
            job_config = bigquery.QueryJobConfig(
                query_parameters=[
                    bigquery.ArrayQueryParameter(
                        "q_embedding", "FLOAT64", [float(v) for v in query_embedding]
                    )
                ]
            )
            sql = BQ_SIMILARITY_SQL.format(table=BQ_TABLE)
            result = get_bq_client().query(sql, job_config=job_config).result(
                timeout=BQ_QUERY_TIMEOUT_SECONDS
            )

            total_data = ""
            for row in result:
                total_data += row.chunk_text or ""

            final_prompt = _fill_template(
                FINAL_ANSWER_PROMPT, query_text=query_text, total_data=total_data
            )
            answer = getGeminiResponse(final_prompt)

            return jsonify(
                question=query_text,
                enriched_query=enriched_query,
                answer=answer,
            )
        except Exception as exc:
            logger.exception("/query failed")
            return jsonify(error="Internal error", detail=str(exc)), 500

    @application.post("/hybrid_search")
    def hybrid_search():
        """Hybrid dense + sparse vector search with Vertex AI Index + RAG answer.

        Body JSON:
          question: str (required)
          neighbor_count: int (optional, default 10)
          alpha: float (0..1, dense weight for RRF, default 0.8)
        Environment required:
          VERTEX_INDEX_ENDPOINT, VERTEX_DEPLOYED_INDEX_ID (and optionally VERTEX_API_ENDPOINT)
          gemini_cleaned_text.json file for TF-IDF corpus.
        """
        body = _json_body()
        if body is None:
            return jsonify(error="Invalid JSON body"), 400

        question = body.get("question")
        if not question:
            return jsonify(error="'question' is required."), 400
        question = str(question)

        try:
            neighbor_count = as_int(body.get("neighbor_count"), field="neighbor_count", default=10)
            alpha = as_float(body.get("alpha"), field="alpha", default=0.8)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if neighbor_count < 1:
            return jsonify(error="'neighbor_count' must be >= 1"), 400
        if not 0.0 <= alpha <= 1.0:
            return jsonify(error="'alpha' must be between 0 and 1"), 400

        try:
            _fit_tfidf_if_needed()
        except Exception as exc:
            logger.exception("TF-IDF setup failed")
            return jsonify(error="TF-IDF setup failed", detail=str(exc)), 500
        if not VERTEX_INDEX_ENDPOINT or not VERTEX_DEPLOYED_INDEX_ID:
            return jsonify(
                error="Missing Vertex index config",
                detail="Set VERTEX_INDEX_ENDPOINT and VERTEX_DEPLOYED_INDEX_ID env vars.",
            ), 500
        try:
            dense_vec = _dense_query_embedding(question)
        except Exception as exc:
            logger.exception("Dense embedding failed")
            return jsonify(error="Dense embedding failed", detail=str(exc)), 500
        try:
            sparse = _sparse_embedding(question)
        except Exception as exc:
            logger.exception("Sparse embedding failed")
            return jsonify(error="Sparse embedding failed", detail=str(exc)), 500
        try:
            datapoint = aiplatform_v1.IndexDatapoint(
                feature_vector=dense_vec,
                sparse_embedding=aiplatform_v1.IndexDatapoint.SparseEmbedding(
                    values=sparse["values"], dimensions=sparse["dimensions"]
                ),
            )
            query_obj = aiplatform_v1.FindNeighborsRequest.Query(
                datapoint=datapoint,
                neighbor_count=neighbor_count,
                rrf=aiplatform_v1.FindNeighborsRequest.Query.RRF(alpha=alpha),
            )
            request_v = aiplatform_v1.FindNeighborsRequest(
                index_endpoint=VERTEX_INDEX_ENDPOINT,
                deployed_index_id=VERTEX_DEPLOYED_INDEX_ID,
                queries=[query_obj],
                return_full_datapoint=False,
            )
            response_v = _vertex_match_client().find_neighbors(request_v)
        except Exception as exc:
            logger.exception("Vertex find_neighbors failed")
            return jsonify(error="Vertex find_neighbors failed", detail=str(exc)), 500

        try:
            corpus_data = _load_corpus()
        except Exception as exc:
            logger.exception("Failed to load corpus for RAG")
            return jsonify(
                error="Failed to load corpus for RAG",
                detail=f"{exc}. Expected {CORPUS_FILENAME} near app or project root.",
            ), 500

        neighbors_out = []
        collected_texts = []
        for nset in response_v.nearest_neighbors:
            for neighbor in nset.neighbors:
                dp_id = str(neighbor.datapoint.datapoint_id)
                distance = getattr(neighbor, "distance", None)
                try:
                    distance = float(distance) if distance is not None else None
                except (TypeError, ValueError):
                    distance = None
                raw_text = corpus_data.get(dp_id, "")
                snippet = raw_text[:400].strip() if raw_text else ""
                neighbors_out.append({"id": dp_id, "distance": distance, "snippet": snippet})
                if raw_text:
                    collected_texts.append(snippet)

        rag_answer = None
        normal_answer = None
        try:
            gemini_client = get_gemini_sdk_client()
            raw_info = "\n".join(collected_texts)
            rag_prompt = (
                f"Provided Question: {question}\n\n"
                f"Embed the provided context snippets into a credible analytical answer.\n\n"
                f"Raw Info:\n{raw_info}"
            )
            rag_answer = (
                gemini_client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=rag_prompt,
                )
                .text.strip()
            )
        except Exception as exc:
            logger.exception("RAG generation failed")
            rag_answer = f"RAG generation failed: {exc}"
        try:
            gemini_client = get_gemini_sdk_client()
            normal_answer = (
                gemini_client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=(
                        f"Provided Question: {question}\n\nGive a professional research-quality answer."
                    ),
                )
                .text.strip()
            )
        except Exception as exc:
            logger.exception("Normal generation failed")
            normal_answer = f"Normal generation failed: {exc}"

        return jsonify(
            question=question,
            neighbor_count=neighbor_count,
            alpha=alpha,
            neighbors=neighbors_out,
            rag_answer=rag_answer,
            normal_answer=normal_answer,
        )

    return application


app = create_app()


if __name__ == "__main__":
    debug = env_bool("FLASK_DEBUG", "0")
    port = as_int(env_str("PORT", "8080"), field="PORT", default=8080)
    if debug:
        logger.warning("Flask debug mode is on; do not use this in production")
    app.run(host="0.0.0.0", port=port, debug=debug)
