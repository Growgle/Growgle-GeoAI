"""Trigger a Vertex Vector Search batch embedding update from a GCS directory."""

from __future__ import annotations

import os
import sys

import google.auth
from dotenv import load_dotenv
from google.cloud import aiplatform
from google.cloud.aiplatform.matching_engine.matching_engine_index import MatchingEngineIndex
from google.oauth2 import service_account

from geodata_utils import SERVICE_ACCOUNT_FILENAME, env_bool, env_str, resolve_existing_path


def _load_credentials(vertex_sa_path: str | None):
    scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    if vertex_sa_path and os.path.isfile(vertex_sa_path):
        return service_account.Credentials.from_service_account_file(vertex_sa_path, scopes=scopes)
    credentials, _ = google.auth.default(scopes=scopes)
    return credentials


def main() -> int:
    load_dotenv()

    project_id = env_str("PROJECT_ID")
    region = env_str("REGION", "us-central1")
    index_id = env_str("INDEX_ID")

    if not project_id:
        raise SystemExit("Missing PROJECT_ID")
    if not index_id:
        raise SystemExit("Missing INDEX_ID")

    contents_delta_uri = env_str("CONTENTS_DELTA_URI")
    if not contents_delta_uri:
        raise SystemExit(
            "Missing CONTENTS_DELTA_URI (should be a GCS *directory*, e.g. gs://<bucket>/vertex/batch_001/)"
        )

    is_complete_overwrite = env_bool("IS_COMPLETE_OVERWRITE", "1")
    debug_auth = env_bool("DEBUG_AUTH", "0")
    vertex_sa_path = resolve_existing_path(
        SERVICE_ACCOUNT_FILENAME, env_str("VERTEX_SA_PATH") or SERVICE_ACCOUNT_FILENAME
    )
    credentials = _load_credentials(vertex_sa_path)

    if debug_auth:
        sa_email = getattr(credentials, "service_account_email", None)
        print("Auth: project:", project_id)
        print("Auth: principal:", sa_email or "(not a service account; likely user ADC)")

    aiplatform.init(project=project_id, location=region, credentials=credentials)

    index_resource_name = f"projects/{project_id}/locations/{region}/indexes/{index_id}"
    index = MatchingEngineIndex(index_name=index_resource_name, credentials=credentials)

    print("Triggering batch update:")
    print("- Index:", index_resource_name)
    print("- contentsDeltaUri:", contents_delta_uri)
    print("- isCompleteOverwrite:", is_complete_overwrite)

    op = index.update_embeddings(
        contents_delta_uri=contents_delta_uri,
        is_complete_overwrite=is_complete_overwrite,
    )

    print("Update operation started:")
    print(op)
    print("Note: index rebuild can take minutes to hours depending on size.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
