"""Read-only deployment capability endpoint for PM2.5 artifact promotion."""

from __future__ import annotations

import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from training import unified_runtime


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send(
            200,
            {
                "status": "ok",
                "service": "pm25-ml-serving",
                "portable_tree_schema": "portable-tree-ensemble-v1",
                "chunk_manifest_schema": "portable-tree-chunk-manifest-v1",
                "supabase_free_plan_chunked_runtime": True,
                "classification_contract": unified_runtime.CLASSIFICATION_CONTRACT,
                "classification_horizons": unified_runtime.CLASSIFICATION_HORIZONS,
                "unified_schema": unified_runtime.SCHEMA,
                "unified_models": {family: spec[0] for family, spec in unified_runtime.MODELS.items()},
                "unified_runtime_sha256": hashlib.sha256(
                    Path(unified_runtime.__file__).read_bytes()
                ).hexdigest(),
                "build_sha": os.environ.get("VERCEL_GIT_COMMIT_SHA") or "unversioned",
            },
        )

    def _send(self, code: int, body: dict) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass
