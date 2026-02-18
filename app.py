# app.py
from __future__ import annotations

import os
import time
import uuid

from fastapi import FastAPI, HTTPException, Header
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from extraction_engine import extract_with_retry

# -----------------------------
# App + Config
# -----------------------------
app = FastAPI(title="OCR Metadata Extractor API", version="1.0")

ALLOWED_ORIGINS = (
    [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    or ["http://localhost:3000"]  # PoC default
)
SERVICE_API_KEY = os.environ.get("SERVICE_API_KEY")  # set this in env for PoC auth
MAX_OCR_CHARS = int(os.environ.get("MAX_OCR_CHARS", "30000"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "2"))
REQUIRE_LLM = os.environ.get("REQUIRE_LLM", "false").lower() == "true"

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,  # safer default
    allow_methods=["*"],       # allow GET /health,/ready and POST /extract
    allow_headers=["*"],
)

# -----------------------------
# Models
# -----------------------------
class OCRRequest(BaseModel):
    ocr_text: str = Field(..., min_length=1, max_length=MAX_OCR_CHARS)

# -----------------------------
# Helpers
# -----------------------------
def _is_llm_enabled() -> bool:
    # Minimal, reliable readiness check for PoC:
    # if key exists, LLM calls can be attempted.
    return bool(os.environ.get("OPENAI_API_KEY"))

def _require_api_key(x_api_key: str | None) -> None:
    # If SERVICE_API_KEY is not set, auth is effectively disabled (useful in local dev).
    if SERVICE_API_KEY and x_api_key != SERVICE_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    # Process is up
    return {"ok": True}

@app.get("/ready")
def ready():
    # Config is present (and LLM can be attempted)
    llm_enabled = _is_llm_enabled()
    if REQUIRE_LLM and not llm_enabled:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY missing / LLM not configured")
    return {
        "ready": True,
        "llm_enabled": llm_enabled,
        "require_llm": REQUIRE_LLM,
        "max_ocr_chars": MAX_OCR_CHARS,
        "max_retries": MAX_RETRIES,
    }

@app.post("/extract")
async def extract_metadata_api(
    request: OCRRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    _require_api_key(x_api_key)

    request_id = str(uuid.uuid4())
    start = time.time()

    # Run sync extraction safely without blocking the event loop
    result, attempts, error = await run_in_threadpool(
        extract_with_retry,
        "api_input",
        request.ocr_text,
        MAX_RETRIES
    )

    if error:
        # Treat as upstream failure (e.g., OpenAI/network) for PoC.
        raise HTTPException(status_code=502, detail=error)

    return {
        "success": True,
        "request_id": request_id,
        "attempts_used": attempts,
        "duration_ms": int((time.time() - start) * 1000),
        "data": result,
    }
