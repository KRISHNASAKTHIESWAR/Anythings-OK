"""
api.py
FastAPI server wrapping the GraphRAG backend.
"""

import os
import uuid
import shutil
import logging
import threading
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graphdb.ingest import ingest_file
from graphdb.retriever import retrieve_and_answer
from graphdb.model import graphdb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AnythingsOK - GraphRAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# In-memory job tracker
jobs: Dict[str, dict] = {}


class ChatRequest(BaseModel):
    message: str


# ── Upload & Ingest ──────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a file and start async ingestion."""
    job_id = str(uuid.uuid4())[:8]
    filename = file.filename or f"upload_{job_id}"
    dest = DATA_DIR / filename

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "processing",
        "filename": filename,
        "doc_id": None,
        "error": None,
    }

    def _run_ingest():
        try:
            doc_id = ingest_file(str(dest))
            jobs[job_id]["status"] = "done"
            jobs[job_id]["doc_id"] = doc_id
        except Exception as e:
            logger.exception(f"Ingestion failed for {filename}")
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(e)

    thread = threading.Thread(target=_run_ingest, daemon=True)
    thread.start()

    return {"job_id": job_id, "filename": filename, "status": "processing"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    """Poll ingestion job status."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


# ── Chat ─────────────────────────────────────────────────────────────

@app.post("/api/chat")
def chat(req: ChatRequest):
    """Streaming GraphRAG chat response."""
    def generate():
        for token in retrieve_and_answer(req.message, stream=True):
            yield token

    return StreamingResponse(generate(), media_type="text/plain")


# ── Documents & Stats ────────────────────────────────────────────────

@app.get("/api/documents")
def list_documents():
    return graphdb.list_documents()


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    graphdb.delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/api/stats")
def get_stats():
    return graphdb.stats()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
