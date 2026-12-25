"""
api/main.py
HTTP API for the frontend: documents, uploads (background ingestion), graph, chat (SSE).

Run from the project root:
    uv run uvicorn api.main:app --reload --port 8000
"""

import asyncio
import json
import logging
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graphdb.ingest import ingest_file
from graphdb.llm import CHAT_MODEL, EXTRACT_MODEL, VISION_MODEL
from graphdb.model import graphdb
from graphdb import sessions
from graphdb.conversation import differs, format_history, recent_turns, rewrite_followup
from graphdb.metrics import build_metrics
from graphdb.dedupe import run_dedupe
from graphdb.embeddings import backfill_embeddings, embeddings_enabled
from graphdb.retriever import retrieve_and_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# job_id -> {status: pending|processing|done|error, filename, stage, doc_id, error, started, finished}
jobs: Dict[str, Dict[str, Any]] = {}
# Separate pools so long ingestions never block chat.
ingest_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
chat_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chat")

# ── Ingest progress: map the pipeline's "[INGEST] Step N: ..." log lines onto the running job ──
_current_job = threading.local()
_STEP_RE = re.compile(r"\[INGEST\] Step \d+: (.+?)\.*$")


class _StageHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        job_id = getattr(_current_job, "id", None)
        if job_id in jobs:
            m = _STEP_RE.search(record.getMessage())
            if m:
                jobs[job_id]["stage"] = m.group(1).strip()


logging.getLogger("graphdb.ingest").addHandler(_StageHandler())

app = FastAPI(title="Anythings-OK API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _display_name(source: Optional[str]) -> str:
    """Uploaded files are stored as '<job_id>_<name>'; show just the original name."""
    name = Path(source or "").name
    return re.sub(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_", "", name) or "untitled"


# ── Health ───────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    try:
        graphdb.stats()
        neo4j_ok = True
    except Exception:
        neo4j_ok = False
    return {
        "status": "ok",
        "neo4j": neo4j_ok,
        "models": {"chat": CHAT_MODEL, "extract": EXTRACT_MODEL, "vision": VISION_MODEL},
        "embeddings": embeddings_enabled(),
    }


@app.post("/api/reindex")
def reindex():
    """Embed chunks that have no vector yet (graphs built before EMBED_MODEL was set)."""
    if not embeddings_enabled():
        raise HTTPException(status_code=400, detail="EMBED_MODEL is not set in .env")
    try:
        return {"embedded": backfill_embeddings()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class DedupeRequest(BaseModel):
    apply: bool = False        # False = preview only
    use_llm: bool = True       # let the local model confirm aliases like "armstrong" / "neil armstrong"


@app.post("/api/dedupe")
def dedupe(req: DedupeRequest):
    """Find (and optionally merge) duplicate entities. Defaults to a preview."""
    try:
        return run_dedupe(apply=req.apply, use_llm=req.use_llm)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Documents & graph ────────────────────────────────────────────────

@app.get("/api/documents")
def list_documents():
    try:
        docs = graphdb.list_documents()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {e}")
    return {"documents": [{**d, "name": _display_name(d.get("source"))} for d in docs]}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    try:
        graphdb.delete_document(doc_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/api/stats")
def get_stats():
    try:
        return graphdb.stats()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {e}")


@app.get("/api/graph")
def get_graph():
    """Entities and relationships for the graph explorer."""
    try:
        return graphdb.get_all_entities_and_rels()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {e}")


# ── Upload + background ingestion ────────────────────────────────────

def _run_ingest(job_id: str, file_path: Path) -> None:
    _current_job.id = job_id
    jobs[job_id].update(status="processing", stage="Starting")
    try:
        doc_id = ingest_file(str(file_path))
        jobs[job_id].update(status="done", doc_id=doc_id, stage="Done")
        logger.info(f"[JOB {job_id}] done, doc_id={doc_id}")
    except Exception as e:
        jobs[job_id].update(status="error", error=str(e))
        logger.error(f"[JOB {job_id}] failed: {e}")
    finally:
        jobs[job_id]["finished"] = time.time()
        _current_job.id = None
        file_path.unlink(missing_ok=True)


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    # Keep only the base name so a crafted filename can't escape UPLOAD_DIR.
    safe_name = Path(file.filename or "upload").name or "upload"
    dest = UPLOAD_DIR / f"{job_id}_{safe_name}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {"status": "pending", "filename": safe_name, "stage": "Queued",
                    "doc_id": None, "error": None, "started": time.time(), "finished": None}
    ingest_pool.submit(_run_ingest, job_id, dest)
    logger.info(f"[UPLOAD] job_id={job_id}, file={safe_name}")
    return {"job_id": job_id, **jobs[job_id]}


@app.get("/api/upload/status/{job_id}")
def upload_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, **jobs[job_id]}


sessions.recover_interrupted()


# ── Sessions ─────────────────────────────────────────────────────────

class RenameRequest(BaseModel):
    title: str


@app.get("/api/sessions")
def list_sessions(q: str = ""):
    return {"sessions": sessions.list_sessions(q)}


@app.post("/api/sessions")
def create_session():
    return sessions.create_session()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, request: RenameRequest):
    if not request.title.strip():
        raise HTTPException(status_code=400, detail="Title cannot be empty")
    if not sessions.rename_session(session_id, request.title):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "renamed"}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    if not sessions.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted"}


# ── Chat (Server-Sent Events) ────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str
    hops: int = 2
    session_id: Optional[str] = None  # when set, the exchange is saved to that session


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Streams `token` events (JSON strings), then `done`, or `error` with a message.
    A follow-up question also gets one `rewrite` event first: the standalone question that was searched for.
    A `metrics` event (tokens, speed, timing, what the answer was built from) comes just before `done`."""
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Persist the exchange. The producer thread finishes the answer even if the client
    # disconnects, so the saved reply is complete.
    answer_id: Optional[str] = None
    user_id: Optional[str] = None
    turns: list = []
    if request.session_id:
        session = sessions.get_session(request.session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        turns = recent_turns(session["messages"])          # read before this exchange is added
        user_id = sessions.add_message(request.session_id, "user", query)["id"]
        answer_id = sessions.add_message(request.session_id, "assistant", status="streaming")["id"]

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def produce() -> None:
        parts: list[str] = []
        t_start = time.time()
        try:
            search_query = query
            if turns:  # a follow-up: make it stand on its own so retrieval can find the right entities
                search_query = rewrite_followup(turns, query, model=CHAT_MODEL)
                if differs(query, search_query):
                    if user_id:
                        sessions.set_rewritten_query(user_id, search_query)
                    loop.call_soon_threadsafe(queue.put_nowait, ("rewrite", search_query))
                else:
                    search_query = query
            t_rewritten = time.time()
            raw: dict = {}
            stream_tokens = retrieve_and_answer(query, model=CHAT_MODEL, stream=True, hops=request.hops,
                                                history=format_history(turns), search_query=search_query,
                                                metrics=raw)
            t_retrieved = time.time()
            t_first = None
            for token in stream_tokens:
                if t_first is None:
                    t_first = time.time()
                parts.append(token)
                loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
            t_end = time.time()
            result = build_metrics(
                raw.get("llm", {}),
                {"rewrite_s": (t_rewritten - t_start) if turns else None, "retrieval_s": t_retrieved - t_rewritten,
                 "first_token_s": (t_first - t_start) if t_first else None, "total_s": t_end - t_start},
                raw.get("trace", {}), raw.get("parts", {}),
                searched=search_query if search_query != query else None)
            if answer_id:
                sessions.finish_message(answer_id, "".join(parts), "done", result)
            loop.call_soon_threadsafe(queue.put_nowait, ("metrics", result))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
        except Exception as e:  # surfaced to the client as an error event
            logger.error(f"[CHAT] {e}")
            if answer_id:
                sessions.finish_message(answer_id, str(e), "error")
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))

    chat_pool.submit(produce)

    async def stream():
        while True:
            kind, payload = await queue.get()
            yield _sse(kind, payload)
            if kind in ("done", "error"):
                break

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
