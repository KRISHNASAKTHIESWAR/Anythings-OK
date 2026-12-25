"""
graphdb/llm.py
Shared Ollama settings and chat helpers. Models are configured in .env.
"""

import json
import os
from pathlib import Path
from typing import Iterator, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat"

CHAT_MODEL = os.getenv("CHAT_MODEL", "").strip()          # answers + community summaries
if not CHAT_MODEL:
    raise RuntimeError("CHAT_MODEL is not set: add e.g. CHAT_MODEL=qwen3.5:9b to .env (see .env.example)")
# Optional per-role overrides; each falls back to CHAT_MODEL.
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "").strip() or CHAT_MODEL  # entity/relationship JSON
VISION_MODEL = os.getenv("VISION_MODEL", "").strip() or CHAT_MODEL    # image descriptions

# Optional embedding model for semantic chunk search (e.g. nomic-embed-text).
# Unset: the vector path is disabled and retrieval is graph-only.
EMBED_MODEL = os.getenv("EMBED_MODEL", "").strip()
EMBED_URL = OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/embed"

NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
# Reasoning before answering is slow and leaks into JSON on some models; opt in for chat only.
CHAT_THINK = os.getenv("CHAT_THINK", "false").lower() in ("1", "true", "yes")


def _payload(model: str, prompt: str, stream: bool, temperature: float, think: bool,
             images: Optional[List[str]], fmt: Optional[str]) -> dict:
    message = {"role": "user", "content": prompt}
    if images:
        message["images"] = images
    payload = {
        "model": model,
        "messages": [message],
        "stream": stream,
        "think": think,
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
    }
    if fmt:
        payload["format"] = fmt
    return payload


def chat(model: str, prompt: str, *, temperature: float = 0, think: bool = False,
         images: Optional[List[str]] = None, fmt: Optional[str] = None,
         timeout: int = 300) -> str:
    """Single Ollama chat call; returns the answer text (thinking excluded)."""
    resp = requests.post(
        OLLAMA_URL,
        json=_payload(model, prompt, False, temperature, think, images, fmt),
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


STAT_KEYS = ("prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration",
             "load_duration", "total_duration")


def chat_stream(model: str, prompt: str, *, temperature: float = 0.1, think: bool = False,
                timeout: int = 300, stats: Optional[dict] = None) -> Iterator[str]:
    """Streaming Ollama chat call; yields answer tokens (thinking excluded).
    If a dict is passed as `stats`, it is filled at the end with Ollama's own counters
    (tokens read and written, and the time each phase took; durations are in nanoseconds)."""
    resp = requests.post(
        OLLAMA_URL,
        json=_payload(model, prompt, True, temperature, think, None, None),
        timeout=timeout,
        stream=True,
    )
    resp.raise_for_status()
    for line in resp.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        content = data.get("message", {}).get("content")
        if content:
            yield content
        if data.get("done", False):
            if stats is not None:
                stats.update({k: data[k] for k in STAT_KEYS if k in data})
            break



def embed(texts: List[str], *, batch_size: int = 16, timeout: int = 120) -> List[List[float]]:
    """Embed texts with the local Ollama embedding model; one vector per input text."""
    if not EMBED_MODEL:
        raise RuntimeError("EMBED_MODEL is not set")
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        resp = requests.post(
            EMBED_URL,
            json={"model": EMBED_MODEL, "input": texts[i:i + batch_size]},
            timeout=timeout,
        )
        resp.raise_for_status()
        vectors.extend(resp.json()["embeddings"])
    return vectors
