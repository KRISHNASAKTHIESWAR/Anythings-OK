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


def chat_stream(model: str, prompt: str, *, temperature: float = 0.1, think: bool = False,
                timeout: int = 300) -> Iterator[str]:
    """Streaming Ollama chat call; yields answer tokens (thinking excluded)."""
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
            break
