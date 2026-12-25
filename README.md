# Anythings-OK

A fully offline, multimodal GraphRAG system. Feed it documents, images, or audio — it builds a knowledge graph, detects communities, and lets you chat with your data. Everything runs locally on your machine.

## How it works

```
File (pdf/docx/png/mp3/...)
  │
  ▼
Extract text ──────────── LlamaIndex (documents), Ollama vision (images), Moonshine (audio)
  │
  ▼
Chunk ─────────────────── Sentence-aware splitting, 300 tokens, 50 overlap
  │
  ▼
Extract entities ──────── Local LLM via Ollama, structured JSON prompts
  │
  ▼
Store graph ───────────── Neo4j(Desktop)(Entity, Chunk, Relationship nodes)
  │
  ▼
Community detection ───── Leiden algorithm via NetworkX (no LLM)
  │
  ▼
Summarize communities ─── Local LLM generates 2-4 sentence summaries
  │
  ▼
Query ─────────────────── Local search (entity neighborhoods) + Global search (community summaries)
```

### What makes this different from regular RAG

Standard RAG splits documents into chunks, embeds them, and retrieves by vector similarity. This works for specific factual questions but fails on broad queries like "summarize everything about X" because no single chunk contains the full picture.

GraphRAG extracts entities and relationships into a knowledge graph, then runs community detection to find clusters of related entities. Each community gets an LLM-generated summary. At query time, the system combines:

- **Local context**: the entity's direct neighborhood in the graph + source text chunks
- **Global context**: community summaries that synthesize information across many chunks

This means both specific and broad questions get good answers.

## Prerequisites

- **Python 3.13+**
- **Neo4j** — [download](https://neo4j.com/download/) and run locally (default neo4j port 7687)
- **Ollama** — [download](https://ollama.com/) for local LLM inference
- **ffmpeg** — needed for non-wav audio files (`winget install ffmpeg` on Windows)

### Ollama models

One multimodal model handles extraction, summaries, chat and image description:

```bash
ollama pull qwen3.5:9b
```

Models are set in `.env` (see `.env.example`): `EXTRACT_MODEL`, `CHAT_MODEL`, `VISION_MODEL`,
plus `OLLAMA_NUM_CTX` (default 8192) and `CHAT_THINK` (let the model reason before answering; slower).
Optional: `ollama pull nomic-embed-text` and set `EMBED_MODEL=nomic-embed-text` to enable semantic chunk search; run `reindex` in the CLI (or `POST /api/reindex`) once to embed documents loaded earlier.
On machines with less memory, `qwen3.5:4b` is a lighter drop-in.

## Install

```bash
git clone https://github.com/adithyaa-s/Anythings-OK
cd Anythings-OK
uv sync
```

## Usage

### Quick start

Make sure these services are running first:

- Neo4j locally
- Ollama locally
- The required models are pulled (`phi3`, `qwen3`, `qwen3-vl:4b`)

Then install the project dependencies:

```bash
git clone https://github.com/adithyaa-s/Anythings-OK
cd Anythings-OK
uv sync
cd web
npm install
```

### Run the backend API

From the project root:

```bash
python api.py
```

On Windows PowerShell, use the project's virtual environment directly:

```powershell
cd C:\path\to\Anythings-OK
.\.venv\Scripts\python.exe api.py
```

The backend requires Neo4j and Ollama to be running first. Start them in
separate terminals (or start them from their desktop applications):

```powershell
# Ollama (skip this if the Ollama desktop app is already running)
ollama serve

# Neo4j Desktop 2 database
# Replace <dbms-id> with the folder name inside .Neo4jDesktop2\Data\dbmss.
& "$env:USERPROFILE\.Neo4jDesktop2\Data\dbmss\<dbms-id>\bin\neo4j.bat" console
```

You can confirm that all three services are listening with:

```powershell
Get-NetTCPConnection -State Listen -LocalPort 7687,11434,8000
```

- Neo4j Bolt: `localhost:7687`
- Ollama: `localhost:11434`
- Backend API: `localhost:8000`

This starts the FastAPI backend on:

- http://localhost:8000

The API exposes upload and chat endpoints used by the website:

- `POST /api/upload`
- `GET /api/jobs/{job_id}`
- `POST /api/chat`
- `GET /api/documents`
- `GET /api/stats`

### Run the website

Open a second terminal, then run:

```bash
cd web
npm run dev
```

This starts the Vite frontend on:

- http://localhost:3000

The frontend is configured to proxy `/api` requests to the backend at `http://localhost:8000`, so the website expects the API to already be running.

If you want a production build instead:

```bash
cd web
npm run build
npm run preview -- --host 0.0.0.0
```

### Load a document

Once the backend is running, upload a file from the website or run the ingestion CLI directly:

```bash
python cli/load.py "path/to/file.pdf"
```

Supported formats:
- **Documents**: PDF, TXT, MD, DOCX, PPTX, EPUB, HTML, CSV, XLSX, JSON, IPYNB (via LlamaIndex)
- **Images**: PNG, JPG, JPEG, WEBP (described by vision model)
- **Audio**: WAV, MP3, M4A, FLAC (transcribed by Moonshine)

### Chat with your data

CLI:

```bash
python cli/main.py
```

Website:

- Start the API and Vite frontend
- Open http://localhost:3000
- Upload a document and ask questions in the chat

Commands inside the CLI:
- `chat` — ask questions about your documents
- `list` — show loaded documents
- `delete` — remove a document and its orphaned entities
- `stats` — graph statistics
- `clear` — wipe the entire graph
- `exit` — quit

### Web interface

Upload files, chat with streaming answers, and explore the knowledge graph in the browser:

```bash
# terminal 1: API (from the project root)
uv run uvicorn api.main:app --reload --port 8000

# terminal 2: frontend (needs pnpm)
cd frontend
pnpm install
pnpm dev        # open http://localhost:5173
```

### Example session

#CLI

![alt text](assets/image.png)

#Web



## Project structure

```
Anythings-OK/
├── backend/
│   ├── extract.py          # Multimodal file extraction (text, image, audio)
│   └── chunker.py          # Sentence-aware text chunking
├── cli/
│   ├── load.py             # Document ingestion CLI
│   └── main.py             # Interactive chat CLI
├── api/
│   └── main.py             # FastAPI server for the web interface
├── frontend/               # React + Vite web interface (pnpm)
├── graphdb/
│   ├── model.py            # Neo4j graph database manager
│   ├── graph_extract.py    # LLM-based entity/relationship extraction
│   ├── community.py        # Leiden community detection + summarization
│   ├── ingest.py           # Full ingestion pipeline
│   ├── sessions.py         # Saved chats (SQLite, data/sessions.db)
│   ├── conversation.py     # Chat memory: recent turns within a token budget, follow-up rewriting
│   ├── metrics.py          # Per-answer numbers: tokens, speed, timing, what the answer was built from
│   ├── dedupe.py           # Merge duplicate entities (aliases like "armstrong" / "neil armstrong")
│   └── retriever.py        # GraphRAG retrieval (local + global + semantic search)
├── eval/                   # Retrieval test bed: graph vs vector vs hybrid on a fixed question set
├── tests/                  # Unit tests (no database needed)
├── pyproject.toml
└── README.md
```

## Architecture details

### Extraction

Images are described by a vision model (Qwen3-VL 4B) running locally via Ollama — it generates a textual description rather than doing OCR. Audio is transcribed by Moonshine, which runs on CPU with no CUDA dependencies. All other document types go through LlamaIndex's `SimpleDirectoryReader`.

### Chunking

Documents are split into ~300 token chunks with 50-token overlap. The chunker splits on sentence boundaries (not mid-word) by first breaking text into paragraphs, then accumulating sentences until the token budget is hit. Overlap pulls back the last ~64 tokens of sentences to preserve context across chunk boundaries.

### Graph extraction

Each chunk is sent to a local LLM with a structured prompt that forces JSON output containing entities (typed: PERSON, ORGANIZATION, TECHNOLOGY, etc.) and relationships. Entity names are normalized (lowercase, no leading "the", possessives or quote marks) and deduplicated across chunks. Relationships are validated — both endpoints must exist as extracted entities, and self-loops are filtered.

### Community detection

After extraction, the entity graph is exported from Neo4j into NetworkX (in-memory). The Leiden algorithm (or Louvain fallback) finds clusters of densely connected entities. Each community gets an LLM-generated summary stored back in Neo4j. This is the core GraphRAG innovation — it enables answering broad questions by providing pre-computed thematic summaries.

### Retrieval

Queries go through these steps:
1. **Entity extraction** — the LLM identifies key entities in the question, supplemented by fuzzy Neo4j search
2. **Local search** — traverse entity neighborhoods (1-2 hops) to gather relationships and source chunks
3. **Semantic search** (optional, when `EMBED_MODEL` is set) — the closest chunks by embedding similarity, so questions that name no known entity still find relevant text
4. **Global search** — fetch community summaries for matched entities
5. **Answer generation** — combined local + global context is sent to the LLM with the original question

### Saved chats and follow-up questions

Chats are saved in a local SQLite file (`data/sessions.db`, never committed) and listed in the sidebar: reopen, rename, search or delete them. Each chat has its own link (`#chat/<id>`), and an answer is saved even if you close the tab while it is being written.

A chat remembers what was said before. When a question is a follow-up ("and who else was on the crew?"), the local model first rewrites it into a standalone question using the recent turns ("Who else was on the Apollo 13 crew?"), and retrieval searches for that; the interface shows it as *Searched for: ...* under your question. The recent turns also go into the answer prompt, capped at about 1,200 tokens (estimated at four characters per token; the newest turns are kept and long earlier answers are clipped), so the retrieved context always keeps its room. A question in a chat with no earlier turns is searched as written and costs no extra model call.

### Answer metrics

Every answer shows what it cost and what it was built from:

- **Stats line** under the answer: tokens read and written, speed (tokens per second), time to the first word and total time. The token counts and speed are the model's own (Ollama reports them after each answer).
- **How I answered**: the standalone question that was searched for, the entities looked for, which of them were found in the graph (with relationships and source passages), how many topic summaries were used, the similar passages with their similarity scores, and whether the context had to be cut to fit.
- **Context meter** above the input: how much of the model's context window (`OLLAMA_NUM_CTX`) the latest answer used, with a breakdown on hover. The totals are exact; the split into question, earlier chat, graph facts, similar passages, summaries and instructions is an estimate (about four characters per token). If Ollama reports a token count that looks too low, which happens when it reuses its cache from the previous request, the estimate is used instead and marked as such.

The numbers are stored with each saved answer, so they are there when you reopen a chat. Chat databases from earlier versions are upgraded automatically.

### Merging duplicate entities

The extractor can write the same thing under different names ("neil armstrong", "neil a. armstrong", "armstrong"). Run `dedupe` in the CLI (or `POST /api/dedupe`) to clean the graph up:

1. Names that differ only by case, a leading "the", possessives, quotes or punctuation are merged.
2. A shorter name whose words all appear in a longer name of the same type is merged only if the local model confirms they are the same thing. A short name that could mean two different things ("kennedy") is left alone.

The command always shows a preview first and changes nothing until you confirm (`{"apply": true}` for the API). Merged names are kept as aliases, so searching for the old name still finds the entity. The model's judgement can vary between runs, so read the preview before applying.

### Retrieval test bed

`eval/` asks a fixed question set in three modes (graph only, vector only, hybrid) and scores each answer, so retrieval changes can be measured instead of guessed:

```bash
uv run python eval/run_eval.py            # all modes, keyword scoring
uv run python eval/run_eval.py --judge    # also let the local model grade each answer
```

`eval/questions_apollo.json` holds 16 questions for the Apollo demo pack, each with the facts an answer must contain. Results (JSON and a markdown table with pass counts, median time and context size per mode and question type) are written to `eval/results/`. Vector and hybrid modes need `EMBED_MODEL`. To test another corpus, write a question file in the same format and pass it with `--questions`.

Run the unit tests with `uv run python -m unittest discover -s tests -t .`.

### Document isolation

All documents share a single Neo4j graph — this is intentional. If two documents mention the same entity (e.g., "TechCorp"), the entity node is reused and both documents' chunks link to it. This builds a richer knowledge base over time. Documents remain traceable via `doc_id` and `source` metadata on chunk nodes, and deleting a document cleans up its chunks and any orphaned entities.
