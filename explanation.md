# Anythings-OK — Complete End-to-End Project & Interview Guide

> **One-Line Summary:**  
> **Anythings-OK** is a 100% offline, privacy-first **Multimodal GraphRAG** system that ingests documents, images, and audio into a **Neo4j** knowledge graph, discovers thematic clusters via the **Leiden community detection algorithm**, and answers both granular factual queries and broad thematic questions using local LLMs via **Ollama**.

---

## Table of Contents
1. [How to Explain This Project in an Interview (The Playbook)](#1-how-to-explain-this-project-in-an-interview-the-playbook)
2. [Problem Statement: Why GraphRAG Over Standard RAG?](#2-problem-statement-why-graphrag-over-standard-rag)
3. [High-Level Architecture Overview](#3-high-level-architecture-overview)
4. [Neo4j Knowledge Graph Schema & Data Model](#4-neo4j-knowledge-graph-schema--data-model)
5. [End-to-End Data Flows (Step-by-Step)](#5-end-to-end-data-flows-step-by-step)
6. [Low-Level Codebase Deep Dive (Module by Module)](#6-low-level-codebase-deep-dive-module-by-module)
7. [Key Engineering Decisions & Trade-offs](#7-key-engineering-decisions--trade-offs)
8. [High-Probability Interview Questions & Answers](#8-high-probability-interview-questions--answers)
9. [Production Scaling & Future Improvements](#9-production-scaling--future-improvements)

---

## 1. How to Explain This Project in an Interview (The Playbook)

When an interviewer says *"Tell me about this project"*, tailor your depth to the time window and watch for their cues.

### A. The 30-Second Elevator Pitch
> *"I built **Anythings-OK**, a fully offline, multimodal GraphRAG system. Standard vector RAG struggles with two things: connecting facts across separate documents and answering broad, global questions like 'What are the main themes across these files?' because top-K chunk retrieval only sees isolated fragments.*  
> *My system solves this by extracting text from documents, images (via a local Vision LLM), and audio (via CPU-based speech-to-text), chunking it on sentence boundaries, and using a local LLM to extract a structured knowledge graph of entities and relationships into Neo4j. It then runs the Leiden community detection algorithm to cluster densely connected entities and pre-computes LLM summaries for each cluster. At query time, it combines 2-hop graph traversal (local context) with community summaries (global context) and streams answers to a React web UI or CLI—all running 100% locally without external API costs or data leakage."*

### B. The 2-Minute Technical Walkthrough (STAR Structure)
1. **Situation / Problem:**  
   Traditional RAG splits documents into fixed chunks and retrieves the top-$K$ chunks by cosine similarity. That fails on **multi-hop reasoning** (connecting Entity A in Doc 1 to Entity C in Doc 2 via Entity B) and **global sensemaking queries** (*"Summarize the key architectural risks across all uploaded documents"*), and most pipelines only handle plain text or require cloud APIs.
2. **Task:**  
   Design and implement an end-to-end, fully local, multimodal GraphRAG architecture (inspired by Microsoft's GraphRAG paper) capable of running on consumer hardware (tight VRAM/RAM constraints) with both a web interface and CLI.
3. **Action (Architecture & Engineering):**
   - **Multimodal Ingestion:** Built a unified router (`backend/extract.py`) that handles 11+ document types via LlamaIndex, describes images & diagrams via `qwen3-vl:4b` on Ollama, and transcribes audio on CPU via `moonshine-voice` + `ffmpeg`.
   - **Structure-Preserving Chunker:** Implemented a custom paragraph- and sentence-aware chunker (`backend/chunker.py`) with reverse-sentence sliding window overlap so sentences are never cut mid-thought.
   - **Resilient Small-Model Graph Extraction:** Engineered a deterministic extraction pipeline (`graphdb/graph_extract.py`) using `phi3` with a 1-shot strict JSON prompt, 3-stage fallback JSON parsing, automatic context-shrinking retries, entity normalization, and graph validation (filtering self-loops and hallucinated endpoints).
   - **Community Detection (Leiden):** Exported the Neo4j entity graph into `NetworkX`/`igraph` (`graphdb/community.py`), ran the **Leiden algorithm** (`RBConfigurationVertexPartition`) to find densely connected communities, and used `qwen3` to summarize each cluster back into Neo4j.
   - **Hybrid Retrieval & Streaming API:** Built a retriever (`graphdb/retriever.py`) that merges **Local Search** (2-hop Neo4j neighborhood + source chunks) and **Global Search** (community summaries), exposed via FastAPI (`api.py`) with background thread ingestion and token-by-token HTTP streaming to a React frontend (`web/`).
4. **Result:**  
   A zero-cost, offline knowledge engine where multiple files across formats (PDFs, Markdown, MP3s, PNGs) automatically merge into a unified, cross-linked knowledge graph that answers both needle-in-a-haystack and high-level thematic queries.

### C. Tips for Delivering the Explanation
- **Lead with the "Why", not the library list:** Start with why Vector RAG breaks on global/multi-hop questions before mentioning Neo4j or Leiden.
- **Highlight your hardware-aware optimizations:** Interviewers love hearing *real constraints*. Mention how you tuned `num_ctx: 2048` (`phi3-small-ctx`, `qwen3-small-ctx`), built regex fallbacks for small-LLM JSON quirks, and chose Moonshine so audio runs on CPU while preserving GPU VRAM for Ollama.
- **Emphasize Cross-Document Entity Resolution:** Explain how all documents share a single graph where normalized entities (`MERGE (ent:Entity {name: e.name})`) automatically bridge separate files, while `doc_id` on `Chunk` nodes still allows clean, orphan-safe document deletion.

---

## 2. Problem Statement: Why GraphRAG Over Standard RAG?

| Dimension | Standard Vector RAG | Anythings-OK (GraphRAG) |
| :--- | :--- | :--- |
| **Data Representation** | Flat, independent text chunks in vector space | Structured Knowledge Graph (`Entity`, `RELATES_TO`, `Chunk`, `Community`) |
| **Specific Factual Queries** | Good if answer is in a single chunk | **Great**: retrieves exact entity relationships + raw source chunks |
| **Multi-Hop Queries** | Poor (requires multiple hops across dissimilar chunks) | **Native**: 2-hop graph traversal walks `(Entity A)-[:RELATES_TO]-(Entity B)-[:RELATES_TO]-(Entity C)` |
| **Broad / Global Queries** (*"What are the main themes?"*) | Fails (top-5 chunks only show a tiny subset of the corpus) | **Excels**: Leiden community summaries pre-synthesize themes across the entire graph |
| **Cross-Document Linking** | Implicit at best (only if embeddings happen to align) | **Explicit**: shared entity nodes (`name` normalized) link chunks from PDF, Audio, and Images together |
| **Explainability** | Opaque cosine similarity score | Transparent graph edges (`source --[RELATION]--> target`) and provenance (`[:MENTIONED_IN]->(Chunk)`) |

---

## 3. High-Level Architecture Overview

### System Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        PRESENTATION LAYER (Clients)                          │
│  ┌────────────────────────────────────┐   ┌────────────────────────────────┐ │
│  │ React 18 + Vite Web UI (Port 3000) │   │ Interactive CLI (cli/main.py)  │ │
│  │  • File Upload + 2s Job Polling    │   │  • chat, list, delete, stats   │ │
│  │  • ReadableStream Token Streaming  │   │  • Direct Python invocation    │ │
│  └─────────────────┬──────────────────┘   └───────────────┬────────────────┘ │
└────────────────────┼──────────────────────────────────────┼──────────────────┘
                     │ HTTP REST / Streaming (/api/*)       │ Direct Import
                     ▼                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         API LAYER — FastAPI (api.py)                         │
│  • POST /api/upload (spawns daemon thread)   • POST /api/chat (Streaming)    │
│  • GET  /api/jobs/{id} (in-memory job state) • GET/DELETE /api/documents     │
└────────────────────┬──────────────────────────────────────┬──────────────────┘
                     │                                      │
        ┌────────────▼────────────┐            ┌────────────▼────────────┐
        │   INGESTION PIPELINE    │            │   RETRIEVAL PIPELINE    │
        │   (graphdb/ingest.py)   │            │  (graphdb/retriever.py) │
        └────────────┬────────────┘            └────────────┬────────────┘
                     │                                      │
   ┌─────────────────┼─────────────────┐                    │
   ▼                 ▼                 ▼                    ▼
┌──────┐         ┌───────┐        ┌─────────┐       ┌────────────────┐
│ Docs │         │Images │        │  Audio  │       │ 1. Query Ent.  │
│(PDF, │         │(PNG,  │        │ (MP3,   │       │    Extraction  │
│MD..) │         │JPG..) │        │ WAV..)  │       │ (LLM + Fuzzy)  │
└──┬───┘         └───┬───┘        └────┬────┘       └───────┬────────┘
   │LlamaIndex       │Ollama           │ffmpeg +            │
   │SimpleDirReader  │qwen3-vl:4b      │Moonshine (CPU)     ├──► Local Search
   └────────┬────────┴─────────────────┘                    │    (1-2 Hop Cypher
            ▼                                               │     + Source Chunks)
   ┌─────────────────────────┐                              │
   │ 2. Sentence-Aware       │                              ├──► Global Search
   │    Chunker (chunker.py) │                              │    (Community
   │    (300 tok, 50 overlap)│                              │     Summaries)
   └────────────┬────────────┘                              │
                ▼                                           ▼
   ┌─────────────────────────┐                      ┌────────────────┐
   │ 3. LLM Graph Extractor  │                      │ 4. Context     │
   │    (graph_extract.py)   │                      │    Assembly &  │
   │    Model: phi3-small-ctx│                      │    LLM Stream  │
   └────────────┬────────────┘                      │ (qwen3-small)  │
                ▼                                   └───────▲────────┘
   ┌─────────────────────────┐                              │
   │ 4. Community Detection  │                              │
   │    (community.py)       │                              │
   │    NetworkX -> igraph   │                              │
   │    Leiden + qwen3 Summ. │                              │
   └────────────┬────────────┘                              │
                │                                           │
                ▼                                           │
┌───────────────────────────────────────────────────────────┴──────────────────┐
│                    STORAGE & INFERENCE INFRASTRUCTURE                        │
│  ┌────────────────────────────────────┐   ┌────────────────────────────────┐ │
│  │   Neo4j Graph DB (Bolt :7687)      │   │  Ollama Local Server (:11434)  │ │
│  │   • (:Chunk)     • (:Entity)       │   │  • phi3-small-ctx (Extraction) │ │
│  │   • (:Community) • [:RELATES_TO]   │   │  • qwen3-small-ctx (QA & Summ) │ │
│  │   • [:MENTIONED_IN] • [:BELONGS_TO]│   │  • qwen3-vl:4b (Vision)        │ │
│  └────────────────────────────────────┘   └────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Technology Stack Breakdown
- **Language & Packaging:** Python 3.13+, managed with `uv` and `pyproject.toml` (`hatchling` build backend).
- **Graph Database:** **Neo4j 5.x** (connected via official `neo4j` Bolt driver on `localhost:7687`).
- **Local LLM Engine:** **Ollama** (`localhost:11434/api/chat`) running 3 task-specialized models:
  - `phi3-small-ctx` (`phi3` with `num_ctx=2048`, `temperature=0`): Fast, structured JSON entity/relationship extraction.
  - `qwen3-small-ctx` (`qwen3` with `num_ctx=2048`): Community summarization and final RAG answer synthesis.
  - `qwen3-vl:4b`: Vision-Language model for converting images, charts, and diagrams into rich text descriptions.
- **Multimodal Extractors:**
  - **Documents:** `llama-index-core` + `llama-index-readers-file` (`SimpleDirectoryReader`).
  - **Audio:** `moonshine-voice` (with fallback to `useful-moonshine-onnx`) + `ffmpeg` for 16kHz mono `.wav` conversion.
- **Graph Analytics:** `networkx`, `igraph`, and `leidenalg` (in-memory graph projection and Leiden clustering).
- **Backend API:** **FastAPI** + **Uvicorn** (`api.py`).
- **Frontend UI:** **React 18**, **Vite 5**, `react-markdown`, custom CSS (`web/`).

---

## 4. Neo4j Knowledge Graph Schema & Data Model

All ingested files populate a single unified property graph in Neo4j (`graphdb/model.py`).

### Node Labels & Properties

1. **`:Chunk`** — Represents a ~300-token slice of raw extracted text.
   - `chunk_id` *(String, Indexed)*: Format `"{doc_id}_{chunk_index}"` (e.g., `"a1b2c3d4-..._0"`).
   - `doc_id` *(String, Indexed)*: UUIDv4 identifying the parent document upload.
   - `text` *(String)*: The raw text content of the chunk.
   - `source` *(String)*: File path of the original file (e.g., `"data/ml_pipeline.md"`).
   - `type` *(String)*: Modality (`"document"`, `"image"`, or `"audio"`).
   - `chunk_index` *(Integer)*: Sequential position within the document.

2. **`:Entity`** — A normalized real-world concept, person, technology, or organization.
   - `name` *(String, Indexed, Primary Merge Key)*: Lowercase, whitespace-normalized entity name (e.g., `"kubernetes"`, `"microsoft"`).
   - `type` *(String)*: One of `PERSON`, `ORGANIZATION`, `LOCATION`, `CONCEPT`, `EVENT`, `TECHNOLOGY`, `DOCUMENT`, `OTHER`.
   - `description` *(String)*: Up to 200-char description extracted by the LLM (longest description wins when merged across chunks).

3. **`:Community`** — A cluster of densely connected entities discovered by the Leiden algorithm.
   - `community_id` *(String, Indexed)*: Format `"comm_{id}"` (e.g., `"comm_0"`).
   - `level` *(Integer)*: Hierarchy level (currently `0`).
   - `member_count` *(Integer)*: Number of entities in the cluster.
   - `summary` *(String)*: 2–4 sentence LLM-generated thematic summary (up to 500 chars).

### Relationships (Edges)

```
(:Entity)-[:RELATES_TO {relation: "USES", description: "...", chunk_id: "..."}]->(:Entity)
(:Entity)-[:MENTIONED_IN]->(:Chunk)
(:Entity)-[:BELONGS_TO]->(:Community)
```

- **`[:RELATES_TO]`** (`Entity -> Entity`): Stores semantic relationships between entities. Because Neo4j Cypher does not allow dynamic relationship type names as query parameters in `MERGE`, all entity-to-entity edges use the `:RELATES_TO` label with a `relation` property (e.g., `"ACQUIRED"`, `"DEPENDS_ON"`) as part of the composite `MERGE` key.
- **`[:MENTIONED_IN]`** (`Entity -> Chunk`): Tracks provenance so every entity can fetch the exact raw text chunks where it appeared.
- **`[:BELONGS_TO]`** (`Entity -> Community`): Maps entities to their Leiden community so local entities can immediately look up their global community summary.

---

## 5. End-to-End Data Flows (Step-by-Step)

### Flow 1: Document Ingestion Pipeline (`graphdb/ingest.py`)
Triggered via `POST /api/upload` (web) or `python cli/load.py <file>` (CLI):

1. **Modality Routing (`backend/extract.py`):**
   - Checks file extension (`os.path.splitext`).
   - `.png/.jpg/.jpeg/.webp` $\rightarrow$ Base64-encodes image, sends to Ollama `qwen3-vl:4b` asking for full textual description, exact text reproduction, and diagram/chart structure.
   - `.wav/.mp3/.m4a/.flac` $\rightarrow$ If not `.wav`, runs `ffmpeg -y -i <path> -ar 16000 -ac 1 <tmp.wav>` to normalize to 16kHz mono PCM, then streams 500ms audio slices into `moonshine_voice.Transcriber` on CPU.
   - Everything else (`.pdf`, `.md`, `.docx`, `.csv`, etc.) $\rightarrow$ `LlamaIndex SimpleDirectoryReader(input_files=[path]).load_data()`.
2. **Sentence-Aware Chunking (`backend/chunker.py`):**
   - Generates a unique `doc_id = str(uuid4())`.
   - Splits raw text by paragraphs (`\n\n`), then splits paragraphs into sentences using regex `(?<=[.!?])\s+(?=[A-Z])`.
   - Accumulates sentences up to `chunk_size=300` estimated tokens (`len(words) * 1.3`).
   - When flushing a chunk, walks backward through the current chunk's sentences to retain up to `chunk_overlap=50` tokens for the next chunk.
3. **Chunk Persistence (`graphdb/model.py`):**
   - Batch-inserts all chunks into Neo4j via `UNWIND $chunks AS c MERGE (chunk:Chunk {chunk_id: c.chunk_id})`.
4. **LLM Entity & Relationship Extraction (`graphdb/graph_extract.py`):**
   - Iterates over each chunk (capped at 800 chars to fit inside the 2048-token context window alongside prompt + output).
   - Calls `phi3-small-ctx` with `temperature=0` and a strict 1-shot JSON prompt.
   - Parses JSON defensively, normalizes entity names to lowercase, filters out invalid edges (where `source` or `target` isn't in `seen_entities`, or `source == target`), and deduplicates across all chunks while accumulating `chunk_ids` per entity.
5. **Graph Persistence (`graphdb/model.py`):**
   - Stores `:Entity` nodes, creates `(:Entity)-[:MENTIONED_IN]->(:Chunk)` edges, and creates `(:Entity)-[:RELATES_TO {relation: ...}]->(:Entity)` edges.
6. **Leiden Community Detection & Summarization (`graphdb/community.py`):**
   - Builds an undirected `networkx.Graph` from the extracted entities and relationships.
   - Converts the NetworkX graph to `igraph` and runs `leidenalg.find_partition(ig_graph, leidenalg.RBConfigurationVertexPartition, resolution_parameter=1.0)` (with automatic fallback to NetworkX `louvain_communities` if `leidenalg` isn't installed).
   - Filters out singleton communities (`len(members) < 2`).
   - Formats each community's member list and internal edges into a prompt and asks `qwen3-small-ctx` for a 2–4 sentence thematic summary.
   - Stores `:Community` nodes and `(:Entity)-[:BELONGS_TO]->(:Community)` edges in Neo4j.

---

### Flow 2: Query & Hybrid GraphRAG Retrieval Pipeline (`graphdb/retriever.py`)
Triggered via `POST /api/chat` (web) or `chat` command (CLI):

1. **Query Entity Extraction (`extract_query_entities`):**
   - **LLM Pass:** Prompts `qwen3-small-ctx` to return a comma-separated list of key entities from the user's question.
   - **Lexical/Fuzzy Supplement:** Splits the user's query into words (`len(word) > 3`) and runs a Cypher `CONTAINS` search (`graphdb.search_entities(word, limit=3)`) against Neo4j so exact/partial matches in the database are never missed even if the LLM misses them. Caps total query entities at 10.
2. **Local Search (`build_local_context`):**
   - For each matched entity, queries Neo4j for its **2-hop neighborhood** (`get_entity_neighborhood(entity_name, hops=2)`):
     - Hop 1: Direct neighbors and connecting `RELATES_TO` edges.
     - Hop 2: Neighbors of those neighbors and their edges.
     - Source Chunks: Up to 5 raw text chunks (`[:MENTIONED_IN]->(c:Chunk)`), truncated to 300 chars each.
   - If exact match returns empty, falls back to fuzzy search (`search_entities(entity_name, limit=1)`).
3. **Global Search (`build_global_context`):**
   - Queries Neo4j for `:Community` summaries linked (`[:BELONGS_TO]`) to any of the matched entities.
   - **Broad-Query Fallback:** If no specific entities matched (or matched entities belong to no communities)—such as when a user asks *"Summarize everything in this database"*—it automatically fetches the top global community summaries ordered by `member_count DESC` (capped at 5 summaries).
4. **Prompt Assembly & Streaming Generation (`retrieve_and_answer`):**
   - Combines `--- Local Knowledge ---` and `--- Global Knowledge ---` into a unified context block (capped at 4,000 characters to respect `num_ctx=2048`).
   - Sends `ANSWER_PROMPT` to `qwen3-small-ctx` (`temperature=0.1`, `stream=True`) and yields tokens over an HTTP `StreamingResponse` (or stdout in CLI).

---

## 6. Low-Level Codebase Deep Dive (Module by Module)

If an interviewer asks you to walk through specific files or functions, use this reference:

### 1. `backend/extract.py` — Multimodal Extraction Layer
- **`_ollama_vision(model, prompt, image_path)`:** Reads image binary, encodes to UTF-8 Base64, and calls `http://localhost:11434/api/chat` with the `images: [img_b64]` payload.
- **`extract_audio(path)`:**
  - Checks if extension is `.wav`. If `.mp3`, `.m4a`, or `.flac`, creates a temporary `.wav` file via `tempfile.NamedTemporaryFile` and invokes `subprocess.run(["ffmpeg", "-y", "-i", path, "-ar", "16000", "-ac", "1", wav_path])`.
  - Uses an event-driven architecture with `moonshine_voice`: attaches a `FileListener(TranscriptEventListener)` that appends `event.line.text` on `on_line_completed`, feeds audio in 500ms chunks (`int(0.5 * sample_rate)`), and cleans up the temporary `.wav` file inside a `finally` block.
- **`extract_text(path)`:** Uses LlamaIndex's `SimpleDirectoryReader(input_files=[path]).load_data()`, stripping empty documents and returning standardized dicts `{"text": ..., "source": path, "type": "document"}`.

### 2. `backend/chunker.py` — Sentence-Aware Semantic Chunker
- **`_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')`:** Zero-width positive lookbehind for sentence-ending punctuation followed by whitespace and a zero-width positive lookahead for a capital letter. Fast, zero-dependency sentence splitting without loading heavy spaCy/NLTK models.
- **`_approx_tokens(text)`:** Multiplies word count by `1.3` (`int(len(text.split()) * 1.3)`), avoiding tokenizer overhead while staying accurate for English prose.
- **Sliding Window Overlap (`lines 84–95`):** When `current_tokens + sent_tokens > chunk_size`, the chunker flushes `current_sents` and iterates over `reversed(current_sents)`, prepending complete sentences into `overlap_sents` until `chunk_overlap` is reached. This guarantees chunks always start and end on clean sentence boundaries.

### 3. `graphdb/graph_extract.py` — Small-LLM Graph Extraction
- **`_parse_json_response(raw)`:** A 3-tier defensive parser built specifically because small 3B/4B local models often add conversational filler around JSON:
  1. Direct `json.loads(raw)`
  2. Regex extraction of fenced code blocks: `` r'```(?:json)?\s*(\{.*?\})\s*```' ``
  3. Greedy brace matching: `r'\{.*\}'` with `re.DOTALL`.
- **Self-Healing Retry Loop (`extract_graph_from_chunk`):**
  - Truncates input chunk to `text[:800]`.
  - If JSON parsing fails or returns 0 entities, it retries up to `max_retries=2` times while shrinking the input to `text[:600]` to reduce cognitive load and context pressure on `phi3-small-ctx`.
- **Cross-Chunk Entity Deduplication (`extract_graph_from_chunks`):**
  - Uses `entity_map` keyed by normalized lowercase entity name.
  - When an entity appears in multiple chunks, it **keeps the longer description** (`if len(ent["description"]) > len(existing["description"])`) and appends the new `chunk_id` to `existing["chunk_ids"]`.
  - Deduplicates relationships using a `rel_set` tuple `(source, target, relation)`.

### 4. `graphdb/community.py` — Leiden Clustering & Summarization
- **`detect_communities(G, resolution=1.0)`:**
  - Converts `nx.Graph` to `igraph.Graph.from_networkx(G)`.
  - Runs `leidenalg.find_partition` using the **Reichardt-Bornholdt configuration model** (`RBConfigurationVertexPartition`).
  - Maps `igraph` integer vertex indices back to `NetworkX` node names (`nx_nodes = list(G.nodes())`) and drops trivial communities of size $< 2$.
- **`_build_community_context(community_members, G)`:** Serializes the subgraph induced by the community members into a human-readable list of entities and intra-community edges (`name --[REL]--> neighbor: desc`), truncating at 3,000 chars before feeding to `qwen3-small-ctx`.

### 5. `graphdb/model.py` — Neo4j Persistence & Graph Traversal
- **Automatic Indexing (`_ensure_indexes`):** Creates 4 range indexes on startup (`Entity(name)`, `Chunk(chunk_id)`, `Community(community_id)`, `Chunk(doc_id)`) so `MERGE` and `MATCH` operations execute in $O(\log N)$ instead of full label scans.
- **2-Hop Neighborhood Traversal (`get_entity_neighborhood`):**
  - Rather than using unbounded variable-length path patterns like `-[:RELATES_TO*1..2]-` (which can cause combinatorial explosion on hub nodes in Cypher), it executes explicit 1-hop queries using undirected matching `(e:Entity {name: $name})-[r:RELATES_TO]-(neighbor:Entity)`, deduplicates neighbors and edges in Python sets (`seen_neighbors`, `seen_rels`), and then iterates over 1st-hop neighbors for the 2nd hop.
- **Orphan-Safe Cascading Delete (`delete_document(doc_id)`):**
  1. `MATCH (c:Chunk {doc_id: $doc_id}) DETACH DELETE c` — deletes all chunks belonging to that file.
  2. `MATCH (e:Entity) WHERE NOT (e)-[:MENTIONED_IN]->(:Chunk) DETACH DELETE e` — deletes entities that were *only* mentioned in that deleted file, while **preserving** shared entities that are still linked to chunks from other uploaded files!
  3. `MATCH (c:Community) WHERE NOT (:Entity)-[:BELONGS_TO]->(c) DELETE c` — cleans up any communities whose members were all deleted.

### 6. `api.py` & `web/` — Asynchronous Web Stack
- **Non-Blocking Ingestion (`api.py`):** Since LLM graph extraction + community summarization takes tens of seconds per document, `POST /api/upload` saves the file to `data/`, generates an 8-char `job_id`, records status `"processing"` in an in-memory `jobs` dictionary, spawns a daemon `threading.Thread(target=_run_ingest, daemon=True)`, and immediately returns `{"job_id": job_id, "status": "processing"}`.
- **Frontend Polling & Streaming (`web/src/App.jsx`):**
  - Polls `GET /api/jobs/{job_id}` every `2000ms` (`setInterval`), updating both Toast notifications and inline system status pills until `status === "done"` or `"error"`.
  - Reads `POST /api/chat` via the Fetch Streams API (`res.body.getReader()` + `TextDecoder`), progressively updating the assistant message state and rendering Markdown in real time via `react-markdown`.
  - Persists multi-chat conversation history and sidebar state in `localStorage`.

---

## 7. Key Engineering Decisions & Trade-offs

Be ready to discuss **why** you built the system this way:

1. **Direct Ollama REST Calls (`requests.post`) vs. Heavy Orchestration Frameworks (LangChain/LlamaIndex LLM wrappers):**
   - *Decision:* Used LlamaIndex *only* for file parsing (`SimpleDirectoryReader`), and wrote direct HTTP calls to Ollama for extraction, summarization, and chat.
   - *Why:* Small local models (`phi3`, `qwen3:4b`) require tight control over prompts, `num_ctx`, `temperature`, and custom JSON parsing. Heavy framework abstractions often inject bloated system prompts that overflow a 2048-token context window or fail silently when JSON is slightly malformed.

2. **Custom `small-ctx` Modelfiles (`num_ctx: 2048`, `temperature: 0`):**
   - *Decision:* Constrained context window to 2,048 tokens and temperature to `0`.
   - *Why:* Many modern local models default to 32k–128k context windows, which allocates massive KV-cache buffers in VRAM and forces Ollama to offload layers to CPU RAM, dropping token generation speed by 5–10x. Capping `num_ctx` at 2,048 keeps the entire model + KV cache in GPU VRAM, and `temperature: 0` maximizes deterministic JSON formatting.

3. **Leiden Algorithm vs. Louvain Algorithm:**
   - *Decision:* Primary community detection uses `leidenalg` (with Louvain as a graceful fallback).
   - *Why:* As shown in the original Leiden paper (Traag et al., 2019) and Microsoft's GraphRAG paper, the Louvain algorithm can produce internally disconnected or poorly connected communities. Leiden guarantees well-connected communities and converges faster.

4. **Shared Multi-Document Graph vs. Isolated Per-Document Graphs:**
   - *Decision:* All documents merge into one unified Neo4j graph, keyed by lowercase entity `name`.
   - *Why:* The core superpower of a Knowledge Graph is **cross-document synthesis**. If `startup_case_study.md` mentions `"PostgreSQL"` and `microservices_architecture.md` also mentions `"PostgreSQL"`, both link to the same `:Entity {name: "postgresql"}` node, immediately enabling cross-document multi-hop queries.

5. **Vision LLM Description (`qwen3-vl:4b`) vs. Traditional OCR (Tesseract):**
   - *Decision:* Used a multimodal Vision LLM to describe images instead of OCR.
   - *Why:* OCR only extracts floating text strings and completely loses the topology of architecture diagrams, flowcharts, tables, or visual scenes. A Vision LLM translates both text *and* structural relationships into prose that the downstream entity extractor can turn into graph edges.

---

## 8. High-Probability Interview Questions & Answers

### Q1: "Why didn't you use vector embeddings alongside the knowledge graph?"
> **Answer:**  
> *"In this architecture, I wanted to build a pure, lightweight GraphRAG pipeline that runs completely offline without maintaining a separate vector index or embedding model in memory. Entry into the graph happens via dual-path entity resolution: an LLM extracts entities from the query, and a lexical Cypher `CONTAINS` search catches exact/substring matches in Neo4j. Once anchor entities are found, 2-hop graph traversal retrieves the exact source chunks (`[:MENTIONED_IN]->(:Chunk)`) and Leiden community summaries provide global context. However, adding hybrid vector search on `:Chunk` and `:Entity` descriptions using Neo4j's native Vector Index would be my #1 next step to handle semantic synonyms where the user's query uses different terminology than the document."*

### Q2: "What happens when two different documents are uploaded in sequence? How are communities updated?"
> **Answer:**  
> *"Good catch! Currently, in `graphdb/ingest.py`, steps 4–6 run community detection on the `entities` and `relationships` extracted from the current ingestion batch and merge them into Neo4j (`comm_0`, `comm_1`, etc.). Notice that `graphdb/model.py` already has `get_all_entities_and_rels()` implemented—in a production multi-document workflow, community detection should pull the full cumulative graph via `get_all_entities_and_rels()` before running Leiden so communities reflect cross-document clusters globally rather than overwriting `comm_0` per file."* *(Mentioning this proactively shows deep code ownership and senior-level self-awareness!)*

### Q3: "How do you prevent small local LLMs (like Phi-3 or Qwen-3 4B) from hallucinating broken graph edges or crashing the pipeline?"
> **Answer:**  
> *"Small models fail in predictable ways, so I built four guardrails in `graphdb/graph_extract.py`:*
> 1. *Prompt engineering: A strict 1-shot JSON schema with a closed enum of 8 entity types and `temperature=0`.*
> 2. *3-Tier JSON parser: Tries raw `json.loads`, then markdown code fence regex extraction, then outer curly-brace regex extraction.*
> 3. *Adaptive Retry: If parsing fails or yields empty entities, it retries up to 2 times while shrinking the chunk slice from 800 to 600 characters.*
> 4. *Referential Integrity Validation: In Python, before touching Neo4j, I filter out any relationship where `source` or `target` was not extracted as a valid entity in `seen_entities`, and I strip out self-loops (`src == tgt`)."*

### Q4: "Why did you write `MERGE (src)-[rel:RELATES_TO {relation: r.relation}]->(tgt)` instead of making the relationship type itself dynamic (like `[:ACQUIRED]`)?"
> **Answer:**  
> *"In Neo4j Cypher, relationship types cannot be parameterized in standard `MERGE` clauses (you can't write `MERGE (a)-[r:$relType]->(b)` without using APOC procedures like `apoc.merge.relationship` or dynamic string concatenation, which risks Cypher injection and breaks query plan caching). By using a uniform `:RELATES_TO` edge type and storing the semantic verb in the `relation` property inside the `MERGE` pattern, we get safe, parameterized `UNWIND` batching out of the box without requiring the user to install the APOC plugin in Neo4j."*

### Q5: "How does your system handle deleting a document when entities are shared across multiple documents?"
> **Answer:**  
> *"Because entities are merged globally across documents (`MERGE (ent:Entity {name: e.name})`), we can't just delete every entity connected to a document's chunks—that would break other documents that share those entities. Instead, `delete_document(doc_id)` uses a 3-step mark-and-sweep pattern in Cypher: first, it `DETACH DELETE`s all `:Chunk` nodes with that `doc_id`. Second, it finds any `:Entity` node that no longer has *any* outgoing `[:MENTIONED_IN]->(:Chunk)` edge and `DETACH DELETE`s those orphaned entities. Third, it deletes any `:Community` node that no longer has any `(:Entity)-[:BELONGS_TO]` edges."*

---

## 9. Production Scaling & Future Improvements

Always keep 3–4 concrete improvements in your back pocket for the *"What would you improve if you had 2 more weeks?"* question:

1. **Global Graph Re-Clustering on Ingestion & Deletion:**  
   Wire `graphdb.get_all_entities_and_rels()` into `ingest_file()` and `delete_document()` so Leiden community detection re-partitions the entire Neo4j graph across all documents rather than only the newly uploaded file's subgraph.
2. **Hybrid Vector + Graph Retrieval (Neo4j Vector Index):**  
   Embed `:Chunk` texts and `:Entity` descriptions using a local embedding model (e.g., `nomic-embed-text` via Ollama) and store them in Neo4j's native HNSW vector index. This solves entity resolution when a query uses synonyms (e.g., querying *"container orchestration"* when the graph node is named `"kubernetes"`).
3. **Hierarchical Multi-Level Communities:**  
   Currently, communities are generated at a single flat resolution (`level=0`, `resolution=1.0`). Running Leiden at multiple resolutions (or recursively clustering communities into super-communities, `level=0, 1, 2`) enables hierarchical map-reduce summarization for massive corpora.
4. **Parallel/Async Batch LLM Extraction & Persistent Job Queue:**  
   Replace the sequential per-chunk `requests.post` loop in `extract_graph_from_chunks` with `asyncio` / `httpx` concurrent requests, and replace the in-memory `jobs` dict in `api.py` with Redis/Celery or SQLite so job statuses survive server restarts.
