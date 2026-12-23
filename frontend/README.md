# Anythings-OK — web interface

React + TypeScript + Vite, managed with pnpm. Talks to the FastAPI server in `../api`.

```bash
pnpm install
pnpm dev        # http://localhost:5173 (proxies /api to http://localhost:8000)
pnpm build      # type-check and build to dist/
pnpm lint
```

Start the API first, from the project root: `uv run uvicorn api.main:app --reload --port 8000`.

## Structure

- `src/api.ts`: typed API client and the chat stream reader (Server-Sent Events)
- `src/components/Sidebar.tsx`: status, graph stats, uploads with live progress, document list
- `src/components/Chat.tsx`: streaming chat with Markdown answers
- `src/components/GraphView.tsx`: interactive entity graph (search, filter by type, connections)
