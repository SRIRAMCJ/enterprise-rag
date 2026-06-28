# Enterprise RAG Knowledge Assistant

An AI-powered assistant that answers questions using company documents via **Retrieval-Augmented Generation (RAG)**.

Every answer includes **citations** with document name, page number, and the relevant chunk. The assistant **never hallucinates** — if the answer cannot be found in the uploaded documents, it responds honestly.

---

## Architecture Diagram

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│   FastAPI    │────▶│  RAG Pipeline │────▶│   Ollama (Qwen3) │
│   Server     │     │              │     │   LLM            │
└──────┬───────┘     └──────┬───────┘     └──────────────────┘
       │                    │
       │                    ▼
       │            ┌──────────────┐
       │            │   Retriever  │
       │            └──────┬───────┘
       │                    │
       │                    ▼
       │            ┌──────────────┐     ┌──────────────────┐
       │            │  ChromaDB    │────▶│ BAAI/bge-m3      │
       │            │  VectorStore │     │ Embeddings        │
       │            └──────────────┘     └──────────────────┘
       │                    ▲
       │                    │
       ▼            ┌──────────────┐
  ┌──────────┐      │   Chunker    │
  │  Upload  │─────▶│  (Recursive) │
  │  PDF     │      └──────┬───────┘
  └──────────┘             │
                           ▼
                   ┌──────────────┐
                   │   Parser     │
                   │  (PyMuPDF)   │
                   └──────────────┘
```

---

## Tech Stack

| Component       | Technology                      |
| --------------- | ------------------------------- |
| Backend         | Python 3.12, FastAPI            |
| LLM             | Qwen3 via Ollama (local)        |
| Framework       | LangChain                       |
| Embedding Model | BAAI/bge-m3 (HuggingFace)       |
| Vector Database  | ChromaDB (persistent)           |
| PDF Parser      | PyMuPDF                         |
| Chunking        | RecursiveCharacterTextSplitter  |
| Server          | Uvicorn                         |
| Configuration   | python-dotenv, pydantic-settings|
| Validation      | Pydantic v2                     |
| Logging         | Python logging module           |

---

## Folder Structure

```
enterprise-rag/
└── backend/
    ├── .env.example
    ├── requirements.txt
    ├── README.md
    └── app/
        ├── __init__.py
        ├── main.py              # FastAPI app entry point
        ├── config.py            # Pydantic settings
        ├── api/
        │   ├── __init__.py
        │   ├── health.py        # GET /, GET /health
        │   ├── upload.py        # POST /upload
        │   └── chat.py          # POST /chat, POST /chat/stream
        ├── services/
        │   ├── __init__.py
        │   ├── parser.py        # PDF text extraction
        │   ├── chunker.py       # Recursive text splitting
        │   ├── embedding.py     # BAAI/bge-m3 embeddings
        │   ├── vectorstore.py   # ChromaDB operations
        │   ├── retriever.py     # Similarity search
        │   ├── generator.py     # Qwen3 LLM via Ollama
        │   └── rag_pipeline.py  # End-to-end orchestrator
        ├── models/
        │   ├── __init__.py
        │   └── schemas.py       # Pydantic request/response models
        ├── utils/
        │   ├── __init__.py
        │   └── logger.py        # Logging & timing utilities
        └── storage/
            ├── __init__.py
            ├── documents/       # Uploaded PDFs
            │   └── .gitkeep
            └── vectordb/        # ChromaDB persistence
                └── .gitkeep
```

---

## Installation

### 1. Prerequisites

- **Python 3.12+**
- **Ollama** installed and running ([download](https://ollama.com/download))

### 2. Clone the repository

```bash
git clone https://github.com/<your-username>/enterprise-rag.git
cd enterprise-rag/backend
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Set up environment variables

```bash
cp .env.example .env
# Edit .env if needed (defaults work for local development)
```

### 6. Run Ollama and pull Qwen3

```bash
# Start Ollama (in a separate terminal)
ollama serve

# Pull the Qwen3 model
ollama pull qwen3
```

### 7. Start the FastAPI server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 8. Open Swagger UI

Navigate to: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Endpoints

### `GET /`

Returns the running status.

```json
{
  "status": "running"
}
```

---

### `GET /health`

Returns the health status.

```json
{
  "status": "healthy"
}
```

---

### `POST /upload`

Upload and index a PDF document.

**Request**: `multipart/form-data` with a `file` field.

**Response**:

```json
{
  "filename": "annual-report-2024.pdf",
  "pages": 42,
  "chunks": 187,
  "status": "indexed"
}
```

**cURL example**:

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@./my-document.pdf"
```

---

### `POST /chat`

Ask a question against the knowledge base.

**Request body**:

```json
{
  "question": "What is the company's revenue for Q3 2024?"
}
```

**Response**:

```json
{
  "answer": "According to the annual report, the company's revenue for Q3 2024 was $12.5 million, representing a 15% year-over-year increase [Source: annual-report-2024.pdf, Page 12].",
  "sources": [
    {
      "document": "annual-report-2024.pdf",
      "page": 12,
      "chunk": "Revenue for Q3 2024 reached $12.5 million...",
      "similarity_score": 0.8932
    }
  ],
  "response_time_seconds": 2.451
}
```

**cURL example**:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the company revenue for Q3 2024?"}'
```

---

### `POST /chat/stream`

Stream the answer as server-sent events (SSE).

**Request body**: Same as `POST /chat`.

**cURL example**:

```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the key findings"}'
```

---

## Configuration

All settings are loaded from environment variables (or a `.env` file). Key settings:

| Variable              | Default                         | Description                    |
| --------------------- | ------------------------------- | ------------------------------ |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`        | Ollama server URL              |
| `OLLAMA_MODEL`        | `qwen3`                         | LLM model name                 |
| `LLM_TEMPERATURE`     | `0.2`                           | LLM sampling temperature       |
| `LLM_MAX_TOKENS`      | `1024`                          | Maximum tokens in response     |
| `EMBEDDING_MODEL`     | `BAAI/bge-m3`                   | HuggingFace embedding model    |
| `CHROMA_PERSIST_DIR`  | `app/storage/vectordb`          | ChromaDB persistence directory |
| `CHUNK_SIZE`          | `800`                           | Characters per chunk           |
| `CHUNK_OVERLAP`       | `150`                           | Overlap between chunks         |
| `TOP_K`               | `5`                             | Number of chunks to retrieve   |
| `MEMORY_WINDOW`       | `5`                             | Conversation history turns     |

---

## Error Handling

| Scenario            | HTTP Status | Message                                    |
| ------------------- | ----------- | ------------------------------------------ |
| No file provided    | 400         | No filename provided                       |
| Non-PDF upload      | 415         | Unsupported file type                      |
| Corrupted PDF       | 422         | Corrupted or invalid PDF                   |
| Empty PDF           | 422         | No extractable text found                  |
| Embedding failure   | 500         | Failed to embed and store chunks           |
| LLM failure         | 500         | Failed to generate answer                  |
| ChromaDB failure    | 500         | Internal vector store error                |
| Invalid request     | 422         | Validation error (Pydantic)                |

---

## Bonus Features

- **Swagger/OpenAPI docs** – auto-generated at `/docs` and `/redoc`
- **Streaming responses** – `/chat/stream` with SSE
- **Conversation memory** – last 5 messages retained per session
- **Document metadata** – filename, page number, chunk ID stored and returned
- **Similarity scores** – cosine similarity included in citations
- **Citation formatting** – sources include document name, page, and chunk text
- **Response timing** – total pipeline time returned in every response
- **Health endpoint** – `GET /health` for monitoring

---

## License

MIT
