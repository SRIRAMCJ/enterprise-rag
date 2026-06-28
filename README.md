# Enterprise RAG Knowledge Assistant

An AI-powered assistant that answers questions using company documents via **Retrieval-Augmented Generation (RAG)**.

See [backend/README.md](backend/README.md) for full documentation.

## Quick Start

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# In a separate terminal:
ollama serve && ollama pull qwen3

# Start the server:
uvicorn app.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for Swagger UI.
