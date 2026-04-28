# llm-rag-api

Production-ready Retrieval-Augmented Generation (RAG) API — chat with your own documents over a simple REST interface. Built with FastAPI, LangChain, and Pinecone.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688?logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-0.1-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

## Real-World Use Case

Companies drop their internal docs (PDFs, Notion exports, Confluence pages, Slack archives) into the system and give employees a private ChatGPT-style assistant that answers questions from those docs — no hallucinations about company policy, no data sent to OpenAI's training sets.

## Architecture

```
Documents (PDF, DOCX, MD, TXT)
        │
        ▼
  Ingestion Pipeline
  (chunk → embed → upsert)
        │
        ▼
  Pinecone Vector Store
        │
  ┌─────┴──────┐
  │            │
  ▼            ▼
Retriever    LLM (Claude / GPT-4)
  │            │
  └─────┬──────┘
        │
        ▼
  RAG Chain → Answer + Sources
        │
        ▼
  FastAPI REST Endpoint
```

## Features

- 📄 Ingest PDFs, DOCX, Markdown, TXT
- 🔍 Semantic search via Pinecone (cosine similarity)
- 🤖 Pluggable LLM backend (Anthropic Claude or OpenAI GPT-4)
- 💬 Streaming responses via SSE
- 📎 Source citations returned with every answer
- 🔐 API key auth middleware
- 🐳 Docker Compose ready

## Project Structure

```
llm-rag-api/
├── app/
│   ├── main.py              # FastAPI app + routes
│   ├── rag_chain.py         # LangChain RAG pipeline
│   ├── auth.py              # API key middleware
│   └── streaming.py         # SSE streaming handler
├── vectorstore/
│   └── pinecone_client.py   # Pinecone wrapper
├── ingestion/
│   ├── ingest.py            # CLI ingestion script
│   ├── chunker.py           # Text splitting strategies
│   └── loaders.py           # PDF, DOCX, MD loaders
├── tests/
│   ├── test_rag.py
│   └── test_ingestion.py
├── docker-compose.yml
└── requirements.txt
```

## Quick Start

```bash
git clone https://github.com/yourusername/llm-rag-api
cd llm-rag-api
pip install -r requirements.txt
cp .env.example .env  # fill in your API keys
```

### Ingest Documents

```bash
# Single file
python ingestion/ingest.py --path docs/handbook.pdf

# Entire folder
python ingestion/ingest.py --path ./docs --recursive
```

### Start the API

```bash
uvicorn app.main:app --reload
# → http://localhost:8000
```

### Ask a Question

```bash
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our PTO policy?"}'
```

**Response:**
```json
{
  "answer": "Employees receive 20 days of PTO per year...",
  "sources": [
    { "file": "handbook.pdf", "page": 12, "score": 0.94 }
  ],
  "tokens_used": 412
}
```

## Environment Variables

```env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...             # optional, if using GPT-4
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX=your-index-name
LLM_PROVIDER=anthropic            # or "openai"
RAG_API_KEY=your-secret-api-key   # protects your endpoint
CHUNK_SIZE=512
CHUNK_OVERLAP=64
```

## Docker

```bash
docker compose up -d
# Producer API at :8000, Pinecone connects on startup
```

## License

MIT
