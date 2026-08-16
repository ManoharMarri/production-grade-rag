# Production RAG API

Production-grade asynchronous Retrieval-Augmented Generation API with RBAC.

## Features
- **Async End-to-End**: Async document processing, chunking, embedding, retrieval, and generation
- **RBAC**: Role-based access control with JWT auth (Admin, User, Viewer)
- **Modular Components**: Strategy pattern for chunking, embedding, retrieval, and LLM
- **Hybrid Search**: Dense vector + sparse keyword with RRF fusion
- **Reranking**: Cohere API and Cross-Encoder support
- **Streaming**: SSE streaming for RAG responses
- **Production Ready**: Structured logging, health checks, rate limiting semaphores

## Quick Start

```bash
# 1. Set environment
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# 2. Run with Docker Compose
docker-compose up --build

# 3. Access API
open http://localhost:8000/docs

# Demo login: admin@example.com / admin123!
```

## Architecture
- **FastAPI** + **Pydantic v2** for API layer
- **Qdrant** for vector storage (async client)
- **OpenAI** for embeddings + LLM (with local fallback)
- **Factory Pattern** for all swappable components
