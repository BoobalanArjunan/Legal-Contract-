# Legal Contract Intelligence RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for legal contract analysis.

## Features

- Secure user authentication
- PDF contract upload and parsing
- Semantic search using vector embeddings
- LLM-powered question answering with source citations
- PostgreSQL backend for user management

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment:
```bash
cp .env.example .env
# Edit .env with your API keys and database credentials
```

3. Initialize the database:
```bash
python -m src.backend.db init
```

4. Run the application:
```bash
streamlit run src/frontend/streamlit_app.py
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  1. Interface & Frontend                │
│              (Streamlit - login.py, app.py)             │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                  2. API & Orchestration                  │
│                 (api.py, ragsystem.py)                    │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                  3. Data Processing                      │
│              (contract_parser scripts)                   │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│            4. Embedding & Vector Database                │
│           (embeddings.py, vector DB scripts)             │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│              5. Backend Relational Database              │
│               (PostgreSQL - db.py)                        │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│              6. External Services (LLM)                   │
│            (Groq API / OpenAI - check_groq.py)           │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                  7. Testing & QA                         │
│         (test_api.py, test_database.py, test_pdf.py)     │
└─────────────────────────────────────────────────────────┘
```

## License

MIT