# Plan: RAG Pipeline for DOU Articles

## Context
This project requires building an end-to-end RAG pipeline that can find precise answers to three atomic sub-questions for each user query from a corpus of 3,851 DOU articles. The answers must be maximally concise (one word, one number, year, or surname). The system needs to be practical, agentic, and use locally stored embeddings for efficiency.

## Implementation Approach

### Architecture Overview
Four-stage pipeline:
1. **Data Ingestion (Offline)**: Load articles, chunk text, generate embeddings, store in persistent vector database
2. **Retrieval (Online)**: Query vector store for initial Top-K=20 context passages with source metadata
3. **Reranking (Online)**: Re-rank retrieved chunks using BGE-reranker for improved precision (Top-K=5)
4. **Synthesis (Online)**: Use constrained LLM generation to produce atomic answers from re-ranked context

### Technology Stack
- **Python 3.12+**
- **Embedding**: Sentence-Transformers (all-MiniLM-L6-v2) - runs locally, no API costs
- **Vector Store**: ChromaDB (specialized vector database for embedding storage and similarity search)
- **Rerank Model (Enhancement)**: BGE-reranker or similar - re-ranks retrieved chunks to improve precision
- **LLM**: OpenAI API with Pydantic schema enforcement via Instructor library
- **Framework**: LangChain for RAG chains and text splitting

### File Structure
```
.
├── data/
│   └── embeddings/              # ChromaDB storage (created at runtime)
├── ua-agent-builder-lab-dev-track/
│   ├── dou_articles.jsonl       # 38,511 KB corpus
│   ├── example_questions.jsonl  # 6,969 KB calibration data
│   ├── test_questions.jsonl     # 14,176 KB test pool
│   └── sample_submission.csv    # Expected output format
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Parse dou_articles.jsonl
│   ├── chunking.py              # Recursive text splitting
│   ├── embedding_service.py     # Embedding model + ChromaDB (vector database)
│   ├── retriever.py             # Vector similarity search
│   ├── reranker.py              # Re-rank retrieved chunks for precision
│   ├── generator.py             # Constrained LLM generation
│   └── orchestrator.py          # Main workflow coordinator
├── pyproject.toml               # Dependencies
├── requirements.txt            # Alternative to pyproject.toml
├── run_rag_pipeline.py         # Entry point script
└── evaluate.py                 # Local validation against example_questions.jsonl
```

### Key Components

#### 1. Data Loader (`src/data_loader.py`)
- Parse JSONL files with robust error handling
- Extract: url, text, title, author, stats
- Store in structured format for chunking

#### 2. Chunker (`src/chunking.py`)
- Use LangChain RecursiveCharacterTextSplitter
- Split strategy: double newline → single newline → punctuation
- Chunk size: 512 tokens, 10% overlap (51 tokens)
- Preserve metadata (url, title) with each chunk

#### 3. Embedding Service (`src/embedding_service.py`)
- Load SentenceTransformer model (all-MiniLM-L6-v2, 384D vectors)
- Embed all chunks, store in ChromaDB at `data/embeddings/`
- Persistent storage - index can be loaded without re-embedding
- Support querying with metadata filters

#### 4. Retriever (`src/retriever.py`)
- Accept query text, retrieve initial Top-K=20 chunks
- Use cosine similarity for initial retrieval
- Return both text and source metadata (urls)

#### 5. Reranker (`src/reranker.py`)
- Load rerank model (e.g., BGE-reranker)
- Re-rank retrieved chunks (Top-K=20 → Top-K=5)
- Significantly improves precision for complex queries
- Only applied when needed (configurable threshold)

#### 6. Generator (`src/generator.py`)
- Create Pydantic schema: `c1: str, c2: str, c3: str`
- Strict prompt engineering:
  - Role: "Technical Research Analyst"
  - Constraint: "One word, one number, one 4-digit year, or one surname only"
  - Base answers ONLY on provided context
- Use OpenAI API with structured output mode

#### 7. Orchestrator (`src/orchestrator.py`)
- Load test_questions.jsonl
- For each question:
  - Vectorize query
  - Retrieve context (top-K chunks)
  - Generate answers with constrained LLM
  - Format: `{question_id, source_urls, c1, c2, c3}`
- Save results as CSV
- Track progress (line numbers)

#### 7. Entry Point (`run_rag_pipeline.py`)
- CLI argument: `--test` to run on test_questions.jsonl
- CLI argument: `--calibrate` to validate against example_questions.jsonl
- Automatically build index if missing

## Implementation Steps

### Phase 1: Setup & Indexing
1. Update `pyproject.toml` with dependencies
2. Create `src/` directory structure
3. Implement `data_loader.py`
4. Implement `chunking.py`
5. Implement `embedding_service.py`
6. Test index creation on sample of 100 articles

### Phase 2: Retrieval & Generation
7. Implement `retriever.py`
8. Implement `reranker.py`
9. Implement `generator.py` with Pydantic schema
10. Implement `orchestrator.py`
11. Create `run_rag_pipeline.py` entry point

### Phase 3: Testing & Validation
11. Run on `example_questions.jsonl` for calibration
12. Run on `test_questions.jsonl` for Leaderboard
13. Verify output matches `sample_submission.csv` format

## Critical Files
- `src/data_loader.py` - Data loading logic
- `src/chunking.py` - Text splitting strategy
- `src/embedding_service.py` - Vector database storage
- `src/retriever.py` - Initial vector search
- `src/reranker.py` - Re-ranking for precision
- `src/generator.py` - Constrained generation
- `src/orchestrator.py` - Main workflow
- `run_rag_pipeline.py` - Entry point

## Testing Plan
1. Verify data loading reads all articles correctly
2. Test chunking preserves metadata integrity
3. Validate embeddings can be retrieved
4. Run on `example_questions.jsonl` and compare to `sub_answers`
5. Check answer constraints (single word/number/year/surname)
6. Generate final CSV matching `sample_submission.csv` format