# MiniRAG

A minimal but complete Retrieval-Augmented Generation pipeline. Ingests PDFs, stores them as searchable vectors, answers questions with citations, and compares three chunking strategies with RAGAS evaluation.

---

## 1. Problem Statement

Large language models hallucinate. They're trained on general knowledge and can't answer questions about your documents. RAG fixes this by retrieving relevant text at query time and grounding the LLM's response in that context.

The core question this project explores: **does chunking strategy matter?** A PDF can be split into fixed-size character windows, recursively on natural boundaries, or semantically by topic. The hypothesis is that semantic chunking produces more coherent context, which should improve faithfulness — but at a latency cost. This project measures whether that trade-off is real.

---

## 2. System Design

### Pipeline

```
Ingestion:  PDF → text extraction → chunker → embedder → Qdrant
Query:      question → embedder → Qdrant search → cross-encoder reranker → LLM → answer + citations
```

### Key Decisions

**Embedding model: `all-MiniLM-L6-v2`**  
Fast on CPU, 384-dim vectors, good enough for retrieval. Not the best possible, but the right trade-off for a project where the bottleneck is the experiment, not the embedder.

**Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`**  
The bi-encoder retrieval step is approximate — it embeds query and passage independently. The cross-encoder sees both together and produces much better relevance scores. We retrieve `top_k=10` from Qdrant and rerank to `top_k=3` for the LLM context. This two-stage design is standard in production RAG.

**Vector store: Qdrant (Docker)**  
Qdrant is production-ready, has a clean Python client, and runs locally in Docker. Alternative: ChromaDB (simpler) or Weaviate (more features). Qdrant's payload filtering lets us compare chunk strategies in the same collection.

**LLM: HuggingFace Inference API or Ollama**  
The LLM is pluggable. HuggingFace's free tier is good enough for evaluation. If you want fully local inference, set `LLM_PROVIDER=ollama` and run `ollama pull llama3`.

### Three Chunking Strategies

| Strategy | How it works | Trade-off |
|---|---|---|
| `fixed_size` | Splits every N characters with overlap | Fast, dumb — breaks mid-sentence |
| `recursive` | Splits on `\n\n` → `\n` → `.` → ` ` until chunks are small enough | Respects sentences and paragraphs |
| `semantic` | Embeds every sentence; starts a new chunk when cosine similarity drops | Best coherence, slowest |

---

## 3. Results

*Run `POST /eval/run` to fill in real numbers. The table below is a placeholder.*

| Strategy | RAGAS Faithfulness | RAGAS Relevancy | P50 Latency |
|---|---|---|---|
| fixed_size | — | — | — |
| recursive | — | — | — |
| semantic | — | — | — |

---

## 4. Key Findings

*To be filled in after running the experiment. Template:*

> "Semantic chunking improved faithfulness by X% over fixed-size, at Y× the ingestion time. Recursive chunking was the best trade-off: within Z% of semantic faithfulness at half the latency."

---

## 5. What I'd Do Next

- **Hybrid retrieval (BM25 + dense)**: keyword search catches exact matches that embeddings miss (product names, IDs, abbreviations)
- **Query routing**: classify the query type first — factual, summarization, comparison — and use different retrieval strategies per type
- **Reranker fine-tuning**: the cross-encoder is trained on MS MARCO (web search), not domain-specific Q&A. Fine-tuning on your golden dataset would likely improve scores meaningfully
- **Caching**: embed the query once and cache results for N minutes. Identical or near-identical questions are common in production
- **Streaming**: the LLM response is blocking right now. FastAPI + async generators would let the frontend stream tokens as they arrive

---

## Setup

### Prerequisites

- Python 3.11+
- Docker Desktop
- A HuggingFace account (for the free Inference API) — or Ollama for local

### 1. Clone and install

```bash
git clone https://github.com/yourusername/minirag.git
cd minirag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# For semantic chunking:
pip install langchain-experimental
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your HF_API_TOKEN
```

### 3. Start Qdrant

```bash
docker compose up -d
# Qdrant UI: http://localhost:6333/dashboard
```

### 4. Start the API

```bash
uvicorn app.main:app --reload
# API docs: http://localhost:8000/docs
```

### 5. Ingest a PDF

```bash
# Single strategy
curl -X POST http://localhost:8000/ingest \
  -F "file=@yourfile.pdf" \
  -F "chunk_strategy=recursive"

# All three strategies (for eval)
./scripts/ingest_all_strategies.sh yourfile.pdf
```

### 6. Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main argument of this paper?"}'
```

### 7. Run evaluation

```bash
# First, edit eval/golden_dataset.json with real Q&A pairs from your document.
# Then:
curl -X POST http://localhost:8000/eval/run
curl http://localhost:8000/eval/latest
```

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/ingest` | POST | Upload a PDF (form: `file`, `chunk_strategy`) |
| `/ingest/{job_id}` | GET | Check ingestion status |
| `/query` | POST | Ask a question, get answer + citations |
| `/eval/run` | POST | Run RAGAS evaluation in background |
| `/eval/latest` | GET | Get latest evaluation results |
| `/docs` | GET | Interactive Swagger UI |

---

## Project Structure

```
minirag/
├── docker-compose.yml        # Qdrant only
├── app/
│   ├── main.py               # FastAPI entrypoint
│   ├── config.py             # Settings from .env
│   ├── api/
│   │   ├── ingest.py         # POST /ingest
│   │   ├── query.py          # POST /query
│   │   └── eval.py           # POST /eval/run, GET /eval/latest
│   ├── pipeline/
│   │   ├── chunking/
│   │   │   ├── fixed_size.py
│   │   │   ├── recursive.py
│   │   │   └── semantic.py
│   │   ├── embedder.py       # sentence-transformers wrapper
│   │   ├── retriever.py      # Qdrant wrapper
│   │   └── reranker.py       # cross-encoder wrapper
│   └── llm/
│       └── client.py         # HuggingFace / Ollama
├── eval/
│   ├── ragas_runner.py       # RAGAS evaluation script
│   └── golden_dataset.json   # 25 Q&A pairs (fill these in)
├── results/
│   └── chunking_results.json # Filled in after eval run
└── scripts/
    ├── ingest_pdf.sh
    ├── query.sh
    └── ingest_all_strategies.sh
```

---

## Stack

| Component | Tool | Why |
|---|---|---|
| API | FastAPI | Fast, automatic OpenAPI docs |
| Chunking | LangChain text splitters | Battle-tested, handles edge cases |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 | Fast on CPU, 384-dim |
| Vector store | Qdrant (Docker) | Production-ready, payload filtering |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Best open-source cross-encoder |
| LLM | HuggingFace Inference API / Ollama | Free tier or fully local |
| Evaluation | RAGAS | Standard RAG evaluation framework |
