# College Handbook Assistant (fully local RAG)

A question-answering assistant for college regulations and policy PDFs.
It runs **100% on a laptop** (CPU only, no API keys, no cloud) and answers only from the documents, with page-level sources.

## Features
- **Hybrid retrieval:** vector search (`nomic-embed-text`) + BM25 keyword search, merged with Reciprocal Rank Fusion
- **Query rewriting:** a small model rewrites the question in formal regulation wording
- **Cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) with a **relevance gate**: if no passage is relevant, the assistant says "I don't know" instead of inventing an answer
- **Page-aware chunking:** whole documents are chunked, and every chunk is mapped back to its start page
- **Evaluation harness:** 20 tuning questions + a held-out set, with an experiment log (`eval/experiments.md`)
- **Streamlit chat UI** with streaming answers and expandable sources

## Tech stack
Python, LangChain, Ollama (`llama3.2` 3B, `qwen2.5:1.5b`, `nomic-embed-text`), ChromaDB, rank-bm25, NLTK, sentence-transformers, Streamlit

## How it works
```
PDFs -> pypdf -> chunks (800/150) -> embeddings -> ChromaDB
Question -> rewrite -> vector + BM25 -> RRF merge -> rerank -> gate -> llama3.2 -> answer + sources
```

## Setup
1. Install [Ollama](https://ollama.com) and pull the models:
   ```
   ollama pull llama3.2
   ollama pull qwen2.5:1.5b
   ollama pull nomic-embed-text
   ```
2. Create the environment and install packages:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Download the PDFs listed in `sources.md` into a `docs/` folder.
4. Build the database: `python ingest.py`

## Run
- Terminal chat: `python query.py`
- Web UI: `streamlit run app.py`
- Evaluation: `python eval.py` (tuning set) and `python eval.py eval/heldout.json` (held-out set)

## Results
Answer accuracy on 20 tuning questions (retrieval of the correct PDF was 100% in every run):

| Run | Change | Answer accuracy |
|---|---|---|
| 1 | Baseline (qwen2.5:1.5b) | 70% |
| 2 | Bigger chunks (1200) | 70% |
| 3 | llama3.2 3B | 80% |
| 4 | + Stemming | 80% |
| 5 | + Query rewriting | 85% |
| 6 | + Reranker + relevance gate (final) | 85% (held-out: 85%) |
| 7 | Extra prompt rules (reverted, no gain) | 75% |

Full details: [`eval/experiments.md`](eval/experiments.md)

## Known limitations
- The 3B model sometimes confuses a rule with its exception (e.g. minimum attendance, maximum semesters).
- Scanned PDFs (`03`, `04`) have no text layer, so they are not searchable yet (OCR needed).
- Retrieval is checked per PDF, not per page.
- On a CPU-only laptop an answer takes about 30-40 seconds.

## Future work
- Compare against a hosted model (Groq) to measure the gain from a stronger LLM
- OCR for the scanned curriculum PDFs
- Page-level retrieval evaluation
- Rerank against both the original and the rewritten query
