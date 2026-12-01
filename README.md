# Nimbus Tech Policy Assistant — Hybrid RAG with Evaluation

An AI assistant that answers employee questions about company policies (leave, travel, IT security,
work from home, onboarding, payroll) **only from company documents, with sources** — in **English or Telugu**.

> Nimbus Tech is a fictional company. The policy documents in `data/docs/` were written for this demo.

## How it works

```
Question ──► Hybrid retrieval ─────────────────────────► LLM (Groq) ──► Answer + citations
             ├─ BM25 keyword search (exact words)          answers ONLY from the
             ├─ Multilingual embeddings (meaning, Telugu)  retrieved chunks, or says
             └─ Reciprocal Rank Fusion merges both          "I don't know"
```

1. **Chunking** (`rag/chunking.py`): documents are split by section headings; each chunk keeps its document title and section, so it makes sense on its own and can be cited.
2. **Hybrid retrieval** (`rag/retriever.py`): BM25 (`rag/bm25.py`, written from scratch) finds exact terms like "MFA" or "PF"; multilingual E5 embeddings (`rag/vector_store.py`) find meaning — so a **Telugu question finds English documents**. Results are merged with Reciprocal Rank Fusion.
3. **Grounded generation** (`rag/generator.py`): the LLM must cite every fact as [1], [2] and must reply "I don't know" when the documents don't contain the answer, which reduces hallucination. It retries automatically when the API is busy (429/503).
4. **Evaluation** (`rag/evaluate.py`) on 23 test questions (`data/eval_set.jsonl`), including Telugu and unanswerable questions:
   - Retrieval: Hit@1, Hit@4, MRR, compared for keyword vs semantic vs hybrid
   - Answers: fact accuracy, and refusal accuracy on questions the documents can't answer

## Results

Run `python -m rag.evaluate` and fill in this table with your numbers:

| Retrieval mode | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| Keyword (BM25) |  |  |  |
| Semantic (E5) |  |  |  |
| Hybrid (RRF) |  |  |  |

| Answer quality | Score |
|---|---|
| Fact accuracy |  |
| Refusal accuracy (unanswerable questions) |  |

## Run it

**Easiest: Google Colab.** Open `run_in_colab.ipynb` in Colab, add `GROQ_API_KEY` in Colab Secrets, and run the cells in order.

**On your computer:**
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key            # Windows PowerShell: $env:GROQ_API_KEY="your_key"
python app.py                           # chat UI at http://127.0.0.1:7860
uvicorn api:app --reload                # REST API, try it at http://127.0.0.1:8000/docs
python -m rag.evaluate                  # evaluation report
pytest -q                               # 12 unit tests (no API key needed)
```

## Tech stack
Python · RAG · BM25 · sentence-transformers (multilingual-e5-small) · NumPy vector search · Groq LLM API · FastAPI · Gradio · pytest · GitHub Actions

## Design decisions
- **Hybrid instead of embeddings only:** embeddings can miss exact terms and numbers; BM25 can't understand Telugu or paraphrases. Using both covers each one's weakness.
- **RRF instead of adding scores:** BM25 and cosine scores are on different scales; RRF only uses ranks.
- **Evaluation first:** the test set includes questions the documents can't answer, to check the bot refuses instead of making things up.
- **Swappable parts:** the LLM and the embedder are plain functions, so the tests use fake versions (fast, free, offline) and switching to OpenAI, Gemini or Chroma means changing one function.
