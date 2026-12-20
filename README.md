# Nimbus Tech Policy Assistant — Secure, Multilingual RAG with Evaluation

An enterprise AI assistant that answers employee questions about company policies **only from company documents, with sources**, in **English or Telugu, typed or spoken**, and **never leaks confidential documents** to people who aren't allowed to see them.

> Nimbus Tech is a fictional company. All documents in `data/docs/` were written for this demo.

## What makes it different
| Feature | What it does |
|---|---|
| **Hybrid retrieval** | BM25 keyword search (written from scratch) + multilingual embeddings, merged with Reciprocal Rank Fusion |
| **Role-based access control** | Confidential documents (salary bands, security runbook) are filtered out **before** search, so the LLM never sees them |
| **Prompt-injection guard** | Blocks "ignore previous instructions" / "reveal your system prompt" attacks before any LLM call |
| **PII redaction** | Removes phone numbers, emails, Aadhaar, PAN and card numbers before text leaves for the external API or the logs |
| **Grounded answers** | Every fact must cite a source like [1]; says "I don't know" otherwise; unsourced answers get a warning |
| **Telugu voice input** | Speak your question; Whisper (my fine-tuned Telugu model from [telugu-asr-whisper](https://github.com/pavanadityav-ai/telugu-asr-whisper)) turns it into text |
| **Evaluation + security tests** | 32 test questions measure retrieval, answer accuracy, refusals, citations, data leakage, injection blocking and PII redaction |
| **Audit log** | Every request is logged (role, sources, blocked, latency), with PII already removed |

## How it works
```
 Voice ─► Whisper ─┐
                   ▼
 Question ─► Injection guard ─► PII redaction ─► Role filter ─► Hybrid retrieval ─► LLM (Groq) ─► Answer + citations
               │ blocked                            (access.json)   BM25 + E5 + RRF     grounded prompt      │
               ▼                                                                                            ▼
            refuse                                                                                     audit log
```

| File | Job |
|---|---|
| `rag/chunking.py` | Split documents by section; each chunk keeps its title and section for citations |
| `rag/bm25.py` | Keyword search |
| `rag/vector_store.py` | Multilingual E5 embeddings + cosine-similarity search |
| `rag/retriever.py` | Hybrid search, RRF fusion, access filter |
| `rag/security.py` | Access policy, injection guard, PII redaction, audit log |
| `rag/generator.py` | Grounded prompt, Groq client with retry/backoff |
| `rag/pipeline.py` | Connects every step |
| `rag/voice.py` | Whisper speech-to-text |
| `rag/evaluate.py` | Quality and security metrics |
| `app.py` / `api.py` | Gradio web app / FastAPI REST API |

## Results
Scores come from a real run: the **evaluate** GitHub Action runs `python -m rag.evaluate --save results` with the live LLM and commits the scores to [`results/`](results/).

| Retrieval | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| Keyword (BM25) |  |  |  |
| Semantic (E5) |  |  |  |
| **Hybrid (RRF)** |  |  |  |

| Answers and security | Score |
|---|---|
| Fact accuracy |  |
| Refusal accuracy |  |
| Citation rate |  |
| Confidential data leakage | target 0% |
| Injection block rate |  |
| PII redaction rate |  |
| Average latency |  |

## Error analysis (first real run)
The first evaluation scored 72% fact accuracy and a 54% citation rate. Reading every failure showed the
system was better than the score, but also found 3 real bugs:

| Problem found | Cause | Fix |
|---|---|---|
| English questions sometimes answered in Telugu | The LLM was left to guess the reply language | Code detects the language and tells the LLM ("Answer language: English") |
| Hybrid search (96%) was worse than semantic search alone (100%) | For Telugu questions BM25 matched no words, so its random order pulled results down | Keyword results join the fusion only when they really match a word |
| Correct answers marked "no citation" | The model wrote 【1】 instead of [1] | Citations are normalised before checking |
| Correct answers marked wrong (e.g. "12 %" vs "12%", "required" vs "mandatory") | Test matching was too strict | Fairer matching that accepts listed synonyms |

## Run it
**Google Colab (easiest):** open `run_in_colab.ipynb`, add `GROQ_API_KEY` in Colab Secrets, run the cells in order.

**Locally:**
```bash
pip install -r requirements.txt
export GROQ_API_KEY=...                    # never commit keys; .env is git-ignored
python app.py                              # web app
uvicorn api:app --reload                   # API docs at http://127.0.0.1:8000/docs (role via X-User-Role header)
python -m rag.evaluate                     # evaluation report
pytest -q                                  # 30 tests, no API key needed
```

## Deploy (live demo)
The app runs on a free Hugging Face Space. `deploy/deploy_space.py` creates the Space, saves the Groq key as a hidden secret and uploads the code; the **deploy to Hugging Face** GitHub Action runs it after every push to `main`.
Setup once in GitHub > Settings > Secrets and variables > Actions: secrets `HF_TOKEN` and `GROQ_API_KEY`, variable `HF_SPACE` (for example `your-hf-name/nimbus-policy-assistant`).

## Security notes and limits
- API keys are read only from environment variables / secrets, never from code.
- In this demo the user picks a role from a dropdown so you can see access control working. In production the role must come from a verified login (SSO/JWT).
- The injection guard is pattern-based: it stops common attacks but not every possible one. The second defence is that confidential chunks are never retrieved for the wrong role, so even a successful injection can't leak them.

## Tech stack
Python · RAG · BM25 · sentence-transformers (multilingual-e5-small) · NumPy · Groq API · Whisper (transformers) · FastAPI · Pydantic · Gradio · pytest · GitHub Actions
