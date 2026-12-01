"""REST API with FastAPI. Other apps (websites, Slack bots) can call this.

Run:  uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
from fastapi import FastAPI
from pydantic import BaseModel

from rag.pipeline import build_default_pipeline

app = FastAPI(title="Nimbus Tech Policy Assistant", version="1.0")
pipeline = build_default_pipeline()   # load models once at startup, not per request


class Question(BaseModel):
    question: str


class Reply(BaseModel):
    answer: str
    citations: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(pipeline.chunks)}


@app.post("/ask", response_model=Reply)
def ask(body: Question):
    result = pipeline.ask(body.question)
    return Reply(answer=result.answer, citations=result.citations())
