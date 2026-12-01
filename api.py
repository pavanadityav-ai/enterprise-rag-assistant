"""REST API with FastAPI. Other apps (websites, Slack bots) can call this.

Run:  uvicorn api:app --reload      then open http://127.0.0.1:8000/docs

Demo auth: the role is sent in the "X-User-Role" header. In production this would
come from a verified login token (SSO/JWT), never from what the user types.
"""
from typing import Literal

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

from rag.pipeline import build_default_pipeline

app = FastAPI(title="Nimbus Tech Policy Assistant", version="2.0")
pipeline = build_default_pipeline()   # load models once at startup, not per request

Role = Literal["employee", "manager", "hr", "it_admin"]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)   # input limits = basic abuse protection


class Reply(BaseModel):
    answer: str
    citations: list[str]
    blocked: bool
    pii_removed: list[str]
    latency_s: float


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(pipeline.chunks)}


@app.post("/ask", response_model=Reply)
def ask(body: Question, x_user_role: Role = Header(default="employee")):
    result = pipeline.ask(body.question, role=x_user_role)
    return Reply(answer=result.answer, citations=result.citations(), blocked=result.blocked,
                 pii_removed=result.pii_removed, latency_s=result.latency_s)
