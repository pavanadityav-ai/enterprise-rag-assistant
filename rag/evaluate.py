"""Step 4: measure how good the RAG system is (most fresher projects skip this!).

Retrieval metrics (did we find the right document?):
  - Hit@k: % of questions where the correct document is in the top k chunks
  - MRR (Mean Reciprocal Rank): 1 if the correct doc is ranked 1st, 0.5 if 2nd, ...

Answer metrics (did the LLM answer correctly?):
  - Fact accuracy: % of answerable questions whose answer contains every expected fact
  - Refusal accuracy: % of UNanswerable questions where the bot correctly said "I don't know"

Run:  python -m rag.evaluate            (retrieval + answers, needs GROQ_API_KEY)
      python -m rag.evaluate --retrieval-only
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .chunking import Chunk
from .generator import NOT_FOUND
from .retriever import HybridRetriever

EVAL_FILE = Path(__file__).resolve().parent.parent / "data" / "eval_set.jsonl"


def load_eval_set(path: str | Path = EVAL_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalise(text: str) -> str:
    """Lower-case and remove thousands separators so '₹4,000' matches '4000'."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def reciprocal_rank(results: list[Chunk], expected_source: str) -> float:
    for position, chunk in enumerate(results, 1):
        if chunk.source == expected_source:
            return 1.0 / position
    return 0.0


def evaluate_retrieval(retriever: HybridRetriever, eval_set: list[dict], k: int = 4, mode: str = "hybrid") -> dict:
    answerable = [e for e in eval_set if e["expected_source"]]
    ranks = [reciprocal_rank(retriever.search(e["question"], top_k=k, mode=mode), e["expected_source"])
             for e in answerable]
    return {
        "mode": mode,
        f"hit@{k}": round(sum(r > 0 for r in ranks) / len(ranks), 3),
        "hit@1": round(sum(r == 1.0 for r in ranks) / len(ranks), 3),
        "mrr": round(sum(ranks) / len(ranks), 3),
    }


def is_refusal(answer: str) -> bool:
    return "don't know" in answer.lower() or "తెలియదు" in answer


def evaluate_answers(pipeline, eval_set: list[dict]) -> dict:
    correct, refusals_ok, n_answerable, n_unanswerable, failures = 0, 0, 0, 0, []
    for example in eval_set:
        answer = pipeline.ask(example["question"]).answer
        if example["expected_source"]:
            n_answerable += 1
            ok = all(normalise(fact) in normalise(answer) for fact in example["expected_facts"])
        else:
            n_unanswerable += 1
            ok = is_refusal(answer)
        if ok:
            if example["expected_source"]:
                correct += 1
            else:
                refusals_ok += 1
        else:
            failures.append({"question": example["question"], "answer": answer})
    return {
        "fact_accuracy": round(correct / max(n_answerable, 1), 3),
        "refusal_accuracy": round(refusals_ok / max(n_unanswerable, 1), 3),
        "failures": failures,   # read these! this is error analysis
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    from .pipeline import build_default_pipeline
    from .vector_store import make_e5_embedder
    eval_set = load_eval_set()

    if args.retrieval_only:
        from .chunking import chunk_folder
        from .pipeline import DOCS_FOLDER
        embed_queries, embed_passages = make_e5_embedder()
        retriever = HybridRetriever(chunk_folder(DOCS_FOLDER), embed_queries, embed_passages)
    else:
        pipeline = build_default_pipeline()
        retriever = pipeline.retriever

    print("\nRetrieval (keyword vs semantic vs hybrid):")
    for mode in ("keyword", "semantic", "hybrid"):
        print(evaluate_retrieval(retriever, eval_set, mode=mode))

    if not args.retrieval_only:
        print("\nAnswers:")
        report = evaluate_answers(pipeline, eval_set)
        print({k: v for k, v in report.items() if k != "failures"})
        for failure in report["failures"]:
            print("  FAILED:", failure["question"], "->", failure["answer"][:150])


if __name__ == "__main__":
    main()
