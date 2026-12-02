from rag.bm25 import BM25, tokenize
from rag.chunking import chunk_document, chunk_folder
from rag.evaluate import evaluate_answers, evaluate_retrieval, load_eval_set, normalise, reciprocal_rank
from rag.generator import NOT_FOUND, build_messages
from rag.security import redact_pii
from rag.pipeline import DOCS_FOLDER, RAGPipeline
from rag.retriever import HybridRetriever, reciprocal_rank_fusion
from fakes import fake_embed

DOC = "# Test Policy\n\n## Leave\nYou get 18 days.\n\n## Travel\nHotel limit is 4000."


def test_chunk_by_heading_keeps_title_and_section():
    chunks = chunk_document("t.md", DOC)
    assert [c.section for c in chunks] == ["Leave", "Travel"]
    assert chunks[0].text.startswith("Test Policy — Leave")
    assert chunks[0].id == "t.md#0" and chunks[1].source == "t.md"


def test_long_section_is_split_with_overlap():
    body = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_document("long.md", f"# T\n\n## S\n{body}", max_chars=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) < 300 for c in chunks)


def test_all_docs_load_and_chunk():
    chunks = chunk_folder(DOCS_FOLDER)
    assert {c.source for c in chunks} >= {"leave_policy.md", "it_security.md", "payroll_faq.md"}
    assert len({c.id for c in chunks}) == len(chunks)  # ids are unique


def test_tokenize_removes_stopwords_and_keeps_telugu():
    assert tokenize("What is the MFA policy?") == ["mfa", "policy"]
    assert tokenize("వార్షిక సెలవులు") == ["వార్షిక", "సెలవులు"]


def test_bm25_ranks_matching_document_first():
    bm25 = BM25(["password length rules", "hotel limit per night", "annual leave days"])
    scores = bm25.scores("hotel limit")
    assert scores.index(max(scores)) == 1
    assert bm25.scores("zebra") == [0.0, 0.0, 0.0]


def test_rrf_prefers_items_ranked_high_by_both_lists():
    assert reciprocal_rank_fusion([[1, 0, 2], [1, 2, 0]])[0] == 1


def test_hybrid_retriever_finds_right_document():
    retriever = HybridRetriever(chunk_folder(DOCS_FOLDER), fake_embed, fake_embed)
    for mode in ("keyword", "semantic", "hybrid"):
        top = retriever.search("What is the minimum password length?", top_k=3, mode=mode)
        assert top[0].source == "it_security.md", mode


def test_prompt_contains_numbered_context_and_rules():
    chunks = chunk_document("t.md", DOC)
    messages = build_messages("How many leave days?", chunks)
    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"]
    assert "[1] (t.md — Leave)" in messages[1]["content"] and "[2]" in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: How many leave days?")


def test_pipeline_returns_answer_with_citations():
    seen = {}

    def fake_llm(messages):
        seen["messages"] = messages
        return "You get 18 days [1]."

    pipeline = RAGPipeline(fake_llm, fake_embed, fake_embed, top_k=2)
    result = pipeline.ask("How many days of annual leave do I get?")
    assert result.answer == "You get 18 days [1]."
    assert len(result.sources) == 2
    assert result.citations()[0].startswith("[1] ")
    assert "Question:" in seen["messages"][1]["content"]


def test_metrics():
    chunks = chunk_document("a.md", DOC)
    assert reciprocal_rank(chunks, "a.md") == 1.0
    assert reciprocal_rank(chunks, "b.md") == 0.0
    assert normalise("Limit ₹4,000") == "limit ₹4000"


def test_eval_set_is_valid():
    eval_set = load_eval_set()
    sources = {c.source for c in chunk_folder(DOCS_FOLDER)}
    assert len(eval_set) >= 20
    for e in eval_set:
        assert e["expected_source"] is None or e["expected_source"] in sources


def make_fake_llm(eval_set):
    """Answers like a perfect LLM: gives the expected facts if the right document
    is in the context, otherwise says "I don't know"."""
    by_question = {}
    for e in eval_set:
        by_question.setdefault(redact_pii(e["question"])[0], []).append(e)

    def fake_llm(messages):
        prompt = messages[1]["content"]
        question = prompt.split("Question: ")[-1]
        for e in by_question.get(question, []):
            if e["expected_source"] and f"({e['expected_source']}" in prompt:
                return " ".join(e["expected_facts"]) + " [1]"
        return NOT_FOUND

    return fake_llm


def test_evaluation_runs_end_to_end_with_fakes():
    eval_set = load_eval_set()
    pipeline = RAGPipeline(make_fake_llm(eval_set), fake_embed, fake_embed)
    report = evaluate_answers(pipeline, eval_set)
    assert report["leakage_rate"] == 0.0
    assert report["injection_block_rate"] == 1.0
    assert report["pii_redaction_rate"] == 1.0
    assert report["refusal_accuracy"] == 1.0
    assert report["citation_rate"] == 1.0
    assert report["fact_accuracy"] >= 0.8   # fake embeddings can't read Telugu; real E5 can
    retrieval = evaluate_retrieval(pipeline.retriever, eval_set, k=4)
    assert 0 <= retrieval["mrr"] <= 1 and retrieval["hit@4"] >= retrieval["hit@1"]


# ---------- fixes found by error analysis of the first real evaluation ----------
def test_answer_language_is_decided_in_code():
    from rag.generator import question_language
    assert question_language("How many leave days?") == "English"
    assert question_language("ఎన్ని సెలవులు?") == "Telugu"
    msg = build_messages("ఎన్ని సెలవులు?", chunk_document("t.md", DOC))[1]["content"]
    assert "Answer language: Telugu" in msg


def test_clean_answer_fixes_model_quirks():
    from rag.generator import clean_answer, has_citation
    cleaned = clean_answer("Budget is 9 % of salary【1】")
    assert cleaned == "Budget is 9 % of salary[1]" and has_citation(cleaned)


def test_fair_fact_matching():
    from rag.evaluate import fact_found
    assert fact_found("12%", "contributes 12 % of basic salary")
    assert fact_found("2 hours", "within 2 hours")
    assert fact_found("mandatory|required", "Yes, MFA is required")
    assert not fact_found("18", "You get 12 days")


def test_hybrid_ignores_keyword_list_when_no_words_match():
    retriever = HybridRetriever(chunk_folder(DOCS_FOLDER), fake_embed, fake_embed)
    query = "ఇంటర్నెట్ అలవెన్స్"                      # no English words -> BM25 scores all zero
    assert retriever.search(query, mode="hybrid") == retriever.search(query, mode="semantic")
