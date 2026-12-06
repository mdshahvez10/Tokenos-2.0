"""The conversation runtime: documents, retrieval, the per-turn controller, memory and the Playground."""

import asyncio
from pathlib import Path

import pytest

from tokenos.chat.controller import PER_TURN_CAP, allocate
from tokenos.chat.documents import CHUNK_CHARS, chunk_pages, load_document
from tokenos.chat.retrieval import HybridIndex
from tokenos.chat.session import ChatSession, summarise
from tokenos.llm.mock import MockLLM
from tokenos.models import LLMRequest, LLMResponse, Usage
from tokenos.tokens import count_text

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    "What problem does TokenOS solve?",
    "What did the v0.1 run show?",
    "Why did fewer tokens cost more?",
    "What is the cache planner?",
    "Explain the three cache layouts and their trade-offs.",
    "How is success checked?",
    "What are the limitations?",
    "How does the controller pick a policy?",
    "What does the ledger do?",
    "Compare the baseline and TokenOS at 250 tools.",
    "What is future work?",
    "How do I run the demo?",
]


def long_doc():
    data = b"\n\n".join((ROOT / f).read_bytes() for f in ("README.md", "docs/EVALUATION.md", "CHANGELOG.md"))
    return load_document("docs.md", data)


def tiny_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with Helvetica text, built by hand (no PDF writer needed)."""
    text = "BT /F1 12 Tf 50 750 Td 14 TL " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(text)} >>\nstream\n{text}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


# ------------------------------------------------------------------ documents
def test_chunks_stay_within_size_and_page():
    pages = ["First paragraph. " * 30 + "\n\n" + "Second paragraph is short.", "Page two text."]
    chunks = chunk_pages(pages)
    assert all(len(c.text) <= CHUNK_CHARS for c in chunks)
    assert {c.page for c in chunks} == {1, 2} and chunks[-1].text == "Page two text."
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))


def test_pdf_and_text_documents_load():
    pdf = load_document("note.pdf", tiny_pdf(["The warranty lasts 18 months.", "Returns within 30 days."]))
    assert pdf.pages == 1 and "warranty lasts 18 months" in pdf.text
    md = long_doc()
    assert md.pages > 5 and len(md.chunks) > 40
    with pytest.raises(ValueError):
        load_document("empty.txt", b"   ")


def test_hybrid_retrieval_finds_the_relevant_passage():
    idx = HybridIndex(
        [
            "The warranty period is 18 months from the date of delivery.",
            "Our office is closed on public holidays.",
            "Refunds are processed within 7 working days.",
        ]
    )
    assert idx.search("How long is the warranty?", 1)[0][0] == 0
    assert idx.search("when are refunds processed", 1)[0][0] == 2
    assert idx.search("warranty", 3, among=[1, 2]) == [] or all(
        i in (1, 2) for i, _ in idx.search("warranty", 3, [1, 2])
    )


# ------------------------------------------------------------------ controller
def test_turn_controller_policies_and_budgets():
    quick = allocate("What is the warranty period?", True)
    deep = allocate("Compare the two plans and explain the trade-offs in detail.", True)
    follow = allocate("what about its cost?", True)
    nodoc = allocate("Who wrote Hamlet?", False)
    assert quick.policy == "QUICK" and quick.effort == "low"
    assert deep.policy == "ANALYTIC" and deep.effort == "medium" and deep.rag_k > quick.rag_k
    assert follow.policy.endswith("FOLLOW_UP") and follow.rag_k < quick.rag_k
    assert nodoc.rag_k == 0 and nodoc.budgets["document"] == 0
    for b in (quick, deep, follow, nodoc):
        assert abs(sum(b.budgets.values()) - PER_TURN_CAP) <= 5
    # Input shares never change between turns, so a new question type does not force a compaction.
    assert quick.budgets == deep.budgets == follow.budgets
    assert deep.max_output_tokens > quick.max_output_tokens


# ------------------------------------------------------------------ session
class TalkativeLLM(MockLLM):
    """Mock with long answers, as a real model gives, so older turns must move into memory."""

    async def generate(self, request: LLMRequest) -> LLMResponse:
        r = await super().generate(request)
        answer = (r.text + " ") + "This is a deliberately long answer sentence that adds context. " * 25
        return r.model_copy(
            update={
                "text": answer,
                "usage": Usage(
                    input_tokens=r.usage.input_tokens,
                    cached_input_tokens=r.usage.cached_input_tokens,
                    output_tokens=count_text(answer, "mock") + 20,
                    reasoning_tokens=20,
                ),
            }
        )


def test_long_chat_tokenos_stays_bounded_while_baseline_grows():
    MockLLM.reset_cache()
    s = ChatSession("mock", long_doc(), llm=TalkativeLLM())
    for q in QUESTIONS:
        s.ask_sync(q)
    base = [t.results["baseline"].usage.input_tokens for t in s.turns]
    tok = [t.results["tokenos"].usage.input_tokens for t in s.turns]
    assert base == sorted(base) and base[-1] > base[0] + 3000  # the full context keeps growing
    assert max(tok) <= PER_TURN_CAP * 1.05  # TokenOS never exceeds its per-turn cap
    assert sum(tok) < 0.5 * sum(base)
    last = s.turns[-1].results["tokenos"].decisions
    assert last["compactions"] >= 1 and last["memory_notes"] > 0  # older turns left the verbatim window
    assert any(t.results["tokenos"].usage.cached_input_tokens > 0 for t in s.turns)  # working set gets cached
    tot = s.totals()
    assert tot["tokenos"]["input"] < tot["baseline"]["input"]


def test_context_is_append_only_between_compactions_and_within_budget():
    MockLLM.reset_cache()
    s = ChatSession("mock", long_doc(), run_baseline=False, llm=TalkativeLLM())
    prev: list = []
    for q in QUESTIONS * 2:
        before = s.compactions
        t = s.ask_sync(q)
        r = t.results["tokenos"]
        if s.compactions == before:  # no compaction: the previous context is an exact prefix (cacheable)
            assert [m for m, _, _ in s._log[: len(prev)]] == prev
        assert r.context_tokens <= s.cap  # what was sent fits the per-turn cap
        assert r.planned["document"] <= r.budget["document"]
        assert r.planned["memory"] <= r.budget["memory"]
        prev = [m for m, _, _ in s._log]
    assert s.compactions >= 1
    assert s.turns[-1].results["tokenos"].decisions["memory_notes"] > 1


def test_chat_without_a_document_and_without_baseline():
    s = ChatSession("mock", None, run_baseline=False)
    t = s.ask_sync("Hello, what can you do?")
    assert set(t.results) == {"tokenos"} and t.results["tokenos"].planned["document"] == 0


def test_summarise_is_extractive_and_short():
    assert summarise("One. Two. Three is long " + "x" * 400) == "One. Two."


def test_openai_body_sends_no_tools_for_a_conversation():
    from tokenos.llm.openai_responses import OpenAIResponsesAdapter
    from tokenos.models import Message

    req = LLMRequest(
        model="gpt-5.6-luna",
        system="s",
        tools=[],
        messages=[Message(kind="user", content="q"), Message(kind="assistant", content="a")],
        effort="low",
        max_output_tokens=500,
    )
    body = OpenAIResponsesAdapter.build_body(req)
    assert "tools" not in body and body["input"][1] == {"role": "assistant", "content": "a"}


# ------------------------------------------------------------------ free-form agent tasks + page
def test_freeform_agent_task_runs_in_both_modes():
    from tokenos.agent.runner import execute_run, freeform_task
    from tokenos.models import RunRequest

    task = freeform_task("Cancel the latest pending order for Aarav Shah.")
    for mode in ("baseline", "tokenos"):
        r = asyncio.run(execute_run(RunRequest(task_id=task.task_id, mode=mode, catalog_size=50), task=task))
        assert r.status == "completed" and r.tool_recall is None and r.eval_reason.startswith("free-form")


def test_playground_page_renders_and_answers(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TOKENOS_OPENAI_API_KEY", "")
    from tokenos.config import get_settings

    get_settings.cache_clear()
    try:
        at = AppTest.from_file("../apps/dashboard/playground.py", default_timeout=120).run()
        assert not at.exception, [e.message for e in at.exception]
        assert at.selectbox[0].value == "mock"  # no key: falls back to the offline model
        at.chat_input[0].set_value("What can you tell me?").run()
        assert not at.exception, [e.message for e in at.exception]
        assert [m.label for m in at.metric][:3] == ["Turns", "Tokens vs baseline", "Cost vs baseline"]
    finally:
        get_settings.cache_clear()
