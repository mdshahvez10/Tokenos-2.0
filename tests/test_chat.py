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
        assert r.planned["memory"] <= r.budget["memory"]  # memory changes only at a compaction
        if s.compactions > before:  # right after a compaction, every component is within its budget
            assert r.planned["document"] <= r.budget["document"] and r.planned["recent"] <= r.budget["recent"]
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


def test_entry_point_opens_on_the_playground(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TOKENOS_OPENAI_API_KEY", "")
    from tokenos.config import get_settings

    get_settings.cache_clear()
    try:
        at = AppTest.from_file("../apps/dashboard/app.py", default_timeout=120).run()
        assert not at.exception, [e.message for e in at.exception]
        assert any("Where should we start?" in m.value for m in at.markdown)  # the landing screen
        assert at.toggle[0].value is False  # light theme by default; the switch sits in the header
    finally:
        get_settings.cache_clear()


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
        assert [m.label for m in at.metric] == [
            "Turns",
            "Input tokens vs baseline",
            "Input cost vs baseline",
            "Total cost vs baseline",
            "Answer tokens per $",
            "Context this turn",
        ]
        assert len(at.get("plotly_chart")) == 3  # context stack, cumulative cost, last turn's budget
    finally:
        get_settings.cache_clear()


# ------------------------------------------------------------------ coverage questions (found in a real session)
SYLLABUS = [
    "Unit 2: Corpus creation. Corpus linguistics. Types of corpora. Treebank annotation. Ambiguity in language. " * 6,
    "Unit 3: Segmentation. Stemming. Tokenization. Word embedding. Dependency parsing. " * 6,
    "Unit 4: Hidden Markov model. Viterbi algorithm. N-gram. Perplexity. POS tagging. " * 6,
]


def test_explain_every_topic_is_a_coverage_question_even_with_a_typo():
    for q in ("what is in the unit 2 explain each topic", "what is in the unit 2 explainn all the topics in it"):
        b = allocate(q, True)
        assert b.coverage and b.effort == "medium" and b.max_output_tokens >= 8000
    assert allocate("Please explainn how HMMs work", True).features.analytic


def test_a_document_that_fits_its_budget_is_sent_whole_and_then_reused():
    from tokenos.chat.documents import Document

    MockLLM.reset_cache()
    doc = Document("syllabus.pdf", 3, chunk_pages(SYLLABUS))
    s = ChatSession("mock", doc)
    for q in ("What is the Viterbi algorithm?", "explain each topic of unit 2", "what about perplexity?"):
        d = s.ask_sync(q).results["tokenos"].decisions
        assert d["passages_in_context"] == len(doc.chunks) and d["retrieval"].startswith("whole document")
    assert [t.results["tokenos"].decisions["context"] for t in s.turns] == ["appended", "reused", "reused"]


def test_coverage_on_a_long_document_fills_the_document_budget_in_order():
    s = ChatSession("mock", long_doc(), run_baseline=False)
    r = s.ask_sync("Summarise the whole document").results["tokenos"]
    ids = [x["chunk"] for x in r.decisions["retrieved"]]
    assert len(ids) > 8 and ids == sorted(ids)  # more than top-k, in reading order
    assert r.planned["document"] <= r.budget["document"]


def test_estimates_are_corrected_from_the_providers_counts():
    class HeavyTokens(MockLLM):  # a document that tokenizes twice as heavily as estimated
        async def generate(self, request):
            r = await super().generate(request)
            u = r.usage.model_copy(update={"input_tokens": r.usage.input_tokens * 2})
            return r.model_copy(update={"usage": u})

    s = ChatSession("mock", long_doc(), run_baseline=False, llm=HeavyTokens())
    for q in QUESTIONS[:4]:
        s.ask_sync(q)
    assert 1.6 < s._scale < 2.1
    for t in s.turns:  # what TokenOS actually sent stays inside the cap in real tokens
        assert t.results["tokenos"].usage.input_tokens <= s.cap * 1.1


def test_a_truncated_answer_is_retried_with_a_large_output_allowance():
    class CutOnce(MockLLM):
        calls: list[int] = []

        async def generate(self, request):
            CutOnce.calls.append(request.max_output_tokens)
            r = await super().generate(request)
            return r.model_copy(update={"incomplete": len(CutOnce.calls) == 1})

    s = ChatSession("mock", None, run_baseline=False, llm=CutOnce())
    r = s.ask_sync("hi").results["tokenos"]
    assert r.decisions["retried"] and CutOnce.calls[1] >= 9000


def test_no_compaction_below_the_cap_so_a_short_chat_costs_no_more_than_the_baseline():
    # Seen on a real chat over a 6-page syllabus: compacting below the cap threw the cache away
    # and TokenOS cost 5% more than the baseline. Below the cap TokenOS now just appends.
    from tokenos.chat.documents import Document

    MockLLM.reset_cache()
    doc = Document("syllabus.pdf", 3, chunk_pages(SYLLABUS))
    s = ChatSession("mock", doc, llm=TalkativeLLM())
    for q in QUESTIONS[:8]:
        s.ask_sync(q)
    tot = s.totals()
    assert s.compactions == 0
    assert tot["tokenos"]["cost"] <= tot["baseline"]["cost"] * 1.02


def test_cost_split_adds_up_to_the_billed_cost():
    from tokenos.chat.charts import fig_cost_split, turns_frame
    from tokenos.eval.charts import DARK

    s = ChatSession("mock", long_doc(), llm=TalkativeLLM())
    for q in QUESTIONS[:3]:
        s.ask_sync(q)
    df = turns_frame(s)
    parts = df[["cost_uncached_input_usd", "cost_cached_input_usd", "cost_reasoning_usd", "cost_answer_usd"]]
    assert (parts.sum(axis=1) - df["cost_usd"]).abs().max() < 1e-9
    assert len(fig_cost_split(df, DARK).data) == 4


def test_tokenos_buys_more_answer_per_dollar_on_a_long_document():
    MockLLM.reset_cache()
    s = ChatSession("mock", long_doc(), llm=TalkativeLLM())
    for q in QUESTIONS:
        s.ask_sync(q)
    tot = s.totals()
    per_dollar = {m: tot[m]["answer"] / tot[m]["cost"] for m in tot}
    assert per_dollar["tokenos"] > 1.15 * per_dollar["baseline"]


def test_document_layout_is_priced():
    s = ChatSession("mock", long_doc(), run_baseline=False)
    d = s.ask_sync("What is the cache planner?").results["tokenos"].decisions
    prices = d["layout_prices_per_1k_turns"]
    assert prices["retrieval"] < prices["whole"] and d["retrieval"].startswith("top")


def test_reasoning_effort_never_changes_within_a_conversation():
    # OpenAI: changing reasoning.effort rewrites the hidden instructions and can lose the cached prefix.
    class Spy(MockLLM):
        efforts: list[str] = []

        async def generate(self, request):
            Spy.efforts.append(request.effort)
            return await super().generate(request)

    s = ChatSession("mock", long_doc(), llm=Spy(), effort="low")
    for q in ("What is TokenOS?", "Explain the three cache layouts and their trade-offs in detail.", "what about it?"):
        s.ask_sync(q)
    # TokenOS: low on every turn, even for an ANALYTIC question; the baseline: medium on every turn
    assert sorted(Spy.efforts) == ["low"] * 3 + ["medium"] * 3


def test_a_small_document_is_sent_whole_and_stays_first_after_compaction():
    MockLLM.reset_cache()
    doc = load_document("EVALUATION.md", (ROOT / "docs/EVALUATION.md").read_bytes())  # ~1.7k tokens
    s = ChatSession("mock", doc, llm=TalkativeLLM())
    for q in QUESTIONS * 3:
        s.ask_sync(q)
        d = s.turns[-1].results["tokenos"].decisions
        assert d["retrieval"].startswith("whole document") and d["passages_in_context"] == len(doc.chunks)
        assert s._log[0][1] == "document"  # the document opens the prompt, so compaction keeps its cache
    assert s.compactions >= 1


def test_task_mode_runs_a_free_form_instruction(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("TOKENOS_OPENAI_API_KEY", "")
    from tokenos.config import get_settings

    get_settings.cache_clear()
    try:
        at = AppTest.from_file("../apps/dashboard/playground.py", default_timeout=120).run()
        at.button_group[0].set_value("Task").run()  # the Chat | Task pills under the message box
        assert not at.exception, [e.message for e in at.exception]
        at.chat_input[0].set_value("Cancel the latest pending order for Aarav Shah.").run()
        assert not at.exception, [e.message for e in at.exception]
        assert [m.label for m in at.metric][:2] == ["Tools sent", "LLM calls"]
    finally:
        get_settings.cache_clear()
