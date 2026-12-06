"""A conversation run through TokenOS and through a full-context baseline, side by side.

Every question goes to both pipelines on the same model:

  baseline : system + the whole document + every previous turn + the question. The context
             grows with every turn, for as long as the conversation lasts.
  tokenos  : an append-only context that the runtime controller keeps inside a budget.
             Each turn the controller budgets the question, RAG fetches only the passages
             that are not already in context, and they are appended with the question, so
             the whole previous prompt is reused from the provider cache. When the per-turn
             cap or a component's budget would be exceeded, TokenOS *compacts* the context:
             - context memory: the newest turns stay word for word, older turns become short
               notes (the ones relevant to the current question first);
             - RAG: only the passages relevant to the current question are kept;
             and then it is append-only again. Compaction leaves room to grow (hysteresis),
             so it happens every few turns, not every turn, and the cache keeps paying.
             Only the per-turn cap triggers it: below the cap, compacting would cost more
             than the cache it throws away.
             Effort and the output reserve follow the question's difficulty.

Both are billed from the provider's usage report, never from estimates.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field

from tokenos.chat.controller import PER_TURN_CAP, POLICIES, SHARES, allocate
from tokenos.chat.documents import Document
from tokenos.chat.retrieval import HybridIndex
from tokenos.controller import REASONING_RESERVE
from tokenos.llm.base import LLMAdapter, get_llm
from tokenos.models import LLMRequest, Message, Usage
from tokenos.pricing import PRICES, billed_cost
from tokenos.tokens import count_text

SYSTEM_CHAT = (
    "You are a helpful assistant in a long conversation. Answer the user's latest question directly and "
    "concisely. When reference passages are provided, base the answer on them and cite pages like (p. 3); "
    "if they do not contain the answer, say so instead of guessing."
)
BASELINE_ANSWER_RESERVE = 7000  # as generous as TokenOS's largest reserve: neither side is cut off
KEEP_RECENT, KEEP_DOCUMENT = 0.45, 0.6  # shares of their budgets kept at a compaction, leaving room to grow
PASSAGE_OVERHEAD = 5  # tokens of the "[p. N]" label and separator added to each passage
# The learned estimate scale lags the provider's count by a few percent, so the cap check keeps a
# small headroom and what is actually sent stays under the cap.
CAP_HEADROOM = 0.97
# Document layout is priced, not guessed. Sending the whole document costs its tokens at the cached price
# on every turn (plus the first, uncached write spread over HORIZON turns); retrieval costs each turn's
# new passages at the full price plus the rest of its context at the cached price. TokenOS takes the
# cheaper one, so more of every dollar is left for the answer. A whole document must also leave room for
# the conversation: at most WHOLE_DOC_MAX_SHARE of the per-turn cap.
HORIZON = 10
WHOLE_DOC_MAX_SHARE = 0.75
NEW_PASSAGE_SHARE = 0.7  # share of a turn's retrieved passages that are not already in context (typical)
_SENT = re.compile(r"(?<=[.!?])\s+")


def tok(text: str, model: str) -> int:
    return count_text(text, model, "text")


def summarise(answer: str, max_chars: int = 280) -> str:
    """Extractive note of an answer: its first sentences. No extra LLM call, so memory costs nothing."""
    out = ""
    for s in _SENT.split(" ".join(answer.split())):
        if out and len(out) + len(s) > max_chars:
            break
        out = f"{out} {s}".strip()
    return out[:max_chars]


@dataclass
class ModeResult:
    mode: str
    answer: str
    usage: Usage
    cost_usd: float
    latency_ms: float
    planned: dict[str, int]  # planned tokens per component
    budget: dict[str, int] | None = None  # TokenOS only
    decisions: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def context_tokens(self) -> int:
        return sum(self.planned.values())


@dataclass
class TurnResult:
    index: int
    question: str
    results: dict[str, ModeResult]


class ChatSession:
    def __init__(
        self,
        model: str = "mock",
        document: Document | None = None,
        cap: int = PER_TURN_CAP,
        run_baseline: bool = True,
        llm: LLMAdapter | None = None,
        session_id: str | None = None,
        effort: str = "low",
        baseline_effort: str = "medium",
    ) -> None:
        self.model, self.document, self.cap, self.run_baseline = model, document, cap, run_baseline
        # One reasoning effort for the whole conversation: OpenAI documents that changing reasoning.effort
        # rewrites the hidden system instructions at the start of the prompt, so a per-turn change throws
        # the cached prefix away. The per-turn controller varies retrieval depth and output reserve instead.
        # TokenOS defaults to low effort: hidden reasoning tokens are billed as output but are not answer,
        # and answering from supplied passages needs little of it. The baseline keeps the usual medium.
        self.effort, self.baseline_effort = effort, baseline_effort
        self.llm = llm
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.turns: list[TurnResult] = []
        self._history: dict[str, list[tuple[str, str]]] = {"baseline": [], "tokenos": []}
        self._doc_index = HybridIndex([c.text for c in document.chunks]) if document else None
        self._chunk_tokens = [tok(c.text, model) for c in document.chunks] if document else []
        self._memory = HybridIndex([])  # one entry per TokenOS turn: "Q ... A ..."
        # TokenOS's context after the system prompt: (message, component, tokens), append-only between compactions.
        self._log: list[tuple[Message, str, int]] = []
        self._in_context: list[int] = []  # chunk ids currently in the log
        self.compactions = 0
        self._notes = 0  # older turns summarised in the memory block
        self._layout: str | None = None  # "whole" or "retrieval", priced on the first document turn
        self._layout_quote: dict[str, float] = {}
        # Provider tokens per estimated token, learned from this conversation's own calls (PDF text with
        # tables or symbols tokenizes heavier than prose). Budget checks use estimates times this.
        self._scale = 1.0

    # ------------------------------------------------------------------ public
    async def ask(self, question: str) -> TurnResult:
        question = question.strip()
        llm = self.llm or get_llm(self.model)
        jobs = [self._tokenos_turn(llm, question)]
        if self.run_baseline:
            jobs.append(self._baseline_turn(llm, question))
        results = await asyncio.gather(*jobs)
        turn = TurnResult(len(self.turns) + 1, question, {r.mode: r for r in results})
        self.turns.append(turn)
        for r in results:
            self._history[r.mode].append((question, r.answer))
        tk = turn.results["tokenos"]
        self._memory.add([f"Q: {question}\nA: {tk.answer}"])
        return turn

    def ask_sync(self, question: str) -> TurnResult:
        return asyncio.run(self.ask(question))

    def totals(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for t in self.turns:
            for mode, r in t.results.items():
                d = out.setdefault(
                    mode, {"input": 0, "cached": 0, "output": 0, "reasoning": 0, "answer": 0, "cost": 0.0}
                )
                d["input"] += r.usage.input_tokens
                d["cached"] += r.usage.cached_input_tokens
                d["output"] += r.usage.output_tokens
                d["reasoning"] += r.usage.reasoning_tokens
                d["answer"] += max(0, r.usage.output_tokens - r.usage.reasoning_tokens)  # visible answer
                d["cost"] += r.cost_usd
        return out

    # --------------------------------------------------------------- pipelines
    async def _baseline_turn(self, llm: LLMAdapter, question: str) -> ModeResult:
        messages: list[Message] = []
        planned = {"system": tok(SYSTEM_CHAT, self.model), "document": 0, "history": 0, "question": 0}
        if self.document:
            text = f"Reference document {self.document.name}:\n\n" + self._doc_text_with_pages()
            messages.append(Message(kind="user", content=text))
            planned["document"] = tok(text, self.model)
        for q, a in self._history["baseline"]:
            messages += [Message(kind="user", content=q), Message(kind="assistant", content=a)]
            planned["history"] += tok(q, self.model) + tok(a, self.model) + 8
        messages.append(Message(kind="user", content=question))
        planned["question"] = tok(question, self.model) + 4
        req = LLMRequest(
            model=self.model,
            system=SYSTEM_CHAT,
            tools=[],
            messages=messages,
            effort=self.baseline_effort,
            max_output_tokens=REASONING_RESERVE[self.effort] + BASELINE_ANSWER_RESERVE,
            cache_key=f"chat-baseline-{self.session_id}",
        )
        return await self._call(llm, "baseline", req, planned)

    async def _tokenos_turn(self, llm: LLMAdapter, question: str) -> ModeResult:
        budget = allocate(question, self.document is not None, self.cap)
        decisions: dict = {"policy": budget.policy, "effort": self.effort, "rag_k": budget.rag_k}
        system_t = tok(SYSTEM_CHAT, self.model)
        q_msg = Message(kind="user", content=question)
        q_t = tok(question, self.model) + 4

        k = self._scale
        hits: list[tuple[int, float]] = []
        whole = False
        if self._doc_index is not None and budget.rag_k:
            doc_budget = budget.budgets["document"]
            if self._layout is None:  # priced once per document, for a typical question, then kept:
                # switching layout mid-conversation would rewrite the prompt and pay for the cache again
                prices = self._layout_prices(POLICIES["LOOKUP"]["rag_k"], k)
                fits = self._whole_doc_tokens() * k <= WHOLE_DOC_MAX_SHARE * self.cap
                self._layout = "whole" if fits and prices["whole"] <= prices["retrieval"] else "retrieval"
                self._layout_quote = {m: round(v * 1000, 3) for m, v in prices.items()}
            prices = {m: v / 1000 for m, v in self._layout_quote.items()}
            decisions["layout_prices_per_1k_turns"] = self._layout_quote
            if self._layout == "whole":
                # Cheaper to send whole (in order): after the first turn it is read from the cache, and
                # nothing can be missed. Kept first in the prompt, so its cache survives compactions.
                hits, whole = [(i, 1.0) for i in range(len(self._chunk_tokens))], True
                decisions["retrieval"] = (
                    f"whole document (${prices['whole'] * 1000:.3f} vs ${prices['retrieval'] * 1000:.3f} "
                    "per 1k turns for retrieval)"
                )
            else:
                ranked = self._doc_index.search(question, len(self._chunk_tokens) if budget.coverage else budget.rag_k)
                if budget.coverage:  # fill the budget with the most relevant passages, then read them in order
                    size, picked = 12.0, []  # the passages' header
                    for i, sc in ranked:
                        t = (self._chunk_tokens[i] + PASSAGE_OVERHEAD) * k
                        if size + t <= doc_budget:
                            picked.append((i, sc))
                            size += t
                    ranked = sorted(picked)
                    decisions["retrieval"] = f"coverage: {len(ranked)} passages filling the document budget"
                else:
                    decisions["retrieval"] = f"top {budget.rag_k} relevant passages"
                hits = ranked
            decisions["retrieved"] = [
                {"chunk": i, "page": self.document.chunks[i].page, "score": round(sc, 4)} for i, sc in hits
            ]
        new = [i for i, _ in hits if i not in self._in_context]
        new_msg, new_t = self._passages_message(new, "Reference passages for the next question")

        # Would appending this turn break the per-turn cap or a component's budget? Then compact first.
        used = self._component_tokens()
        # Compaction is cache-aware: it rebuilds the prompt, so the provider cache is lost and the whole
        # new prompt is billed at the full price once. Below the cap the append-only context is served
        # from the cache at a tenth of the price, so compacting early would cost more than it saves
        # (seen on a real chat: -13% tokens but +5% cost). The component budgets say what a compaction
        # keeps; the per-turn cap says when one is needed.
        over = []
        if (system_t + sum(used.values()) + new_t + q_t) * k > self.cap * CAP_HEADROOM:
            over.append("per-turn cap")
        if over:
            self._compact(
                question,
                [i for i, _ in hits],
                budget.budgets,
                keep_all=whole or budget.coverage,
                doc_limit=WHOLE_DOC_MAX_SHARE * self.cap if whole else None,
            )
            self.compactions += 1
            decisions["context"] = f"compacted ({', '.join(over)})"
        else:
            if new_msg is not None:
                self._log.append((new_msg, "document", new_t))
                self._in_context += new
            decisions["context"] = "appended" if new else "reused"
        decisions["new_passages"] = len(new) if not over else 0

        planned = {"system": system_t, "document": 0, "memory": 0, "recent": 0, "question": q_t}
        for comp, t in self._component_tokens().items():
            planned[comp] += t
        decisions.update(
            {
                "passages_in_context": len(self._in_context),
                "recent_turns": sum(1 for m, c, _ in self._log if c == "recent" and m.kind == "user"),
                "memory_notes": self._notes,
                "compactions": self.compactions,
            }
        )
        req = LLMRequest(
            model=self.model,
            system=SYSTEM_CHAT,
            tools=[],
            messages=[m for m, _, _ in self._log] + [q_msg],
            effort=self.effort,
            max_output_tokens=budget.max_output_tokens,
            cache_key=f"chat-tokenos-{self.session_id}",
        )
        r = await self._call(llm, "tokenos", req, planned)
        if r.usage.input_tokens and not r.decisions.get("retried") and not r.error:
            observed = r.usage.input_tokens / max(sum(planned.values()), 1)
            self._scale = min(3.0, max(0.6, 0.5 * self._scale + 0.5 * observed))
        decisions["estimate_scale"] = round(self._scale, 2)
        # The turn joins the log, so the next prompt starts with this whole one (cached).
        self._log.append((q_msg, "recent", q_t))
        a_msg = Message(kind="assistant", content=r.answer)
        self._log.append((a_msg, "recent", tok(r.answer, self.model) + 4))
        r.budget, r.decisions = budget.budgets, {**decisions, **r.decisions}
        return r

    def _compact(
        self,
        question: str,
        hits: list[int],
        budgets: dict[str, int],
        keep_all: bool = False,
        doc_limit: float | None = None,
    ) -> None:
        """Rebuild the context: memory notes, the passages this question needs, the newest turns verbatim."""
        history = self._history["tokenos"]
        # Newest turns verbatim, within a share of the recent budget (leaves room to append again).
        recent, used = [], 0
        for idx in range(len(history) - 1, -1, -1):
            q, a = history[idx]
            t = tok(q, self.model) + tok(a, self.model) + 8
            if (used + t) * self._scale > budgets["recent"] * KEEP_RECENT:
                break
            recent.insert(0, idx)
            used += t
        older = [i for i in range(len(history)) if i not in recent]
        # Older turns become notes: the ones relevant to this question first, then the newest.
        ranked = [i for i, _ in self._memory.search(question, len(older), among=older)] if older else []
        ranked += [i for i in reversed(older) if i not in ranked]
        notes, note_t = [], 0
        for i in ranked:
            q, a = history[i]
            note = f"(turn {i + 1}) Q: {q} | A: {summarise(a)}"
            t = tok(note, self.model)
            if note_t + t > budgets["memory"]:
                continue
            notes.append((i, note))
            note_t += t
        # Passages: this question's, within a share of the document budget (all of it for a whole-document
        # or coverage question, which needs every passage it asked for).
        keep, size, share = [], 12.0, 1.0 if keep_all else KEEP_DOCUMENT
        limit = doc_limit if doc_limit is not None else budgets["document"] * share
        for i in hits:
            t = (self._chunk_tokens[i] + PASSAGE_OVERHEAD) * self._scale
            if size + t <= limit:
                keep.append(i)
                size += t
        if keep_all:
            keep.sort()
        # Order: passages first (a whole document is identical across compactions, so its cached prefix
        # survives them), then the memory notes (new at every compaction), then the newest turns.
        log: list[tuple[Message, str, int]] = []
        msg, t = self._passages_message(keep, "Reference passages")
        if msg is not None:
            log.append((msg, "document", t))
        if notes:
            text = "Notes from earlier in this conversation:\n" + "\n".join(n for _, n in sorted(notes))
            log.append((Message(kind="user", content=text), "memory", tok(text, self.model)))
        for i in recent:
            q, a = history[i]
            log.append((Message(kind="user", content=q), "recent", tok(q, self.model) + 4))
            log.append((Message(kind="assistant", content=a), "recent", tok(a, self.model) + 4))
        self._log, self._in_context, self._notes = log, keep, len(notes)

    def _layout_prices(self, rag_k: int, k: float) -> dict[str, float]:
        """Expected input cost per turn (USD) of the whole-document and the retrieval layouts."""
        p_in, p_cached, _ = PRICES.get(self.model, PRICES["gpt-5.6-luna"])
        doc = self._whole_doc_tokens() * k
        in_context = set(self._in_context) == set(range(len(self._chunk_tokens)))
        write = 0.0 if in_context else doc * (p_in - p_cached) / HORIZON  # first write, spread over the horizon
        whole = (doc * p_cached + write) / 1e6
        n = len(self._chunk_tokens)
        avg = sum(self._chunk_tokens) / max(n, 1)
        new = min(rag_k, n) * (avg + PASSAGE_OVERHEAD) * k * NEW_PASSAGE_SHARE
        # Retrieved passages accumulate (append-only) until a compaction: on average about 3/4 of the
        # document budget, or of the document if it is smaller, sits in context and is read from the cache.
        kept = min(doc, self.cap * SHARES["document"]) * 0.75
        retrieval = (new * p_in + kept * p_cached) / 1e6
        return {"whole": whole, "retrieval": retrieval}

    def _whole_doc_tokens(self) -> float:
        return sum(self._chunk_tokens) + PASSAGE_OVERHEAD * len(self._chunk_tokens) + 12

    def _component_tokens(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for _, comp, t in self._log:
            out[comp] = out.get(comp, 0) + t
        return out

    def _passages_message(self, ids: list[int], title: str) -> tuple[Message | None, int]:
        if not ids:
            return None, 0
        text = f"{title}:\n\n" + "\n\n".join(
            f"[p. {self.document.chunks[i].page}] {self.document.chunks[i].text}" for i in ids
        )
        return Message(kind="user", content=text), tok(text, self.model)

    # ----------------------------------------------------------------- helpers
    def _doc_text_with_pages(self) -> str:
        return "\n\n".join(f"[p. {c.page}] {c.text}" for c in self.document.chunks)

    async def _call(self, llm: LLMAdapter, mode: str, req: LLMRequest, planned: dict[str, int]) -> ModeResult:
        usage, cost, t0, retried = Usage(), 0.0, time.perf_counter(), False
        try:
            for attempt in (0, 1):
                resp = await llm.generate(req)
                for f in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
                    setattr(usage, f, getattr(usage, f) + getattr(resp.usage, f))
                cost += billed_cost(self.model, resp.usage)
                if not resp.incomplete or attempt == 1:
                    break
                retried = True  # truncated: retry once with a much larger output reserve (same effort: keeps the cache)
                req = req.model_copy(update={"max_output_tokens": max(req.max_output_tokens * 2, 9000)})
            answer = resp.text if not resp.incomplete else (resp.text or "(answer truncated twice)")
            error = None
        except Exception as exc:  # noqa: BLE001 - a failed call is shown, not raised, in a live demo
            answer, error = "", f"{type(exc).__name__}: {exc}"
        return ModeResult(
            mode=mode,
            answer=answer,
            usage=usage,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - t0) * 1000,
            planned=planned,
            decisions={"retried": retried},
            error=error,
        )
