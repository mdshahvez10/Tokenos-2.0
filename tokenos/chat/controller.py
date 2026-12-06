"""Runtime controller for conversations: a token budget for every turn, from the question itself.

Like the agent controller, it reads transparent features and picks a policy template; the
difference is that it runs on *every* turn, so the effort follows the conversation as it goes:
a quick follow-up gets a small, cheap turn (few new passages, low effort, short output) and an
analytical question a large one. Input budgets are fixed shares of the per-turn cap (see SHARES).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tokenos.controller import REASONING_RESERVE
from tokenos.models import Effort

PER_TURN_CAP = 8000  # a conversation carries more prose than a tool call

# Input shares of the per-turn cap are the same on every turn, on purpose: the context is
# append-only so the provider can cache it, and a budget that changed with each question would
# force a compaction (and throw the cached prefix away) whenever the question type changed.
# What the controller varies per turn is how much new evidence to fetch (rag_k), the reasoning
# effort and the output reserve, and whether the context must be compacted.
SHARES = {"system": 0.04, "document": 0.40, "memory": 0.12, "recent": 0.38, "question": 0.06}
# Output reserves are generous on purpose: max_output_tokens is only a ceiling (unused tokens
# cost nothing), while an answer cut off by a tight ceiling costs a whole extra call and still
# loses the answer. Reasoning spend is controlled by the effort level instead.
POLICIES: dict[str, dict] = {
    "QUICK": {"rag_k": 3, "effort": "low", "answer_reserve": 1200},
    "LOOKUP": {"rag_k": 5, "effort": "low", "answer_reserve": 2000},
    "ANALYTIC": {"rag_k": 8, "effort": "medium", "answer_reserve": 3500},
    # "Explain every topic", "summarise the whole document": fill the document budget instead of top-k.
    "COVERAGE": {"rag_k": 10**6, "effort": "medium", "answer_reserve": 7000},
}

_FOLLOW_UP = re.compile(
    r"\b(it|that|this|those|these|they|them|its|their|above|earlier|previous|again|you said|tell me more)\b", re.I
)
_ANALYTIC = re.compile(  # word stems, so a typo such as "explainn" or "summarise" vs "summarize" still matches
    r"\b(compar|contrast|summar|explain|describ|elaborat|why\b|analy|evaluat|discuss|pros\b|cons\b|differen|"
    r"implication|critiqu|assess|derive|prove|design|plan\b|step[- ]by[- ]step|in detail|trade-?off|teach|walk me)",
    re.I,
)
_COVERAGE = re.compile(
    r"\b(all|each|every|whole|entire|complete|full|overall)\b[^.?!]{0,40}?"
    r"\b(topics?|units?|modules?|sections?|chapters?|parts?|points?|concepts?|questions?|document|syllabus|pdf|"
    r"file|content|paper|report|book)\b"
    r"|\b(summar\w*|overview|outline)\b[^.?!]{0,30}?\b(document|pdf|file|syllabus|paper|report|chapter|unit|book)\b"
    r"|\blist (all|every)",
    re.I,
)


@dataclass(frozen=True)
class TurnFeatures:
    words: int
    follow_up: bool
    analytic: bool
    multi_part: bool
    has_document: bool
    coverage: bool = False


@dataclass(frozen=True)
class TurnBudget:
    policy: str
    effort: Effort
    rag_k: int
    budgets: dict[str, int]
    reasoning_reserve: int
    answer_reserve: int
    features: TurnFeatures

    @property
    def coverage(self) -> bool:
        return self.policy.startswith("COVERAGE")

    @property
    def max_output_tokens(self) -> int:
        return self.reasoning_reserve + self.answer_reserve


def features(question: str, has_document: bool) -> TurnFeatures:
    words = len(question.split())
    return TurnFeatures(
        words=words,
        follow_up=bool(_FOLLOW_UP.search(question)) and words <= 15,
        analytic=bool(_ANALYTIC.search(question)),
        multi_part=question.count("?") > 1 or len(re.findall(r"\band\b|;", question, re.I)) >= 2,
        has_document=has_document,
        coverage=bool(_COVERAGE.search(question)),
    )


def allocate(question: str, has_document: bool, cap: int = PER_TURN_CAP) -> TurnBudget:
    f = features(question, has_document)
    if f.coverage and has_document:
        policy = "COVERAGE"
    elif f.analytic or f.multi_part or f.words > 40:
        policy = "ANALYTIC"
    elif f.words <= 12 and not f.multi_part:
        policy = "QUICK"
    else:
        policy = "LOOKUP"
    tpl = POLICIES[policy]
    shares = dict(SHARES)
    rag_k = tpl["rag_k"]
    if f.follow_up and policy != "COVERAGE":  # "what about its cost?" leans on the conversation
        rag_k = max(1, rag_k // 2)
    if not has_document:  # nothing to retrieve: the conversation gets that room
        shares["recent"] += shares["document"] * 0.65
        shares["memory"] += shares["document"] * 0.35
        shares["document"] = 0.0
        rag_k = 0
    effort: Effort = tpl["effort"]
    return TurnBudget(
        policy=policy + ("+FOLLOW_UP" if f.follow_up else ""),
        effort=effort,
        rag_k=rag_k,
        budgets={k: int(v * cap) for k, v in shares.items()},
        reasoning_reserve=REASONING_RESERVE[effort],
        answer_reserve=tpl["answer_reserve"],
        features=f,
    )
