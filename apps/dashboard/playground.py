"""TokenOS Playground: give the model any document and question, or any task, and watch TokenOS budget it live.

Layout, top to bottom: the composer (message box with the file attachment, mode, model and
settings in one card), the headline numbers, the charts, then the conversation.
"""

from __future__ import annotations

import asyncio
import re

import pandas as pd
import streamlit as st

from apps.dashboard.ui import chart_theme, header, page_state
from apps.dashboard.ui import current as current_theme
from tokenos.agent.runner import execute_run, freeform_task
from tokenos.chat.charts import (
    COMPONENT_LABEL,
    LABEL,
    fig_context_stack,
    fig_cost_split,
    fig_turn_budget,
    turns_frame,
)
from tokenos.chat.controller import PER_TURN_CAP
from tokenos.chat.documents import load_document
from tokenos.chat.session import ChatSession
from tokenos.config import get_settings
from tokenos.envs.sandbox import SandboxState
from tokenos.eval.charts import fig_run_steps
from tokenos.models import RunRequest
from tokenos.storage.db import Store

MODELS = ["gpt-5.6-luna", "gpt-5.6-terra", "mock"]
theme = chart_theme()
state = page_state()
has_key = bool(get_settings().openai_api_key)


def show(fig) -> None:  # noqa: ANN001
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")  # let the page glow through
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def page_css(mode: str) -> str:
    dark = mode == "dark"
    glow = (
        "radial-gradient(ellipse 75% 60% at 50% 42%, #18296a 0%, #0d1430 42%, #121214 78%)"
        if dark
        else "radial-gradient(ellipse 75% 60% at 50% 40%, #e3eaff 0%, #f5f7fc 50%, #ffffff 80%)"
    )
    box_bg, box_border = ("#1e1f22", "#2e3138") if dark else ("#ffffff", "#d9dde6")
    shadow = "0 10px 40px rgba(0,0,0,.45)" if dark else "0 10px 34px rgba(30,50,110,.12)"
    return f"""
.stApp {{ background: {glow}; background-attachment: fixed; }}
[data-testid="stHeader"] {{ background: transparent; }}
.tk-hero {{ text-align: center; margin: 10vh 0 2.4rem; }}
.tk-hero h1 {{ font-size: 3.1rem; font-weight: 400; letter-spacing: -0.015em; margin-bottom: .4rem; }}
.tk-hero p {{ opacity: .62; font-size: 1.02rem; }}
.st-key-composer_box {{ position: relative; }}
.st-key-composer_box [data-testid="stChatInput"] > div {{
  border-radius: 34px !important; background: {box_bg} !important; border: 1px solid {box_border} !important;
  min-height: 68px; box-shadow: {shadow}; padding-left: 8px; }}
.st-key-composer_box [data-testid="stChatInput"] textarea {{ font-size: 1.08rem; padding-right: 200px !important; }}
.st-key-model_slot {{ position: absolute; right: 70px; top: 14px; width: 175px; z-index: 5; }}
.st-key-model_slot [role="group"], .st-key-model_slot [data-baseweb="select"] > div {{
  background: transparent !important; border: none !important; box-shadow: none !important; }}
.st-key-model_slot input {{ text-align: right; font-size: 1rem; }}
.st-key-composer_row {{ margin-top: .35rem; }}
.st-key-composer_row button {{ border-radius: 999px !important; }}
.st-key-doc_chip {{ margin-top: -.2rem; }}
.st-key-doc_chip, .st-key-doc_chip > div {{ width: 100%; }}
.st-key-doc_chip p, .st-key-doc_chip [data-testid="stCaptionContainer"] {{ text-align: center; width: 100%; }}
"""


def answer_md(text: str) -> str:
    """Model answers often use # headings; shrink them so an answer reads as an answer."""
    return re.sub(r"^#{1,3}\s", "#### ", text, flags=re.M) if text else "_(empty answer)_"


def usage_line(r) -> str:  # noqa: ANN001
    u = r.usage
    return (
        f"in {u.input_tokens:,} · cached {u.cached_input_tokens:,} · out {u.output_tokens:,} · "
        f"${r.cost_usd:.5f} · {r.latency_ms / 1000:.1f}s"
    )


def new_session(doc=None) -> ChatSession:  # noqa: ANN001
    return ChatSession(
        state["model"], doc, cap=int(state["cap"]), run_baseline=state["compare"], effort=state["effort"]
    )  # the baseline keeps the usual "medium" effort


state.setdefault("model", MODELS[0] if has_key else "mock")
state.setdefault("cap", PER_TURN_CAP)
state.setdefault("compare", True)
state.setdefault("effort", "low")
state.setdefault("mode", "Chat")
if "chat" not in state:
    state["chat"] = new_session()

if state["mode"] not in ("Chat", "Task"):  # older sessions called it "Agent"
    state["mode"] = "Task"
session: ChatSession = state["chat"]
chat_mode = state["mode"] == "Chat"
landing = not session.turns if chat_mode else not state.get("agent")

st.markdown(f"<style>{page_css(current_theme())}</style>", unsafe_allow_html=True)
header("TokenOS", small=True)

if landing:
    st.markdown(
        "<div class='tk-hero'><h1>Where should we start?</h1><p>Any document, any question, any task. "
        "TokenOS and a full-context baseline answer side by side, and every token is counted.</p></div>",
        unsafe_allow_html=True,
    )
    area = st.columns([1, 3.4, 1])[1]
else:
    area = st.container()

# ================================================================== composer
with area:
    with st.container(key="composer_box"):
        prompt = st.chat_input(
            "Ask TokenOS anything, or attach a document with +" if chat_mode else "Give the agent any task",
            accept_file=chat_mode,
            file_type=["pdf", "txt", "md"] if chat_mode else None,
            key="composer",
        )
        with st.container(key="model_slot"):  # drawn inside the message box, on the right (see page_css)
            model = st.selectbox(
                "Model",
                MODELS,
                index=MODELS.index(state["model"]),
                label_visibility="collapsed",
            )
    with st.container(key="composer_row", horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
        mode = st.segmented_control(
            "Mode", ["Chat", "Task"], default=state["mode"], label_visibility="collapsed", key="mode_pick"
        )
        if mode and mode != state["mode"]:
            state["mode"] = mode
            st.rerun()
        go_batch, batch = False, ""
        if chat_mode:
            with st.popover("Long chat", icon=":material/playlist_play:"):
                batch = st.text_area(
                    "One question per line", height=220, placeholder="What is this document about?\nExplain …"
                )
                go_batch = st.button("Run all", type="primary", width="stretch")
        else:
            with st.popover("Sandbox data", icon=":material/database:"):
                snap = SandboxState().snapshot()
                st.dataframe(
                    pd.DataFrame(snap["customers"].values())[["customer_id", "name", "email"]], hide_index=True
                )
                st.dataframe(
                    pd.DataFrame(snap["products"].values())[["product_id", "name", "available"]], hide_index=True
                )
        with st.popover("Settings", icon=":material/tune:"):
            cap = st.number_input("TokenOS per-turn cap (tokens)", 2000, 32000, int(state["cap"]), step=1000)
            compare = st.toggle("Run the baseline alongside", value=state["compare"])
            effort = (
                st.segmented_control(
                    "TokenOS reasoning effort (fixed for the conversation; the baseline uses medium)",
                    ["low", "medium"],
                    default=state["effort"],
                    help="Hidden reasoning is billed as output but is not answer, so TokenOS defaults to low. It is "
                    "chosen once per conversation: changing reasoning effort between turns rewrites OpenAI's hidden "
                    "instructions and loses the prompt cache.",
                )
                or state["effort"]
            )
            if not chat_mode:
                state["size"] = st.select_slider(
                    "Tools in the catalogue (25 real, the rest distractors)",
                    options=[25, 50, 100, 150, 200, 250, 278],
                    value=state.get("size", 100),
                )
            if st.button("New conversation", icon=":material/restart_alt:", width="stretch"):
                state["chat"] = new_session(session.document)
                st.rerun()
    with st.container(key="doc_chip", horizontal=True, horizontal_alignment="center"):
        if chat_mode and session.document:
            d = session.document
            st.caption(
                f":material/description: **{d.name}** · {d.pages} pages · ~{sum(session._chunk_tokens):,} tokens"
            )
        elif not chat_mode:
            st.caption(
                f":material/construction: {state.get('size', 100)} tools in the catalogue · change it in Settings"
            )

if (model, cap, compare, effort) != (state["model"], state["cap"], state["compare"], state["effort"]):
    state.update(model=model, cap=cap, compare=compare, effort=effort)
    state["chat"] = new_session(session.document)
    session = state["chat"]
if model != "mock" and not has_key:
    st.error("TOKENOS_OPENAI_API_KEY is not set: add it to .env and restart, or pick the mock model.")
    st.stop()

# ================================================================== actions
if chat_mode:
    if prompt is not None:
        files = getattr(prompt, "files", None) or []
        text = (getattr(prompt, "text", prompt) or "").strip()
        if files:
            try:
                doc = load_document(files[0].name, files[0].getvalue())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read {files[0].name}: {exc}")
                st.stop()
            state["chat"] = session = new_session(doc)
        if text:
            with st.spinner("TokenOS and the baseline are answering…"):
                session.ask_sync(text)
        st.rerun()  # redraw the composer too, so it shows the document just attached
    if go_batch:
        questions = [q for q in batch.splitlines() if q.strip()]
        if not questions:
            st.warning("Type at least one question, one per line.")
        bar = st.progress(0.0) if questions else None
        for i, q in enumerate(questions, 1):
            bar.progress(i / len(questions), text=f"Turn {len(session.turns) + 1}: {q[:90]}")
            session.ask_sync(q)
        if questions:
            st.rerun()
elif prompt:
    task = freeform_task(prompt if isinstance(prompt, str) else prompt.text)
    store = Store()
    with st.spinner("Running TokenOS and the baseline…"):
        state["agent"] = {
            "instruction": task.prompt,
            "runs": {
                m: asyncio.run(
                    execute_run(
                        RunRequest(task_id=task.task_id, mode=m, model=model, catalog_size=state["size"]),
                        store=store,
                        eval_label="playground",
                        task=task,
                    )
                )
                for m in (("baseline", "tokenos") if compare else ("tokenos",))
            },
        }


# ================================================================== results
def kpis(cards: list[tuple[str, str, str | None]]) -> None:
    for col, (label, value, sub) in zip(st.columns(len(cards)), cards, strict=True):
        col.metric(label, value, sub, delta_color="off", delta_arrow="off", border=True)


def pct(a: float, b: float) -> str:
    return f"{a / b - 1:+.0%}" if b else "–"


if chat_mode:
    df = turns_frame(session)
    if df.empty:
        if not landing:
            st.info(
                "Attach a document with **+** (optional), then ask a question, or open **Long chat** to "
                "play a list of questions. Long documents and long conversations show the effect best."
            )
    else:
        tot = session.totals()
        k, b = tot["tokenos"], tot.get("baseline")
        last = session.turns[-1].results
        tk_last = last["tokenos"]
        if b:

            def input_cost(mode: str) -> float:
                rows = df[df["mode"] == mode]
                return float(rows["cost_uncached_input_usd"].sum() + rows["cost_cached_input_usd"].sum())

            ki, bi = input_cost("tokenos"), input_cost("baseline")
            kpis(
                [
                    ("Turns", f"{len(session.turns)}", f"{session.compactions} compactions"),
                    ("Input tokens vs baseline", pct(k["input"], b["input"]), f"{k['input']:,} vs {b['input']:,}"),
                    # What TokenOS controls: the context it sends. Unaffected by how long each answer happens to be.
                    ("Input cost vs baseline", pct(ki, bi), f"${ki:.4f} vs ${bi:.4f}"),
                    ("Total cost vs baseline", pct(k["cost"], b["cost"]), f"${k['cost']:.4f} vs ${b['cost']:.4f}"),
                    # Token utilization: how much answer each dollar buys (higher is better). Context that is
                    # re-sent or uncached eats the budget; TokenOS moves that money to the answers.
                    (
                        "Answer tokens per $",
                        f"{k['answer'] / k['cost']:,.0f}" if k["cost"] else "–",
                        (
                            f"baseline {b['answer'] / b['cost']:,.0f} · {(k['answer'] / k['cost']) / (b['answer'] / b['cost']):.1f}x"
                            if k["cost"] and b["cost"] and b["answer"]
                            else None
                        ),
                    ),
                    (
                        "Context this turn",
                        f"{tk_last.usage.input_tokens:,}",
                        f"baseline {last['baseline'].usage.input_tokens:,}",
                    ),
                ]
            )
            st.caption(
                ":material/info: **Token utilization:** TokenOS spends less on context (priced layout, cache, "
                "retrieval, memory) and on hidden reasoning, so more of every dollar buys **answer**: see *Answer "
                "tokens per $* and *Where each dollar goes*. The two answers are written separately and their lengths "
                "differ by chance, so the **total** cost can swing either way on a single turn; judge by the trend."
            )
        else:
            kpis(
                [
                    ("Turns", f"{len(session.turns)}", f"{session.compactions} compactions"),
                    ("Tokens", f"{k['input'] + k['output']:,}", None),
                    ("Cost", f"${k['cost']:.4f}", None),
                    ("Served from cache", f"{k['cached'] / max(k['input'], 1):.0%}", None),
                ]
            )
        g1, g2, g3 = st.columns([2.1, 1.2, 1.2])
        with g1:
            show(fig_context_stack(df, theme, session.cap))
        with g2:
            show(fig_cost_split(df, theme))
        with g3:
            show(fig_turn_budget(tk_last.budget or {}, tk_last.planned, theme))

        left, right = st.columns([3.2, 1.2])
        with left:
            st.markdown("##### Conversation")
            with st.container(height=760):
                for t in reversed(session.turns):  # newest first: the turn you just asked is on top
                    newest = t.index == len(session.turns)
                    with st.expander(f"Turn {t.index} · {t.question[:110]}", expanded=newest):
                        modes = [m for m in ("tokenos", "baseline") if m in t.results]
                        for col, m in zip(st.columns(len(modes)), modes, strict=True):
                            r = t.results[m]
                            with col.container(border=True):
                                tag = f" · `{r.decisions.get('policy')}`" if m == "tokenos" else ""
                                st.markdown(f"**{LABEL[m]}**{tag}")
                                if r.error:
                                    st.error(r.error)
                                else:
                                    st.markdown(answer_md(r.answer))
                                st.caption(usage_line(r))
        with right:
            st.markdown("##### What TokenOS decided")
            dec = tk_last.decisions
            with st.container(border=True):
                st.markdown(
                    f"**Policy** `{dec.get('policy')}`  \n**Effort** {dec.get('effort')} · **new passages** "
                    + ("all that fit" if (dec.get("rag_k") or 0) > 1000 else f"up to {dec.get('rag_k')}")
                    + f"  \n**Context** {dec.get('context', '–')}"
                )
                pages = ", ".join(str(pg) for pg in sorted({x["page"] for x in dec.get("retrieved", [])}))
                st.markdown(
                    f"**Retrieval** {dec.get('retrieval', 'no document')}  \n"
                    f"**RAG** {dec.get('passages_in_context', 0)} passages in context"
                    + (f" (retrieved from pages {pages})" if pages else "")
                    + f"  \n**Memory** {dec.get('recent_turns', 0)} recent turns verbatim, "
                    f"{dec.get('memory_notes', 0)} older turns as notes"
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Component": [COMPONENT_LABEL[p] for p in tk_last.planned if p in COMPONENT_LABEL],
                            "Used": [v for p, v in tk_last.planned.items() if p in COMPONENT_LABEL],
                            "Budget": [(tk_last.budget or {}).get(p) for p in tk_last.planned if p in COMPONENT_LABEL],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            st.download_button(
                "Download the numbers (CSV)",
                df.to_csv(index=False).encode(),
                file_name=f"tokenos-chat-{session.session_id}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
else:
    agent = state.get("agent")
    if not agent:
        if not landing:
            st.info(
                "Type any instruction for the sandbox's commerce, CRM and calendar tools, e.g. *Check Aarav Shah's "
                "orders, cancel the one that is still pending and book a 15-minute follow-up call on 2026-11-06 at "
                "11:00.* Choose the catalogue size beside the mode switch."
            )
    else:
        runs, store = agent["runs"], Store()
        st.markdown(f"**Instruction:** {agent['instruction']}")
        tk = runs["tokenos"]
        if "baseline" in runs:
            bl = runs["baseline"]
            kpis(
                [
                    ("Tools sent", f"{tk.tools_exposed}", f"baseline {bl.tools_exposed}"),
                    ("LLM calls", f"{tk.llm_calls}", f"baseline {bl.llm_calls}"),
                    ("Tokens vs baseline", pct(tk.usage.total_tokens, bl.usage.total_tokens), None),
                    ("Cost vs baseline", pct(tk.billed_cost_usd, bl.billed_cost_usd), None),
                    (
                        "Served from cache",
                        f"{tk.usage.cached_input_tokens / max(tk.usage.input_tokens, 1):.0%}",
                        f"baseline {bl.usage.cached_input_tokens / max(bl.usage.input_tokens, 1):.0%}",
                    ),
                ]
            )
        modes = [m for m in ("tokenos", "baseline") if m in runs]
        for col, m in zip(st.columns(len(modes)), modes, strict=True):
            r = runs[m]
            with col.container(border=True):
                st.markdown(f"**{LABEL[m]}**")
                if r.error:
                    st.error(r.error)
                st.markdown(answer_md(r.final_text or "_(no final answer)_"))
                st.caption(
                    f"{r.llm_calls} calls · {r.usage.input_tokens:,} in · {r.usage.cached_input_tokens:,} cached · "
                    f"${r.billed_cost_usd:.5f}"
                )
                if m == "tokenos":
                    ev = {e["type"]: e["payload"] or {} for e in store.get_events(r.run_id) if e["step"] == 0}
                    sel, plan = ev.get("tool_selection", {}), ev.get("cache_plan", {})
                    st.caption(
                        f"Policy `{ev.get('allocation', {}).get('policy')}` · cache layout `{plan.get('strategy')}` · "
                        "tools chosen: " + ", ".join(f"`{n}`" for n in sel.get("exposed", []))
                    )
                usage = pd.DataFrame(store.get_usage(r.run_id))
                if not usage.empty:
                    show(fig_run_steps(usage, theme))
