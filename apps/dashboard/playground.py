"""TokenOS Playground: give the model any document and question, or any task, and watch TokenOS budget it live.

Every question runs through TokenOS and through a full-context baseline on the same model.
Token counts and costs come from the provider's usage report.
"""

from __future__ import annotations

import asyncio
import hashlib

import pandas as pd
import streamlit as st

from tokenos.agent.runner import execute_run, freeform_task
from tokenos.chat.charts import (
    COMPONENT_LABEL,
    LABEL,
    fig_context_per_turn,
    fig_cumulative_cost,
    fig_turn_budget,
    turns_frame,
)
from tokenos.chat.controller import PER_TURN_CAP
from tokenos.chat.documents import load_document
from tokenos.chat.session import ChatSession
from tokenos.config import get_settings
from tokenos.envs.sandbox import SandboxState
from tokenos.eval.charts import DARK, LIGHT, fig_run_steps
from tokenos.models import RunRequest
from tokenos.storage.db import Store

theme = DARK if getattr(st.context.theme, "type", None) == "dark" else LIGHT
MODELS = ["gpt-5.6-luna", "gpt-5.6-terra", "mock"]


def show(fig) -> None:  # noqa: ANN001
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def usage_line(r) -> str:  # noqa: ANN001
    u = r.usage
    return (
        f"in {u.input_tokens:,} · cached {u.cached_input_tokens:,} · out {u.output_tokens:,} · "
        f"${r.cost_usd * 1e6:,.0f}µ · {r.latency_ms / 1000:.1f}s"
    )


st.title("TokenOS Playground")
st.caption(
    "Give the model any document and any questions, or any task for the tools. Each one runs through TokenOS "
    "and through a full-context baseline on the same model; every token is counted from the provider's usage."
)

# ---------------------------------------------------------------- settings
has_key = bool(get_settings().openai_api_key)
c1, c2, c3 = st.columns([1.2, 1, 1])
model = c1.selectbox(
    "Model", MODELS, index=0 if has_key else 2, help="mock runs offline: answers are stand-ins, accounting is real"
)
cap = c2.number_input("TokenOS per-turn cap (tokens)", 2000, 32000, PER_TURN_CAP, step=1000)
compare = c3.toggle("Run the baseline alongside", value=True)
if model != "mock" and not has_key:
    st.error("TOKENOS_OPENAI_API_KEY is not set: add it to .env and restart, or pick the mock model.")
    st.stop()
if model == "mock":
    st.info("Offline mock model: answers are extracts from the context, but token counts and caching follow Luna's.")

tab_chat, tab_agent = st.tabs(["Chat with a document", "Agent task"])

# ======================================================================= chat
with tab_chat:
    up = st.file_uploader(
        "External source (optional): any PDF, TXT or MD. Long documents show the effect best.",
        type=["pdf", "txt", "md"],
    )
    data = up.getvalue() if up else b""
    key = hashlib.sha1(data + f"{model}|{cap}|{compare}".encode()).hexdigest()
    if st.session_state.get("chat_key") != key:
        doc = None
        if up:
            try:
                doc = load_document(up.name, data)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read {up.name}: {exc}")
                st.stop()
        st.session_state.chat_key = key
        st.session_state.chat = ChatSession(model, doc, cap=int(cap), run_baseline=compare)
    session: ChatSession = st.session_state.chat

    if session.document:
        d = session.document
        doc_tokens = sum(session._chunk_tokens)
        st.caption(
            f"**{d.name}** · {d.pages} pages · {len(d.chunks)} passages · ~{doc_tokens:,} tokens. "
            f"The baseline sends all of it on every turn; TokenOS retrieves what each question needs."
        )
    if st.button("New conversation", icon=":material/restart_alt:"):
        st.session_state.chat = ChatSession(model, session.document, cap=int(cap), run_baseline=compare)
        st.rerun()

    with st.expander("Play a long conversation (one question per line)"):
        batch = st.text_area(
            "Questions", height=160, placeholder="What is this document about?\nWhat does it say about …?"
        )
        if st.button("Run all", type="primary"):
            questions = [q for q in batch.splitlines() if q.strip()]
            if not questions:
                st.warning("Type at least one question, one per line.")
            bar = st.progress(0.0)
            for i, q in enumerate(questions, 1):
                bar.progress(i / len(questions), text=f"Turn {len(session.turns) + 1}: {q[:80]}")
                session.ask_sync(q)
            st.rerun()

    question = st.chat_input("Ask anything (about the document, or a follow-up)")
    if question:
        with st.spinner("TokenOS and the baseline are answering…"):
            session.ask_sync(question)

    left, right = st.columns([1.15, 1])
    with left:
        if not session.turns:
            st.info("Ask a question below, or play a list of questions, to start the conversation.")
        box = st.container(height=640) if session.turns else st.container()
        with box:
            for t in session.turns:
                with st.chat_message("user"):
                    st.markdown(f"**Turn {t.index}.** {t.question}")
                cols = st.columns(len(t.results))
                for col, mode in zip(cols, [m for m in ("tokenos", "baseline") if m in t.results], strict=False):
                    r = t.results[mode]
                    with col, st.chat_message("assistant", avatar=":material/bolt:" if mode == "tokenos" else None):
                        st.caption(LABEL[mode] + (f" · {r.decisions.get('policy')}" if mode == "tokenos" else ""))
                        if r.error:
                            st.error(r.error)
                        else:
                            st.markdown(r.answer or "_(empty answer)_")
                        st.caption(usage_line(r))
    with right:
        df = turns_frame(session)
        if not df.empty:
            tot = session.totals()
            k = tot["tokenos"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Turns", len(session.turns), border=True)
            if "baseline" in tot and tot["baseline"]["cost"]:
                b = tot["baseline"]
                tb, tk = b["input"] + b["output"], k["input"] + k["output"]
                m2.metric(
                    "Tokens vs baseline",
                    f"{tk / tb - 1:+.0%}",
                    f"{tk:,} vs {tb:,}",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                )
                m3.metric(
                    "Cost vs baseline",
                    f"{k['cost'] / b['cost'] - 1:+.0%}",
                    f"${k['cost']:.4f} vs ${b['cost']:.4f}",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                )
            else:
                m2.metric("Tokens", f"{k['input'] + k['output']:,}", border=True)
                m3.metric("Cost", f"${k['cost']:.4f}", border=True)
            show(fig_context_per_turn(df, theme, int(cap)))
            last = session.turns[-1].results["tokenos"]
            show(fig_turn_budget(last.budget or {}, last.planned, theme))
            show(fig_cumulative_cost(df, theme))
            with st.expander("What TokenOS decided on the last turn"):
                dec = last.decisions
                st.markdown(
                    f"- **Policy** {dec.get('policy')} · **effort** {dec.get('effort')} · "
                    f"fetch up to **{dec.get('rag_k')}** new passages\n"
                    f"- **RAG working set:** {dec.get('working_set', 'no document')}, "
                    f"{dec.get('passages_in_context', 0)} passages in context"
                    + (
                        " (pages " + ", ".join(str(r["page"]) for r in dec.get("retrieved", [])) + " retrieved)"
                        if dec.get("retrieved")
                        else ""
                    )
                    + f"\n- **Memory:** {dec.get('recent_turns', 0)} recent turns verbatim, "
                    f"{dec.get('memory_notes', 0)} older turns as notes, {dec.get('turns_left_out', 0)} left out"
                    + ("\n- Response was truncated and retried at lower effort" if dec.get("retried") else "")
                )
                st.dataframe(
                    pd.DataFrame(
                        {
                            "component": [COMPONENT_LABEL[p] for p in last.planned],
                            "budget": [(last.budget or {}).get(p) for p in last.planned],
                            "used": list(last.planned.values()),
                        }
                    ),
                    hide_index=True,
                )
            st.download_button(
                "Download this conversation's numbers (CSV)",
                df.to_csv(index=False).encode(),
                file_name=f"tokenos-chat-{session.session_id}.csv",
                mime="text/csv",
            )

# ====================================================================== agent
with tab_agent:
    st.caption(
        "Type any instruction for the sandbox's tools (commerce, CRM, calendar). TokenOS chooses which tools the "
        "model sees, out of a catalogue padded with distractors, and how to lay out the prompt."
    )
    with st.expander("What is in the sandbox"):
        snap = SandboxState().snapshot()
        st.dataframe(
            pd.DataFrame(snap["customers"].values())[["customer_id", "name", "email", "tier"]], hide_index=True
        )
        st.dataframe(pd.DataFrame(snap["products"].values())[["product_id", "name", "price_inr", "available"]])
    instruction = st.text_area(
        "Instruction",
        placeholder="e.g. Check Aarav Shah's orders and cancel the one that is still pending, "
        "then book him a 15-minute follow-up call on 2026-11-06 at 11:00.",
    )
    size = st.slider("Tools in the catalogue (25 real, the rest distractors)", 25, 278, 100, step=25)
    run_agent = st.button("Run", type="primary")
    if run_agent and not instruction.strip():
        st.warning("Type an instruction first.")
    elif run_agent:
        task = freeform_task(instruction)
        store = Store()
        with st.spinner("Running TokenOS and the baseline…"):
            runs = {
                mode: asyncio.run(
                    execute_run(
                        RunRequest(task_id=task.task_id, mode=mode, model=model, catalog_size=size),
                        store=store,
                        eval_label="playground",
                        task=task,
                    )
                )
                for mode in (("baseline", "tokenos") if compare else ("tokenos",))
            }
        st.session_state.agent_runs = runs
    runs = st.session_state.get("agent_runs")
    if runs:
        store = Store()
        cols = st.columns(len(runs))
        for col, mode in zip(cols, [m for m in ("tokenos", "baseline") if m in runs], strict=False):
            r = runs[mode]
            with col:
                st.subheader(LABEL[mode])
                if r.error:
                    st.error(r.error)
                st.markdown(r.final_text or "_(no final answer)_")
                a, b, c, d = st.columns(4)
                a.metric("LLM calls", r.llm_calls, border=True)
                b.metric("Tools sent", r.tools_exposed, border=True)
                c.metric("Input tokens", f"{r.usage.input_tokens:,}", border=True)
                d.metric("Cost", f"${r.billed_cost_usd * 1e6:,.0f}µ", border=True)
                if mode == "tokenos":
                    ev = {e["type"]: e["payload"] or {} for e in store.get_events(r.run_id) if e["step"] == 0}
                    sel, plan = ev.get("tool_selection", {}), ev.get("cache_plan", {})
                    st.caption(
                        f"Policy {ev.get('allocation', {}).get('policy')} · cache layout {plan.get('strategy')} · "
                        f"tools chosen: " + ", ".join(f"`{n}`" for n in sel.get("exposed", []))
                    )
                usage = pd.DataFrame(store.get_usage(r.run_id))
                if not usage.empty:
                    show(fig_run_steps(usage, theme))
        if "baseline" in runs and runs["baseline"].billed_cost_usd:
            bt, kt = runs["baseline"], runs["tokenos"]
            st.success(
                f"TokenOS used {kt.usage.total_tokens / max(bt.usage.total_tokens, 1) - 1:+.0%} tokens and "
                f"{kt.billed_cost_usd / bt.billed_cost_usd - 1:+.0%} cost compared with the baseline on this task."
            )
