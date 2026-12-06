"""Shared page chrome: the light/dark switch, chart theme and server-side page state.

Streamlit applies a theme when a browser session starts, so the switch stores the choice in
the URL (?theme=dark), sets the theme options and reloads the page once. State that must
survive the reload (the Playground's conversation) is kept on the server, keyed by ?s=.
"""

from __future__ import annotations

import uuid

import streamlit as st
import streamlit.components.v1 as components

from tokenos.eval.charts import DARK, LIGHT, Theme

THEMES = {
    "light": {
        "base": "light",
        "backgroundColor": "#ffffff",
        "secondaryBackgroundColor": "#f3f4f6",
        "textColor": "#191919",
        "primaryColor": "#257de0",
    },
    "dark": {
        "base": "dark",
        "backgroundColor": "#191919",
        "secondaryBackgroundColor": "#242424",
        "textColor": "#efefef",
        "primaryColor": "#338ced",
    },
}


def current() -> str:
    return "dark" if st.query_params.get("theme") == "dark" else "light"


def chart_theme() -> Theme:
    return DARK if current() == "dark" else LIGHT


def apply_theme() -> None:
    """Called by the entry point on every run."""
    wanted = THEMES[current()]
    if st._config.get_option("theme.base") != wanted["base"] and not st.session_state.get("_themed"):
        st.session_state["_reload"] = True  # this browser session started in the other theme: reload once
    st.session_state["_themed"] = True
    for key, value in wanted.items():
        st._config.set_option(f"theme.{key}", value)
    if st.session_state.pop("_reload", False):
        components.html("<script>window.parent.location.reload()</script>", height=0)


def _switch() -> None:
    st.query_params["theme"] = "dark" if st.session_state["_dark"] else "light"
    st.session_state["_reload"] = True


def header(title: str, caption: str | None = None, small: bool = False) -> None:
    left, right = st.columns([14, 1.3], vertical_alignment="center")
    with left:
        st.markdown(f"{'####' if small else '##'} {title}")
        if caption:
            st.caption(caption)
    right.toggle(":material/dark_mode:", value=current() == "dark", key="_dark", on_change=_switch)


@st.cache_resource
def _states() -> dict[str, dict]:
    return {}


def page_state() -> dict:
    """Per-visitor state that survives a page reload (the theme switch), kept in server memory."""
    sid = st.query_params.get("s")
    if not sid:
        sid = uuid.uuid4().hex[:10]
        st.query_params["s"] = sid
    return _states().setdefault(sid, {})
