"""TokenOS dashboard: the live Playground and the evaluation results.

streamlit run apps/dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

from apps.dashboard.ui import apply_theme

st.set_page_config(page_title="TokenOS", layout="wide")
apply_theme()
page = st.navigation(
    [
        st.Page("playground.py", title="Playground", icon=":material/forum:", default=True),
        st.Page("results.py", title="Results", icon=":material/insights:"),
    ]
)
page.run()
