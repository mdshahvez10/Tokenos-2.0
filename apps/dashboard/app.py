"""TokenOS dashboard: evaluation results and the live Playground.

streamlit run apps/dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="TokenOS", layout="wide")
page = st.navigation(
    [
        st.Page("results.py", title="Results", icon=":material/insights:", default=True),
        st.Page("playground.py", title="Playground", icon=":material/forum:"),
    ]
)
page.run()
