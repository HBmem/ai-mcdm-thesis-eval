"""Run with: streamlit run app.py -- --results results"""
import argparse
from pathlib import Path

import streamlit as st

from dashboard.catalog import scan
from dashboard.ui import choose_run


ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=ROOT / "results")
args = parser.parse_args()
st.set_page_config(page_title="MCDM experiment review", page_icon=":material/analytics:", layout="wide")

page = st.navigation([
    st.Page("dashboard/pages/runs.py", title="Runs", icon=":material/folder_open:"),
    st.Page("dashboard/pages/mcdm.py", title="MCDM results", url_path="mcdm", icon=":material/bar_chart:"),
    st.Page("dashboard/pages/ai.py", title="AI interpretation", url_path="ai", icon=":material/article:"),
    st.Page("dashboard/pages/compare.py", title="Compare runs", url_path="compare", icon=":material/compare_arrows:"),
], position="top")

st.sidebar.caption("Read-only review of saved experiment results")
st.sidebar.button("Refresh results", icon=":material/refresh:", width="stretch")
catalog, warnings = scan(args.results)
st.session_state["catalog"] = catalog
st.session_state["catalog_warnings"] = warnings
st.session_state["results_root"] = args.results.resolve()
if page.url_path in {"mcdm", "ai"}:
    st.session_state["active_run"] = choose_run() if catalog else None
page.run()
