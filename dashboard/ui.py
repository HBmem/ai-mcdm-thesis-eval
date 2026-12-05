"""Shared Streamlit controls and safe rendering helpers."""
import json

import pandas as pd
import streamlit as st

from src.common.privacy import sanitize


MCDM_PAGE = "dashboard/pages/mcdm.py"
AI_PAGE = "dashboard/pages/ai.py"


def title(value):
    return str(value).replace("_", " ").capitalize()


def text(value):
    st.text(sanitize(str(value)))


def badge(label, color="gray"):
    st.badge(sanitize(str(label)), color=color)


def verdict_color(status):
    return {
        "passed": "green", "completed": "green", "accepted": "green", "validated": "green",
        "rejected": "red", "failed": "red", "invalid": "red", "aborted": "red",
        "partial": "orange", "blocked": "orange", "needs_review": "orange",
    }.get(str(status), "gray")


def table(rows, label):
    if rows is None or (not isinstance(rows, pd.DataFrame) and not rows):
        st.caption("No saved data.")
        return
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame([
        {key: display(value) if isinstance(value, (dict, list)) else value for key, value in row.items()}
        for row in sanitize(rows)
    ])
    st.dataframe(frame, hide_index=True, width="stretch", alt=label)


def show_value(value, label):
    if value is None:
        st.caption("Recorded value: null")
    elif isinstance(value, dict):
        table([{"Field": key, "Value": display(item)} for key, item in value.items()], label)
    elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        table([{key: display(item) for key, item in row.items()} for row in value], label)
    else:
        text(display(value))


def display(value):
    if isinstance(value, (list, dict, bool)) or value is None:
        return json.dumps(sanitize(value), ensure_ascii=False)
    return str(value)


def raw(label, key, payload):
    panel = st.expander(label, key=key, on_change="rerun")
    if panel.open:
        with panel:
            st.json(sanitize(payload()), expanded=False)


def choose_run(label="Run", key="selected_run", exclude=None, *, allowed=None, panel=None, use_link=True):
    panel = st.sidebar if panel is None else panel
    options = [run for run in st.session_state["catalog"]
               if run.directory and run.key != exclude and (allowed is None or run.key in allowed)]
    if not options:
        panel.caption("No eligible saved runs.")
        return None
    by_key = {run.key: run for run in options}
    linked = st.query_params.get("run") if use_link else None
    route_key, preference_key = f"{key}_linked", f"{key}_preference"
    if linked and linked != st.session_state.get(route_key):
        st.session_state[route_key] = linked
        if linked in by_key:
            st.session_state[key] = linked
            st.session_state[preference_key] = linked
        else:
            st.warning("The linked run is unavailable.")
    elif not linked:
        st.session_state.pop(route_key, None)
    if st.session_state.get(key) not in by_key:
        preferred = st.session_state.get(preference_key)
        st.session_state[key] = preferred if preferred in by_key else options[0].key
    selected = panel.selectbox(label, list(by_key), format_func=lambda run_key: by_key[run_key].label, key=key)
    st.session_state[preference_key] = selected
    return by_key[selected]
