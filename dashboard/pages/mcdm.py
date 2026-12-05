import streamlit as st

from dashboard.ai import load_ai
from dashboard.catalog import object_of
from dashboard.evidence_labels import name_index
from dashboard.mcdm import load_mcdm
from dashboard.mcdm_view import follow_field, show_checks, show_diagnostics, show_entity, show_inputs
from dashboard.ui import badge, raw, show_value, text, verdict_color


st.title("MCDM results")
run = st.session_state["active_run"]
if not run:
    st.info("No readable saved runs are available.")
    st.stop()

st.subheader(run.label)
badge(run.status, verdict_color(run.status))
numerical = load_mcdm(run)
names = name_index(numerical)
execution = object_of(numerical.result.get("execution"))
for issue in numerical.issues:
    st.warning(issue)
for message in execution.get("messages", []) if isinstance(execution.get("messages"), list) else []:
    text(message)

sections = ["Calculations", "Diagnostics", "Inputs", "Assertions and comparisons", "Provenance"]
linked = st.query_params.get("section")
section = st.segmented_control("MCDM section", sections, default=linked if linked in sections else sections[0])
if section == "Calculations":
    entities = list(numerical.entities)
    if not entities:
        st.info("No readable numerical calculations were saved.")
        st.stop()
    linked_entity = (st.query_params.get("scope"), st.query_params.get("entity"))
    entity = st.selectbox("Calculation", entities,
                          index=entities.index(linked_entity) if linked_entity in entities else 0,
                          format_func=lambda item: f"{item[0].capitalize()} · {item[1]}")
    if entity == linked_entity:
        follow_field(numerical, names, entity)
    show_entity(numerical.entities[entity], names)
elif section == "Diagnostics":
    show_diagnostics(run, load_ai(run, execution), names)
elif section == "Inputs":
    follow_field(numerical, names)
    show_inputs(numerical.result, names)
elif section == "Assertions and comparisons":
    show_checks(numerical)
elif section == "Provenance":
    show_value(numerical.result.get("provenance"), "Run provenance")
    raw("Raw result snapshot", "mcdm_raw", lambda: numerical.result)
