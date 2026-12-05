import streamlit as st

from dashboard.ai import STAGES, load_ai, load_stage
from dashboard.ai_view import audit_panel, select_repetition, select_section, show_stage_status, stage_details
from dashboard.catalog import object_of
from dashboard.mcdm import load_mcdm


st.title("AI interpretation")
st.caption("Confidence is model-assigned. Evidence links show source values for review.")
run = st.session_state["active_run"]
if not run:
    st.info("No readable saved runs are available.")
    st.stop()
st.subheader(run.label)
numerical = load_mcdm(run)
pipeline = load_ai(run, object_of(numerical.result.get("execution")))
repetition = select_repetition(pipeline, "ai_repeat")
if repetition is None:
    st.info(f"No saved AI repetitions. Run AI status: {run.ai_status or 'unknown'}.")
    st.stop()
stage = st.selectbox("Pipeline stage", list(STAGES), key="ai_stage")
show_stage_status(pipeline, repetition, stage)
artifacts, issues, audits = load_stage(run, repetition, stage, pipeline)
for issue in issues:
    st.warning(issue)
group = st.selectbox("Stakeholder group", list(artifacts), key="ai_group") if stage == "Stakeholder group profiles" and artifacts else ""
artifact = artifacts.get(group)
if artifact is None:
    st.info("No usable artifact was saved for this stage or group.")
else:
    section = select_section([artifact], "ai_section")
    stage_details(artifact, numerical, section, "ai_stage_details")
if group:
    audits = [path for path in audits if f"/groups/{group}/" in path]
audit_panel(run, audits, "ai", numerical)
