import streamlit as st
from streamlit_extras.grid import grid

from dashboard.ai import STAGES, load_ai, load_stage
from dashboard.ai_view import audit_panel, select_repetition, select_section, show_stage_status, stage_details
from dashboard.catalog import object_of
from dashboard.mcdm import load_mcdm
from dashboard.mcdm_view import show_deltas
from dashboard.model_metadata import run_models
from dashboard.ui import badge, choose_run


st.title("Compare runs")
models = {run.key: run_models(st.session_state["results_root"], run)
          for run in st.session_state["catalog"] if run.directory}
options = sorted({name for names in models.values() for name in names})
controls = grid(2, vertical_align="top")
left_model = controls.selectbox("Left AI model", options, index=None, placeholder="All models", key="compare_left_model")
right_model = controls.selectbox("Right AI model", options, index=None, placeholder="All models", key="compare_right_model")


def eligible(model):
    return {key for key, names in models.items() if model is None or model in names}


left_options, right_options = eligible(left_model), eligible(right_model)
if len(right_options) == 1 and left_options - right_options:
    left_options -= right_options
left = choose_run("Left run", "compare_left", allowed=left_options,
                  panel=controls.container(), use_link=False)
if not left:
    st.stop()
right = choose_run("Right run", "compare_right", exclude=left.key, allowed=right_options,
                   panel=controls.container(), use_link=False)
if not right:
    st.info("Select two distinct saved runs to compare them.")
    st.stop()

runs = (left, right)
numerical = tuple(load_mcdm(run) for run in runs)
for column, side, run in zip(st.columns(2), ("Left", "Right"), runs):
    with column.container(border=True):
        st.subheader(f"{side} · {run.name or run.case}")
        st.caption(run.label)
        with st.container(horizontal=True):
            for model in models[run.key]:
                badge(model, "violet")

view = st.segmented_control("Compare", ["MCDM results", "AI interpretation"], default="MCDM results")
if view == "MCDM results":
    for run, data in zip(runs, numerical):
        for issue in data.issues:
            st.warning(f"{run.label}: {issue}")
    show_deltas(*numerical)
elif view == "AI interpretation":
    pipelines = [load_ai(run, object_of(data.result.get("execution"))) for run, data in zip(runs, numerical)]
    repetitions = []
    for i, (col, pipeline) in enumerate(zip(st.columns(2), pipelines)):
        with col:
            repetitions.append(select_repetition(pipeline, f"compare_repetition_{i}"))
            if not pipeline.repetitions:
                st.info("No saved AI repetitions.")
    stage = st.selectbox("Pipeline stage", list(STAGES), key="compare_stage")
    loaded = [
        load_stage(run, rep, stage, pipeline) if rep is not None else ({}, (), [])
        for run, rep, pipeline in zip(runs, repetitions, pipelines)
    ]
    groups = sorted({group for artifacts, _, _ in loaded for group in artifacts if group})
    group = st.selectbox("Stakeholder group", groups, key="compare_group") if groups else ""
    section = select_section([artifacts.get(group) for artifacts, _, _ in loaded], "compare_section")
    for i, (col, run, rep, pipeline, data, loaded_stage) in enumerate(
        zip(st.columns(2), runs, repetitions, pipelines, numerical, loaded)
    ):
        with col:
            artifacts, issues, audits = loaded_stage
            show_stage_status(pipeline, rep, stage)
            for issue in issues:
                st.warning(issue)
            artifact = artifacts.get(group)
            if artifact is None:
                st.info("No usable artifact was saved for this stage or group.")
            else:
                stage_details(artifact, data, section, f"compare_{i}")
            if group:
                audits = [path for path in audits if f"/groups/{group}/" in path]
            audit_panel(run, audits, f"compare_{i}", data)
