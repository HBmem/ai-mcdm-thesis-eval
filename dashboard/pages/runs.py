import streamlit as st

from dashboard.model_metadata import run_models
from dashboard.ui import AI_PAGE, MCDM_PAGE, badge, choose_run, table, verdict_color


st.title("Experiment runs")
catalog = st.session_state["catalog"]
for warning in st.session_state["catalog_warnings"]:
    st.warning(warning)
if not catalog:
    st.info("No saved experiment runs found. Check the results directory or refresh after a run is saved.")
    st.stop()

models = {run.key: run_models(st.session_state["results_root"], run) for run in catalog}
with st.container(horizontal=True, vertical_alignment="bottom"):
    search = st.text_input("Search runs", placeholder="Case, model, run ID, or status").casefold().strip()
    selected = st.multiselect("Filter by AI model", sorted({name for names in models.values() for name in names}))
filtered = [run for run in catalog if (not selected or set(selected).intersection(models[run.key]))
            and search in " ".join((run.case, run.name, run.batch, run.run_id, run.status,
                                    run.availability, run.ai_status, *models[run.key])).casefold()]
table([
    {"Case": row.case, "Name": row.name, "Batch": row.batch, "Batch created (UTC)": row.created, "Run ID": row.run_id,
     "Status": row.status, "Availability": row.availability, "AI status": row.ai_status,
     "AI model": ", ".join(models[row.key]), "AI repetitions recorded": row.repetitions}
    for row in filtered
], "Saved experiment runs")
run = choose_run("Run to review", "catalog_run", allowed={row.key for row in filtered}, use_link=False)
if run:
    st.subheader(run.name or run.case)
    st.caption(f"{run.execution} · {run.run_id}")
    with st.container(horizontal=True):
        badge(run.status, verdict_color(run.status))
        if run.ai_status:
            badge(f"AI: {run.ai_status}", verdict_color(run.ai_status))
        for model in models[run.key]:
            badge(model, "violet")
    with st.container(horizontal=True):
        st.page_link(MCDM_PAGE, label="Review MCDM results", query_params={"run": run.key})
        st.page_link(AI_PAGE, label="Review AI interpretation", query_params={"run": run.key})
