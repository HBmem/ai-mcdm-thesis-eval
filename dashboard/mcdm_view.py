"""Numerical views shared by individual review and comparison."""
import pandas as pd
import streamlit as st

from dashboard.ai import STAGES, load_stage
from dashboard.catalog import object_of, objects
from dashboard.evidence import at, snapshot_of
from dashboard.evidence_labels import evidence_display, label_id, name_index
from dashboard.mcdm import comparison, ranking
from dashboard.ui import badge, raw, show_value, table, text, title


def weights(entity):
    return objects(object_of(entity.get("weighting")).get("criterion_weights"))


def applied_weights(entity):
    return [{"criterion_id": key, "weight": value} for key, value in
            object_of(object_of(entity.get("metadata")).get("applied_criterion_weights")).items()]


def show_entity(entity, names):
    metadata = object_of(entity.get("metadata"))
    ranks = ranking(entity)
    st.subheader("TOPSIS rankings")
    scores = [row for row in ranks if type(row.get("closeness_coefficient")) in (int, float)
              and isinstance(row.get("alternative_id"), str)]
    if scores:
        chart_rows = [{**row, "alternative": label_id(names, "alternative", row["alternative_id"])} for row in scores]
        st.bar_chart(pd.DataFrame(chart_rows), x="alternative", y="closeness_coefficient",
                     x_label="Alternative", y_label="TOPSIS closeness", horizontal=True,
                     alt="Saved TOPSIS scores by alternative")
    table(evidence_display(ranks, names), "Saved TOPSIS rankings")
    st.subheader("AHP weighting and consistency")
    weighting = object_of(entity.get("weighting"))
    ratio = weighting.get("consistency_ratio")
    threshold = weighting.get("consistency_threshold")
    if type(ratio) in (int, float) or type(threshold) in (int, float):
        with st.container(horizontal=True):
            if type(ratio) in (int, float):
                st.metric("Consistency ratio", f"{ratio:.6g}", border=True, width="content")
            if type(threshold) in (int, float):
                st.metric("Consistency threshold", f"{threshold:.6g}", border=True, width="content")
    if weighting.get("exceeds_consistency_threshold") is True:
        st.warning("Consistency ratio exceeds the saved threshold.", icon=":material/warning:")
    table(evidence_display(weights(entity), names), "Original AHP weights")
    st.subheader("Applied ranking weights")
    if metadata.get("ranking_weight_source"):
        st.caption(f"Weight source: {title(metadata['ranking_weight_source'])}")
    table(evidence_display(applied_weights(entity), names), "Weights applied to TOPSIS")
    details = {k: metadata[k] for k in ("participant_count", "voting_power", "effective_voting_power", "weighting_source")
               if metadata.get(k) is not None}
    if details:
        show_value(details, "Aggregation and weight provenance")
    matrix = entity.get("pairwise_matrix")
    if isinstance(matrix, list) and matrix and all(
        isinstance(row, list) and len(row) == len(matrix) and all(type(cell) in (int, float) for cell in row)
        for row in matrix
    ):
        with st.expander("AHP pairwise matrix"):
            ids = [str(row.get("criterion_id")) for row in weights(entity)]
            labels = ([label_id(names, "criterion", identifier) for identifier in ids]
                      if len(ids) == len(matrix) and len(set(ids)) == len(ids) else None)
            st.dataframe(pd.DataFrame(matrix, columns=labels, index=labels), alt="AHP pairwise matrix")
    stages = object_of(metadata.get("stages"))
    if stages:
        table([{"Stage": title(name), "Status": row.get("status"), "Seconds": row.get("duration_seconds"),
                "Error": object_of(row.get("error")).get("message")}
               for name, row in stages.items() if isinstance(row, dict)], "Numerical stage status")


def diagnostics(run, pipeline):
    for repetition in pipeline.repetitions:
        for stage in STAGES:
            artifacts, _, _ = load_stage(run, repetition, stage)
            for artifact in artifacts.values():
                try:
                    snapshot, _ = snapshot_of(artifact)
                except KeyError:
                    continue
                origin = snapshot.get("input_origin") or object_of(artifact.data.get("request")).get("input_origin")
                for diagnostic in objects(snapshot.get("diagnostics")):
                    identifier = diagnostic.get("diagnostic_id")
                    if isinstance(identifier, str):
                        yield (identifier, artifact.path), diagnostic, origin


def show_diagnostics(run, pipeline, names):
    choices = {key: (value, origin) for key, value, origin in diagnostics(run, pipeline)}
    if not choices:
        st.info("No saved diagnostic snapshots are available.")
        return
    linked = (st.query_params.get("diagnostic"), st.query_params.get("artifact"))
    if linked[0] and linked not in choices:
        st.warning("The linked diagnostic snapshot is unavailable.")
    options = list(choices)
    choice = st.selectbox("Diagnostic and source", options,
                          index=options.index(linked) if linked in choices else 0,
                          format_func=lambda pair: f"{pair[0]} · {pair[1].removesuffix('/artifact.json')}")
    value, origin = choices[choice]
    badge("Reported input snapshot" if origin == "reported" else "Saved diagnostic snapshot",
          "orange" if origin == "reported" else "gray")
    st.caption(f"{title(value.get('kind', 'Diagnostic'))} · {value.get('method', '')} · {value.get('status', '')}")
    text(choice[1])
    metric = st.query_params.get("metric")
    if linked == choice and metric:
        show_linked_value(value, metric, choice[1], names)
    for limitation in value.get("limitations", []) if isinstance(value.get("limitations"), list) else []:
        text(limitation)
    result = value.get("result")
    if isinstance(result, dict):
        for field, item in result.items():
            if field != "schema_version":
                st.subheader(title(field))
                show_value(evidence_display(item, names, (field,)), title(field))
    else:
        show_value(evidence_display(result, names), "Diagnostic result")


def follow_field(numerical, names, entity_key=None):
    """Expose the exact deep-linked value from a known numerical source."""
    source, field = st.query_params.get("source"), st.query_params.get("field")
    if not source or not field or not field.startswith("/"):
        return
    current = numerical.result
    if source == numerical.inputs_source and source != "result.json" and entity_key is None:
        current = numerical.result.get("inputs")
    elif source != "result.json":
        locations = numerical.locations.get(entity_key, {})
        keys = [key for key, (file, _) in locations.items() if file == source and key]
        if len(keys) != 1:
            return
        current = numerical.entities[entity_key][keys[0]]
    show_linked_value(current, field, source, names)


def show_linked_value(current, field, source, names):
    if not field.startswith("/"):
        return
    try:
        path = []
        for segment in field[1:].split("/"):
            part = segment.replace("~1", "/").replace("~0", "~")
            part = int(part) if isinstance(current, list) else part
            path.append(part)
            current = at(current, (part,))
    except (KeyError, ValueError):
        st.warning("The linked field is unavailable.")
        return
    st.subheader("Cited source value")
    text(f"{source}#{field}")
    show_value(evidence_display(current, names, path), "Cited numerical source value")


def show_inputs(result, names):
    inputs = object_of(result.get("inputs"))
    session = object_of(inputs.get("session"))
    if inputs.get("scenario_policy_question"):
        text(inputs["scenario_policy_question"])
    for key in ("criteria", "alternatives", "stakeholder_groups"):
        st.subheader(title(key))
        show_value(evidence_display(session.get(key), names, (key,)), title(key))
    st.subheader("Processing settings")
    show_value(inputs.get("processing"), "Numerical methods and configuration")


def show_checks(numerical):
    st.subheader("Assertions")
    show_value(numerical.result.get("assertions"), "Assertion outcomes")
    st.subheader("Saved baseline comparisons")
    result = numerical.result.get("comparison")
    show_value(result, "Stored baseline comparison")


def show_deltas(left, right):
    def session(numerical):
        return next((entity for (scope, _), entity in numerical.entities.items() if scope == "session"), {})

    a, b = session(left), session(right)
    st.caption("Deltas are right minus left. Rows match by saved ID. Missing values have no delta.")
    a_ids = {row.get("alternative_id") for row in ranking(a) if isinstance(row.get("alternative_id"), str)}
    b_ids = {row.get("alternative_id") for row in ranking(b) if isinstance(row.get("alternative_id"), str)}
    if a_ids != b_ids:
        st.warning("The saved alternative sets differ. Compare TOPSIS scores in the context of each run.")
    st.subheader("Session ranks and TOPSIS scores")
    table(list(comparison(ranking(a), ranking(b), "alternative_id", ("rank", "closeness_coefficient"))), "Rank and score comparison")
    st.subheader("Session AHP weights")
    table(list(comparison(weights(a), weights(b), "criterion_id", ("weight",))), "AHP weight comparison")
    st.subheader("Weights applied to TOPSIS")
    table(list(comparison(applied_weights(a), applied_weights(b), "criterion_id", ("weight",))), "Applied weight comparison")
