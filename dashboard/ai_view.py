"""Stage-specific AI presentation and citation popovers."""
import re

import streamlit as st

from src.common.privacy import sanitize
from dashboard.ai import STATUS_KEYS, sections
from dashboard.catalog import READ_ERRORS, object_of, objects, read_json
from dashboard.evidence import pointer, resolve
from dashboard.evidence_labels import evidence_display, label_id, name_index
from dashboard.model_metadata import UNKNOWN, batch_config, metadata, run_configuration
from dashboard.ui import MCDM_PAGE, badge, raw, show_value, text, title, verdict_color


def select_repetition(pipeline, key):
    if not pipeline.repetitions:
        return None
    return st.selectbox("AI repetition", pipeline.repetitions, key=key)


def show_stage_status(pipeline, repetition, stage):
    execution = object_of(object_of(pipeline.execution.get("ai_repetitions")).get(str(repetition)))
    status = object_of(execution.get("stages")).get(STATUS_KEYS[stage])
    if status:
        badge(f"Stage: {title(status)}", verdict_color(status))
    reason = execution.get({"Explanation report": "reporting_blocked_reason",
                            "Decision advisory": "advisory_blocked_reason"}.get(stage, ""))
    if reason:
        text(reason)


def evidence_popover(claim, artifact, numerical, names, key):
    refs = objects(claim.body.get("evidence"))
    if not refs:
        st.caption("No structured citations recorded.")
        return
    panel = st.popover(f"Evidence ({len(refs)})", key=key, on_change="rerun", icon=":material/source:")
    if not panel.open:
        return
    with panel:
        for ref in refs:
            identifier = ref.get("object_id", "?")
            st.divider()
            kind = ref.get("object_type")
            label = label_id(names, kind, identifier) if kind in ("criterion", "alternative", "group") else identifier
            text(f"{title(kind or 'Evidence')} · {label}")
            st.caption(f"Run: {numerical.summary.run_id}")
            item = resolve(artifact, ref, numerical)
            if item is None:
                badge("Citation could not be resolved", "orange")
                continue
            color = "green" if item.state.startswith("Matches") else "orange" if (
                item.state.startswith(("Differs", "Reported")) or "unavailable" in item.state
            ) else "blue"
            badge(item.state, color)
            text(f"Model input · {artifact.path}#{pointer(item.path)}")
            show_value(evidence_display(item.value, names, item.path, object_kind=kind), "Cited model input value")
            if item.numerical_file:
                text(f"Saved MCDM or input · {item.numerical_file}#{pointer(item.numerical_path)}")
                if item.numerical_value != item.value:
                    show_value(evidence_display(item.numerical_value, names, item.numerical_path, object_kind=kind),
                               "Saved source value")
            if item.section:
                params = {"run": numerical.summary.key, "section": item.section}
                if item.entity:
                    params.update(entity=item.entity, scope=item.scope)
                if item.numerical_file:
                    params.update(source=item.numerical_file, field=pointer(item.numerical_path))
                if item.section == "Diagnostics":
                    params.update(diagnostic=str(identifier), artifact=artifact.path, metric=pointer(ref["field_path"]))
                st.page_link(MCDM_PAGE, label="Open source in MCDM results", query_params=params)


DETAIL_FIELDS = {
    "decision_relevance": "Decision relevance",
    "observed_consequence": "Observed consequence",
    "question_to_evaluate": "Question to evaluate",
    "proposed_modification": "Proposed modification",
    "expected_analytical_benefit": "Expected analytical benefit",
    "tradeoff_or_prerequisite": "Trade-off or prerequisite",
    "tradeoffs_or_limitations": "Trade-offs and limitations",
    "further_evidence_needed": "Further evidence needed",
    "evaluation_needed": "Evaluation needed",
    "approvals_needed": "Approvals needed",
    "verification_needed": "Verification needed",
    "observed_winner_ids": "Observed winners",
    "source_finding_ids": "Source findings",
    "assumptions": "Assumptions",
    "uncertainties": "Uncertainties",
    "caveats": "Caveats",
    "limitations": "Limitations",
}


def claim_card(claim, artifact, numerical, names, key, *, featured=False):
    body = claim.body
    with st.container(border=True):
        with st.container(horizontal=True):
            kind = body.get("claim_kind")
            rec = "proposal" in body or "proposed_modification" in body or body.get("status") == "proposed"
            if rec:
                badge("Recommendation", "violet")
            badge(title(kind) if kind else "Type not recorded", "blue" if kind == "fact" else "gray")
            confidence = body.get("confidence")
            color = "blue" if confidence == "high" else "orange" if confidence == "low" else "gray"
            badge(f"AI confidence: {title(confidence)}" if confidence else "Confidence not recorded", color)
            for field in ("claim_type", "assessment", "category", "status"):
                if body.get(field):
                    badge(title(body[field]))
            if claim.review:
                badge(f"Review: {title(claim.review)}", verdict_color(claim.review))
            if claim.reference_status:
                badge(f"References: {title(claim.reference_status)}", verdict_color(claim.reference_status))
        headline = next((body[k] for k in ("statement", "proposal", "issue", "configuration") if body.get(k)), None)
        if featured and headline:
            # Escaped Markdown keeps saved prose literal inside the callout.
            message = re.sub(r"([^\w\s])", r"\\\1", sanitize(str(headline)))
            st.info(message, icon=":material/insights:", title="Key finding")
        else:
            text(headline or "No statement recorded.")
        for field, label in DETAIL_FIELDS.items():
            detail = evidence_display(body.get(field), names, (field,))
            if detail:
                st.caption(label)
                for item in detail if isinstance(detail, list) else [detail]:
                    if isinstance(item, dict) and "detail" in item:
                        text(f"{title(item.get('kind', 'Uncertainty'))}: {item['detail']}")
                    else:
                        text(item)
        evidence_popover(claim, artifact, numerical, names, f"{key}_evidence")


def show_model(item):
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            badge(f":material/smart_toy: {item.name}", "violet")
            if not item.returned and item.name != UNKNOWN:
                badge("Requested model only")
            if item.returned and item.requested and item.returned != item.requested:
                text(f"Requested model: {item.requested}")
            if item.provider:
                text(f"Provider: {item.provider} ({item.provider_source.lower()})")
            if item.version:
                text(f"Model version: {item.version}")
            if item.prompt_version:
                text(f"Prompt version: {item.prompt_version}")
        if item.settings:
            with st.container(horizontal=True):
                for setting, value, source in item.settings:
                    text(f"{title(setting)}: {value} ({source.lower()})")


def model_for(record, numerical):
    return metadata(record, run_configuration(numerical.result),
                    batch_config(st.session_state["results_root"], numerical.summary))


def stage_details(artifact, numerical, section, key):
    data = artifact.data
    request = object_of(data.get("request"))
    snapshot = object_of(data.get("input_snapshot"))
    origin = object_of(snapshot.get("evidence_snapshot")).get("input_origin") or request.get("input_origin")
    show_model(model_for(data, numerical))
    with st.container(horizontal=True):
        if origin == "reported":
            badge("Reported inputs used", "orange")
        if data.get("validation_status"):
            badge(f"Validation: {title(data['validation_status'])}", verdict_color(data["validation_status"]))
        if artifact.export.get("redacted"):
            badge("Saved export redacted")
    details = sections(artifact).get(section)
    if details is None or not details[1]:
        st.info("No saved claims in this section.")
    else:
        names = name_index(numerical)
        for i, claim in enumerate(details[1]):
            claim_card(claim, artifact, numerical, names, f"{key}_{section}_{i}",
                       featured=i == 0 and section in ("decision_frame", "executive_summary"))
    for field in ("required_disclosures", "required_limitations"):
        if isinstance(data.get(field), list) and data[field]:
            st.caption(title(field))
            for entry in data[field]:
                text(entry)
    for issue in objects(object_of(data.get("content_review")).get("issues")):
        if issue.get("message"):
            text(issue["message"])
    raw("Raw stage artifact", f"{key}_raw", lambda: artifact.export)


def audit_panel(run, audits, key, numerical):
    if not audits:
        return
    panel = st.expander("Saved calls and responses", key=f"{key}_audit", on_change="rerun")
    if panel.open:
        with panel:
            selected = st.selectbox("Audit record", audits, key=f"{key}_audit_file")
            try:
                payload = read_json(run.directory, selected)
            except READ_ERRORS:
                st.warning("The selected audit record is unreadable.")
            else:
                show_model(model_for(payload, numerical))
                cleaned = sanitize(payload)
                if payload.get("redacted") or cleaned != payload:
                    badge("Audit record redacted")
                st.json(cleaned, expanded=False)


def select_section(artifacts, key):
    choices = {}
    for artifact in artifacts:
        if artifact is not None:
            choices.update({section: heading for section, (heading, _) in sections(artifact).items() if section not in choices})
    if choices:
        return st.selectbox("Section", list(choices), format_func=choices.get, key=key)
    return None
