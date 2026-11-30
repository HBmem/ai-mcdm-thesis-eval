"""Checks for identifiers and known misleading language in stakeholder prose."""

import re
from collections.abc import Iterable

from src.ai.reporting.models import DataExplanationReportingInput


def display_names(snapshot: DataExplanationReportingInput) -> dict[str, str]:
    names = {item.id: item.name for item in (*snapshot.criteria, *snapshot.alternatives)}
    names.update({entry.group.id: entry.group.name for entry in snapshot.groups})
    if snapshot.session_calculation is not None:
        names[snapshot.session_calculation.entity_id] = "the combined session"
    return names


def _whole(value: str) -> str:
    return rf"(?<!\w){re.escape(value)}(?!\w)"


def normalize_display_aliases(text: str, names: dict[str, str], unambiguous: frozenset[str]) -> str:
    """Remove explicit redundant aliases and expand unambiguous standalone IDs."""
    for key, name in sorted(names.items(), key=lambda item: len(item[0]), reverse=True):
        if key.casefold() == name.casefold():
            continue
        # A matching name next to the ID disambiguates uses such as project
        # A1 versus assumption A1. Preserve numeric qualifiers.
        alias = _whole(key)
        label = _whole(name)
        text = re.sub(
            rf"({label})\s*\(\s*{alias}(?=\s*(?:[),]|\d))\s*,?\s*",
            r"\1 (",
            text,
        )
        text = re.sub(rf"({label}) \(\s*\)", r"\1", text)
        text = re.sub(rf"{alias}\s*\(\s*({label})\s*\)", r"\1", text)
        text = re.sub(rf"({label})[^\S\n]+{alias}(?!\s*[-–—])", r"\1", text)
        if key in unambiguous:
            text = re.sub(rf"({label})|{alias}", lambda match: match[1] or name, text)
    return text


def verification_unresolved(status: str | None) -> bool:
    normalized = (status or "").strip().casefold().replace("-", "_").replace(" ", "_")
    return normalized in {
        "", "not_evaluated", "unverified", "unknown", "pending",
        "not_verified", "unavailable", "not_assessed",
    }


def prose_problem(
    snapshot: DataExplanationReportingInput, fields: Iterable[str], *, report: bool = False,
) -> tuple[str, str] | None:
    names = display_names(snapshot)
    text = "\n".join(fields)
    unmasked = text
    for name in sorted(set(names.values()), key=len, reverse=True):
        unmasked = re.sub(_whole(name), " ", unmasked, flags=re.IGNORECASE)
    raw_ids = {key for key, name in names.items() if key.casefold() != name.casefold()}
    raw_ids.update(
        ref.object_id for ref in snapshot.available_evidence
        if ref.object_type in {"constraint", "objective", "assumption", "diagnostic", "scenario"}
    )
    if any(re.search(_whole(key), unmasked) for key in raw_ids):
        return "stakeholder_identifier", "Use display names in prose and keep identifiers in citations or audit fields."

    constraints = snapshot.scenario.constraints or ()
    soft_names = tuple(names[item.parameter] for item in constraints if item.type == "soft" and item.parameter in names)
    unresolved_hard = any(item.type == "hard" and verification_unresolved(item.verification_status) for item in constraints)
    # These checks cover the audited failure patterns. Citations alone do not verify prose.
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        if (
            (re.search(r"\bsoft (?:constraint|preference|schedule)\b", sentence, re.I)
             or any(re.search(_whole(name), sentence, re.I) for name in soft_names))
            and re.search(r"\b(?:hard (?:constraint|requirement)|filter out|exclude|disqualify|feasibility (?:gate|requirement)|only (?:over|include) feasible)\b", sentence, re.I)
            and not re.search(r"\b(?:not|never|rather than|only for hard)\b", sentence, re.I)
        ):
            return "soft_constraint_as_gate", "Use the soft preference as a comparison trade-off, separate from hard eligibility."
        if unresolved_hard and re.search(
            r"\b(?:(?:all (?:projects|options|alternatives)|projects|options|alternatives) (?:are|remain) (?:fully )?feasible|"
            r"(?:meets?|satisf(?:y|ies)) all (?:hard )?(?:constraints|requirements)|"
            r"ensur\w* .{0,95}only (?:over|include) feasible)\b", sentence, re.I,
        ) and not re.search(r"\b(?:if|whether|once|not|cannot|unverified|unresolved)\b", sentence, re.I):
            return "unverified_feasibility", "Keep feasibility open until unresolved hard requirements have been verified."
        if re.search(r"\b(?:support|back|endorse)(?:s|ed|ing)?\b|\b(?:consensus|unanimity)\b", sentence, re.I) and re.search(
            r"\b(?:groups?|stakeholders?|rank(?:ed|ings?)?)\b", sentence, re.I,
        ) and not re.search(r"\b(?:not|cannot|neither|no evidence of|unknown)\b", sentence, re.I):
            return "unsupported_endorsement", "Describe modeled rankings without inferring stakeholder endorsement."
        if re.search(r"\b(?:score gap|score margin|top.two .*margin)\b", sentence, re.I) and re.search(
            r"\b(?:sensitiv\w*|instabil\w*|could (?:change|flip)|fragil\w*)\b", sentence, re.I,
        ) and not re.search(r"\b(?:not|cannot|untested|doesn't)\b", sentence, re.I):
            return "score_gap_as_sensitivity", "A baseline score gap does not establish sensitivity. Describe completed tests separately."
        if report and any(re.search(_whole(entry.group.name), sentence, re.I) for entry in snapshot.groups) and re.search(
            r"\b(?:highest|largest|greatest|most|leading|top|first|prioriti[sz]\w*)\b", sentence, re.I,
        ) and re.search(r"\b(?:criteri\w+|weigh\w+|rank\w*|scor\w*|prioriti[sz]\w*)\b", sentence, re.I):
            return "reserved_group_headline", "Use the application-authored group leaders. Explain their implications without restating group leaders."
    return None
