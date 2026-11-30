"""Generate the report's headline facts directly from its numerical snapshot."""
from math import isfinite
from operator import eq, ge, gt, le, lt

from src.ai.comprehension.models import EvidenceReference
from src.ai.reporting.models import DataExplanationReport, DataExplanationReportingInput, ReportClaim
from src.ai.stakeholder_language import verification_unresolved
from src.mcdm.diagnostics import winner_ids


def headline_claims(
    snapshot: DataExplanationReportingInput, *, stakeholder_names: bool = True,
) -> tuple[ReportClaim, ...]:
    calculation = snapshot.session_calculation
    if calculation is None:
        return ()
    offered = {reference.identity(): reference for reference in snapshot.available_evidence}
    criterion_names = {criterion.id: criterion.name for criterion in snapshot.criteria}
    claims = []

    def record(statement: str, reference: EvidenceReference) -> None:
        if reference.identity() in offered:
            claims.append(ReportClaim(
                claim_type="computed_result", claim_kind="fact", confidence="high",
                statement=statement, evidence=(reference,),
            ))

    weights = calculation.metadata.applied_criterion_weights
    if weights:
        leaders = winner_ids(weights)
        labels = ", ".join(
            f"{criterion_names[key]} ({weights[key]:.4f})" if stakeholder_names
            else f"{criterion_names.get(key, key)} ({key}, {weights[key]:.4f})"
            for key in leaders
        )
        record(
            f"Highest applied session criterion weight: {labels}.",
            EvidenceReference(
                object_type="calculation", object_id=calculation.entity_id,
                field_path=("metadata", "applied_criterion_weights"),
            ),
        )

    if calculation.ranking is not None and calculation.ranking.rankings:
        rankings = {entry.alternative_id: entry for entry in calculation.ranking.rankings}
        scores = {key: entry.closeness_coefficient for key, entry in rankings.items()}
        leaders = winner_ids(scores)
        labels = ", ".join(
            f"{rankings[key].alternative_name} ({scores[key]:.4f})" if stakeholder_names
            else f"{rankings[key].alternative_name} ({key}, {scores[key]:.4f})"
            for key in leaders
        )
        reference = EvidenceReference(
            object_type="calculation", object_id=calculation.entity_id, field_path=("ranking", "rankings"),
        )
        record(f"Highest-scoring session alternatives: {labels}.", reference)
        if len(scores) >= 2:
            first, second = sorted(scores, key=lambda key: (-scores[key], key))[:2]
            gap = 0.0 if len(leaders) > 1 else scores[first] - scores[second]
            labels = (
                (rankings[first].alternative_name, rankings[second].alternative_name)
                if stakeholder_names else (first, second)
            )
            record(f"Baseline top-two session score gap ({labels[0]} and {labels[1]}): {gap:.4f}.", reference)
    return tuple(claims)


def group_leader_claims(snapshot: DataExplanationReportingInput) -> tuple[ReportClaim, ...]:
    offered = {ref.identity(): ref for ref in snapshot.available_evidence}
    criteria = {criterion.id: criterion.name for criterion in snapshot.criteria}
    claims = []
    for entry in snapshot.groups:
        calculation = entry.calculation
        if calculation is None:
            continue
        weights = calculation.metadata.applied_criterion_weights
        ranked = calculation.ranking.rankings if calculation.ranking is not None else ()
        rows = {row.alternative_id: row for row in ranked}
        sources = (
            (("metadata", "applied_criterion_weights"), [
                f"{criteria[key]} ({weights[key]:.4f})" for key in winner_ids(weights)
            ] if weights else [], "highest applied criterion weight"),
            (("ranking", "rankings"), [
                rows[key].alternative_name for key in winner_ids({
                    key: row.closeness_coefficient for key, row in rows.items()
                })
            ] if rows else [], "highest modeled project ranking"),
        )
        for path, labels, description in sources:
            reference = offered.get(("calculation", calculation.entity_id, path))
            if reference is not None and labels:
                suffix = " (tie)" if len(labels) > 1 else ""
                claims.append(ReportClaim(
                    claim_type="computed_result", claim_kind="fact", confidence="high",
                    statement=f"For {entry.group.name}, {description}: {', '.join(labels)}{suffix}.",
                    evidence=(reference,),
                ))
    return tuple(claims)


def constraint_claims(snapshot: DataExplanationReportingInput) -> tuple[ReportClaim, ...]:
    offered = {ref.identity(): ref for ref in snapshot.available_evidence}
    claims = []
    comparisons = {"<=": le, "<": lt, ">=": ge, ">": gt, "==": eq}
    criteria = {criterion.id: criterion for criterion in snapshot.criteria}
    for constraint in snapshot.scenario.constraints or ():
        refs = {
            key: offered.get(("constraint", constraint.id, (key,)))
            for key in ("description", "type", "verification_status", "parameter", "value", "operator", "unit", "scope")
        }
        if not all(refs[key] for key in ("description", "type", "verification_status")):
            continue
        category = "Hard requirement" if constraint.type == "hard" else "Soft preference" if constraint.type == "soft" else "Recorded constraint"
        status = (constraint.verification_status or "").strip().casefold()
        unresolved = verification_unresolved(status)
        statement = f"{category}: {constraint.description.rstrip('.')}."
        statement += (
            " Verification is unresolved." if unresolved
            else f" Recorded verification status: {status.replace('_', ' ')}."
        )
        evidence = [refs[key] for key in ("description", "type", "verification_status")]
        criterion = criteria.get(constraint.parameter)
        compare = comparisons.get(constraint.operator)
        values = []
        value_refs = []
        for alternative in snapshot.alternatives:
            value = next((item.value for item in alternative.criterion_values if item.criterion_id == constraint.parameter), None)
            reference = offered.get(("alternative", alternative.id, ("criterion_values",)))
            if value is not None and reference is not None:
                values.append(value)
                value_refs.append(reference)
        numeric_fields = ("parameter", "value", "operator", "unit", "scope")
        criterion_unit = offered.get(("criterion", constraint.parameter, ("unit",)))
        if (
            criterion is not None and compare is not None
            and constraint.scope == "individual_project"
            and constraint.unit == criterion.unit and type(constraint.value) in (int, float)
            and isfinite(constraint.value) and all(map(isfinite, values))
            and values and len(values) == len(snapshot.alternatives)
            and criterion_unit is not None
            and all(refs[key] for key in numeric_fields)
        ):
            met = sum(compare(value, constraint.value) for value in values)
            units = f" {constraint.unit}" if constraint.unit else ""
            statement += (
                f" Recorded values range from {min(values):g} to {max(values):g}{units}. "
                f"{met} of {len(values)} recorded values meet the stated threshold."
            )
            evidence.extend(refs[key] for key in numeric_fields)
            evidence.append(criterion_unit)
            evidence.extend(value_refs)
        if constraint.type == "soft":
            statement += " Use this preference when comparing options."
        claims.append(ReportClaim(
            claim_type="contextual_interpretation", claim_kind="inference", confidence="high",
            statement=statement, evidence=tuple(evidence),
        ))
    return tuple(claims)


def application_claims(snapshot: DataExplanationReportingInput) -> dict[str, tuple[ReportClaim, ...]]:
    return {
        "aggregate_results": headline_claims(snapshot),
        "stakeholder_patterns": group_leader_claims(snapshot),
        "limitations": constraint_claims(snapshot),
    }


def with_headlines(
    snapshot: DataExplanationReportingInput, report: DataExplanationReport,
) -> DataExplanationReport:
    return report.model_copy(update={
        name: section.model_copy(update={"claims": (*claims, *section.claims)})
        for name, claims in application_claims(snapshot).items()
        for section in (getattr(report, name),)
    })
