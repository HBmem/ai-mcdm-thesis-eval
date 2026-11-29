"""Generate the report's headline facts directly from its numerical snapshot."""
from src.ai.comprehension.models import EvidenceReference
from src.ai.reporting.models import DataExplanationReport, DataExplanationReportingInput, ReportClaim
from src.mcdm.diagnostics import winner_ids


def headline_claims(snapshot: DataExplanationReportingInput) -> tuple[ReportClaim, ...]:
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
        labels = ", ".join(f"{criterion_names.get(key, key)} ({key}, {weights[key]:.4f})" for key in leaders)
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
        labels = ", ".join(f"{rankings[key].alternative_name} ({key}, {scores[key]:.4f})" for key in leaders)
        reference = EvidenceReference(
            object_type="calculation", object_id=calculation.entity_id, field_path=("ranking", "rankings"),
        )
        record(f"Highest-scoring session alternatives: {labels}.", reference)
        if len(scores) >= 2:
            first, second = sorted(scores, key=lambda key: (-scores[key], key))[:2]
            gap = 0.0 if len(leaders) > 1 else scores[first] - scores[second]
            record(f"Baseline top-two session score gap ({first} and {second}): {gap:.4f}.", reference)
    return tuple(claims)


def with_headlines(
    snapshot: DataExplanationReportingInput, report: DataExplanationReport,
) -> DataExplanationReport:
    section = report.aggregate_results
    return report.model_copy(update={
        "aggregate_results": section.model_copy(update={"claims": (*headline_claims(snapshot), *section.claims)}),
    })
