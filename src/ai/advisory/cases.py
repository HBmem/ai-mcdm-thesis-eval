"""Catalog and materialization of application-owned advisory outcomes."""
from collections import Counter
from dataclasses import dataclass

from src.ai.advisory.models import EvaluatedConfiguration, PolicyDecisionAdvisoryInput
from src.ai.comprehension.context import EvidenceResolutionError
from src.ai.comprehension.models import EvidenceReference
from src.ai.reporting.context import resolve_reporting_evidence


CRITERION_REMOVAL_METHOD = "one_at_a_time_ranking_criterion_removal_v1"


@dataclass(frozen=True)
class EvaluatedCase:
    reference: EvidenceReference
    entity_id: str
    removed_criterion_id: str
    winner_ids: tuple[str, ...]
    limitations: tuple[str, ...]
    winner_changed: bool = False

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.reference.object_id, self.entity_id, self.removed_criterion_id)

    def materialize(
        self, supplementary: tuple[EvidenceReference, ...] = (), *,
        names: dict[str, str] | None = None,
    ) -> EvaluatedConfiguration:
        winners = ", ".join(self.winner_ids)
        label = "Recorded winner IDs (tied)" if len(self.winner_ids) > 1 else "Recorded winner ID"
        configuration = f"Remove criterion {self.removed_criterion_id} from the ranking for {self.entity_id}."
        consequence = f"{label} for this completed criterion-removal case: {winners}."
        if names is not None:
            winners = ", ".join(names[key] for key in self.winner_ids)
            configuration = f"Omit {names[self.removed_criterion_id]} from the ranking for {names[self.entity_id]}."
            consequence = f"The recalculated leaders tied: {winners}." if len(self.winner_ids) > 1 else f"{winners} ranked first in this recalculation."
        return EvaluatedConfiguration(
            status="evaluated", claim_kind="fact", confidence="high",
            configuration=configuration,
            observed_consequence=consequence,
            diagnostic_id=self.reference.object_id,
            entity_id=self.entity_id,
            removed_criterion_id=self.removed_criterion_id,
            observed_winner_ids=self.winner_ids,
            evidence=(self.reference, *supplementary),
            limitations=(*self.limitations, "This outcome applies only to the selected single-criterion removal case."),
        )


def evaluated_case_catalog(advisory_input: PolicyDecisionAdvisoryInput) -> dict[str, EvaluatedCase]:
    snapshot = advisory_input.evidence_snapshot
    offered = {ref.identity(): ref for ref in snapshot.available_evidence}
    criteria = {criterion.id for criterion in snapshot.criteria}
    alternatives = {alternative.id for alternative in snapshot.alternatives}
    entities = {group.group.id for group in snapshot.groups}
    if snapshot.session_calculation is not None:
        entities.add(snapshot.session_calculation.entity_id)
    catalog = []
    for diagnostic in snapshot.diagnostics:
        if (
            diagnostic.status != "completed"
            or diagnostic.method != CRITERION_REMOVAL_METHOD
            or len(diagnostic.entity_ids) != 1
            or diagnostic.entity_ids[0] not in entities
        ):
            continue
        reference = offered.get(("diagnostic", diagnostic.diagnostic_id, ("result",)))
        if reference is None:
            continue
        try:
            result = resolve_reporting_evidence(snapshot, reference)
        except EvidenceResolutionError:
            continue
        if not isinstance(result, dict) or not isinstance(result.get("cases"), list):
            continue
        entity_id = diagnostic.entity_ids[0]
        recorded_entity = result.get("group_id") or result.get("session_id")
        if recorded_entity is not None and recorded_entity != entity_id:
            continue
        cases = result["cases"]
        if not all(isinstance(case, dict) for case in cases):
            continue
        counts = Counter(
            case["removed_criterion_id"] for case in cases
            if isinstance(case.get("removed_criterion_id"), str)
        )
        for case in cases:
            criterion = case.get("removed_criterion_id")
            winners = case.get("winner_ids")
            if (
                case.get("status") != "completed"
                or not isinstance(criterion, str) or criterion not in criteria or counts[criterion] != 1
                or not isinstance(winners, list) or not winners
                or not all(isinstance(key, str) and key in alternatives for key in winners)
                or len(winners) != len(set(winners))
            ):
                continue
            baseline = result.get("baseline_winner_ids")
            changed = (
                isinstance(baseline, list) and bool(baseline)
                and all(isinstance(key, str) and key in alternatives for key in baseline)
                and set(winners) != set(baseline)
            )
            catalog.append(EvaluatedCase(
                reference, entity_id, criterion, tuple(winners), diagnostic.limitations, changed,
            ))
    return {
        f"CASE{index}": case
        for index, case in enumerate(sorted(catalog, key=lambda item: item.identity), 1)
    }


def stakeholder_case_catalog(advisory_input: PolicyDecisionAdvisoryInput) -> dict[str, EvaluatedCase]:
    changed = [(key, case) for key, case in evaluated_case_catalog(advisory_input).items() if case.winner_changed]
    return dict(changed[:3])


def evidence_matches_case(
    reference: EvidenceReference, entity_id: str, diagnostic_entities: dict[str, tuple[str, ...]],
) -> bool:
    if reference.object_type in {"group", "calculation"}:
        return reference.object_id == entity_id
    if reference.object_type == "diagnostic":
        return diagnostic_entities.get(reference.object_id) == (entity_id,)
    return True  # Scenario, criteria, alternatives, and processing are shared context.
