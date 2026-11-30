from src.ai.advisory.models import (
    PolicyDecisionAdvisoryInput,
    AdvisoryResponse,
    PolicyDecisionAdvisoryResponseV2,
)
import re
from src.ai.comprehension.context import EvidenceResolutionError
from src.ai.comprehension.models import ValidationIssue
from src.ai.reporting.context import resolve_reporting_evidence
from src.ai.advisory.cases import CRITERION_REMOVAL_METHOD, evaluated_case_catalog, evidence_matches_case, stakeholder_case_catalog
from src.ai.stakeholder_language import display_names, prose_problem


ADVISORY_IMPROVEMENT_KINDS = ("fact", "inference", "evidence_gap")
ADVISORY_CONFIGURATION_KINDS = {"evaluated": ("fact",), "proposed": ("hypothesis",)}


def validate_policy_decision_advisory_response(
    *,
    advisory_input: PolicyDecisionAdvisoryInput,
    response: AdvisoryResponse,
    require_claim_labels: bool = True,
    require_verified_cases: bool = False,
) -> tuple[ValidationIssue, ...]:
    snapshot = advisory_input.evidence_snapshot
    offered = {ref.identity() for ref in snapshot.available_evidence}
    diagnostics = {item.diagnostic_id: item for item in snapshot.diagnostics}
    diagnostic_entities = {key: diagnostic.entity_ids for key, diagnostic in diagnostics.items()}
    stakeholder = isinstance(response, PolicyDecisionAdvisoryResponseV2)
    case_catalog = stakeholder_case_catalog if stakeholder else evaluated_case_catalog
    catalog = (
        {case.identity: case for case in case_catalog(advisory_input).values()}
        if require_verified_cases or stakeholder else {}
    )
    issues: list[ValidationIssue] = []

    def check_prose(fields: tuple[str, ...], path: tuple[str | int, ...]) -> None:
        problem = prose_problem(snapshot, fields)
        if problem:
            code, message = problem
            issues.append(ValidationIssue(code=code, message=message, response_path=path))

    def check_citations(evidence, path: tuple[str | int, ...]) -> None:
        seen = set()
        for index, ref in enumerate(evidence):
            ref_path = (*path, index)
            identity = ref.identity()
            if require_verified_cases and identity in seen:
                issues.append(ValidationIssue(
                    code="duplicate_advisory_evidence",
                    message="Canonical advisory citations must be unique within each item.",
                    response_path=ref_path,
                ))
            seen.add(identity)
            if identity not in offered:
                issues.append(ValidationIssue(
                    code="unoffered_advisory_evidence",
                    message="Evidence reference was not offered.",
                    response_path=ref_path,
                ))
                continue

            try:
                resolve_reporting_evidence(snapshot, ref)
            except EvidenceResolutionError:
                issues.append(ValidationIssue(
                    code="unresolvable_advisory_evidence",
                    message="Evidence reference could not be resolved.",
                    response_path=ref_path,
                ))

    if stakeholder:
        proposals = set()
        action_count = 0
        for index, item in enumerate(response.policy_improvements):
            path = ("policy_improvements", index)
            fields = (item.proposal, item.decision_relevance, item.tradeoff_or_prerequisite, item.evaluation_needed)
            proposal = " ".join(re.findall(r"\w+", item.proposal.casefold()))
            label_error = item.label_error(("hypothesis",), required=True)
            if label_error or not proposal or not all(field.strip() for field in fields) or proposal in proposals:
                issues.append(ValidationIssue(
                    code="invalid_policy_improvement",
                    message=label_error or "Supply a distinct concrete policy proposal, relevance, prerequisite, and evaluation.",
                    response_path=path,
                ))
            if proposal not in proposals and item.category != "candidate_criterion":
                action_count += 1
            proposals.add(proposal)
            if item.category != "candidate_criterion" and re.match(
                r"\s*(?:rerun|recalculate|run (?:a |the )?(?:sensitivity|experiment)|reweight|perturb|change (?:the )?weights)\b",
                item.proposal, re.IGNORECASE,
            ):
                issues.append(ValidationIssue(
                    code="experiment_in_policy_section",
                    message="Use this section for interventions or project alternatives. Put model experiments in evaluation improvements.",
                    response_path=path,
                ))
            check_prose(fields, path)
            check_citations(item.evidence, (*path, "evidence"))
        gap = response.policy_options_gap
        if (action_count < 2 and not (gap or "").strip()) or (action_count >= 2 and gap is not None):
            issues.append(ValidationIssue(
                code="invalid_policy_options_gap",
                message="Explain why fewer than two distinct actions or alternatives are supported, or return null when there are two.",
                response_path=("policy_options_gap",),
            ))
        if gap is not None:
            check_prose((gap,), ("policy_options_gap",))

    improvements = response.evaluation_improvements if stakeholder else response.improvements
    for index, improvement in enumerate(improvements):
        path = ("evaluation_improvements" if stakeholder else "improvements", index)
        label_error = improvement.label_error(
            ADVISORY_IMPROVEMENT_KINDS, required=require_claim_labels,
        )
        if label_error:
            issues.append(ValidationIssue(
                code="invalid_claim_label",
                message=label_error,
                response_path=path,
            ))
        check_citations(improvement.evidence, (*path, "evidence"))
        if stakeholder:
            check_prose((
                improvement.issue, improvement.proposed_modification, improvement.expected_analytical_benefit,
                *improvement.tradeoffs_or_limitations, *improvement.further_evidence_needed, *improvement.approvals_needed,
            ), path)

    alternatives = response.technical_appendix if stakeholder else response.conditional_alternatives
    seen_cases = set()
    for index, alternative in enumerate(alternatives):
        base_path = ("technical_appendix" if stakeholder else "conditional_alternatives", index)
        diagnostic_path = (*base_path, "diagnostic_id")
        check_citations(alternative.evidence, (*base_path, "evidence"))
        label_error = alternative.label_error(
            ADVISORY_CONFIGURATION_KINDS[alternative.status],
            required=require_claim_labels,
        )
        if label_error:
            issues.append(ValidationIssue(
                code="invalid_claim_label",
                message=label_error,
                response_path=base_path,
            ))

        if alternative.status != "evaluated":
            if (require_claim_labels or alternative.claim_kind is not None) and (
                not alternative.question_to_evaluate.strip() or not alternative.evaluation_needed.strip()
            ):
                issues.append(ValidationIssue(
                    code="invalid_advisory_hypothesis",
                    message="Proposals require a testable question and an evaluation step.",
                    response_path=base_path,
                ))
            continue

        if require_verified_cases or stakeholder:
            key = (alternative.diagnostic_id, alternative.entity_id, alternative.removed_criterion_id)
            if stakeholder and key in seen_cases:
                issues.append(ValidationIssue(
                    code="duplicate_advisory_case", message="Select each appendix case at most once.", response_path=base_path,
                ))
            seen_cases.add(key)
            case = catalog.get(key)
            if case is None:
                issues.append(ValidationIssue(
                    code="ineligible_advisory_case",
                    message="Select a case from the completed criterion-removal catalog.",
                    response_path=base_path,
                ))
                continue
            supplementary = alternative.evidence[1:]
            names = display_names(snapshot) if stakeholder else None
            if alternative != case.materialize(supplementary, names=names):
                issues.append(ValidationIssue(
                    code="advisory_case_binding_mismatch",
                    message="Evaluated fields and the primary citation must match the recorded case.",
                    response_path=base_path,
                ))
            for offset, ref in enumerate(supplementary, start=1):
                if ref == case.reference or not evidence_matches_case(ref, alternative.entity_id, diagnostic_entities):
                    issues.append(ValidationIssue(
                        code="advisory_evidence_scope_mismatch",
                        message="Use supplementary evidence scoped to the selected entity or shared scenario context.",
                        response_path=(*base_path, "evidence", offset),
                    ))
            continue

        diagnostic = diagnostics.get(alternative.diagnostic_id)
        if diagnostic is None:
            issues.append(ValidationIssue(
                code="advisory_diagnostic_not_found",
                message="Diagnostic was not found in the evidence snapshot.",
                response_path=diagnostic_path,
            ))
            continue

        if not any(
            ref.object_type == "diagnostic"
            and ref.object_id == alternative.diagnostic_id
            and ref.field_path == ("result",)
            for ref in alternative.evidence
        ):
            issues.append(ValidationIssue(
                code="advisory_result_citation_missing",
                message="Evaluated configuration must cite the diagnostic result.",
                response_path=(*base_path, "evidence"),
            ))

        guards_passed = True
        if diagnostic.status != "completed":
            issues.append(ValidationIssue(
                code="advisory_diagnostic_not_completed",
                message="Selected diagnostic is not completed.",
                response_path=diagnostic_path,
            ))
            guards_passed = False

        if diagnostic.method != CRITERION_REMOVAL_METHOD:
            issues.append(ValidationIssue(
                code="unsupported_advisory_diagnostic_method",
                message="Diagnostic method is not supported for evaluated configurations.",
                response_path=diagnostic_path,
            ))
            guards_passed = False

        if alternative.entity_id not in diagnostic.entity_ids:
            issues.append(ValidationIssue(
                code="advisory_entity_not_in_diagnostic",
                message="Selected entity is not part of the diagnostic.",
                response_path=(*base_path, "entity_id"),
            ))
            guards_passed = False

        if not guards_passed:
            continue

        result = diagnostic.result
        if not isinstance(result, dict) or not isinstance(result.get("cases"), list):
            issues.append(ValidationIssue(
                code="invalid_advisory_diagnostic_result",
                message="Diagnostic result does not contain a valid cases list.",
                response_path=diagnostic_path,
            ))
            continue

        cases = result["cases"]
        if not all(isinstance(case, dict) for case in cases):
            issues.append(ValidationIssue(
                code="invalid_advisory_diagnostic_result",
                message="Diagnostic result contains an invalid case.",
                response_path=diagnostic_path,
            ))
            continue

        matching_cases = [
            case for case in cases
            if case.get("removed_criterion_id") == alternative.removed_criterion_id
        ]
        criterion_path = (*base_path, "removed_criterion_id")

        if not matching_cases:
            issues.append(ValidationIssue(
                code="advisory_case_not_found",
                message="Selected criterion-removal case was not found.",
                response_path=criterion_path,
            ))
            continue

        if len(matching_cases) != 1:
            issues.append(ValidationIssue(
                code="advisory_case_not_unique",
                message="Selected criterion-removal case is not unique.",
                response_path=criterion_path,
            ))
            continue

        case = matching_cases[0]
        if case.get("status") != "completed":
            issues.append(ValidationIssue(
                code="advisory_case_not_completed",
                message="Selected criterion-removal case is not completed.",
                response_path=criterion_path,
            ))
            continue

        winner_ids = case.get("winner_ids")
        if not isinstance(winner_ids, list) or not all(
            isinstance(winner_id, str) for winner_id in winner_ids
        ):
            issues.append(ValidationIssue(
                code="invalid_advisory_case_winners",
                message="Selected diagnostic case has invalid winner IDs.",
                response_path=criterion_path,
            ))
            continue

        observed = alternative.observed_winner_ids
        if (
            len(observed) != len(set(observed))
            or set(observed) != set(winner_ids)
        ):
            issues.append(ValidationIssue(
                code="advisory_winners_mismatch",
                message="Observed winner IDs do not match the selected diagnostic case.",
                response_path=(*base_path, "observed_winner_ids"),
            ))

    return tuple(issues)
