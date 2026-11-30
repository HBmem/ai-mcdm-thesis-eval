from dataclasses import dataclass
from typing import Literal

from src.ai.comprehension.context import (
    EvidenceResolutionError,
)
from src.ai.comprehension.models import (
    DiagnosticKind,
    EvidenceReference,
    ValidationIssue,
)
from src.ai.reporting.context import (
    resolve_reporting_evidence,
)
from src.ai.reporting.models import (
    DataExplanationReport,
    DataExplanationReportingInput,
    ReportClaim,
    ReportSection,
)
from src.ai.models.analysis import ClaimKind
from src.ai.reporting.headlines import application_claims, headline_claims
from src.ai.stakeholder_language import prose_problem


REPORT_CLAIM_KINDS: dict[str, tuple[ClaimKind, ...]] = {
    "computed_result": ("fact",),
    "descriptive_comparison": ("inference",),
    "contextual_interpretation": ("fact", "inference", "hypothesis"),
    "evidence_gap": ("evidence_gap",),
}


ReportSectionName = Literal[
    "executive_summary",
    "decision_context",
    "aggregate_results",
    "stakeholder_patterns",
    "methodology",
    "limitations",
    "agreement",
    "influence",
    "robustness",
]
DiagnosticSectionName = Literal[
    "agreement",
    "influence",
    "robustness",
]


_OPTIONAL_SECTION_KINDS: dict[
    DiagnosticSectionName,
    frozenset[DiagnosticKind],
] = {
    "agreement": frozenset({"agreement"}),
    "influence": frozenset({"influence"}),
    "robustness": frozenset({
        "robustness",
        "sensitivity",
    }),
}


def _completed_diagnostic_ids(
    reporting_input: DataExplanationReportingInput,
    section_name: DiagnosticSectionName,
) -> set[str]:
    allowed_kinds = _OPTIONAL_SECTION_KINDS[
        section_name
    ]

    return {
        diagnostic.diagnostic_id
        for diagnostic in reporting_input.diagnostics
        if (
            diagnostic.status == "completed"
            and diagnostic.kind in allowed_kinds
        )
    }


def required_diagnostic_sections(reporting_input: DataExplanationReportingInput) -> dict[str, bool]:
    return {
        section_name: bool(_completed_diagnostic_ids(reporting_input, section_name))
        for section_name in _OPTIONAL_SECTION_KINDS
    }


def eligible_diagnostic_reference_ids(
    reporting_input: DataExplanationReportingInput,
    offered: dict[str, EvidenceReference],
) -> dict[str, tuple[str, ...]]:
    eligible = {}
    for section in _OPTIONAL_SECTION_KINDS:
        diagnostic_ids = _completed_diagnostic_ids(reporting_input, section)
        eligible[section] = tuple(
            evidence_id for evidence_id, reference in offered.items()
            if reference.object_type == "diagnostic"
            and reference.object_id in diagnostic_ids
            and reference.field_path[:1] == ("result",)
        )
    return eligible


@dataclass(frozen=True, slots=True)
class ReportClaimCandidate:
    section: ReportSectionName
    claim_index: int
    claim: ReportClaim

    @property
    def response_path(
        self,
    ) -> tuple[str | int, ...]:
        return (
            self.section,
            "claims",
            self.claim_index,
        )


@dataclass(frozen=True, slots=True)
class ReportValidationResult:
    claims: tuple[ReportClaimCandidate, ...]
    issues: tuple[ValidationIssue, ...]

    @property
    def valid(self) -> bool:
        return not self.issues


def extract_report_claims(
    report: DataExplanationReport,
) -> tuple[ReportClaimCandidate, ...]:
    section_names: tuple[ReportSectionName, ...] = (
        "executive_summary",
        "decision_context",
        "aggregate_results",
        "stakeholder_patterns",
        "methodology",
        "limitations",
        "agreement",
        "influence",
        "robustness",
    )

    candidates: list[ReportClaimCandidate] = []

    for section_name in section_names:
        section: ReportSection | None = getattr(
            report,
            section_name,
        )

        if section is None:
            continue

        for index, claim in enumerate(section.claims):
            candidates.append(
                ReportClaimCandidate(
                    section=section_name,
                    claim_index=index,
                    claim=claim,
                )
            )

    return tuple(candidates)


def validate_report_response(
    *,
    reporting_input: DataExplanationReportingInput,
    report: DataExplanationReport,
    require_claim_labels: bool = True,
    require_primary_diagnostic: bool = False,
    require_headlines: bool = False,
    stakeholder_prose: bool = False,
) -> ReportValidationResult:
    claims = extract_report_claims(report)
    issues: list[ValidationIssue] = []
    owned = (
        application_claims(reporting_input) if stakeholder_prose and require_headlines
        else {"aggregate_results": headline_claims(reporting_input, stakeholder_names=False)}
        if require_headlines else {}
    )
    for section, expected in owned.items():
        if getattr(report, section).claims[:len(expected)] != expected:
            issues.append(ValidationIssue(
                code="headline_facts_mismatch",
                message="Application-owned headline claims must exactly match the saved calculation.",
                response_path=(section, "claims"),
            ))
    if stakeholder_prose:
        for section in dict.fromkeys(candidate.section for candidate in claims):
            content = getattr(report, section)
            problem = prose_problem(reporting_input, (content.heading,)) if content is not None else None
            if problem:
                code, message = problem
                issues.append(ValidationIssue(code=code, message=message, response_path=(section, "heading")))

    available_evidence = {
        reference.identity()
        for reference
        in reporting_input.available_evidence
    }

    known_finding_ids = {
        finding.finding_id
        for finding
        in reporting_input.comprehension_findings
    }

    for candidate in claims:
        claim = candidate.claim
        if stakeholder_prose and candidate.claim_index >= len(owned.get(candidate.section, ())):
            problem = prose_problem(reporting_input, (
                claim.statement, claim.verification_needed or "", *claim.assumptions, *claim.caveats,
                *(item.detail for item in claim.uncertainties),
            ), report=True)
            if problem:
                code, message = problem
                issues.append(ValidationIssue(code=code, message=message, response_path=candidate.response_path))
        label_error = claim.label_error(
            REPORT_CLAIM_KINDS[claim.claim_type], required=require_claim_labels,
        )
        if label_error:
            issues.append(ValidationIssue(
                code="invalid_claim_label",
                message=label_error,
                response_path=candidate.response_path,
            ))
        if claim.claim_kind == "hypothesis" and (
            candidate.section != "limitations"
            or not (claim.verification_needed or "").strip()
        ):
            issues.append(ValidationIssue(
                code="invalid_report_hypothesis",
                message="Report hypotheses belong in limitations and require a verification step.",
                response_path=candidate.response_path,
            ))
        elif claim.claim_kind != "hypothesis" and claim.verification_needed is not None:
            issues.append(ValidationIssue(
                code="unexpected_verification_step",
                message="Use verification_needed only for a hypothesis.",
                response_path=(*candidate.response_path, "verification_needed"),
            ))
        for evidence_index, reference in enumerate(
            candidate.claim.evidence
        ):
            evidence_path = (
                *candidate.response_path,
                "evidence",
                evidence_index,
            )

            if (
                reference.identity()
                not in available_evidence
            ):
                issues.append(
                    ValidationIssue(
                        code="report_evidence_not_offered",
                        message=(
                            "The report claim cited evidence "
                            "that was not supplied."
                        ),
                        response_path=evidence_path,
                    )
                )
                continue

            try:
                resolve_reporting_evidence(
                    reporting_input,
                    reference,
                )
            except EvidenceResolutionError:
                issues.append(
                    ValidationIssue(
                        code=(
                            "unresolvable_report_evidence"
                        ),
                        message=(
                            "The report claim cited evidence "
                            "that does not resolve against "
                            "the reporting input."
                        ),
                        response_path=evidence_path,
                    )
                )

        for finding_index, finding_id in enumerate(
            candidate.claim.source_finding_ids
        ):
            if finding_id not in known_finding_ids:
                issues.append(
                    ValidationIssue(
                        code="unknown_source_finding",
                        message=(
                            "The report claim references an "
                            "unknown DCL finding."
                        ),
                        response_path=(
                            *candidate.response_path,
                            "source_finding_ids",
                            finding_index,
                        ),
                    )
                )

    claims_by_section = {
        section_name: tuple(
            candidate
            for candidate in claims
            if candidate.section == section_name
        )
        for section_name in _OPTIONAL_SECTION_KINDS
    }

    for section_name in _OPTIONAL_SECTION_KINDS:
        section = getattr(report, section_name)

        diagnostic_ids = _completed_diagnostic_ids(
            reporting_input,
            section_name,
        )
        if require_primary_diagnostic:
            diagnostic_ids &= {
                reference.object_id for reference in reporting_input.available_evidence
                if reference.object_type == "diagnostic" and reference.field_path[:1] == ("result",)
            }

        if section is None:
            if diagnostic_ids:
                issues.append(
                    ValidationIssue(
                        code="missing_diagnostic_section",
                        message=(
                            "A completed diagnostic is "
                            "available, but its report section "
                            "was omitted."
                        ),
                        response_path=(section_name,),
                    )
                )

            continue

        if not diagnostic_ids:
            issues.append(
                ValidationIssue(
                    code="unsupported_diagnostic_section",
                    message=(
                        "The report includes an analytical "
                        "section without an applicable "
                        "completed diagnostic."
                    ),
                    response_path=(section_name,),
                )
            )
            continue

        for candidate in claims_by_section[
            section_name
        ]:
            if require_primary_diagnostic:
                evidence = candidate.claim.evidence[:1]
                if (
                    candidate.claim.claim_type == "evidence_gap"
                    or not evidence
                    or evidence[0].object_type != "diagnostic"
                    or evidence[0].object_id not in diagnostic_ids
                    or evidence[0].field_path[:1] != ("result",)
                ):
                    issues.append(ValidationIssue(
                        code="invalid_primary_diagnostic",
                        message="Cite an eligible completed diagnostic result first. Put standalone evidence gaps in limitations.",
                        response_path=(*candidate.response_path, "evidence"),
                    ))
                continue
            cited_diagnostic_ids = {
                reference.object_id
                for reference in candidate.claim.evidence
                if reference.object_type == "diagnostic"
            }

            if cited_diagnostic_ids.isdisjoint(
                diagnostic_ids
            ):
                issues.append(
                    ValidationIssue(
                        code=(
                            "diagnostic_claim_without_"
                            "diagnostic_evidence"
                        ),
                        message=(
                            "A diagnostic-section claim must "
                            "cite an applicable completed "
                            "diagnostic."
                        ),
                        response_path=(
                            *candidate.response_path,
                            "evidence",
                        ),
                    )
                )

    return ReportValidationResult(
        claims=claims,
        issues=tuple(issues),
    )


def reduce_invalid_report(
    snapshot: DataExplanationReportingInput,
    report: DataExplanationReport,
    issues: tuple[ValidationIssue, ...],
) -> DataExplanationReport | None:
    """On the last attempt, omit rejected prose without relaxing evidence checks."""
    rejected = {}
    headings = set()
    sections = {candidate.section for candidate in extract_report_claims(report)}
    for issue in issues:
        path = issue.response_path
        if len(path) < 2 or path[0] not in sections:
            return None
        section = path[0]
        if path[1:] == ("heading",):
            headings.add(section)
        elif len(path) >= 3 and path[1] == "claims" and isinstance(path[2], int):
            rejected.setdefault(section, set()).add(path[2])
        else:
            return None

    updates = {}
    for name in rejected.keys() | headings | {"limitations"}:
        section = getattr(report, name)
        kept = tuple(claim for index, claim in enumerate(section.claims) if index not in rejected.get(name, ()))
        if not kept and name in _OPTIONAL_SECTION_KINDS:
            diagnostic_ids = _completed_diagnostic_ids(snapshot, name)
            reference = next((
                ref for ref in snapshot.available_evidence
                if ref.object_type == "diagnostic" and ref.object_id in diagnostic_ids
                and ref.field_path == ("result",)
            ), None)
            if reference is None:
                return None
            kept = (ReportClaim(
                statement="A completed diagnostic is available in the evidence. Its interpretation was omitted after validation.",
                claim_type="computed_result", claim_kind="fact", confidence="high",
                evidence=(reference,),
            ),)
        if not kept or name == "limitations":
            kept += (ReportClaim(
                statement=(
                    "This report is abbreviated. Some generated claims were omitted after validation."
                    if name == "limitations" else
                    "The generated interpretation for this section was omitted after validation."
                ),
                claim_type="evidence_gap", claim_kind="evidence_gap", confidence="high", evidence=(),
            ),)
        updates[name] = section.model_copy(update={
            "claims": kept,
            "heading": name.replace("_", " ").title() if name in headings else section.heading,
        })
    candidate = report.model_copy(update=updates)
    if validate_report_response(
        reporting_input=snapshot, report=candidate, require_primary_diagnostic=True, stakeholder_prose=True,
    ).valid:
        return candidate
    return None
