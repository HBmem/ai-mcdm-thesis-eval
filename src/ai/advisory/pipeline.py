from dataclasses import dataclass
from datetime import datetime, timezone
import math
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from src.ai.advisory.models import (
    PolicyDecisionAdvisoryInput,
    PolicyDecisionAdvisoryResponse,
)
from src.ai.advisory.progress import (
    AdvisoryCallProgress,
    AdvisoryProgressCallback,
)
from src.ai.advisory.prompts import (
    POLICY_DECISION_ADVISORY_PROMPT_VERSION,
    build_policy_decision_advisory_messages,
)
from src.ai.advisory.records import (
    AdvisoryCallError,
    AdvisoryCallRecord,
    AdvisoryRequestMetadata,
    PolicyDecisionAdvisoryArtifact,
    validate_advisory_request_binding,
)
from src.ai.advisory.validation import (
    ADVISORY_CONFIGURATION_KINDS,
    ADVISORY_IMPROVEMENT_KINDS,
    validate_policy_decision_advisory_response,
)
from src.ai.backend import BackendCallError, StructuredAIBackend
from src.ai.advisory.wire import AdvisoryRepair, AdvisoryWire
from src.ai.models.analysis import ValidationIssue
from src.ai.reporting.context import validate_reporting_available_evidence
from src.ai.retry import choose_retry_delay


@dataclass(frozen=True, slots=True)
class AdvisoryOutcome:
    calls: tuple[AdvisoryCallRecord, ...]

    @property
    def succeeded(self) -> bool:
        return self.calls[-1].status == "completed"

    def __post_init__(self) -> None:
        if not self.calls:
            raise ValueError(
                "An advisory outcome requires at least one call record."
            )

        first_request = self.calls[0].request
        if any(call.request != first_request for call in self.calls):
            raise ValueError("An advisory outcome cannot mix requests.")

        expected_attempts = list(range(1, len(self.calls) + 1))
        actual_attempts = [call.attempt for call in self.calls]
        if actual_attempts != expected_attempts:
            raise ValueError("Advisory call attempts must be consecutive.")

        for call in self.calls[:-1]:
            if call.status != "failed" or call.retry is None:
                raise ValueError(
                    "Every nonfinal advisory call must be a failed "
                    "attempt with a scheduled retry."
                )

        earlier_failed_drafts = set()
        for call in self.calls:
            if call.attempt_mode == "item_repair" and call.repair_source_call_id not in earlier_failed_drafts:
                raise ValueError("An item repair must reference an earlier failed full draft.")
            if call.attempt_mode == "full" and call.status == "failed":
                earlier_failed_drafts.add(call.call_id)

        if self.calls[-1].retry is not None:
            raise ValueError(
                "The final advisory call cannot have a pending retry."
            )


def run_policy_decision_advisory(
    *,
    backend: StructuredAIBackend,
    request: AdvisoryRequestMetadata,
    input_snapshot: PolicyDecisionAdvisoryInput,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_wait_seconds: float,
    on_progress: AdvisoryProgressCallback | None = None,
) -> AdvisoryOutcome:
    def emit(event: AdvisoryCallProgress) -> None:
        if on_progress is not None:
            on_progress(event)

    if max_retries < 0:
        raise ValueError("Retries must be >= 0.")

    if (
        not math.isfinite(retry_base_seconds)
        or retry_base_seconds <= 0
    ):
        raise ValueError("Retry base seconds must be positive and finite.")

    if (
        not math.isfinite(retry_max_wait_seconds)
        or retry_max_wait_seconds <= 0
    ):
        raise ValueError("Retry maximum wait must be positive and finite.")

    validate_advisory_request_binding(request, input_snapshot)

    if request.prompt_version != POLICY_DECISION_ADVISORY_PROMPT_VERSION:
        raise ValueError(
            "Request prompt version does not match "
            "the active advisory prompt."
        )

    input_issues = validate_reporting_available_evidence(
        input_snapshot.evidence_snapshot
    )
    if input_issues:
        now = datetime.now(timezone.utc)
        call = AdvisoryCallRecord(
            call_id=uuid4().hex,
            request=request,
            attempt=1,
            input_snapshot=input_snapshot,
            messages=(),
            status="failed",
            started_at=now,
            completed_at=now,
            error=AdvisoryCallError(
                phase="input",
                code="invalid_advisory_evidence",
                message=(
                    "Advisory input contains unresolvable "
                    "evidence references."
                ),
                issues=input_issues,
            ),
        )
        return AdvisoryOutcome(calls=(call,))

    wire = AdvisoryWire(
        snapshot=input_snapshot, references=input_snapshot.evidence_snapshot.available_evidence,
        build_messages=lambda payload, short: build_policy_decision_advisory_messages(input_snapshot, payload, short),
        model=PolicyDecisionAdvisoryResponse,
        claim_rules={
            "ImprovementProposal": {"improvement": ADVISORY_IMPROVEMENT_KINDS},
            "EvaluatedConfiguration": {"evaluated": ADVISORY_CONFIGURATION_KINDS["evaluated"]},
            "ProposedConfiguration": {"proposed": ADVISORY_CONFIGURATION_KINDS["proposed"]},
        },
    )

    calls: list[AdvisoryCallRecord] = []
    pending: AdvisoryRepair | None = None

    for attempt in range(1, max_retries + 2):
        messages, full_contract = wire.attempt()
        contract = full_contract
        if pending is not None:
            messages, contract = pending.attempt(input_snapshot, full_contract)
            if wire.feedback is not None:
                messages = (*messages, wire.feedback)
        audit = {
            "provider_schema_hash": contract.fingerprint, "projection_tier": wire.tier,
            "attempt_mode": "item_repair" if pending is not None else "full",
            "repair_source_call_id": pending.source_call_id if pending else None,
            "repair_targets": pending.targets if pending else (),
        }
        call_id = uuid4().hex
        emit(AdvisoryCallProgress(
            stage=request.stage,
            attempt=attempt,
            max_attempts=max_retries + 1,
            state="request_started",
        ))
        started_at = datetime.now(timezone.utc)

        try:
            generation = backend.generate_structured(
                messages=tuple(message.model_dump() for message in messages),
                response_model=PolicyDecisionAdvisoryResponse,
                contract=contract,
            )
        except BackendCallError as error:
            can_retry = error.retryable and attempt <= max_retries
            retry = (
                choose_retry_delay(
                    attempt=attempt,
                    provider_details=error.provider_details,
                    base_seconds=retry_base_seconds,
                    max_wait_seconds=retry_max_wait_seconds,
                )
                if can_retry
                else None
            )

            calls.append(AdvisoryCallRecord(
                call_id=call_id,
                request=request,
                attempt=attempt,
                input_snapshot=input_snapshot,
                messages=messages,
                **audit,
                normalizations=tuple(contract.normalizations),
                status="failed",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                receipt=error.receipt,
                raw_response=error.raw_text,
                parsed_response=None,
                error=AdvisoryCallError(
                    phase=error.phase,
                    code=error.code,
                    message=str(error),
                    issues=error.issues,
                    provider_details=error.provider_details,
                ),
                retry=retry,
            ))

            if retry is None:
                return AdvisoryOutcome(calls=tuple(calls))

            emit(AdvisoryCallProgress(
                stage=request.stage,
                attempt=attempt,
                max_attempts=max_retries + 1,
                state="retry_wait",
                delay_seconds=retry.delay_seconds,
                code=error.code,
                limit_source=(
                    error.provider_details.limit_source
                    if error.provider_details is not None
                    else None
                ),
            ))
            if pending is None:
                if error.phase == "schema":
                    pending = AdvisoryRepair.from_failure(error.raw_text, call_id, error.issues)
                if pending is None:
                    wire.retry_after(error)
                else:
                    wire.feedback = None
            elif error.phase != "provider":
                wire.repair(error.issues or (
                    ValidationIssue(code=error.code, message="Return complete operations for the listed targets."),
                ))
            time.sleep(retry.delay_seconds)
            continue

        issues = validate_policy_decision_advisory_response(
            advisory_input=input_snapshot,
            response=generation.value,
            require_verified_cases=True,
        )
        if issues:
            retry = (
                choose_retry_delay(
                    attempt=attempt,
                    provider_details=None,
                    base_seconds=retry_base_seconds,
                    max_wait_seconds=retry_max_wait_seconds,
                )
                if attempt <= max_retries
                else None
            )

            calls.append(AdvisoryCallRecord(
                call_id=call_id,
                request=request,
                attempt=attempt,
                input_snapshot=input_snapshot,
                messages=messages,
                **audit,
                normalizations=tuple(contract.normalizations),
                status="failed",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                receipt=generation.receipt,
                raw_response=generation.raw_text,
                parsed_response=None,
                error=AdvisoryCallError(
                    phase="validation",
                    code="invalid_advisory_response",
                    message=(
                        "The structured advisory response failed "
                        "application validation."
                    ),
                    issues=issues,
                ),
                retry=retry,
            ))

            if retry is None:
                return AdvisoryOutcome(calls=tuple(calls))

            emit(AdvisoryCallProgress(
                stage=request.stage,
                attempt=attempt,
                max_attempts=max_retries + 1,
                state="retry_wait",
                delay_seconds=retry.delay_seconds,
                code="invalid_advisory_response",
            ))
            if pending is None:
                pending = AdvisoryRepair.from_failure(generation.raw_text, call_id, issues)
                if pending is not None:
                    wire.feedback = None
            if pending is None or pending.source_call_id != call_id:
                wire.repair(issues)
            time.sleep(retry.delay_seconds)
            continue

        calls.append(AdvisoryCallRecord(
            call_id=call_id,
            request=request,
            attempt=attempt,
            input_snapshot=input_snapshot,
            messages=messages,
            **audit,
            normalizations=tuple(contract.normalizations),
            status="completed",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            receipt=generation.receipt,
            raw_response=generation.raw_text,
            parsed_response=generation.value,
        ))
        return AdvisoryOutcome(calls=tuple(calls))

    raise RuntimeError("Unreachable advisory retry state.")


def build_policy_decision_advisory_artifact(
    *,
    outcome: AdvisoryOutcome,
) -> PolicyDecisionAdvisoryArtifact:
    final_call = outcome.calls[-1]

    if final_call.status != "completed":
        raise ValueError(
            "An advisory artifact requires a completed final call."
        )

    if final_call.parsed_response is None or final_call.receipt is None:
        raise ValueError(
            "A completed advisory call must contain a response and receipt."
        )

    artifact_id = uuid5(
        NAMESPACE_URL,
        f"policy-decision-advisory-artifact:{final_call.call_id}",
    ).hex

    return PolicyDecisionAdvisoryArtifact(
        artifact_id=artifact_id,
        source_call_id=final_call.call_id,
        request=final_call.request,
        input_snapshot=final_call.input_snapshot,
        response=final_call.parsed_response,
        receipt=final_call.receipt,
    )
