from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable
import time
from typing import Generic, TypeVar
from uuid import uuid4, uuid5, NAMESPACE_URL

from src.ai.backend import BackendCallError, StructuredAIBackend, StructuredGeneration
from src.ai.comprehension.models import (
    DCL_CLAIM_KINDS,
    DCLCallError,
    DCLCallRecord,
    DCLRequestMetadata,
    DCLStageInput,
    SessionProfileArtifact,
    SessionProfileInput,
    SessionProfileResponse,
    SessionUnderstandingArtifact,
    SessionUnderstandingInput,
    SessionUnderstandingResponse,
    GroupProfileArtifact,
    GroupProfileInput,
    GroupProfileResponse,
    PromptMessage,
    StoredInterpretation,
)
from src.ai.comprehension.progress import DCLCallProgress, DCLProgressCallback
from src.ai.comprehension.prompts import (
    CLAIM_LABEL_PROMPT_VERSIONS,
    SESSION_PROFILE_PROMPT_VERSION,
    SESSION_UNDERSTANDING_PROMPT_VERSION,
    GROUP_PROFILE_PROMPT_VERSION,
    build_group_profile_messages,
    build_session_profile_messages,
    build_session_understanding_messages,
)
from src.ai.comprehension.serialization import hash_input_snapshot
from src.ai.comprehension.validation import materialize_validated_findings, validate_available_evidence, validate_response_evidence
from src.ai.models.analysis import Record
from src.ai.retry import choose_retry_delay
from src.ai.wire import StageWire


ResponseT = TypeVar("ResponseT", bound=Record)


def make_artifact_id(request_id: str) -> str:
    return uuid5(
        NAMESPACE_URL,
        f"dcl-artifact:{request_id}",
    ).hex


@dataclass(frozen=True, slots=True)
class DCLStageOutcome(Generic[ResponseT]):
    generation: StructuredGeneration[ResponseT] | None
    calls: tuple[DCLCallRecord, ...]
    findings: tuple[StoredInterpretation, ...] = ()

    @property
    def succeeded(self) -> bool:
        return self.generation is not None

    def __post_init__(self) -> None:
        if not self.calls:
            raise ValueError("A stage outcome requires at least one call record.")

        final_call = self.calls[-1]

        # Failed outcome
        if self.generation is None:
            if final_call.status != "failed":
                raise ValueError("An unsuccessful outcome must end with a failed call.")

            if self.findings:
                raise ValueError("An unsuccessful outcome cannot expose findings.")

            return

        # Successful outcome
        if final_call.status != "completed":
            raise ValueError("A successful outcome must end with a completed call.")

        if final_call.parsed_response != self.generation.value:
            raise ValueError("The completed call and stage generation must contain the same response.")

        if final_call.receipt != self.generation.receipt:
            raise ValueError("The completed call and stage generation must contain the same receipt.")

        if final_call.raw_response != self.generation.raw_text:
            raise ValueError("The completed call and stage generation must contain the same raw response.")

        parsed_response = final_call.parsed_response

        if parsed_response is None:
            raise ValueError("A successful outcome requires a parsed response.")

        # Revalidate the citations against the exact input snapshot used by the successful provider call.
        reference_validation = validate_response_evidence(
            final_call.input_snapshot,
            parsed_response,
            require_claim_labels=final_call.request.prompt_version in CLAIM_LABEL_PROMPT_VERSIONS,
        )

        if not reference_validation.valid:
            raise ValueError("A successful outcome cannot contain invalid findings.")

        # Reconstruct the canonical findings from the response. This verifies IDs, paths, drafts, validation status, completeness, and deterministic ordering.
        expected_findings = materialize_validated_findings(
            request_id=final_call.request.request_id,
            validation=reference_validation,
        )

        if not expected_findings:
            raise ValueError("A successful DCL outcome requires findings.")

        if self.findings != expected_findings:
            raise ValueError("The outcome findings must exactly match the reference-validated response findings.")


def run_dcl_stage(
    *,
    backend: StructuredAIBackend,
    request: DCLRequestMetadata,
    input_snapshot: DCLStageInput,
    build_messages: Callable[[str, bool], tuple[PromptMessage, ...]],
    response_model: type[ResponseT],
    max_retries: int,
    retry_base_seconds: float,
    retry_max_wait_seconds: float,
    on_progress: DCLProgressCallback | None = None,
) -> DCLStageOutcome[ResponseT]:
    if max_retries < 0:
        raise ValueError("Retries must be >= 0.")
    if retry_base_seconds <= 0:
        raise ValueError("Retry base seconds must be positive.")

    if retry_max_wait_seconds <= 0:
        raise ValueError("Retry maximum wait must be positive.")

    def emit(event: DCLCallProgress) -> None:
        if on_progress is not None:
            on_progress(event)

    input_issues = validate_available_evidence(
        input_snapshot
    )

    if input_issues:
        now = datetime.now(timezone.utc)

        call = DCLCallRecord(
            call_id=uuid4().hex,
            request=request,
            attempt=1,
            input_snapshot=input_snapshot,

            # No messages were sent to the provider.
            messages=(),

            status="failed",
            started_at=now,
            completed_at=now,
            receipt=None,
            raw_response=None,
            parsed_response=None,
            error=DCLCallError(
                phase="input",
                code="invalid_available_evidence",
                message=(
                    "The DCL input contains invalid "
                    "evidence references."
                ),
                issues=input_issues,
            ),
        )

        return DCLStageOutcome(
            generation=None,
            calls=(call,),
            findings=(),
        )
    
    calls: list[DCLCallRecord] = []

    wire = StageWire(
        snapshot=input_snapshot, references=input_snapshot.available_evidence,
        build_messages=build_messages, model=response_model,
        claim_rules={"InterpretationDraft": DCL_CLAIM_KINDS},
        selectors={"InterpretationDraft": "assessment"},
    )

    for attempt in range(1, max_retries + 2):
        attempt_messages, contract = wire.attempt()
        audit = {"provider_schema_hash": contract.fingerprint, "projection_tier": wire.tier}
        emit(DCLCallProgress(
            stage=request.stage,
            group_id=request.group_id,
            attempt=attempt,
            max_attempts=max_retries + 1,
            state="request_started",
        ))

        started_at = datetime.now(timezone.utc)

        try:
            generation = backend.generate_structured(
                messages=tuple(message.model_dump() for message in attempt_messages),
                response_model=response_model,
                contract=contract,
            )
        except BackendCallError as error:
            can_retry = (
                error.retryable
                and attempt <= max_retries
            )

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

            calls.append(
                DCLCallRecord(
                    call_id=uuid4().hex,
                    request=request,
                    attempt=attempt,
                    input_snapshot=input_snapshot,
                    messages=attempt_messages,
                    **audit,
                    normalizations=tuple(contract.normalizations),
                    status="failed",
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                    receipt=error.receipt,
                    raw_response=error.raw_text,
                    parsed_response=None,
                    error=DCLCallError(
                        phase=error.phase,
                        code=error.code,
                        message=str(error),
                        issues=error.issues,
                        provider_details=error.provider_details,
                    ),
                    retry=retry,
                )
            )

            if retry is None:
                return DCLStageOutcome(
                    generation=None,
                    calls=tuple(calls),
                    findings=(),
                )

            emit(DCLCallProgress(
                stage=request.stage,
                group_id=request.group_id,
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

            wire.retry_after(error)
            time.sleep(retry.delay_seconds)
            continue

        reference_validation = validate_response_evidence(
            input_snapshot,
            generation.value,
        )

        if not reference_validation.valid:
            issue_codes = {issue.code for issue in reference_validation.issues}
            if issue_codes == {"invalid_claim_label"}:
                error_phase = "validation"
                error_code = "invalid_claim_labels"
                error_message = "The structured response contains missing or invalid claim labels."
            elif "invalid_claim_label" in issue_codes:
                error_phase = "validation"
                error_code = "invalid_dcl_response"
                error_message = "The structured response contains invalid claim labels and evidence references."
            else:
                error_phase = "references"
                error_code = "invalid_evidence_references"
                error_message = "The structured response contains invalid evidence references."

            can_retry = attempt <= max_retries

            retry = (
                choose_retry_delay(
                    attempt=attempt,
                    provider_details=None,
                    base_seconds=retry_base_seconds,
                    max_wait_seconds=retry_max_wait_seconds,
                )
                if can_retry
                else None
            )
            calls.append(
                DCLCallRecord(
                    call_id=uuid4().hex,
                    request=request,
                    attempt=attempt,
                    input_snapshot=input_snapshot,
                    messages=attempt_messages,
                    **audit,
                    normalizations=tuple(contract.normalizations),
                    status="failed",
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),

                    # A provider response was received.
                    receipt=generation.receipt,
                    raw_response=generation.raw_text,

                    # The structured response failed post-schema validation.
                    parsed_response=None,

                    error=DCLCallError(
                        phase=error_phase,
                        code=error_code,
                        message=error_message,
                        issues=reference_validation.issues,
                    ),
                    retry=retry,
                )
            )

            if retry is None:
                return DCLStageOutcome(
                    generation=None,
                    calls=tuple(calls),
                    findings=(),
                )

            emit(DCLCallProgress(
                stage=request.stage,
                group_id=request.group_id,
                attempt=attempt,
                max_attempts=max_retries + 1,
                state="retry_wait",
                delay_seconds=retry.delay_seconds,
                code=error_code,
                limit_source=None,
            ))

            wire.repair(reference_validation.issues)
            time.sleep(retry.delay_seconds)
            continue

        findings = materialize_validated_findings(
            request_id=request.request_id,
            validation=reference_validation,
        )

        calls.append(
            DCLCallRecord(
                call_id=uuid4().hex,
                request=request,
                attempt=attempt,
                input_snapshot=input_snapshot,
                messages=attempt_messages,
                **audit,
                normalizations=tuple(contract.normalizations),
                status="completed",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
                receipt=generation.receipt,
                raw_response=generation.raw_text,
                parsed_response=generation.value,
                error=None,
            )
        )

        return DCLStageOutcome(
            generation=generation,
            calls=tuple(calls),
            findings=findings,
        )

    raise RuntimeError("Unreachable DCL retry state.")


def run_session_understanding_stage(
    *,
    backend: StructuredAIBackend,
    request: DCLRequestMetadata,
    input_snapshot: SessionUnderstandingInput,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_wait_seconds: float,
    on_progress: DCLProgressCallback | None = None,
) -> DCLStageOutcome[
    SessionUnderstandingResponse
]:
    if request.stage != "session_understanding":
        raise ValueError(
            "Session-understanding execution requires "
            "session-understanding request metadata."
        )

    if request.group_id is not None:
        raise ValueError(
            "Session-understanding requests must not "
            "claim a group scope."
        )

    if (
        request.prompt_version
        != SESSION_UNDERSTANDING_PROMPT_VERSION
    ):
        raise ValueError(
            "Request prompt version does not match "
            "the active session-understanding prompt."
        )

    if request.input_hash != hash_input_snapshot(
        input_snapshot
    ):
        raise ValueError(
            "Request input hash does not match the "
            "supplied input snapshot."
        )

    return run_dcl_stage(
        backend=backend,
        request=request,
        input_snapshot=input_snapshot,
        build_messages=lambda payload, short: build_session_understanding_messages(input_snapshot, payload, short),
        response_model=(
            SessionUnderstandingResponse
        ),
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
        retry_max_wait_seconds=retry_max_wait_seconds,
        on_progress=on_progress,
    )


def build_session_understanding_artifact(
    *,
    request: DCLRequestMetadata,
    input_snapshot: SessionUnderstandingInput,
    outcome: DCLStageOutcome[
        SessionUnderstandingResponse
    ],
) -> SessionUnderstandingArtifact:
    if not outcome.succeeded:
        raise ValueError(
            "Cannot build an artifact from a failed "
            "session-understanding outcome."
        )

    generation = outcome.generation

    if generation is None:
        raise RuntimeError(
            "Successful outcome is missing its generation."
        )

    if request.stage != "session_understanding":
        raise ValueError(
            "Session-understanding artifact requires "
            "matching request metadata."
        )

    if request.group_id is not None:
        raise ValueError(
            "Session-understanding artifact must not "
            "claim a group scope."
        )

    final_call = outcome.calls[-1]

    if final_call.status != "completed":
        raise ValueError(
            "An artifact requires a completed final call."
        )

    if final_call.parsed_response != generation.value:
        raise ValueError(
            "Final call response does not match the "
            "stage generation."
        )

    if final_call.receipt != generation.receipt:
        raise ValueError(
            "Final call receipt does not match the "
            "stage generation."
        )

    return SessionUnderstandingArtifact(
        artifact_id=make_artifact_id(
            request.request_id
        ),
        request=request,
        input_snapshot=input_snapshot,
        response=generation.value,
        receipt=generation.receipt,
        findings=outcome.findings,
        required_limitations=(
            input_snapshot.required_limitations
        ),
    )


def run_group_profile_stage(
    *,
    backend: StructuredAIBackend,
    request: DCLRequestMetadata,
    input_snapshot: GroupProfileInput,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_wait_seconds: float,
    on_progress: DCLProgressCallback | None = None,
) -> DCLStageOutcome[GroupProfileResponse]:
    if request.stage != "stakeholder_group_profile":
        raise ValueError("Group-profile execution requires group-profile request metadata.")

    if request.group_id != input_snapshot.group.id:
        raise ValueError("Request and snapshot must identify the same group.")

    if request.prompt_version != GROUP_PROFILE_PROMPT_VERSION:
        raise ValueError("Request prompt version does not match the active group-profile prompt.")

    actual_hash = hash_input_snapshot(input_snapshot)

    if request.input_hash != actual_hash:
        raise ValueError("Request input hash does not match the supplied input snapshot.")

    return run_dcl_stage(
        backend=backend,
        request=request,
        input_snapshot=input_snapshot,
        build_messages=lambda payload, short: build_group_profile_messages(input_snapshot, payload, short),
        response_model=GroupProfileResponse,
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
        retry_max_wait_seconds=retry_max_wait_seconds,
        on_progress=on_progress,
    )


def build_group_profile_artifact(
    *,
    request: DCLRequestMetadata,
    input_snapshot: GroupProfileInput,
    outcome: DCLStageOutcome[GroupProfileResponse],
) -> GroupProfileArtifact:
    """Build an artifact from a successfully validated stage outcome."""

    if not outcome.succeeded:
        raise ValueError(
            "Cannot build an artifact from a failed stage outcome."
        )

    generation = outcome.generation

    # Helps type checkers understand the succeeded invariant.
    if generation is None:
        raise RuntimeError(
            "Successful outcome is missing its generation."
        )

    if request.stage != "stakeholder_group_profile":
        raise ValueError(
            "Group-profile artifacts require group-profile metadata."
        )

    if request.group_id != input_snapshot.group.id:
        raise ValueError(
            "Request and input must identify the same group."
        )

    final_call = outcome.calls[-1]

    if final_call.status != "completed":
        raise ValueError(
            "An artifact requires a completed final call."
        )

    if final_call.parsed_response != generation.value:
        raise ValueError(
            "Final call response does not match the stage generation."
        )

    if final_call.receipt != generation.receipt:
        raise ValueError(
            "Final call receipt does not match the stage generation."
        )

    return GroupProfileArtifact(
        artifact_id=make_artifact_id(
            request.request_id
        ),
        request=request,
        input_snapshot=input_snapshot,
        response=generation.value,
        receipt=generation.receipt,
        findings=outcome.findings,
        required_limitations=(
            input_snapshot.required_limitations
        ),
    )

def run_session_profile_stage(
    *,
    backend: StructuredAIBackend,
    request: DCLRequestMetadata,
    input_snapshot: SessionProfileInput,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_wait_seconds: float,
    on_progress: DCLProgressCallback | None = None,
) -> DCLStageOutcome[SessionProfileResponse]:
    if request.stage != "session_profile":
        raise ValueError(
            "Session-profile execution requires "
            "session-profile request metadata."
        )

    if request.group_id is not None:
        raise ValueError(
            "Session-profile requests must not "
            "claim a group scope."
        )

    if (
        request.prompt_version
        != SESSION_PROFILE_PROMPT_VERSION
    ):
        raise ValueError(
            "Request prompt version does not match "
            "the active session-profile prompt."
        )

    if request.input_hash != hash_input_snapshot(
        input_snapshot
    ):
        raise ValueError(
            "Request input hash does not match the "
            "supplied input snapshot."
        )

    return run_dcl_stage(
        backend=backend,
        request=request,
        input_snapshot=input_snapshot,
        build_messages=lambda payload, short: build_session_profile_messages(input_snapshot, payload, short),
        response_model=SessionProfileResponse,
        max_retries=max_retries,
        retry_base_seconds=retry_base_seconds,
        retry_max_wait_seconds=retry_max_wait_seconds,
        on_progress=on_progress,
    )

def build_session_profile_artifact(
    *,
    request: DCLRequestMetadata,
    input_snapshot: SessionProfileInput,
    outcome: DCLStageOutcome[
        SessionProfileResponse
    ],
) -> SessionProfileArtifact:
    if not outcome.succeeded:
        raise ValueError(
            "Cannot build an artifact from a failed "
            "session-profile outcome."
        )

    generation = outcome.generation

    if generation is None:
        raise RuntimeError(
            "Successful outcome is missing its generation."
        )

    if request.stage != "session_profile":
        raise ValueError(
            "Session-profile artifact requires "
            "matching request metadata."
        )

    if request.group_id is not None:
        raise ValueError(
            "Session-profile artifact must not claim "
            "a group scope."
        )

    final_call = outcome.calls[-1]

    if final_call.status != "completed":
        raise ValueError(
            "An artifact requires a completed final call."
        )

    if final_call.parsed_response != generation.value:
        raise ValueError(
            "Final call response does not match the "
            "stage generation."
        )

    if final_call.receipt != generation.receipt:
        raise ValueError(
            "Final call receipt does not match the "
            "stage generation."
        )

    return SessionProfileArtifact(
        artifact_id=make_artifact_id(
            request.request_id
        ),
        request=request,
        input_snapshot=input_snapshot,
        response=generation.value,
        receipt=generation.receipt,
        findings=outcome.findings,
        required_limitations=(
            input_snapshot.required_limitations
        ),
    )
