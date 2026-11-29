from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class Record(BaseModel):
    """Base contract for records crossing the AI boundary."""
    
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        frozen=True
    )


ClaimKind = Literal["fact", "inference", "hypothesis", "evidence_gap"]
ClaimConfidence = Literal["high", "medium", "low"]


class ValidationIssue(Record):
    """A sanitized, machine-readable issue tied to a response location."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    response_path: tuple[str | int, ...] = ()


class LabeledClaim(Record):
    """Classification supplied by the model and checked on new responses."""

    claim_kind: ClaimKind | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Whether the claim is a fact, inference, hypothesis, or evidence gap.",
    )
    confidence: ClaimConfidence | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Qualitative support within the supplied evidence, not external verification.",
    )

    def label_error(
        self, allowed_kinds: tuple[ClaimKind, ...], *, required: bool,
    ) -> str | None:
        if not required and self.claim_kind is None and self.confidence is None:
            return None
        if self.claim_kind is None or self.confidence is None:
            return "Supply both claim_kind and confidence."
        if self.claim_kind not in allowed_kinds:
            return f"claim_kind must be one of: {', '.join(allowed_kinds)}."
        if self.claim_kind == "hypothesis" and self.confidence == "high":
            return "A hypothesis must have medium or low confidence."
        return None
