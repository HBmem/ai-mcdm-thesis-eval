"""Common validation and audit addressing for item-level provider repairs."""
from jsonschema import Draft202012Validator

from src.ai.backend import WireValidationError
from src.ai.models.analysis import ValidationIssue


def strict_object(properties: dict) -> dict:
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


def choices(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


def checked_operations(schema: dict, payload: object, targets: tuple[str, ...]) -> dict:
    error = next(Draft202012Validator(schema).iter_errors(payload), None)
    if error is not None:
        raise WireValidationError((ValidationIssue(
            code="invalid_claim_repair",
            message="Supply one allowed operation per target and use the supplied item schema.",
            response_path=tuple(error.absolute_path),
        ),))
    operations = {edit["target"]: edit for edit in payload["operations"]}
    if len(payload["operations"]) != len(operations) or operations.keys() != set(targets):
        raise WireValidationError((ValidationIssue(
            code="invalid_repair_targets",
            message="Supply each listed target exactly once.",
        ),))
    return operations
