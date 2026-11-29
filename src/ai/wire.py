"""Provider-only projections and response contracts for the AI stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import islice
import json
from collections.abc import Callable
from typing import Literal, get_args

from jsonschema import Draft202012Validator
from pydantic import BaseModel

from src.ai.backend import BackendCallError, WireValidationError
from src.ai.comprehension.models import EvidenceReference, PromptMessage
from src.ai.models.analysis import ClaimConfidence, ValidationIssue


ProjectionTier = Literal["compact", "short"]
_PATH = tuple[str | int, ...]

DIAGNOSTIC_SUMMARY_FIELDS = frozenset({
    "alternative_count", "baseline_winner_ids", "baseline_winner_removed_ids",
    "cases", "completed_case_count", "criteria", "criterion_assessments",
    "criterion_ids", "dominance_pairs", "entities", "entity_assessments",
    "evaluated_group_ids", "group_winners", "groups", "highest_support_alternative_ids",
    "pairwise_correlations", "participant_group_summaries", "session_winner_ids",
    "shared_top_alternative_ids", "support", "survivor_winner_changed_removal_ids",
    "unavailable_case_count", "winner_changed_case_count", "winner_changed_criterion_ids",
})
_CASE_FIELDS = frozenset({
    "status", "reason", "not_evaluable_reason", "criterion_id", "requested_delta",
    "removed_criterion_id", "removed_alternative_id", "omitted_group_id",
    "winner_ids", "baseline_winner_ids", "recomputed_winner_ids",
    "baseline_survivor_winner_ids", "baseline_winner_removed", "winner_changed",
    "survivor_winner_changed", "maximum_absolute_score_delta",
    "maximum_absolute_rank_delta", "maximum_absolute_weight_delta",
})
_SHORT_CASE_FIELDS = _CASE_FIELDS - {
    "baseline_survivor_winner_ids", "maximum_absolute_rank_delta",
    "maximum_absolute_weight_delta",
}
_SOURCE_SUMMARY_FIELDS = ("finding_id", "group_id", "entity_ids", "stage")


def compact_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _project_diagnostic(diagnostic: dict, tier: ProjectionTier) -> None:
    result = diagnostic.get("result")
    if not isinstance(result, dict):
        return
    if isinstance(result.get("cases"), list):
        for key in ("baseline_entries", "baseline_applied_weights", "applied_weights"):
            result.pop(key, None)
        fields = _SHORT_CASE_FIELDS if tier == "short" else _CASE_FIELDS
        result["cases"] = [
            {key: value for key, value in case.items() if key in fields}
            if isinstance(case, dict) else case
            for case in result["cases"]
        ]
    if tier == "short":
        result.pop("rank_vectors", None)
        result.pop("baseline_entries", None)


def _visible_diagnostic_reference(reference: EvidenceReference, diagnostics: dict) -> bool:
    if reference.object_type != "diagnostic":
        return True
    value = diagnostics.get(reference.object_id)
    for part in reference.field_path:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and isinstance(part, int) and 0 <= part < len(value):
            value = value[part]
        else:
            return False
    return True


class EvidenceCatalog:
    def __init__(self, references: tuple[EvidenceReference, ...]) -> None:
        ordered = sorted(references, key=lambda ref: compact_json(ref.identity()))
        self.references = {f"E{index}": ref for index, ref in enumerate(ordered, 1)}

    def project(self, snapshot: BaseModel, tier: ProjectionTier) -> tuple[dict, dict[str, EvidenceReference]]:
        payload = snapshot.model_dump(mode="json", round_trip=True)
        evidence_snapshot = payload.get("evidence_snapshot", payload)
        evidence_snapshot.pop("available_evidence")
        diagnostics = evidence_snapshot.get("diagnostics", [])
        for diagnostic in diagnostics:
            _project_diagnostic(diagnostic, tier)
        by_id = {diagnostic["diagnostic_id"]: diagnostic for diagnostic in diagnostics}
        visible = {
            evidence_id: ref for evidence_id, ref in self.references.items()
            if _visible_diagnostic_reference(ref, by_id)
        }
        evidence_snapshot["available_evidence"] = {
            evidence_id: [ref.object_type, ref.object_id, list(ref.field_path)]
            for evidence_id, ref in visible.items()
        }

        for key in ("prior_interpretations", "comprehension_findings"):
            if key in evidence_snapshot:
                evidence_snapshot[key] = [
                    {
                        **{field: item[field] for field in _SOURCE_SUMMARY_FIELDS if field in item},
                        "statement": item["draft"]["statement"],
                        "assessment": item["draft"]["assessment"],
                    }
                    for item in evidence_snapshot[key]
                ]

        if "explanatory_report" in payload:
            payload["explanatory_report"] = {
                key: [claim["statement"] for claim in section["claims"]]
                for key, section in payload["explanatory_report"].items() if isinstance(section, dict)
            }
        return payload, visible


def _closed_objects(schema: dict) -> None:
    """Render explicit keys for strict structured-output providers."""
    schema.pop("default", None)
    schema.pop("discriminator", None)
    if "const" in schema:
        schema["enum"] = [schema.pop("const")]
    if "oneOf" in schema:
        schema["anyOf"] = schema.pop("oneOf")
    if "properties" in schema:
        schema["required"] = list(schema["properties"])
        schema["additionalProperties"] = False
    for key in ("items",):
        if isinstance(schema.get(key), dict):
            _closed_objects(schema[key])
    for key in ("anyOf", "prefixItems"):
        for child in schema.get(key, ()):
            _closed_objects(child)
    for key in ("properties", "$defs"):
        for child in schema.get(key, {}).values():
            _closed_objects(child)


def _claim_variant(
    base: dict, kind: str, *, selector: tuple[str, str] | None = None,
) -> dict:
    properties = dict(base["properties"])
    properties["claim_kind"] = {"type": "string", "enum": [kind]}
    properties["confidence"] = {
        "type": "string",
        "enum": ["medium", "low"] if kind == "hypothesis" else list(get_args(ClaimConfidence)),
    }
    if selector:
        field, value = selector
        properties[field] = {"type": "string", "enum": [value]}
    evidence = {"type": "array", "items": {"$ref": "#/$defs/EvidenceId"}}
    if kind != "evidence_gap" or base["properties"]["evidence"].get("minItems"):
        evidence["minItems"] = 1
    properties["evidence"] = evidence
    if "verification_needed" in properties:
        properties["verification_needed"] = (
            {"type": "string", "minLength": 1} if kind == "hypothesis" else {"type": "null"}
        )
    return {**base, "properties": properties}


def _property_names(schema: dict) -> set[str]:
    properties = schema.get("properties", {})
    names = set(properties)
    for section in (properties, schema.get("$defs", {})):
        for child in section.values():
            names.update(_property_names(child))
    for branch in schema.get("anyOf", ()):
        names.update(_property_names(branch))
    items = schema.get("items")
    if isinstance(items, dict):
        names.update(_property_names(items))
    return names


def response_schema(
    model: type[BaseModel],
    *,
    claim_rules: dict[str, dict[str, tuple[str, ...]]],
    selectors: dict[str, str],
    reporting_sections: dict[str, bool] | None = None,
    evidence_ids: tuple[str, ...],
) -> dict:
    # Start from the stored Pydantic shape without its older provider-specific overrides.
    schema = BaseModel.model_json_schema.__func__(model)
    definitions = schema["$defs"]
    definitions.pop("EvidenceReference", None)
    definitions["EvidenceId"] = {"type": "string"}
    if 0 < len(evidence_ids) <= 128:
        definitions["EvidenceId"]["enum"] = list(evidence_ids)
    for name, mapping in claim_rules.items():
        base = definitions[name]
        variants = [
            _claim_variant(base, kind, selector=(selectors[name], value) if name in selectors else None)
            for value, kinds in mapping.items()
            for kind in kinds
        ]
        if name == "ReportClaim":
            definitions["LimitationClaim"] = {"anyOf": variants}
            definitions["LimitationSection"] = {
                **definitions["ReportSection"],
                "properties": {
                    **definitions["ReportSection"]["properties"],
                    "claims": {
                        **definitions["ReportSection"]["properties"]["claims"],
                        "items": {"$ref": "#/$defs/LimitationClaim"},
                    },
                },
            }
            schema["properties"]["limitations"] = {"$ref": "#/$defs/LimitationSection"}
            variants = [
                variant for variant in variants
                if variant["properties"]["claim_kind"]["enum"] != ["hypothesis"]
            ]
        definitions[name] = {"anyOf": variants}
    for section, available in (reporting_sections or {}).items():
        schema["properties"][section] = {"$ref": "#/$defs/ReportSection"} if available else {"type": "null"}
    _closed_objects(schema)
    return schema


def normalize_evidence_ids(
    ids: list, offered: dict[str, EvidenceReference], path: _PATH,
    normalizations: list[ValidationIssue], *, primary: str | None = None,
) -> list[tuple[int, object]]:
    """Keep original indexes for errors and remove only repeated offered IDs."""
    seen = {primary} if primary in offered else set()
    remaining = []
    for index, evidence_id in enumerate(ids):
        if isinstance(evidence_id, str) and evidence_id in offered:
            if evidence_id in seen:
                normalizations.append(ValidationIssue(
                    code="duplicate_evidence_id_normalized",
                    message="Removed a repeated offered evidence ID.",
                    response_path=(*path, index),
                ))
                continue
            seen.add(evidence_id)
        remaining.append((index, evidence_id))
    return remaining


@dataclass(frozen=True)
class EvidenceResponseContract:
    schema: dict
    offered: dict[str, EvidenceReference]
    normalize_repeats: bool = field(default=False, kw_only=True)
    normalizations: list[ValidationIssue] = field(default_factory=list, compare=False, kw_only=True)

    @property
    def fingerprint(self) -> str:
        return sha256(compact_json(self.schema).encode()).hexdigest()

    def decode(self, payload: object) -> object:
        issues: list[ValidationIssue] = []
        schema_errors = list(islice(Draft202012Validator(self.schema).iter_errors(payload), 30))
        property_names = _property_names(self.schema)

        def alternatives(value: object) -> list[str]:
            # A legacy structured citation may identify the intended source.
            if not isinstance(value, dict) or not isinstance(value.get("field_path"), list):
                return []
            path = value["field_path"]
            matching = [
                (key, ref) for key, ref in self.offered.items()
                if ref.object_id == value.get("object_id")
            ]
            exact = [key for key, ref in matching if list(ref.field_path) == path]
            if exact:
                return exact[:4]
            parents = [
                (key, len(ref.field_path)) for key, ref in matching
                if ref.object_type == value.get("object_type")
                and list(ref.field_path) == path[:len(ref.field_path)]
            ]
            return [key for key, _ in sorted(parents, key=lambda item: -item[1])[:4]]

        def decode_evidence(ids: list, path: _PATH) -> list:
            result = []
            seen: set[str] = set()
            offered_neighbors = list(dict.fromkeys(
                evidence_id for evidence_id in ids
                if isinstance(evidence_id, str) and evidence_id in self.offered
            ))
            entries = (
                normalize_evidence_ids(ids, self.offered, path, self.normalizations)
                if self.normalize_repeats else enumerate(ids)
            )
            for index, evidence_id in entries:
                if len(issues) >= 30:
                    break
                if not isinstance(evidence_id, str) or evidence_id not in self.offered:
                    candidates = alternatives(evidence_id)
                    neighbors = ", ".join(offered_neighbors[:4])
                    if candidates:
                        hint = f" Offered IDs for the referenced source: {', '.join(candidates)}."
                    elif neighbors:
                        hint = f" Other offered IDs in this claim: {neighbors}."
                    else:
                        hint = ""
                    issues.append(ValidationIssue(
                        code="unknown_evidence_id",
                        message=(
                            "Choose an ID from this attempt's available_evidence catalog."
                            + (hint + " Use one only if it supports the claim." if hint else "")
                        ),
                        response_path=(*path, index),
                    ))
                elif evidence_id in seen:
                    issues.append(ValidationIssue(
                        code="duplicate_evidence_id", message="Cite each evidence ID at most once per claim.",
                        response_path=(*path, index),
                    ))
                else:
                    seen.add(evidence_id)
                    result.append(self.offered[evidence_id].model_dump(mode="json"))
            return result

        def walk(value: object, path: _PATH) -> object:
            if len(path) > 16:
                return value  # Invalid shapes are handled by the schema validator.
            if isinstance(value, dict):
                return {
                    key: (
                        decode_evidence(item, (*path, key))
                        if key == "evidence" and isinstance(item, list)
                        else walk(item, (*path, key))
                    ) if key in property_names else item
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [walk(item, (*path, index)) for index, item in enumerate(value)]
            return value

        decoded = walk(payload, ())

        for error in schema_errors:
            if error.validator in {"anyOf", "required"} and isinstance(error.instance, dict):
                # Report missing keys directly instead of a generic union or object error.
                fields = (
                    set(error.validator_value) if error.validator == "required" else
                    set.intersection(*(set(branch.get("required", ())) for branch in error.validator_value))
                )
                missing = fields - error.instance.keys()
                if missing:
                    issues.extend(ValidationIssue(
                        code="missing", message="Supply the required field.",
                        response_path=(*error.absolute_path, name),
                    ) for name in sorted(missing))
                    continue
            issues.append(ValidationIssue(
                code=f"wire_{error.validator}",
                message={
                    "anyOf": "Use an allowed claim-label combination and check confidence, evidence, and verification requirements.",
                    "minItems": "Supply the required nonempty list.",
                    "type": "Use the expected field type. Include a section object when this diagnostic section is required.",
                    "required": "Supply all required keys for this object.",
                    "enum": "Select an allowed value from the response schema.",
                }.get(error.validator, "Match the expected response schema at this location."),
                response_path=tuple(error.absolute_path),
            ))
        if issues:
            raise WireValidationError(tuple(dict.fromkeys(issues))[:30])
        return decoded


class StageWire:
    """Build the current attempt and retain its projection tier across retries."""

    def __init__(
        self, *, snapshot: BaseModel, references: tuple[EvidenceReference, ...],
        build_messages: Callable[[str, bool], tuple[PromptMessage, ...]], model: type[BaseModel],
        claim_rules: dict[str, dict[str, tuple[str, ...]]],
        selectors: dict[str, str] | None = None,
        reporting_sections: dict[str, bool] | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.catalog = EvidenceCatalog(references)
        self.build_messages = build_messages
        self.model = model
        self.claim_rules = claim_rules
        self.selectors = selectors or {}
        self.reporting_sections = reporting_sections
        self.tier: ProjectionTier = "compact"
        self.feedback: PromptMessage | None = None

    def attempt(self) -> tuple[tuple[PromptMessage, ...], EvidenceResponseContract]:
        payload, offered = self.catalog.project(self.snapshot, self.tier)
        messages = self.build_messages(compact_json(payload), self.tier == "short")
        if self.feedback is not None:
            messages = (*messages, self.feedback)
        contract = EvidenceResponseContract(
            schema=response_schema(
                self.model, claim_rules=self.claim_rules, selectors=self.selectors,
                reporting_sections=self.reporting_sections, evidence_ids=tuple(offered),
            ),
            offered=offered,
            normalize_repeats=True,
        )
        return messages, contract

    def retry_after(self, error: BackendCallError) -> None:
        if error.receipt is not None and error.receipt.finish_reason == "length":
            self.tier = "short"
            self.feedback = PromptMessage(
                role="user",
                content="The previous response reached the length limit. Use this smaller input and return concise, complete JSON.",
            )
        elif error.phase in {"parsing", "schema", "response"}:
            self.repair(error.issues)

    def repair(self, issues: tuple[ValidationIssue, ...]) -> None:
        lines = [
            "The previous response failed. Return a complete replacement JSON object. "
            "Select citations only from the supplied evidence IDs and use the claim rules in the system prompt."
        ]
        for issue in issues[:10]:
            path = "/" + "/".join(
                str(part) if isinstance(part, int) or part.isascii() and part.isidentifier() and len(part) <= 48
                else "<field>"
                for part in issue.response_path
            )
            lines.append(f"- {path[:160]}: {issue.message}")
        if len(issues) > 10:
            lines.append(f"Another {len(issues) - 10} issues were omitted. Check every claim.")
        self.feedback = PromptMessage(role="user", content="\n".join(lines))
