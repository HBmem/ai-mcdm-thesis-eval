from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from src.ai.advisory.orchestration import run_advisory_for_reporting_repetition
from src.ai.advisory.cases import evaluated_case_catalog
from src.ai.advisory.models import PolicyDecisionAdvisoryResponse
from src.ai.advisory.prompts import build_policy_decision_advisory_messages
from src.ai.advisory.validation import ADVISORY_CONFIGURATION_KINDS, ADVISORY_IMPROVEMENT_KINDS
from src.ai.advisory.wire import AdvisoryWire
from src.ai.backend import BackendReceipt, OpenAICompatibleBackend, StructuredGeneration, WireValidationError
from src.ai.config import AIConfig, AIProvider
from src.ai.comprehension.context import resolve_evidence
from src.ai.comprehension.inputs import (
    build_group_profile_input,
    build_group_profile_inputs,
    build_session_profile_input,
    build_session_understanding_input,
)
from src.ai.comprehension.models import (
    ContentReview,
    DCLCallRecord,
    DiagnosticContext,
    GroupProfileResponse,
    InterpretationDraft,
    SessionProfileResponse,
    SessionUnderstandingResponse,
)
from src.ai.comprehension.orchestration import run_dcl_repetition_for_result
from src.ai.comprehension.pipeline import run_session_understanding_stage
from src.ai.comprehension.prompts import (
    build_group_profile_messages,
)
from src.ai.comprehension.requests import create_session_understanding_request
from src.ai.comprehension.serialization import (
    hash_input_snapshot,
)
from src.ai.comprehension.validation import (
    validate_available_evidence,
    validate_response_evidence,
)
from src.ai.diagnostics import build_group_diagnostic_contexts, build_session_diagnostic_contexts
from src.ai.reporting.context import validate_reporting_available_evidence
from src.ai.reporting.inputs import build_data_explanation_reporting_input
from src.ai.reporting.headlines import headline_claims
from src.ai.reporting.orchestration import run_reporting_for_dcl_repetition
from src.ai.reporting.models import DataExplanationReport
from src.ai.reporting.validation import REPORT_CLAIM_KINDS
from src.ai.wire import EvidenceResponseContract, response_schema
from src.experiments.loader import load_experiments
from src.experiments.runner import prepare_runs, execute_experiments, execute_run


ROOT = Path(__file__).resolve().parents[1]


class DiagnosticCitingBackend:
    def generate_structured(self, *, messages, response_model, contract):
        snapshot = json.loads(messages[1]["content"].split("INPUT_SNAPSHOT:\n", 1)[1])

        def finding(object_type, field_path, object_id=None):
            reference = next(
                ref for ref in contract.offered.values()
                if ref.object_type == object_type and ref.field_path == tuple(field_path)
                and (object_id is None or ref.object_id == object_id)
            )
            return InterpretationDraft.model_validate({
                "statement": "Interpretation for the evidence handoff test.",
                "assessment": "supported",
                "claim_kind": "fact",
                "confidence": "high",
                "evidence": [reference],
                "assumptions": [],
                "uncertainties": [],
                "caveats": [],
            }, strict=False)

        scenario = finding("scenario", ["decision_question"])
        if response_model is GroupProfileResponse:
            response = response_model(
                priorities=finding("calculation", ["weighting", "criterion_weights"]),
                ranking=finding("calculation", ["ranking", "rankings"]),
                representation=scenario,
                diagnostics=(finding("diagnostic", ["result"], snapshot["diagnostics"][0]["diagnostic_id"]),),
                limitations=(),
            )
        elif response_model is SessionProfileResponse:
            response = response_model(
                priorities=scenario, ranking=scenario, group_comparisons=(scenario,),
                agreement=(), influence=(), robustness=(), limitations=(scenario,),
            )
        else:
            response = response_model(
                decision_frame=scenario,
                **{name: (scenario,) for name in response_model.model_fields if name != "decision_frame"},
            )

        return StructuredGeneration(
            value=response,
            raw_text=response.model_dump_json(),
            receipt=BackendReceipt(requested_model="test", received_at=datetime.now(timezone.utc)),
        )


class WireProvider:
    """Exercise the real adapter while returning deterministic wire responses."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.requests = []
        self.reject_reporting = False
        self.report_case = "length"
        self.advisory_case = "scope"

    def create(self, **kwargs):
        self.requests.append(kwargs)
        schema_info = kwargs["response_format"]["json_schema"]
        name = schema_info["name"]
        schema = schema_info["schema"]
        messages = kwargs["messages"]
        body = messages[1]["content"]
        if body.startswith("ADVISORY_REPAIR:\n"):
            payload = json.loads(body.split("\n", 1)[1])
            operations = [
                {
                    "target": target["target"], "action": "replace",
                    "item": {
                        "status": "evaluated", "case_id": target["eligible_case_ids"][0],
                        "evidence": [],
                    },
                }
                for target in payload["targets"]
            ]
            if self.advisory_case == "exhaust":
                operations[0]["target"] = "conditional_alternatives/9"
            return self.response({"operations": operations})
        if body.startswith("REPORT_REPAIR:\n"):
            payload = json.loads(body.split("\n", 1)[1])
            operations = []
            for target in payload["targets"]:
                claim = target["claim"]
                claim["evidence"] = [key for key in claim["evidence"] if key in payload["available_evidence"]]
                eligible = target["eligible_primary_ids"]
                if eligible and claim.get("diagnostic_evidence_id") not in eligible:
                    claim["diagnostic_evidence_id"] = eligible[0]
                if self.reject_reporting:
                    claim["evidence"].append("E0")
                if self.report_case == "empty_section":
                    operations.append({"target": target["target"], "action": "remove", "claim": None})
                    continue
                operations.append({"target": target["target"], "action": "replace", "claim": claim})
            return self.response({"operations": operations})
        marker = {
            "DataExplanationReport": "REPORTING_INPUT",
            "PolicyDecisionAdvisoryResponse": "ADVISORY_INPUT",
        }.get(name, "INPUT_SNAPSHOT")
        payload = json.loads(body.split(f"{marker}:\n", 1)[1])
        snapshot = payload.get("evidence_snapshot", payload)
        catalog = snapshot["available_evidence"]

        def select(object_type, path, object_id=None):
            return next(
                key for key, ref in catalog.items()
                if ref[0] == object_type and ref[2] == path
                and (object_id is None or ref[1] == object_id)
            )

        scenario = select("scenario", ["decision_question"])
        population = {
            "statement": "A recorded decision context is available.",
            "claim_kind": "fact", "confidence": "high", "evidence": [scenario],
            "assumptions": [], "uncertainties": [], "caveats": [],
        }
        finding = {**population, "assessment": "supported"}
        finish = "stop"

        if name == "SessionUnderstandingResponse":
            response = {field: [finding] for field in schema["properties"]}
            response["decision_frame"] = finding
        elif name == "GroupProfileResponse":
            diagnostic_id = next(
                d["diagnostic_id"] for d in snapshot["diagnostics"]
                if d["method"] == "one_at_a_time_ranking_criterion_removal_v1"
            )
            response = {
                "priorities": finding, "ranking": finding, "representation": finding,
                "diagnostics": [{**finding, "evidence": [select("diagnostic", ["result"], diagnostic_id)]}],
                "limitations": [],
            }
            if snapshot["group"]["id"] == "city_government":
                response["representation"] = {**finding, "evidence": [scenario, scenario, scenario]}
        elif name == "SessionProfileResponse":
            response = {
                "priorities": finding, "ranking": finding, "group_comparisons": [finding],
                "agreement": [], "influence": [], "robustness": [], "limitations": [finding],
            }
        elif name == "DataExplanationReport":
            def section(evidence_id):
                return {
                    "heading": "Recorded results",
                    "claims": [{
                        **population, "claim_type": "contextual_interpretation",
                        "source_finding_ids": [], "verification_needed": None,
                        "evidence": [evidence_id],
                    }],
                }
            response = {
                key: section(scenario) for key in schema["properties"]
                if key not in {"schema_version", "agreement", "influence", "robustness"}
            }
            response["schema_version"] = "reporting-response-v1"
            for key, ids in snapshot["eligible_diagnostic_evidence"].items():
                response[key] = section(ids[0]) if ids else None
                if ids:
                    response[key]["claims"][0]["diagnostic_evidence_id"] = ids[0]

            if self.report_case == "duplicate":
                response["aggregate_results"]["claims"][0]["evidence"] = [scenario, scenario]
            elif self.report_case == "missing_section":
                if len(messages) == 2:
                    response.pop("methodology")
            elif self.report_case in {"wrong_primary", "empty_section"}:
                for key in ("agreement", "influence", "robustness"):
                    if response[key]:
                        response[key]["claims"][0]["diagnostic_evidence_id"] = scenario
            elif len(messages) == 2:
                finish = "length"
            elif self.reject_reporting or "length limit" in messages[-1]["content"]:
                response["executive_summary"]["claims"][0]["evidence"] = [scenario, "E0"]
        else:
            case_id, case = next(iter(payload["evaluated_cases"].items()))
            wrong = next(
                key for key, ref in catalog.items() if ref[0] == "group" and ref[1] != case["entity_id"]
            )
            response = {
                "schema_version": "policy-decision-advisory-response-v1",
                "improvements": [],
                "conditional_alternatives": [
                    {"status": "evaluated", "case_id": case_id, "evidence": [wrong]},
                    {
                        "status": "proposed", "claim_kind": "hypothesis", "confidence": "medium",
                        "configuration": "Consider a further sensitivity check.",
                        "question_to_evaluate": "Would the result remain stable?",
                        "evaluation_needed": "Run the scenario again under the proposed change.",
                        "evidence": [scenario, scenario],
                        "limitations": ["The proposed case has not been evaluated."],
                    },
                ],
            }
        return self.response(response, finish)

    def response(self, response, finish="stop"):
        raw = json.dumps(response)
        message = SimpleNamespace(content=raw if finish == "stop" else raw[:40], refusal=None)
        return SimpleNamespace(
            id=f"mock-{len(self.requests)}", model="mock-model", usage=None,
            choices=[SimpleNamespace(finish_reason=finish, message=message)],
        )


class GroupProfileInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        experiments = load_experiments(
            ROOT / "experiments"
        )

        runs = prepare_runs(
            experiments,
            "S00",
        )

        cls.result = execute_run(runs[0])

        if (
            cls.result.execution.get("numerical_status")
            != "completed"
        ):
            raise RuntimeError(
                "The S00 numerical fixture did not complete."
            )

    def test_real_result_projects_all_groups_in_order(self):
        profiles = build_group_profile_inputs(
            result=self.result,
        )

        expected_group_ids = [
            group["id"]
            for group in self.result.inputs[
                "session"
            ]["stakeholder_groups"]
        ]

        self.assertEqual(len(expected_group_ids), 5)
        self.assertEqual(len(profiles), 5)

        self.assertEqual(
            [profile.group.id for profile in profiles],
            expected_group_ids,
        )

        for profile in profiles:
            with self.subTest(group=profile.group.id):
                self.assertIsNotNone(profile.calculation)

                self.assertEqual(
                    profile.calculation.entity_id,
                    profile.group.id,
                )

                self.assertEqual(
                    validate_available_evidence(profile),
                    (),
                )

                messages = build_group_profile_messages(
                    profile
                )

                self.assertEqual(len(messages), 2)
                self.assertEqual(
                    [message.role for message in messages],
                    ["system", "user"],
                )

    def test_group_diagnostic_findings_only_carry_forward_with_their_evidence(self):
        group_diagnostics = build_group_diagnostic_contexts(self.result)
        session_diagnostics = build_session_diagnostic_contexts(self.result)
        outcome = run_dcl_repetition_for_result(
            backend=DiagnosticCitingBackend(),
            result=self.result,
            ai_repetition=1,
            max_retries=0,
            retry_base_seconds=1,
            retry_max_wait_seconds=1,
            diagnostics_by_group=group_diagnostics,
            session_diagnostics=session_diagnostics,
        )

        self.assertEqual(outcome.status, "completed")
        self.assertEqual(outcome.calls[-1].request.stage, "session_profile")
        snapshot = outcome.calls[-1].input_snapshot
        priors = {prior.finding_id: prior.draft for prior in snapshot.prior_interpretations}
        artifacts = (outcome.state.session_understanding, *outcome.state.group_profiles)
        for artifact in artifacts:
            for finding in artifact.findings:
                self.assertEqual(priors[finding.finding_id], finding.draft)
                for reference in finding.draft.evidence:
                    self.assertIn(reference, snapshot.available_evidence)
                    self.assertEqual(
                        resolve_evidence(snapshot, reference),
                        resolve_evidence(artifact.input_snapshot, reference),
                    )

        cited_diagnostics = tuple(diagnostics[0] for diagnostics in group_diagnostics.values())
        self.assertEqual(snapshot.diagnostics, (*session_diagnostics, *cited_diagnostics))
        self.assertEqual(type(snapshot).model_validate_json(snapshot.model_dump_json()), snapshot)
        incomplete = snapshot.model_copy(update={
            "available_evidence": tuple(
                ref for ref in snapshot.available_evidence
                if ref.object_id != cited_diagnostics[0].diagnostic_id
            ),
        })
        with self.assertRaisesRegex(ValidationError, "cites evidence unavailable"):
            type(snapshot).model_validate_json(incomplete.model_dump_json())

        reporting = build_data_explanation_reporting_input(result=self.result, state=outcome.state)
        self.assertEqual(validate_reporting_available_evidence(reporting), ())

        state = outcome.state.model_copy(update={"session_profile": None})
        rebuild = build_session_profile_input(
            result=self.result, state=state,
            diagnostics=(*session_diagnostics, cited_diagnostics[0]),
        )
        self.assertEqual(rebuild, snapshot)

        conflict = cited_diagnostics[0].model_copy(update={"method": "different-method"})
        with self.assertRaisesRegex(ValueError, "Conflicting diagnostic"):
            build_session_profile_input(result=self.result, state=state, diagnostics=(conflict,))

        first_group, *other_groups = state.group_profiles
        rejected_group = first_group.model_copy(update={
            "content_review": ContentReview(status="rejected"),
        })
        rejected_state = state.model_copy(update={"group_profiles": (rejected_group, *other_groups)})
        rebuild = build_session_profile_input(
            result=self.result, state=rejected_state, diagnostics=session_diagnostics,
        )
        self.assertEqual(rebuild.diagnostics, (*session_diagnostics, *cited_diagnostics[1:]))
        self.assertFalse(any(
            prior.source_request_id == first_group.request.request_id
            for prior in rebuild.prior_interpretations
        ))

        group_call = next(call for call in outcome.calls if call.request.group_id is not None)
        response = group_call.parsed_response
        diagnostic_finding = response.diagnostics[0]
        invalid_reference = diagnostic_finding.evidence[0].model_copy(
            update={"object_id": "unknown-diagnostic"}
        )
        invalid_response = response.model_copy(update={
            "diagnostics": (diagnostic_finding.model_copy(update={"evidence": (invalid_reference,)}),),
        })
        validation = validate_response_evidence(group_call.input_snapshot, invalid_response)
        self.assertEqual([issue.code for issue in validation.issues], ["evidence_not_offered"])

    def test_projection_hashes_are_stable(self):
        first = build_group_profile_inputs(
            result=self.result,
        )

        second = build_group_profile_inputs(
            result=self.result,
        )

        first_hashes = [
            hash_input_snapshot(profile)
            for profile in first
        ]

        second_hashes = [
            hash_input_snapshot(profile)
            for profile in second
        ]

        self.assertEqual(first_hashes, second_hashes)
        for fingerprint in first_hashes:
            self.assertRegex(fingerprint, r"^[0-9a-f]{64}$")

    def test_claim_label_failures_retry_with_targeted_feedback(self):
        snapshot = build_session_understanding_input(result=self.result)
        request = create_session_understanding_request(
            run_id="test-run", ai_repetition=1, input_snapshot=snapshot,
        )
        received_messages = []

        class RepairBackend(DiagnosticCitingBackend):
            def generate_structured(self, *, messages, response_model, contract):
                received_messages.append(messages)
                valid = super().generate_structured(messages=messages, response_model=response_model, contract=contract)
                changes = {1: {"claim_kind": None}, 2: {"claim_kind": "evidence_gap"}}
                update = changes.get(len(received_messages))
                if update is None:
                    return valid
                draft = valid.value.decision_frame.model_copy(update=update)
                response = valid.value.model_copy(update={"decision_frame": draft})
                return StructuredGeneration(
                    value=response_model.model_validate_json(response.model_dump_json()),
                    raw_text=response.model_dump_json(), receipt=valid.receipt,
                )

        with patch("src.ai.comprehension.pipeline.time.sleep"):
            outcome = run_session_understanding_stage(
                backend=RepairBackend(), request=request, input_snapshot=snapshot,
                max_retries=2, retry_base_seconds=1, retry_max_wait_seconds=1,
            )

        self.assertTrue(outcome.succeeded)
        first, second, third = outcome.calls
        for call in (first, second):
            self.assertEqual(call.error.phase, "validation")
            self.assertEqual(call.error.code, "invalid_claim_labels")
            self.assertEqual(call.error.issues[0].response_path, ("decision_frame",))
            self.assertEqual(DCLCallRecord.model_validate_json(call.model_dump_json()), call)
        self.assertIn("/decision_frame: Supply both", second.messages[-1].content)
        self.assertIn("/decision_frame: claim_kind must be one of: fact, inference", third.messages[-1].content)
        for call, sent in zip(outcome.calls, received_messages, strict=True):
            self.assertEqual(tuple(message.model_dump() for message in call.messages), sent)
            self.assertEqual(call.messages[:2], first.messages)

    def test_generation_schemas_require_compatible_non_null_labels(self):
        for model in (SessionUnderstandingResponse, GroupProfileResponse, SessionProfileResponse):
            with self.subTest(model=model.__name__):
                variants = model.model_json_schema()["$defs"]["InterpretationDraft"]["anyOf"]
                pairs = set()
                for variant in variants:
                    self.assertTrue({"claim_kind", "confidence"} <= set(variant["required"]))
                    fields = variant["properties"]
                    self.assertEqual(fields["confidence"], {"type": "string", "enum": ["high", "medium", "low"]})
                    self.assertEqual(fields["claim_kind"]["type"], "string")
                    pairs.update((assessment, kind) for assessment in fields["assessment"]["enum"]
                                 for kind in fields["claim_kind"]["enum"])
                self.assertEqual(pairs, {
                    ("supported", "fact"), ("supported", "inference"),
                    ("conditional", "inference"), ("insufficient_evidence", "evidence_gap"),
                })

    def test_wire_pipeline_recovers_and_preserves_audit_through_advisory(self):
        client = WireProvider()
        backend = OpenAICompatibleBackend(
            config=AIConfig(provider=AIProvider.OPENROUTER, model="mock-model", base_url="https://example.test", api_key="test"),
            client=client,
        )
        with TemporaryDirectory() as output:
            runs = prepare_runs(load_experiments(ROOT / "experiments"), "S00")
            _, results = execute_experiments(runs, output=Path(output))
        result = results[0]
        self.assertEqual(result.status, "passed")
        common = {
            "backend": backend, "result": result, "max_retries": 2,
            "retry_base_seconds": 1, "retry_max_wait_seconds": 1,
        }
        with patch("src.ai.reporting.pipeline.time.sleep"):
            comprehension = run_dcl_repetition_for_result(
                **common, ai_repetition=1,
                diagnostics_by_group=build_group_diagnostic_contexts(result),
                session_diagnostics=build_session_diagnostic_contexts(result),
            )
            self.assertEqual(comprehension.status, "completed", [(call.request.stage, call.error) for call in comprehension.calls if call.error])
            reporting = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
            self.assertEqual(reporting.status, "completed", [call.error for call in reporting.stage_outcome.calls])
            advisory = run_advisory_for_reporting_repetition(**common, reporting_outcome=reporting)
            self.assertEqual(advisory.status, "completed", advisory)

        first, second, third = reporting.stage_outcome.calls
        self.assertEqual([call.projection_tier for call in (first, second, third)], ["compact", "short", "short"])
        self.assertEqual(first.error.code, "incomplete_response")
        self.assertTrue(first.raw_response)
        self.assertLess(len(second.messages[1].content), len(first.messages[1].content))
        self.assertEqual(second.error.issues[0].code, "unknown_evidence_id")
        repair = json.loads(third.messages[1].content.split("\n", 1)[1])
        self.assertEqual(third.repair_targets, ("executive_summary/claims/0",))
        self.assertEqual(third.repair_source_call_id, second.call_id)
        self.assertEqual(repair["targets"][0]["issues"][0]["response_path"], ["executive_summary", "claims", 0, "evidence", 1])
        self.assertNotEqual(second.provider_schema_hash, third.provider_schema_hash)
        self.assertLess(len(third.messages[1].content), len(second.messages[1].content))
        self.assertEqual(third.parsed_response.executive_summary.claims[0].evidence[0].object_type, "scenario")
        self.assertIsInstance(json.loads(third.raw_response)["operations"][0]["claim"]["evidence"][0], str)
        self.assertTrue(third.parsed_response.aggregate_results.claims[0].statement.startswith("Highest applied"))
        for call in (first, second, third, advisory.stage_outcome.calls[-1]):
            self.assertEqual(type(call).model_validate_json(call.model_dump_json()), call)
        city_calls = [call for call in comprehension.calls if call.request.group_id == "city_government"]
        (city_call,) = city_calls
        self.assertEqual(len(city_call.normalizations), 2)
        self.assertEqual(len(city_call.parsed_response.representation.evidence), 1)
        self.assertEqual(len(json.loads(city_call.raw_response)["representation"]["evidence"]), 3)

        advisory_draft, advisory_repair = advisory.stage_outcome.calls
        self.assertEqual(advisory_draft.error.issues[0].code, "advisory_evidence_scope_mismatch")
        self.assertEqual(advisory_repair.repair_targets, ("conditional_alternatives/0",))
        self.assertEqual(advisory_repair.repair_source_call_id, advisory_draft.call_id)
        self.assertLess(len(advisory_repair.messages[1].content), len(advisory_draft.messages[1].content))
        evaluated, proposed = advisory_repair.parsed_response.conditional_alternatives
        self.assertEqual(evaluated.evidence[0].field_path, ("result",))
        self.assertEqual(evaluated.evidence[0].object_id, evaluated.diagnostic_id)
        self.assertEqual(len(evaluated.evidence), 1)
        self.assertEqual(proposed.configuration, "Consider a further sensitivity check.")
        self.assertEqual(len(proposed.evidence), 1)
        self.assertEqual(len(advisory_repair.normalizations), 1)
        artifact = advisory.artifact
        self.assertEqual(type(artifact).model_validate_json(artifact.model_dump_json()), artifact)
        altered_artifact = artifact.model_dump(mode="json")
        altered_artifact["response"]["conditional_alternatives"][0]["observed_consequence"] = "Edited outcome."
        with self.assertRaisesRegex(ValidationError, "advisory_case_binding_mismatch"):
            type(artifact).model_validate_json(json.dumps(altered_artifact))
        altered_artifact["request"]["prompt_version"] = "policy-decision-advisory-v4"
        self.assertEqual(
            type(artifact).model_validate_json(json.dumps(altered_artifact)).response.conditional_alternatives[0].observed_consequence,
            "Edited outcome.",
        )

        replay = advisory_repair.model_dump(mode="json")
        replay["request"]["prompt_version"] = "policy-decision-advisory-v4"
        replay["parsed_response"]["conditional_alternatives"][0]["observed_consequence"] = "Historical prose."
        for key in ("attempt_mode", "repair_source_call_id", "repair_targets", "normalizations"):
            replay.pop(key)
        self.assertIsNone(type(advisory_repair).model_validate_json(json.dumps(replay)).attempt_mode)

        client.advisory_case = "exhaust"
        with patch("src.ai.advisory.pipeline.time.sleep"):
            exhausted = run_advisory_for_reporting_repetition(**common, reporting_outcome=reporting)
        self.assertEqual(exhausted.status, "failed")
        self.assertIsNone(exhausted.artifact)
        self.assertEqual([call.attempt_mode for call in exhausted.stage_outcome.calls], ["full", "item_repair", "item_repair"])

        snapshot = advisory_repair.input_snapshot
        catalog = evaluated_case_catalog(snapshot)
        selected_id, selected = next(iter(catalog.items()))

        def wire_for(source):
            return AdvisoryWire(
                snapshot=source, references=source.evidence_snapshot.available_evidence,
                build_messages=lambda payload, short: build_policy_decision_advisory_messages(source, payload, short),
                model=PolicyDecisionAdvisoryResponse,
                claim_rules={
                    "ImprovementProposal": {"improvement": ADVISORY_IMPROVEMENT_KINDS},
                    "EvaluatedConfiguration": {"evaluated": ADVISORY_CONFIGURATION_KINDS["evaluated"]},
                    "ProposedConfiguration": {"proposed": ADVISORY_CONFIGURATION_KINDS["proposed"]},
                },
            )

        wire = wire_for(snapshot)
        _, contract = wire.attempt()
        wire.tier = "short"
        _, short_contract = wire.attempt()
        self.assertEqual(contract.cases, short_contract.cases)
        self.assertEqual(contract.primary_ids, short_contract.primary_ids)
        sample = {"status": "evaluated", "case_id": selected_id, "evidence": []}
        payload = {
            "schema_version": "policy-decision-advisory-response-v1",
            "improvements": [], "conditional_alternatives": [sample],
        }
        forged = deepcopy(payload)
        forged["conditional_alternatives"][0]["observed_winner_ids"] = ["invented"]
        with self.assertRaises(WireValidationError):
            contract.decode(forged)
        forged["conditional_alternatives"][0] = {**sample, "case_id": "unknown"}
        with self.assertRaises(WireValidationError) as invalid:
            contract.decode(forged)
        self.assertEqual(invalid.exception.issues[0].code, "unknown_advisory_case_id")

        snapshot_data = snapshot.evidence_snapshot
        diagnostic = next(d for d in snapshot_data.diagnostics if d.diagnostic_id == selected.reference.object_id)
        other_diagnostics = tuple(d for d in snapshot_data.diagnostics if d != diagnostic)
        result_payload = deepcopy(diagnostic.result)
        selected_case = next(c for c in result_payload["cases"] if c["removed_criterion_id"] == selected.removed_criterion_id)
        selected_case["winner_ids"] = [alternative.id for alternative in snapshot_data.alternatives[:2]]
        tied_snapshot = snapshot.model_copy(update={"evidence_snapshot": snapshot_data.model_copy(update={
            "diagnostics": (*other_diagnostics, diagnostic.model_copy(update={"result": result_payload})),
        })})
        bound = evaluated_case_catalog(tied_snapshot)[selected_id].materialize()
        self.assertEqual(bound.observed_winner_ids, tuple(selected_case["winner_ids"]))
        self.assertIn("tied", bound.observed_consequence)
        selected_case["winner_ids"] = ["unrecorded-alternative"]
        self.assertNotIn(selected.identity, {case.identity for case in evaluated_case_catalog(tied_snapshot).values()})
        selected_case["winner_ids"] = list(bound.observed_winner_ids)
        result_payload["cases"].append(deepcopy(selected_case))
        ambiguous = evaluated_case_catalog(tied_snapshot)
        self.assertNotIn(selected.identity, {case.identity for case in ambiguous.values()})

        empty = snapshot.model_copy(update={"evidence_snapshot": snapshot_data.model_copy(update={"diagnostics": ()})})
        _, empty_contract = wire_for(empty).attempt()
        self.assertEqual(empty_contract.cases, {})
        self.assertNotIn("EvaluatedConfiguration", empty_contract.schema["$defs"])
        with self.assertRaises(WireValidationError):
            empty_contract.decode(payload)

        client.reject_reporting = True
        with patch("src.ai.reporting.pipeline.time.sleep"):
            rejected = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
        self.assertEqual(rejected.status, "failed")
        self.assertEqual(len(rejected.stage_outcome.calls), 3)
        self.assertIsNone(rejected.stage_outcome.calls[-1].retry)
        self.assertIsNone(rejected.artifact)
        self.assertEqual([call.attempt_mode for call in rejected.stage_outcome.calls], ["full", "full", "claim_repair"])

        client.reject_reporting = False
        client.report_case = "duplicate"
        with patch("src.ai.reporting.pipeline.time.sleep"):
            deduped = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
        self.assertEqual(deduped.status, "completed")
        (dedup_call,) = deduped.stage_outcome.calls
        self.assertEqual(dedup_call.normalizations[0].response_path, ("aggregate_results", "claims", 0, "evidence", 1))
        self.assertEqual(dedup_call.normalizations[0].code, "duplicate_evidence_id_normalized")
        self.assertEqual(
            dedup_call.parsed_response.decision_context.model_dump_json(),
            third.parsed_response.decision_context.model_dump_json(),
        )
        self.assertEqual(type(dedup_call).model_validate_json(dedup_call.model_dump_json()), dedup_call)

        client.report_case = "missing_section"
        with patch("src.ai.reporting.pipeline.time.sleep"):
            regenerated = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
        self.assertEqual(regenerated.status, "completed")
        self.assertEqual([call.attempt_mode for call in regenerated.stage_outcome.calls], ["full", "full"])
        # A saved v4 call lacks the new audit data and is validated against its own contract.
        old = dedup_call.model_dump(mode="json")
        old["request"]["prompt_version"] = "data-explanation-reporting-v4"
        old.pop("attempt_mode")
        old.pop("normalizations")
        self.assertIsNone(type(dedup_call).model_validate_json(json.dumps(old)).attempt_mode)

        client.report_case = "wrong_primary"
        with patch("src.ai.reporting.pipeline.time.sleep"):
            rescoped = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
        self.assertEqual(rescoped.status, "completed")
        bad, fixed = rescoped.stage_outcome.calls
        self.assertIn("invalid_primary_diagnostic", {issue.code for issue in bad.error.issues})
        self.assertEqual(fixed.repair_targets, ("agreement/claims/0", "influence/claims/0", "robustness/claims/0"))
        for section in ("agreement", "influence", "robustness"):
            self.assertEqual(getattr(fixed.parsed_response, section).claims[0].evidence[0].object_type, "diagnostic")

        client.report_case = "empty_section"
        with patch("src.ai.reporting.pipeline.time.sleep"):
            emptied = run_reporting_for_dcl_repetition(**common, dcl_outcome=comprehension)
        self.assertEqual(emptied.status, "failed")
        self.assertIn("wire_minItems", {issue.code for issue in emptied.stage_outcome.calls[-1].error.issues})

        snapshot = deduped.input_snapshot
        calculation = snapshot.session_calculation
        weights = calculation.metadata.applied_criterion_weights
        weight_keys = list(weights)[:2]
        ranking = calculation.ranking
        top = ranking.rankings[0]
        tied = ranking.rankings[1].model_copy(update={"closeness_coefficient": top.closeness_coefficient})
        tied_calculation = calculation.model_copy(update={
            "metadata": replace(calculation.metadata, applied_criterion_weights=dict.fromkeys(weight_keys, 0.5)),
            "ranking": ranking.model_copy(update={"rankings": [top, tied]}),
        })
        tied_headlines = headline_claims(snapshot.model_copy(update={"session_calculation": tied_calculation}))
        self.assertIn(f"({weight_keys[0]}, 0.5000)", tied_headlines[0].statement)
        self.assertIn(f"({weight_keys[1]}, 0.5000)", tied_headlines[0].statement)
        self.assertIn(f"({top.alternative_id},", tied_headlines[1].statement)
        self.assertIn(f"({tied.alternative_id},", tied_headlines[1].statement)
        self.assertTrue(tied_headlines[2].statement.endswith("0.0000."))
        single = calculation.model_copy(update={"ranking": ranking.model_copy(update={"rankings": [top]})})
        self.assertEqual(len(headline_claims(snapshot.model_copy(update={"session_calculation": single}))), 2)
        self.assertEqual(headline_claims(snapshot.model_copy(update={"session_calculation": None})), ())

    def test_report_wire_schema_enforces_hypotheses_diagnostics_and_citation_uniqueness(self):
        evidence = build_session_understanding_input(result=self.result).available_evidence[0]
        offered = {"E1": evidence}
        contract = EvidenceResponseContract(
            schema=response_schema(
                DataExplanationReport, claim_rules={"ReportClaim": REPORT_CLAIM_KINDS},
                selectors={"ReportClaim": "claim_type"},
                reporting_sections={"agreement": True, "influence": False, "robustness": False},
                evidence_ids=tuple(offered),
            ),
            offered=offered,
        )
        claim = {
            "claim_kind": "fact", "claim_type": "computed_result", "confidence": "high",
            "evidence": ["E1"], "statement": "A recorded result.", "verification_needed": None,
            "source_finding_ids": [], "assumptions": [], "uncertainties": [], "caveats": [],
        }
        report = {
            name: {"heading": name, "claims": [dict(claim)]}
            for name in ("executive_summary", "decision_context", "aggregate_results",
                         "stakeholder_patterns", "methodology", "limitations", "agreement")
        }
        report.update(schema_version="reporting-response-v1", influence=None, robustness=None)
        report["limitations"]["claims"][0].update(
            claim_type="contextual_interpretation", claim_kind="hypothesis", confidence="medium",
            verification_needed="Compare with an independently measured outcome.",
        )
        decoded = DataExplanationReport.model_validate_json(json.dumps(contract.decode(report)))
        self.assertEqual(decoded.limitations.claims[0].evidence, (evidence,))

        cases = (
            ("missing label", "decision_context", {"claim_kind": None}, "wire_anyOf"),
            ("empty evidence", "limitations", {"evidence": []}, "wire_anyOf"),
            ("hypothesis outside limitations", "executive_summary", report["limitations"]["claims"][0], "wire_anyOf"),
            ("duplicate citation", "methodology", {"evidence": ["E1", "E1"]}, "duplicate_evidence_id"),
        )
        for label, section, update, code in cases:
            with self.subTest(label=label):
                invalid = deepcopy(report)
                invalid[section]["claims"][0].update(update)
                with self.assertRaises(WireValidationError) as rejected:
                    contract.decode(invalid)
                self.assertIn(code, {issue.code for issue in rejected.exception.issues})

        report["agreement"] = None
        with self.assertRaises(WireValidationError) as rejected:
            contract.decode(report)
        self.assertEqual(rejected.exception.issues[0].response_path, ("agreement",))

    def test_unknown_calculation_group_is_rejected(self):
        result = deepcopy(self.result)

        unexpected = deepcopy(result.mcdm.groups[0])
        unexpected.entity_id = "unknown_group"

        result.mcdm.groups.append(unexpected)

        target_group = result.inputs[
            "session"
        ]["stakeholder_groups"][0]["id"]

        with self.assertRaisesRegex(
            ValueError,
            "calculations reference unknown",
        ):
            build_group_profile_input(
                result=result,
                group_id=target_group,
            )

    def test_duplicate_diagnostic_ids_are_rejected(self):
        target_group = self.result.inputs[
            "session"
        ]["stakeholder_groups"][0]["id"]

        diagnostic = DiagnosticContext(
            diagnostic_id="agreement",
            kind="agreement",
            method="synthetic-test",
            entity_ids=(target_group,),
            status="not_run",
            result=None,
            limitations=("Test diagnostic.",),
        )

        with self.assertRaisesRegex(
            ValueError,
            "unique identifiers",
        ):
            build_group_profile_input(
                result=self.result,
                group_id=target_group,
                diagnostics=(
                    diagnostic,
                    diagnostic,
                ),
            )

    def test_diagnostic_for_another_group_is_rejected(self):
        group_ids = [
            group["id"]
            for group in self.result.inputs[
                "session"
            ]["stakeholder_groups"]
        ]

        target_group = group_ids[0]
        other_group = group_ids[1]

        diagnostic = DiagnosticContext(
            diagnostic_id="agreement",
            kind="agreement",
            method="synthetic-test",
            entity_ids=(other_group,),
            status="not_run",
            result=None,
            limitations=("Test diagnostic.",),
        )

        with self.assertRaisesRegex(
            ValueError,
            "must cover the target group",
        ):
            build_group_profile_input(
                result=self.result,
                group_id=target_group,
                diagnostics=(diagnostic,),
            )
