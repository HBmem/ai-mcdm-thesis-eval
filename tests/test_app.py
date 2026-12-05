import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

from streamlit.testing.v1 import AppTest

from dashboard.ai import load_ai, load_stage, sections
from dashboard.catalog import scan
from dashboard.evidence import pointer, resolve
from dashboard.evidence_labels import evidence_display, name_index
from dashboard.mcdm import comparison, load_mcdm
from dashboard.model_metadata import UNKNOWN, metadata, run_models


APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def saved_run(self, batch="batch", run_id="run-1", score=0.9, case="S00"):
        directory = f"experiments/{case}/control/r001/{run_id}"
        self.write(f"{batch}/manifest.json", {
            "schema_version": "1.0",
            "created_at": "2026-11-30T00:00:00Z",
            "runs": {f"{case}/control#r001": {
                "case_key": f"{case}/control", "run_id": run_id, "status": "passed", "directory": directory,
            }},
        })
        self.write(f"{batch}/{directory}/result.json", {
            "schema_version": "2.0", "run_id": run_id, "case_key": f"{case}/control",
            "name": "Transport options", "status": "passed",
            "mcdm": {"session": {"entity_id": f"{case}/control", "scope": "session",
                                 "weighting": {"criterion_weights": [{"criterion_id": "C1", "weight": 1.0}]},
                                 "metadata": {"applied_criterion_weights": {"C1": 1.0}},
                                 "ranking": {"rankings": [{"alternative_id": "A", "rank": 1,
                                                           "alternative_name": "Bus",
                                                           "closeness_coefficient": score}]}}},
            "inputs": {"session": {"criteria": [{"id": "C1", "name": "Travel time", "unit": "minutes"}]}},
            "execution": {"ai_status": "completed", "ai_repetitions": {"1": {"stages": {"session_profile": "completed"}}}},
        })
        return f"{batch}/{directory}"

    def saved_profile(self, directory, run_id="run-1", repetition=1, score=0.8, model=None):
        citation = {"object_type": "calculation", "object_id": "S00/control",
                    "field_path": ["ranking", "rankings", 0, "closeness_coefficient"]}
        claim = {"statement": "A ranks first.", "claim_kind": "fact", "confidence": "high",
                 "assessment": "supported", "evidence": [citation]}
        path = f"ai/repetitions/r{repetition:03d}/data_comprehension/session_profile/artifact.json"
        self.write(f"{directory}/{path}", {
            "schema_version": "dcl-artifact-export-v1",
            "artifact": {
                "request": {"run_id": run_id, "ai_repetition": repetition, "stage": "session_profile",
                            "input_origin": "reported"},
                "receipt": {"returned_model": model} if model else {},
                "input_snapshot": {"criteria": [{"id": "C1", "unit": "minutes"}], "calculation": {
                    "entity_id": "S00/control", "scope": "session",
                    "ranking": {"rankings": [{"alternative_id": "A", "rank": 1,
                                              "closeness_coefficient": score}]}},
                    "diagnostics": [{"diagnostic_id": "session:margin", "kind": "score_margin",
                                     "status": "completed", "result": {"gap": 0.2}}]},
                "response": {"ranking": claim},
                "findings": [{"response_path": ["ranking"], "reference_status": "validated",
                              "content_review": {"status": "rejected"}}],
            },
        })
        return citation

    def run_app(self, app=None):
        if app is None:
            app = AppTest.from_file(str(APP), default_timeout=15)
        with patch.object(sys, "argv", ["app.py", "--results", str(self.root)]):
            app.run()
        self.assertFalse(app.exception, [element.value for element in app.exception])
        return app

    def test_empty_results(self):
        app = self.run_app()
        self.assertIn("No saved experiment runs", app.info[0].value)

    def test_catalog_keeps_valid_and_partial_runs(self):
        self.saved_run()
        self.write("unsupported/manifest.json", {"schema_version": "1.0", "runs": []})
        self.write("broken/manifest.json", {"schema_version": "unknown"})
        self.write("partial/manifest.json", {"schema_version": "1.0", "runs": {
            "pending": {"case_key": "pending", "status": "pending"},
            "missing": {"case_key": "missing", "run_id": "missing", "directory": "missing"},
            "unsafe": {"case_key": "unsafe", "run_id": "unsafe", "directory": "../batch"},
        }})
        catalog, warnings = scan(self.root)
        by_case = {run.case: run for run in catalog if run.case}
        self.assertEqual(by_case["S00/control"].availability, "Saved")
        self.assertEqual(by_case["pending"].availability, "Pending")
        self.assertEqual(by_case["missing"].availability, "Missing result snapshot")
        self.assertIsNone(by_case["unsafe"].directory)
        self.assertTrue(warnings)

    def test_stage_isolation_and_reported_evidence(self):
        directory = self.saved_run()
        citation = self.saved_profile(directory, repetition=2)
        bad = self.write(f"{directory}/ai/repetitions/r002/data_explanation_reporting/artifact.json", {})
        bad.write_text("{", encoding="utf-8")
        run = scan(self.root)[0][0]
        mcdm = load_mcdm(run)
        pipeline = load_ai(run, mcdm.result["execution"])
        self.assertEqual(pipeline.repetitions, (1, 2))
        profile = load_stage(run, 2, "Session profile")[0][""]
        self.assertTrue(load_stage(run, 2, "Explanation report")[1])
        claim = sections(profile)["ranking"][1][0]
        self.assertEqual(claim.review, "rejected")
        self.assertEqual(claim.body["confidence"], "high")
        item = resolve(profile, citation, mcdm)
        self.assertEqual((item.value, item.numerical_value), (0.8, 0.9))
        self.assertEqual(item.state, "Differs from saved MCDM")
        self.assertEqual(pointer(item.numerical_path), "/mcdm/session/ranking/rankings/0/closeness_coefficient")
        self.assertIsNone(resolve(profile, {**citation, "field_path": ["absent"]}, mcdm))
        diagnostic = resolve(profile, {"object_type": "diagnostic", "object_id": "session:margin",
                                       "field_path": ["result", "gap"]}, mcdm)
        self.assertEqual((diagnostic.value, diagnostic.section), (0.2, "Diagnostics"))
        criterion = resolve(profile, {"object_type": "criterion", "object_id": "C1",
                                      "field_path": ["unit"]}, mcdm)
        self.assertEqual((criterion.value, criterion.section), ("minutes", "Inputs"))
        self.assertEqual(pointer(criterion.numerical_path), "/inputs/session/criteria/0/unit")

    def test_comparison_keeps_missing_values(self):
        rows = list(comparison([{"id": "A", "rank": 1}, {"id": "B", "rank": 2}],
                               [{"id": "A", "rank": 2}], "id", ("rank",)))
        self.assertEqual([row["Δ rank"] for row in rows], [1, None])

    def test_model_receipt_has_precedence_and_settings_keep_zero(self):
        item = metadata({
            "receipt": {"returned_model": "vendor/snapshot", "requested_model": "vendor/latest",
                        "model_version": "1.2"},
            "request": {"prompt_version": "prompt-v3", "parameters": {"temperature": 0}},
        }, batch={"provider": "openrouter", "model": "vendor/latest", "max_tokens": 1})
        self.assertEqual((item.name, item.requested), ("vendor/snapshot", "vendor/latest"))
        self.assertEqual((item.provider, item.provider_source), ("openrouter", "Batch configuration"))
        self.assertEqual((item.version, item.prompt_version), ("1.2", "prompt-v3"))
        self.assertEqual(item.settings, (("temperature", 0, "Request"),))
        self.assertEqual(metadata({}).name, UNKNOWN)
        self.assertEqual(metadata({"receipt": {"requested_model": "vendor/model"}}).name, "vendor/model")
        self.assertEqual(metadata({"receipt": {"returned_model": "x"}}, batch={"model": "y", "provider": "z"}).provider, "")

    def test_nested_evidence_labels_preserve_ids_and_values(self):
        run_dir = self.saved_run()
        self.saved_profile(run_dir)
        numerical = load_mcdm(scan(self.root)[0][0])
        names = name_index(numerical)
        original = {"cases": [{"winner_ids": ["A", "B"], "applied_weights": {"C1": 0.25},
                               "alternative_changes": [{"alternative_id": "A", "score_delta": -0.5}]}]}
        row = evidence_display(original, names)["cases"][0]
        self.assertEqual(row["winner_ids"], ["Bus (A)", "B (name unavailable)"])
        self.assertEqual(row["applied_weights"], {"Travel time (C1)": 0.25})
        change = row["alternative_changes"][0]
        self.assertEqual(list(change)[0], "alternative_name")
        self.assertEqual((change["alternative_name"], change["alternative_id"], change["score_delta"]),
                         ("Bus", "A", -0.5))
        self.assertEqual(original["cases"][0]["winner_ids"], ["A", "B"])
        self.assertEqual(evidence_display("C1", names, ("criteria", 0, "id")), "Travel time (C1)")

    def test_model_filters_cross_experiments_and_keep_mixed_runs(self):
        mixed = self.saved_run()
        self.saved_profile(mixed, model="Model A")
        self.saved_profile(mixed, repetition=2, model="Model B")
        other = self.saved_run("other", "run-2", case="S01")
        self.saved_profile(other, run_id="run-2", model="Model B")
        self.saved_run("unknown", "run-3")
        first = next(run for run in scan(self.root)[0] if run.run_id == "run-1")
        self.assertEqual(run_models(self.root, first), ("Model A", "Model B"))
        app = self.run_app()
        app.multiselect[0].select("Model A")
        self.run_app(app)
        self.assertEqual(app.dataframe[0].value["Run ID"].tolist(), ["run-1"])
        app.switch_page("dashboard/pages/compare.py")
        self.run_app(app)
        app.selectbox(key="compare_left_model").select("Model A")
        app.selectbox(key="compare_right_model").select("Model B")
        self.run_app(app)
        self.assertTrue(app.selectbox(key="compare_left").value.endswith("/run-1"))
        self.assertTrue(app.selectbox(key="compare_right").value.endswith("/run-2"))

    def test_reads_sidecars_when_snapshot_is_missing(self):
        directory = self.saved_run()
        citation = self.saved_profile(directory)
        (self.root / directory / "result.json").unlink()
        self.write(f"{directory}/mcdm/session/ranking.json",
                   {"rankings": [{"alternative_id": "A", "closeness_coefficient": 0.9}]})
        self.write(f"{directory}/mcdm/session/pairwise_matrix.json", [[1.0]])
        run = scan(self.root)[0][0]
        numerical = load_mcdm(run)
        artifact = load_stage(run, 1, "Session profile")[0][""]
        item = resolve(artifact, citation, numerical)
        self.assertEqual(item.numerical_file, "mcdm/session/ranking.json")
        self.assertEqual(numerical.entities[("session", run.case)]["pairwise_matrix"], [[1.0]])
        self.assertTrue(numerical.issues)

    def test_both_advisory_versions_and_bad_version(self):
        directory = self.saved_run()
        run = scan(self.root)[0][0]
        path = f"{directory}/ai/repetitions/r001/policy_decision_advisory/artifact.json"
        for version, subject in (("v1", "improvements"), ("v2", "evaluation_improvements")):
            with self.subTest(version=version):
                self.write(path, {"schema_version": "advisory-artifact-export-v1", "artifact": {
                    "request": {"run_id": run.run_id, "ai_repetition": 1, "stage": "policy_decision_advisory"},
                    "response": {"schema_version": f"policy-decision-advisory-response-{version}",
                                 subject: [{"issue": "Test the assumptions.", "confidence": "low"}]},
                }})
                artifact = load_stage(run, 1, "Decision advisory")[0][""]
                self.assertEqual(sections(artifact)[subject][1][0].body["confidence"], "low")
        self.write(path, {"schema_version": "advisory-artifact-export-v1", "artifact": {
            "request": {"run_id": run.run_id, "ai_repetition": 1, "stage": "policy_decision_advisory"},
            "response": {"schema_version": ["malformed"]},
        }})
        self.assertTrue(load_stage(run, 1, "Decision advisory")[1])

    def test_pages_and_evidence_destination(self):
        directory = self.saved_run()
        self.saved_profile(directory)
        self.write(f"{directory}/ai/repetitions/r001/data_comprehension/session_profile/calls/a001.json",
                   {"status": "completed", "api_key": "fixture-secret-value"})
        self.saved_profile(self.saved_run("second", "run-2", score=0.7), run_id="run-2")
        files = {p: p.stat().st_mtime_ns for p in self.root.rglob("*.json")}
        app = self.run_app()
        self.assertEqual(len(app.dataframe[0].value), 2)
        app.switch_page("dashboard/pages/mcdm.py")
        run = next(run for run in scan(self.root)[0] if run.run_id == "run-1")
        app.query_params.update(
            run=run.key, section="Calculations", scope="session", entity="S00/control",
            source="result.json", field="/mcdm/session/ranking/rankings/0/closeness_coefficient",
        )
        self.run_app(app)
        self.assertTrue(any(element.value == "0.9" for element in app.text))
        app.switch_page("dashboard/pages/ai.py")
        self.run_app(app)
        app.selectbox(key="ai_stage").select("Session profile")
        self.run_app(app)
        self.assertTrue(any(element.value == "A ranks first." for element in app.text))
        app.session_state["ai_stage_details_ranking_0_evidence"] = True
        self.run_app(app)
        link = next(item for item in app.page_link if item.label == "Open source in MCDM results")
        self.assertEqual(parse_qs(link.query_string)["run"], [run.key])
        app.session_state["ai_stage_details_raw"] = True
        self.run_app(app)
        self.assertTrue(app.json)
        app.session_state["ai_audit"] = True
        self.run_app(app)
        self.assertTrue(any("[REDACTED]" in element.value for element in app.json))
        self.assertTrue(all("fixture-secret-value" not in element.value for element in app.json))
        app.switch_page("dashboard/pages/compare.py")
        self.run_app(app)
        self.assertEqual(len(app.dataframe), 3)
        app.get("segmented_control")[0].set_value("AI interpretation")
        self.run_app(app)
        app.selectbox(key="compare_stage").select("Session profile")
        self.run_app(app)
        self.assertEqual(sum(element.value == "A ranks first." for element in app.text), 2)
        self.assertEqual(files, {p: p.stat().st_mtime_ns for p in files})
