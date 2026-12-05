"""Load AI repetitions, stage artifacts and reviewable claims."""
from dataclasses import dataclass
import re

from dashboard.catalog import READ_ERRORS, object_of, objects, read_json, safe_path


STAGES = {
    "Session understanding": "data_comprehension/session_understanding",
    "Stakeholder group profiles": "data_comprehension/group_profiles/groups",
    "Session profile": "data_comprehension/session_profile",
    "Explanation report": "data_explanation_reporting",
    "Decision advisory": "policy_decision_advisory",
}
STATUS_KEYS = dict(zip(STAGES, (
    "session_understanding", "stakeholder_group_profiles", "session_profile",
    "data_explanation_reporting", "policy_decision_advisory",
)))


@dataclass(frozen=True)
class StageArtifact:
    path: str
    export: dict

    @property
    def data(self):
        return self.export["artifact"]


@dataclass(frozen=True)
class Claim:
    body: dict
    review: str = ""
    reference_status: str = ""
    finding_id: str = ""


@dataclass(frozen=True)
class AIRun:
    repetitions: tuple
    execution: dict


def load_ai(run, execution):
    numbers = {
        int(key) for key in object_of(execution.get("ai_repetitions"))
        if re.fullmatch(r"[0-9]{1,9}", key) and int(key) > 0
    }
    if run.directory:
        try:
            root = safe_path(run.directory, "ai/repetitions")
            if root.is_dir():
                numbers.update(
                    int(path.name[1:]) for path in root.iterdir()
                    if re.fullmatch(r"r[0-9]{3,9}", path.name) and path.is_dir()
                )
        except READ_ERRORS:
            pass
    return AIRun(tuple(sorted(numbers - {0})), execution)


def load_stage(run, repetition, stage, pipeline=None):
    if run.directory is None:
        return {}, (), []
    root = f"ai/repetitions/r{repetition:03d}/{STAGES[stage]}"
    groups = stage == "Stakeholder group profiles"
    roots, artifacts, issues, audits = [], {}, [], []
    if groups and pipeline:
        summary = object_of(object_of(pipeline.execution.get("ai_repetitions")).get(str(repetition)))
        expected_groups = summary.get("expected_group_ids")
        for group in expected_groups if isinstance(expected_groups, list) else []:
            if isinstance(group, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", group) and group not in {".", ".."}:
                roots.append((group, f"{root}/{group}"))
    try:
        directory = safe_path(run.directory, root)
        if groups and directory.is_dir():
            roots.extend((p.name, f"{root}/{p.name}") for p in sorted(directory.iterdir()) if p.is_dir())
        elif not groups:
            roots = [("", root)]
    except READ_ERRORS:
        issues.append(f"Unreadable stage directory: {root}")
    if groups:
        artifacts.update(dict.fromkeys(key for key, _ in roots))
    for key, relative in dict.fromkeys(roots):
        path = f"{relative}/artifact.json"
        try:
            export = read_json(run.directory, path)
            data = object_of(export.get("artifact"))
            request = object_of(data.get("request"))
            expected = STATUS_KEYS[stage] if not groups else "stakeholder_group_profile"
            wrapper = {
                "Explanation report": "data-explanation-report-artifact-export-v1",
                "Decision advisory": "advisory-artifact-export-v1",
            }.get(stage, "dcl-artifact-export-v1")
            payload = data.get("report" if stage == "Explanation report" else "response")
            if (export.get("schema_version") != wrapper or not isinstance(payload, dict)
                    or (request.get("run_id"), request.get("ai_repetition"), request.get("stage"))
                    != (run.run_id, repetition, expected)
                    or (groups and request.get("group_id") != key)):
                raise ValueError("Unsupported artifact or mismatched stage identity")
            if stage == "Decision advisory" and payload.get("schema_version") not in (
                "policy-decision-advisory-response-v1", "policy-decision-advisory-response-v2"
            ):
                raise ValueError("Unsupported advisory response")
            if stage == "Explanation report" and payload.get("schema_version") != "reporting-response-v1":
                raise ValueError("Unsupported reporting response")
            artifacts[key] = StageArtifact(path, export)
        except FileNotFoundError:
            pass
        except READ_ERRORS:
            issues.append(f"Malformed, unsupported, or inaccessible artifact: {path}")
        for kind in ("calls", "responses"):
            try:
                folder = safe_path(run.directory, f"{relative}/{kind}")
                if folder.is_dir():
                    audits.extend(f"{relative}/{kind}/{p.name}" for p in sorted(folder.glob("*.json")))
            except READ_ERRORS:
                issues.append(f"Unreadable audit directory: {relative}/{kind}")
    return artifacts, tuple(issues), audits


def sections(artifact):
    data = artifact.data
    report = object_of(data.get("report"))
    payload = object_of(data.get("response"))
    review = str(object_of(data.get("content_review")).get("status") or "")
    if report:
        return {
            key: (str(section.get("heading") or key), [Claim(item, review) for item in objects(section.get("claims"))])
            for key, section in report.items() if isinstance(section, dict)
        }
    findings = {}
    for finding in objects(data.get("findings")):
        path = finding.get("response_path")
        if isinstance(path, list) and all(type(part) in (str, int) for part in path):
            findings[tuple(path)] = finding
    result = {}
    for key, value in payload.items():
        if key == "policy_options_gap" and isinstance(value, str):
            value = {"statement": value, "claim_kind": "evidence_gap"}
        if not isinstance(value, (dict, list)):
            continue
        claims = []
        for index, body in enumerate(value if isinstance(value, list) else [value]):
            if not isinstance(body, dict):
                continue
            path = (key, index) if isinstance(value, list) else (key,)
            finding = findings.get(path, {})
            claims.append(Claim(
                body, str(object_of(finding.get("content_review")).get("status") or review),
                str(finding.get("reference_status") or ""), str(finding.get("finding_id") or ""),
            ))
        result[key] = (key.replace("_", " ").capitalize(), claims)
    return result
