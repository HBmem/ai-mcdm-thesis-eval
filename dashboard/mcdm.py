"""Saved numerical results and numerical source locations."""
from dataclasses import dataclass

from dashboard.catalog import READ_ERRORS, RunSummary, object_of, objects, read_json, read_value, safe_path


@dataclass(frozen=True)
class MCDMRun:
    summary: RunSummary
    result: dict
    entities: dict
    locations: dict
    issues: tuple
    inputs_source: str = "result.json"


def load_mcdm(run):
    result, issues = {}, []
    if run.directory is None:
        return MCDMRun(run, {}, {}, {}, (run.availability,))
    try:
        result = read_json(run.directory, "result.json")
        if (result.get("schema_version"), result.get("run_id"), result.get("case_key")) != (
            "2.0", run.run_id, run.case
        ):
            result = {}
            issues.append("Result schema or identity does not match the catalog.")
    except READ_ERRORS:
        issues.append("Result snapshot is missing or unreadable.")

    result = dict(result)
    inputs_source = "result.json"
    for field, relative, expected in (
        ("execution", "metadata/execution.json", dict),
        ("provenance", "metadata/provenance.json", dict),
        ("assertions", "assertions/results.json", list),
        ("comparison", "comparisons/results.json", (dict, type(None))),
        ("inputs", "inputs/resolved.json", dict),
    ):
        if field in result:
            continue
        try:
            value = read_value(run.directory, relative)
            if not isinstance(value, expected):
                raise ValueError("Unexpected sidecar structure")
            result[field] = value
            if field == "inputs":
                inputs_source = relative
        except FileNotFoundError:
            continue
        except READ_ERRORS:
            issues.append(f"Unreadable {relative}")

    mcdm = object_of(result.get("mcdm"))
    entities, locations = {}, {}
    for scope, field in (("session", "session"), ("group", "groups"), ("participant", "participants")):
        source = mcdm.get(field)
        rows = [((), source)] if scope == "session" else [
            ((i,), value) for i, value in enumerate(source if isinstance(source, list) else [])
        ]
        for suffix, entity in rows:
            entity_id = object_of(entity).get("entity_id")
            if not isinstance(entity_id, str):
                continue
            key = (scope, entity_id)
            entities[key] = entity
            locations[key] = {"": ("result.json", ("mcdm", field, *suffix))}

    # Sidecars can survive an interrupted checkpoint; the snapshot takes precedence.
    for scope, folder in (("session", "session"), ("group", "groups"), ("participant", "participants")):
        try:
            base = safe_path(run.directory, f"mcdm/{folder}")
            directories = [base] if scope == "session" else sorted(base.iterdir()) if base.is_dir() else []
        except READ_ERRORS:
            issues.append(f"Cannot scan {scope} sidecars.")
            continue
        for directory in directories:
            key = (scope, run.case if scope == "session" else directory.name)
            if key in entities:
                continue
            entity, paths = {"scope": scope, "entity_id": key[1]}, {}
            for name in ("ranking", "weighting", "metadata", "pairwise_matrix"):
                relative = directory.relative_to(run.directory) / f"{name}.json"
                try:
                    value = read_value(run.directory, relative)
                    if name == "pairwise_matrix" and not isinstance(value, list):
                        raise ValueError("Expected a matrix array")
                    if name != "pairwise_matrix" and value is not None and not isinstance(value, dict):
                        raise ValueError("Expected an entity result object")
                    entity[name] = value
                    paths[name] = (relative.as_posix(), ())
                except FileNotFoundError:
                    continue
                except READ_ERRORS:
                    issues.append(f"Unreadable {relative.as_posix()}")
            if paths:
                entities[key], locations[key] = entity, paths
    return MCDMRun(run, result, entities, locations, tuple(issues), inputs_source)


def ranking(entity):
    return objects(object_of(entity.get("ranking")).get("rankings"))


def comparison(left, right, identity, measures):
    def index(rows):
        return {row[identity]: row for row in rows if isinstance(row.get(identity), str)}

    a, b = index(left), index(right)
    for key in dict.fromkeys((*a, *b)):
        row = {identity: key}
        for measure in measures:
            old, new = a.get(key, {}).get(measure), b.get(key, {}).get(measure)
            row[f"Left {measure}"] = old
            row[f"Right {measure}"] = new
            row[f"Δ {measure}"] = new - old if type(old) in (int, float) and type(new) in (int, float) else None
        yield row
