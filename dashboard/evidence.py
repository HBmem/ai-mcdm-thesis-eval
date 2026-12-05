"""Resolve structured citations against the exact artifact input and saved MCDM."""
from dataclasses import dataclass

from dashboard.catalog import object_of


def at(value, path):
    for part in path:
        if isinstance(value, dict) and isinstance(part, str):
            value = value[part]
        elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
            value = value[part]
        else:
            raise KeyError(part)
    return value


def pointer(path):
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in path)


def locate(root, candidates, id_field, object_id):
    matches = []
    for path in candidates:
        try:
            value = at(root, path)
        except KeyError:
            continue
        rows = enumerate(value) if isinstance(value, list) else [(None, value)]
        for index, row in rows:
            candidate = object_of(row)
            suffix = (*path, index) if index is not None else path
            if candidate.get(id_field) == object_id:
                matches.append(suffix)
    if len(matches) != 1:
        raise KeyError(object_id)
    return matches[0]


def snapshot_of(artifact):
    path = ("artifact", "input_snapshot")
    snapshot = object_of(at(artifact.export, path))
    if "evidence_snapshot" in snapshot:
        path += ("evidence_snapshot",)
        snapshot = object_of(snapshot.get("evidence_snapshot"))
    return snapshot, path


def snapshot_location(snapshot, kind, identifier):
    if kind == "processing" and identifier == "mcdm_processing":
        return ("processing",)
    if kind == "scenario":
        return locate(snapshot, [("scenario",)], "scenario_id", identifier)
    if kind in {"objective", "assumption", "constraint"}:
        return locate(snapshot, [("scenario", kind + "s")], "id", identifier)
    if kind in {"criterion", "alternative"}:
        collection = "criteria" if kind == "criterion" else "alternatives"
        return locate(snapshot, [(collection,)], "id", identifier)
    if kind == "diagnostic":
        return locate(snapshot, [("diagnostics",)], "diagnostic_id", identifier)
    groups = snapshot.get("groups")
    indexes = range(len(groups)) if isinstance(groups, list) else ()
    if kind == "group":
        return locate(snapshot, [("group",), ("groups",), *(
            ("groups", i, "group") for i in indexes
        )], "id", identifier)
    if kind == "calculation":
        return locate(snapshot, [("calculation",), ("session_calculation",), *(
            ("groups", i, "calculation") for i in indexes
        )], "entity_id", identifier)
    raise KeyError(kind)


@dataclass(frozen=True)
class ResolvedEvidence:
    value: object
    file: str
    path: tuple
    state: str
    section: str
    entity: str = ""
    scope: str = ""
    numerical_file: str = ""
    numerical_path: tuple = ()
    numerical_value: object = None


def resolve(artifact, reference, mcdm):
    kind, identifier, fields = (reference.get(k) for k in ("object_type", "object_id", "field_path"))
    if not isinstance(kind, str) or not isinstance(identifier, str) or not isinstance(fields, list) or not fields:
        return None
    if not all(type(field) in (int, str) for field in fields):
        return None
    try:
        snapshot, prefix = snapshot_of(artifact)
        base = snapshot_location(snapshot, kind, identifier)
        value = at(snapshot, (*base, *fields))
    except KeyError:
        return None
    path = (*prefix, *base, *fields)
    origin = snapshot.get("input_origin") or object_of(artifact.data.get("request")).get("input_origin")
    if kind == "diagnostic":
        state = "Reported diagnostic snapshot" if origin == "reported" else "Saved diagnostic snapshot"
        return ResolvedEvidence(value, artifact.path, path, state, "Diagnostics")
    if kind == "calculation":
        scope = object_of(at(snapshot, base)).get("scope")
        if scope not in ("session", "group"):
            return ResolvedEvidence(value, artifact.path, path, "Saved AI input only", "")
        key = (scope, identifier)
        locations = mcdm.locations.get(key, {})
        field = fields[0]
        try:
            numerical_value = at(mcdm.entities[key], fields)
            file, location = locations[""] if "" in locations else locations[field]
            tail = fields if "" in locations else fields[1:]
        except KeyError:
            return ResolvedEvidence(value, artifact.path, path, "Numerical source unavailable", "Calculations", identifier, scope)
        state = "Matches saved MCDM" if value == numerical_value else "Differs from saved MCDM"
        return ResolvedEvidence(value, artifact.path, path, state, "Calculations", identifier, scope,
                                file, (*location, *tail), numerical_value)
    input_paths = {
        "criterion": ("session", "criteria"), "alternative": ("session", "alternatives"),
        "group": ("session", "stakeholder_groups"), "objective": ("scenario_objectives",),
        "constraint": ("scenario_constraints",), "assumption": ("scenario_assumptions",),
    }
    inputs = object_of(mcdm.result.get("inputs"))
    try:
        if kind in input_paths:
            numerical_path = (*locate(inputs, [input_paths[kind]], "id", identifier), *fields)
        elif kind == "processing":
            numerical_path = ("processing", *fields)
        elif kind == "scenario":
            aliases = {"scenario_id": "scenario_id", "title": "name", "description": "scenario_description",
                       "decision_question": "scenario_policy_question", "context": "scenario_context",
                       "objectives": "scenario_objectives", "assumptions": "scenario_assumptions",
                       "constraints": "scenario_constraints"}
            numerical_path = (aliases[fields[0]], *fields[1:])
        else:
            raise KeyError(kind)
        original = at(inputs, numerical_path)
    except KeyError:
        return ResolvedEvidence(value, artifact.path, path, "Saved AI input only", "")
    state = "Matches saved input" if value == original else "Differs from saved input"
    if mcdm.inputs_source == "result.json":
        numerical_path = ("inputs", *numerical_path)
    return ResolvedEvidence(value, artifact.path, path, state, "Inputs", numerical_file=mcdm.inputs_source,
                            numerical_path=numerical_path, numerical_value=original)
