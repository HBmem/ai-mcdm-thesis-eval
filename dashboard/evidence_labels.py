"""Presentation labels for structured evidence IDs within one numerical run."""
from dashboard.catalog import object_of, objects


COLLECTIONS = {"criterion": "criteria", "alternative": "alternatives", "group": "stakeholder_groups"}
MAP_FIELDS = {
    "applied_weights": "criterion", "baseline_applied_weights": "criterion",
    "applied_criterion_weights": "criterion", "effective_voting_powers": "group",
    "score_deltas": "alternative", "rank_deltas": "alternative",
}


def name_index(numerical):
    names = {kind: {} for kind in COLLECTIONS}
    session = object_of(object_of(numerical.result.get("inputs")).get("session"))
    for kind, collection in COLLECTIONS.items():
        for row in objects(session.get(collection)):
            _add(names[kind], row.get("id"), row.get("name"))
    for entity in numerical.entities.values():
        for kind, parent, field in (("criterion", "weighting", "criterion_weights"),
                                    ("alternative", "ranking", "rankings")):
            for row in objects(object_of(entity.get(parent)).get(field)):
                _add(names[kind], row.get(f"{kind}_id"), row.get(f"{kind}_name"))
    return names


def _add(mapping, identifier, name):
    if isinstance(identifier, str) and isinstance(name, str) and name.strip():
        mapping.setdefault(identifier, name)


def field_kind(field):
    if field == "related_criteria" or field.endswith(("criterion_id", "criterion_ids")):
        return "criterion"
    if field.endswith(("alternative_id", "alternative_ids", "winner_ids", "_removal_ids")):
        return "alternative"
    if field.endswith(("group_id", "group_ids")):
        return "group"
    return ""


def label_id(names, kind, identifier):
    if not isinstance(identifier, str):
        return str(identifier)
    found = names.get(kind, {}).get(identifier)
    return f"{found} ({identifier})" if found else f"{identifier} (name unavailable)"


def evidence_display(value, names, path=(), *, object_kind=""):
    """Create a labeled copy for display, preserving original values and pointers."""
    # Paths include indices for list elements and map keys for scalar citations.
    fields = [part for part in path if isinstance(part, str)]
    field = fields[-1] if fields else ""
    if len(fields) > 1 and fields[-2] in MAP_FIELDS:
        return {label_id(names, MAP_FIELDS[fields[-2]], field): value}
    if field == "id":
        kind = object_kind or next((kind for kind, collection in COLLECTIONS.items()
                                    if collection in fields[:-1]), "")
        if kind in COLLECTIONS and isinstance(value, str):
            return label_id(names, kind, value)
    if field == "parameter" and ("scenario_constraints" in fields or "constraints" in fields):
        if isinstance(value, str) and value in names["criterion"]:
            return label_id(names, "criterion", value)
    return _display(value, names, field)


def _display(value, names, field):
    kind = field_kind(field)
    if isinstance(value, list):
        return [_display(item, names, field) for item in value]
    if isinstance(value, dict):
        if field in MAP_FIELDS:
            return {label_id(names, MAP_FIELDS[field], key): item for key, item in value.items()}
        labeled = {}
        identifiers = {}
        if field in COLLECTIONS.values() and isinstance(value.get("id"), str):
            kind = next(kind for kind, collection in COLLECTIONS.items() if field == collection)
            identifier = value["id"]
            labeled["name"] = names[kind].get(identifier) or f"{identifier} (name unavailable)"
            identifiers["id"] = identifier
        for key, item in value.items():
            key_kind = field_kind(key)
            if key_kind and isinstance(item, str) and key.endswith("_id"):
                label_key = key[:-3] + "_name"
                labeled[label_key] = names[key_kind].get(item) or f"{item} (name unavailable)"
                identifiers[key] = item
        for key, item in value.items():
            if key not in identifiers and key not in labeled:
                labeled[key] = _display(item, names, key)
        return {**labeled, **identifiers}
    if kind and isinstance(value, str):
        return label_id(names, kind, value)
    return value
