"""Read model attribution from saved AI records and configuration."""
from dataclasses import dataclass
from functools import lru_cache

from dashboard.catalog import READ_ERRORS, object_of, read_json, safe_path
from src.common.privacy import sanitize


UNKNOWN = "Unknown model"
SETTINGS = ("temperature", "top_p", "seed", "max_tokens", "max_completion_tokens",
            "frequency_penalty", "presence_penalty", "reasoning_effort")


def saved_text(*values):
    return next((sanitize(value.strip()) for value in values
                 if isinstance(value, str) and value.strip()), "")


@dataclass(frozen=True)
class ModelMetadata:
    returned: str
    requested: str
    provider: str
    provider_source: str
    version: str
    prompt_version: str
    settings: tuple

    @property
    def name(self):
        return self.returned or self.requested or UNKNOWN


def batch_config(root, run):
    try:
        batch = safe_path(root, run.batch)
        data = read_json(batch, "ai/preflight.json")
        return object_of(data.get("configuration")) if data.get("batch_id") == batch.name else {}
    except READ_ERRORS:
        return {}


def metadata(record, run_config=None, batch=None):
    receipt = object_of(record.get("receipt"))
    request = object_of(record.get("request"))
    config = object_of(record.get("configuration"))
    run_config = object_of(run_config)
    batch = object_of(batch)
    returned = saved_text(receipt.get("returned_model"), receipt.get("model"))
    requested = saved_text(receipt.get("requested_model"), receipt.get("request_model"),
                           request.get("model"), config.get("model"))

    def compatible(source):
        model = saved_text(source.get("model"))
        return not model or model == (requested or returned or model)

    run_config = run_config if compatible(run_config) else {}
    batch = batch if compatible(batch) else {}
    requested = requested or saved_text(run_config.get("model"), batch.get("model"))
    sources = (("Response", receipt), ("Request", request), ("Call configuration", config),
               ("Run configuration", run_config), ("Batch configuration", batch))
    provider, origin = "", ""
    settings = {}
    for label, source in sources:
        if not provider and (provider := saved_text(source.get("provider"))):
            origin = label
        # Batch preflight settings apply to the probe, not the actual generation.
        if label == "Batch configuration":
            continue
        params = {**object_of(source.get("parameters")), **source}
        for key in SETTINGS:
            value = params.get(key)
            if key not in settings and type(value) in (str, float, int, bool):
                settings[key] = (key, sanitize(value), label)
    return ModelMetadata(returned, requested, provider, origin,
                         saved_text(receipt.get("model_version"), receipt.get("version"),
                                    request.get("model_version"), config.get("model_version"),
                                    run_config.get("model_version"), batch.get("model_version")),
                         saved_text(request.get("prompt_version")), tuple(settings.values()))


def _files(run):
    if run.directory is None:
        return
    try:
        base = safe_path(run.directory, "ai/repetitions")
        for pattern in ("*/**/artifact.json", "*/**/responses/*.json", "*/**/calls/*.json"):
            for path in base.glob(pattern):
                try:
                    relative = path.relative_to(run.directory)
                    stat = safe_path(run.directory, relative).stat()
                except READ_ERRORS:
                    continue
                yield relative, (stat.st_ino, stat.st_mtime_ns, stat.st_size)
    except READ_ERRORS:
        return


@lru_cache(maxsize=1024)
def _observed(directory, relative, signature, run_id):
    try:
        record = read_json(directory, relative)
    except READ_ERRORS:
        return ""
    if relative.name == "artifact.json":
        record = object_of(record.get("artifact"))
    request = object_of(record.get("request"))
    if (record.get("run_id") or request.get("run_id")) != run_id:
        return ""
    item = metadata(record)
    return item.returned or item.requested


def run_configuration(result):
    return object_of(object_of(result.get("inputs")).get("ai"))


def run_models(root, run):
    models = {_observed(run.directory, path, stamp, run.run_id) for path, stamp in _files(run)}
    models.discard("")
    if models:
        return tuple(sorted(models))
    if run.directory is None or run.ai_status == "not_requested":
        return (UNKNOWN,)
    try:
        candidate = read_json(run.directory, "result.json")
        config = run_configuration(candidate) if candidate.get("run_id") == run.run_id else {}
    except READ_ERRORS:
        config = {}
    return (metadata({}, config, batch_config(root, run)).name,)
