"""Discover batches and safely read saved JSON objects."""
from dataclasses import dataclass
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path


def object_of(value):
    return value if isinstance(value, dict) else {}


def objects(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe artifact path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes its directory")
    return path


@lru_cache(maxsize=128)
def _decode(path, signature):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON number {value}")

    def finite_float(value):
        number = float(value)
        if not isfinite(number):
            raise ValueError("Non-finite JSON number")
        return number

    return json.loads(path.read_bytes(), parse_constant=reject_constant, parse_float=finite_float)


def read_value(root, relative):
    path = safe_path(root, relative)
    stat = path.stat()
    if not path.is_file():
        raise ValueError("Expected a regular file")
    return _decode(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def read_json(root, relative):
    value = read_value(root, relative)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


@dataclass(frozen=True)
class RunSummary:
    batch: str
    execution: str
    case: str
    run_id: str
    status: str
    directory: Path | None
    created: str
    availability: str
    name: str = ""
    ai_status: str = ""
    repetitions: int = 0

    @property
    def key(self):
        return f"{self.batch}/{self.execution}/{self.run_id}"

    @property
    def label(self):
        return f"{self.case} · {self.batch[:16]} · {self.run_id[:8]}"


READ_ERRORS = (OSError, ValueError, RuntimeError)


def scan(root):
    root = root.resolve()
    warnings, runs = [], []
    if not root.is_dir():
        return runs, ["Results directory is missing or inaccessible."]
    manifests = sorted(root.rglob("manifest.json"), reverse=True)
    for manifest in manifests:
        batch = manifest.parent.relative_to(root).as_posix()
        try:
            data = read_json(root, manifest.relative_to(root))
            if data.get("schema_version") != "1.0" or not isinstance(data.get("runs"), dict):
                raise ValueError("Unsupported manifest structure")
        except READ_ERRORS as error:
            detail = str(error) if isinstance(error, ValueError) else type(error).__name__
            warnings.append(f"{batch}: unable to read manifest ({detail}).")
            runs.append(RunSummary(batch, "", "", "", "Unknown", None, "", "Unsupported or unreadable manifest"))
            continue
        entries = data["runs"]
        if not entries:
            runs.append(RunSummary(batch, "", "", "", str(data.get("status", "Unknown")), None,
                                   str(data.get("created_at") or ""), "No runs recorded"))
        for execution, entry in entries.items():
            directory, result = None, {}
            entry = object_of(entry)
            case, run_id, relative = (entry.get(field) for field in ("case_key", "run_id", "directory"))
            availability = "Pending"
            try:
                if not isinstance(case, str):
                    raise ValueError("Missing or invalid case key")
                if relative is not None:
                    if not isinstance(relative, str) or not relative or not isinstance(run_id, str) or not run_id:
                        raise ValueError("Invalid run directory or run ID")
                    directory = safe_path(manifest.parent, relative)
                    result = read_json(directory, "result.json")
                    if result.get("schema_version") != "2.0":
                        result = {}
                        directory = None
                        availability = "Unsupported result schema"
                    elif result.get("run_id") != run_id or result.get("case_key") != case:
                        directory, result = None, {}
                        availability = "Run identity mismatch"
                    else:
                        availability = "Saved"
                elif entry.get("status") != "pending":
                    availability = "Missing run directory"
            except FileNotFoundError:
                availability = "Missing result snapshot"
            except READ_ERRORS:
                availability = "Malformed or unsafe run data"
            execution_data = object_of(result.get("execution"))
            runs.append(RunSummary(
                batch, execution, str(case or ""), str(run_id or ""),
                str(result.get("status", entry.get("status", "Unknown"))),
                directory, str(data.get("created_at") or ""), availability,
                str(result.get("name") or ""), str(execution_data.get("ai_status") or ""),
                len(object_of(execution_data.get("ai_repetitions"))),
            ))
    return sorted(runs, key=lambda run: (run.created, run.batch, run.execution), reverse=True), warnings
