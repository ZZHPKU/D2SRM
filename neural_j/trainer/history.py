from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path


HISTORY_SCHEMA_VERSION = 1
HISTORY_EVENTS = {
    "run_start",
    "train",
    "validation",
    "lr_change",
    "checkpoint",
    "resume",
}


def _encoded_record(record: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            dict(record),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def read_history(path: str | Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError("history records must be JSON objects")
        records.append(value)
    return records


def write_history(path: str | Path, records: Iterable[Mapping[str, object]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as stream:
        for expected_index, record in enumerate(records):
            value = dict(record)
            if value.get("record_index") != expected_index:
                raise ValueError("history record_index must be contiguous")
            stream.write(_encoded_record(value))


def history_prefix_metadata(
    path: str | Path,
    *,
    record_count: int | None = None,
) -> dict[str, object]:
    lines = Path(path).read_bytes().splitlines(keepends=True)
    if record_count is None:
        record_count = len(lines)
    if isinstance(record_count, bool) or not 0 <= record_count <= len(lines):
        raise ValueError("history record_count is outside the file")
    digest = hashlib.sha256()
    for line in lines[:record_count]:
        digest.update(line)
    return {
        "schema_version": HISTORY_SCHEMA_VERSION,
        "record_count": record_count,
        "sha256": digest.hexdigest(),
    }


def validate_history_prefix(path: str | Path, expected: object) -> None:
    if not isinstance(expected, Mapping):
        raise TypeError("checkpoint history metadata must be a mapping")
    if expected.get("schema_version") != HISTORY_SCHEMA_VERSION:
        raise ValueError("unsupported checkpoint history schema_version")
    count = expected.get("record_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("checkpoint history record_count must be non-negative")
    actual = history_prefix_metadata(path, record_count=count)
    if actual != dict(expected):
        raise ValueError("history prefix count/hash differs from checkpoint")


class HistoryWriter:
    def __init__(
        self,
        path: str | Path | None,
        *,
        append: bool = False,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.records: list[dict[str, object]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if append and self.path.exists():
                self.records.extend(read_history(self.path))
            else:
                self.path.write_text("", encoding="utf-8")
    def append(self, *, event: str, step: int, fields: Mapping[str, object]) -> dict[str, object]:
        if event not in HISTORY_EVENTS:
            raise ValueError(f"unsupported history event: {event!r}")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("history step must be a non-negative integer")
        if any(key in fields for key in ("event", "step", "record_index")):
            raise ValueError("history fields cannot override event, step, or record_index")
        record = {
            "event": event,
            "step": step,
            "record_index": len(self.records),
            **dict(fields),
        }
        self.append_record(record)
        return record

    def append_record(self, record: Mapping[str, object]) -> None:
        value = dict(record)
        if value.get("record_index") != len(self.records):
            raise ValueError("history record_index must be contiguous")
        if value.get("event") not in HISTORY_EVENTS:
            raise ValueError("history record has an unsupported event")
        self.records.append(value)
        if self.path is not None:
            with self.path.open("ab") as stream:
                stream.write(_encoded_record(value))

    def prefix_metadata(self) -> dict[str, object]:
        if self.path is None:
            digest = hashlib.sha256()
            for record in self.records:
                digest.update(_encoded_record(record))
            return {
                "schema_version": HISTORY_SCHEMA_VERSION,
                "record_count": len(self.records),
                "sha256": digest.hexdigest(),
            }
        return history_prefix_metadata(self.path)


__all__ = [
    "HISTORY_EVENTS",
    "HISTORY_SCHEMA_VERSION",
    "HistoryWriter",
    "history_prefix_metadata",
    "read_history",
    "validate_history_prefix",
    "write_history",
]
