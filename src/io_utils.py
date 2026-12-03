"""Incremental result writing and resume helpers.

Pattern for every long job:

    done = load_done_ids(out_path)
    for ex in examples:
        if ex["id"] in done:
            continue
        append_jsonl(out_path, {"id": ex["id"], "output": work(ex)})
"""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any


def _ends_mid_line(path: Path) -> bool:
    """True if a previous write was cut off before its newline."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def append_jsonl(path: str | Path, record: dict) -> None:
    """Append one JSON record as a line and flush to disk immediately."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    if _ends_mid_line(path):
        line = "\n" + line  # keep the broken line separate from the new record
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    """Read all records; return [] if the file does not exist. Broken lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    # Split on bytes so a line cut inside a multi-byte character only spoils itself.
    with open(path, "rb") as f:
        for number, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                records.append(json.loads(raw.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                warnings.warn(f"{path}: skipping broken line {number} (interrupted write?)")
    return records


def load_done_ids(path: str | Path, id_key: str = "id") -> set:
    """Return the set of IDs already written, so a restarted job can skip them."""
    return {r[id_key] for r in read_jsonl(path) if id_key in r}


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write to a temp file and rename, so a disconnect cannot leave a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_jsonl(path: str | Path, records: list[dict]) -> None:
    """Write all records to a temp file in the same folder, fsync, then rename onto `path`,
    so a Colab disconnect can never leave a half-written split file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
