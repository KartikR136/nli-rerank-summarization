"""Dataset loading with fallbacks. Every dataset is returned as {"id", "source", "reference"}."""
from __future__ import annotations

import inspect
import itertools
import logging
from typing import Any, Callable, Iterable

from src.utils import load_config

STREAMING_LIMIT = 5000  # up to this many examples, stream instead of downloading everything
log = logging.getLogger(__name__)


def _supports_remote_code() -> bool:
    """Script-based datasets need datasets < 4.0."""
    import datasets

    return int(datasets.__version__.split(".")[0]) < 4


def _attempts(spec: dict, split: str, n: int | None) -> list[tuple[str, dict]]:
    """Ordered (description, load_dataset kwargs) pairs to try."""
    base: dict[str, Any] = {"path": spec["hf_id"], "split": split}
    config = spec.get("config")
    named = {**base, **({"name": config} if config else {})}
    folder = config or "default"
    parquet = {**base, "revision": "refs/convert/parquet",
               "data_files": {split: f"{folder}/{split}/*.parquet"}}

    full = [("primary loader", {**named, "trust_remote_code": False})]
    if _supports_remote_code():
        full.append(("trust_remote_code=True", {**named, "trust_remote_code": True}))
    full.append(("parquet branch (refs/convert/parquet)", parquet))
    if spec["hf_id"] == "EdinburghNLP/xsum":
        # Parquet conversion proposed in pull request #9 of the dataset repo.
        full.append(("parquet files from refs/pr/9", {
            **base, "revision": "refs/pr/9",
            "data_files": {split: f"data/{split}-*.parquet"}}))

    streamed = [(f"streaming, {label}", {**kwargs, "streaming": True}) for label, kwargs in full]
    # Small requests: stream first to save RAM and disk. Otherwise download first.
    if n is not None and n <= STREAMING_LIMIT:
        return streamed + full
    return full + streamed


def _unify(rows: Iterable[dict], spec: dict) -> list[dict]:
    """Rename dataset-specific fields to id / source / reference."""
    return [{"id": str(r["id"]), "source": r[spec["source_field"]],
             "reference": r[spec["ref_field"]]} for r in rows]


def load_summarization_dataset(name: str, split: str, n: int | None = None) -> list[dict]:
    """Return a list of {"id", "source", "reference"} dicts (the first `n` of `split`).

    `name` is a key under `datasets:` in the config ("xsum" or "cnn_dm"). Passing n=None
    loads the whole split into memory; avoid that on free Colab for the training split.
    """
    cfg = load_config()  # sets HF_HOME before datasets is imported
    if name not in cfg["datasets"]:
        raise KeyError(f"Unknown dataset '{name}'. Choose from {list(cfg['datasets'])}.")
    spec = cfg["datasets"][name]
    import datasets

    accepted = inspect.signature(datasets.load_dataset).parameters
    errors = []
    for label, kwargs in _attempts(spec, split, n):
        if "trust_remote_code" not in accepted:
            kwargs.pop("trust_remote_code", None)
        try:
            data = datasets.load_dataset(**kwargs)
            if n is not None:
                data = itertools.islice(data, n)
            records = _unify(data, spec)
            if not records:
                raise ValueError("loader returned no examples")
        except Exception as exc:  # any failure: move on to the next path
            reason = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else ""
            errors.append(f"{label}: {type(exc).__name__}: {reason}")
            log.warning("%s: '%s' failed (%s)", name, label, type(exc).__name__)
            continue
        print(f"  {name}/{split}: loaded {len(records)} examples via {label}")
        return records
    raise RuntimeError(f"All loading paths failed for '{name}':\n  " + "\n  ".join(errors))
