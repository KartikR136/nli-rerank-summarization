"""Frozen dev / test splits. Every later phase loads its data through load_split().

Examples are selected by SHA-256 order, never by a random number generator, so the result
does not depend on row order or on library versions.
"""
from __future__ import annotations

import gc
import hashlib
import heapq
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from src.io_utils import read_jsonl
from src.utils import REPO_ROOT, count_tokens, load_config

SPLIT_NAMES = ["tiny", "dev", "test_500", "test_1000", "human_60"]
DATASETS = ["xsum", "cnn_dm"]
DEV_SIDE = ["dev", "tiny"]                          # parent first
TEST_SIDE = ["test_1000", "test_500", "human_60"]   # parent first
SCHEMA = {"id": str, "dataset": str, "source": str, "reference": str,
          "src_tokens_bart": int, "src_tokens_t5": int, "ref_tokens_bart": int,
          "over_1024_bart": bool, "over_512_t5": bool, "over_512_nli": bool}
ROOT_MANIFEST = REPO_ROOT / "splits_manifest.json"
CHUNK = 200
TRAIN_BUFFER = 1000  # spare heap slots, so replaced duplicates do not leave gaps
TRAIN_RE = re.compile(r"train_\d+")


# ---------------------------------------------------------------- paths and hashes

def split_dir(cfg: dict) -> Path:
    """<data_dir>/splits (create if missing)."""
    path = Path(cfg["paths"]["data_dir"]) / "splits"
    path.mkdir(parents=True, exist_ok=True)
    return path


def split_path(dataset: str, split_name: str, cfg: dict | None = None) -> Path:
    """<data_dir>/splits/<dataset>_<split_name>.jsonl"""
    cfg = cfg or load_config()
    return split_dir(cfg) / f"{dataset}_{split_name}.jsonl"


def manifest_path(cfg: dict) -> Path:
    """<data_dir>/splits/manifest.json"""
    return split_dir(cfg) / "manifest.json"


def read_manifest(path: Path) -> dict | None:
    """Parse a manifest file, or return None if it does not exist."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def hash_key(seed: int, dataset: str, record_id: str, salt: str = "") -> str:
    """sha256 hex digest of "seed:dataset:salt:id", or "seed:dataset:id" without a salt."""
    parts = [str(seed), dataset, salt, record_id] if salt else [str(seed), dataset, record_id]
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()


def ids_digest(ids: list[str]) -> str:
    """sha256 of the ids joined by newlines."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    """sha256 of a file's bytes (detects edits to the text, not only to the ids)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(text: str) -> str:
    """sha256 of the lowercase, whitespace-collapsed text."""
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- selection

def _reject_reason(record: dict, filters: dict) -> str | None:
    """Which length / emptiness filter removes this record, if any."""
    source, reference = record["source"] or "", record["reference"] or ""
    if not source.strip() or not reference.strip():
        return "empty"
    if len(source.split()) < filters["min_source_words"]:
        return "too_short_source"
    if len(reference.split()) < filters["min_reference_words"]:
        return "too_short_reference"
    return None


def filter_pool(records: list[dict], filters: dict) -> tuple[list[dict], dict]:
    """Apply decision D5. Return (kept_records, removal_counts)."""
    counts = {key: 0 for key in ("input", "empty", "too_short_source", "too_short_reference",
                                 "duplicate_id", "duplicate_source", "kept")}
    counts["input"] = len(records)
    valid = []
    for record in records:
        reason = _reject_reason(record, filters)
        if reason:
            counts[reason] += 1
        else:
            valid.append(record)
    # Sort by content too, so "which duplicate survives" never depends on the input order.
    valid.sort(key=lambda r: (r["id"], r["source"], r["reference"]))
    kept, seen_ids, seen_sources = [], set(), set()
    for record in valid:
        if record["id"] in seen_ids:
            counts["duplicate_id"] += 1
            continue
        seen_ids.add(record["id"])
        if filters.get("drop_duplicate_sources", True):
            digest = source_hash(record["source"])
            if digest in seen_sources:  # sorted by id, so the smallest id was kept
                counts["duplicate_source"] += 1
                continue
            seen_sources.add(digest)
        kept.append(record)
    counts["kept"] = len(kept)
    return kept, counts


def order_by_hash(records: list[dict], seed: int, dataset: str, salt: str = "") -> list[dict]:
    """Sort ascending by hash_key (ties impossible because ids are unique)."""
    return sorted(records, key=lambda r: hash_key(seed, dataset, r["id"], salt))


def remove_overlap(records: list[dict], others: Iterable[dict]) -> tuple[list[dict], int]:
    """Drop records that share an id or a normalized source with any record in `others`."""
    ids, sources = set(), set()
    for other in others:
        ids.add(other["id"])
        sources.add(source_hash(other["source"]))
    kept = [r for r in records
            if r["id"] not in ids and source_hash(r["source"]) not in sources]
    return kept, len(records) - len(kept)


def load_pool(dataset: str, hf_split: str, cfg: dict) -> tuple[list[dict], dict]:
    """Download a whole validation / test split and filter it."""
    from src.data import load_summarization_dataset

    print(f"  downloading the full {dataset}/{hf_split} split "
          "(can be several hundred MB the first time)...", flush=True)
    return filter_pool(load_summarization_dataset(dataset, hf_split, n=None),
                       cfg["splits"]["filters"])


def build_test_splits(pool: list[dict], dataset: str, seed: int, sizes: dict) -> dict:
    """test_1000, test_500 and human_60 from a filtered test pool."""
    test_1000 = order_by_hash(pool, seed, dataset)[:sizes["test_1000"]]
    test_500 = test_1000[:sizes["test_500"]]
    human = order_by_hash(test_500, seed, dataset, salt="human")[:sizes["human_60"]]
    return {"test_1000": test_1000, "test_500": test_500, "human_60": human}


def build_dev_splits(pool: list[dict], test_pool: list[dict], dataset: str, seed: int,
                     sizes: dict) -> tuple[dict, int]:
    """dev and tiny from a filtered dev pool, after removing anything also in the test pool."""
    pool, overlap = remove_overlap(pool, test_pool)
    dev = order_by_hash(pool, seed, dataset)[:sizes["dev"]]
    return {"dev": dev, "tiny": dev[:sizes["tiny"]]}, overlap


def select_train_subset(dataset: str, n: int, seed: int, cfg: dict,
                        exclude: list[dict]) -> tuple[list[dict], int]:
    """Stream the train split once and keep the n records with the smallest train hash.

    Only about n + TRAIN_BUFFER records are held in memory. Records that overlap `exclude`
    (dev and test) are skipped. Returns (records, number of rows read).
    """
    import datasets

    from src.data import _attempts, _unify  # reuse the Phase 0 loading paths

    spec, filters = cfg["datasets"][dataset], cfg["splits"]["filters"]
    banned_ids = {r["id"] for r in exclude}
    banned_sources = {source_hash(r["source"]) for r in exclude}
    errors = []
    for label, kwargs in _attempts(spec, "train", 1):
        if not kwargs.get("streaming"):
            continue  # never load the train split fully
        chosen: dict[str, dict] = {}
        owner: dict[str, str] = {}      # source hash -> smallest id seen with that text
        heap: list[tuple[int, str]] = []  # max-heap on the hash value
        read = 0
        try:
            for row in datasets.load_dataset(**kwargs):
                record = _unify([row], spec)[0]
                read += 1
                if read % 20000 == 0:
                    print(f"  read {read} training rows...", flush=True)
                if _reject_reason(record, filters) or record["id"] in banned_ids:
                    continue
                digest = source_hash(record["source"])
                if digest in banned_sources:
                    continue
                previous = owner.get(digest)
                if previous is not None and previous <= record["id"]:
                    continue
                owner[digest] = record["id"]
                if previous is not None:
                    chosen.pop(previous, None)
                key = int(hash_key(seed, dataset, record["id"], "train"), 16)
                chosen[record["id"]] = record
                heapq.heappush(heap, (-key, record["id"]))
                while len(chosen) > n + TRAIN_BUFFER:
                    _, worst = heapq.heappop(heap)
                    chosen.pop(worst, None)
        except Exception as exc:  # restart from scratch on the next loading path
            errors.append(f"{label}: {type(exc).__name__}: {str(exc)[:200]}")
            print(f"  {label} failed after {read} rows ({type(exc).__name__})")
            continue
        if not read:
            errors.append(f"{label}: no rows")
            continue
        print(f"  train subset read {read} rows via {label}")
        return order_by_hash(list(chosen.values()), seed, dataset, "train")[:n], read
    raise RuntimeError("Could not stream the train split:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------- annotation

@lru_cache(maxsize=None)
def _tokenizer(model_id: str, fallback: str | None = None) -> Any:
    """Load a tokenizer once, trying the fallback ID if the first one fails."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception:
        if not fallback:
            raise
        print(f"  could not load tokenizer {model_id}, using {fallback}")
        return AutoTokenizer.from_pretrained(fallback)


def annotate(records: list[dict], dataset: str, cfg: dict) -> list[dict]:
    """Add token counts and length flags (see SCHEMA), processing 200 records at a time."""
    names, limits = cfg["splits"]["tokenizers"], cfg["splits"]["limits"]
    bart = _tokenizer(names["bart"])
    t5 = _tokenizer(names["t5"], cfg["models"].get("fallbacks", {}).get("t5_base"))
    output = []
    for start in range(0, len(records), CHUNK):
        chunk = records[start:start + CHUNK]
        src_bart = count_tokens([r["source"] for r in chunk], bart)
        src_t5 = count_tokens([r["source"] for r in chunk], t5)
        ref_bart = count_tokens([r["reference"] for r in chunk], bart)
        for record, n_bart, n_t5, n_ref in zip(chunk, src_bart, src_t5, ref_bart):
            output.append({
                "id": record["id"], "dataset": dataset,
                "source": record["source"], "reference": record["reference"],
                "src_tokens_bart": n_bart, "src_tokens_t5": n_t5, "ref_tokens_bart": n_ref,
                **length_flags(n_bart, n_t5, limits),
            })
        gc.collect()
    return output


def length_flags(src_tokens_bart: int, src_tokens_t5: int, limits: dict) -> dict:
    """The three "source is too long" flags."""
    return {"over_1024_bart": src_tokens_bart > limits["bart_input"],
            "over_512_t5": src_tokens_t5 > limits["t5_input"],
            "over_512_nli": src_tokens_bart > limits["nli_input"]}


# ---------------------------------------------------------------- loading

def load_split(dataset: str, split_name: str, cfg: dict | None = None,
               verify: bool = True) -> list[dict]:
    """Read a frozen split. With verify=True, check it against the manifest."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {DATASETS}.")
    if split_name not in SPLIT_NAMES and not TRAIN_RE.fullmatch(split_name):
        raise ValueError(f"Unknown split '{split_name}'. Choose from {SPLIT_NAMES}.")
    cfg = cfg or load_config()
    path = split_path(dataset, split_name, cfg)
    if not path.exists():
        raise FileNotFoundError(f"Split '{dataset}_{split_name}' not found. "
                                "Run: python scripts/make_splits.py")
    records = read_jsonl(path)
    if verify:
        manifest = read_manifest(manifest_path(cfg)) or {}
        entry = manifest.get("datasets", {}).get(dataset, {}).get("splits", {}).get(split_name)
        if entry and (ids_digest([r["id"] for r in records]) != entry["ids_sha256"]
                      or file_digest(path) != entry.get("file_sha256", file_digest(path))):
            raise RuntimeError(f"Split '{dataset}_{split_name}': the split file changed after "
                               f"it was frozen ({path}). Restore it from a backup.")
    return records


def load_train_subset(dataset: str, n: int, cfg: dict | None = None) -> list[dict]:
    """Read <data_dir>/splits/<dataset>_train_<n>.jsonl and check it against the held-out splits.

    The held-out files are read only to prove that nothing in them is trained on.
    """
    cfg = cfg or load_config()
    path = split_path(dataset, f"train_{n}", cfg)
    if not path.exists():
        raise FileNotFoundError(f"Training subset '{path.name}' not found. Run: python "
                                f"scripts/make_splits.py --only {dataset} --train-subset {n}")
    records = read_jsonl(path)
    if len(records) != n:
        raise RuntimeError(f"{path.name} has {len(records)} records, expected {n}")

    def normalized(text: str) -> str:
        return " ".join(text.lower().split())

    ids = {r["id"] for r in records}
    texts = {normalized(r["source"]) for r in records}
    for name in ("dev", "test_1000", "human_60"):
        held_out = load_split(dataset, name, cfg)
        shared = sum(r["id"] in ids or normalized(r["source"]) in texts for r in held_out)
        if shared:
            raise RuntimeError(f"Leakage: {shared} example(s) of {dataset}_{name} are also "
                               f"in {path.name}")
    return records
