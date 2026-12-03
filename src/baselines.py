"""Phase 2 shared code: lead baseline, beam-search generation with resume, text metrics."""
from __future__ import annotations

import gc
import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

from src.io_utils import append_jsonl, atomic_write_json, load_done_ids, read_jsonl
from src.splits import ids_digest, load_split

FINETUNED = "t5_xsum_ft"
LEAD = "lead"
LEAD_SENTENCES = {"xsum": 1, "cnn_dm": 3}
WORD_RE = re.compile(r"\w+")


# ---------------------------------------------------------------- paths and settings

def baseline_dir(cfg: dict) -> Path:
    """<outputs_dir>/baselines"""
    return Path(cfg["paths"]["outputs_dir"]) / "baselines"


def output_path(cfg: dict, dataset: str, model: str, split: str) -> Path:
    """The JSONL file of one job."""
    return baseline_dir(cfg) / f"{dataset}_{model}_{split}.jsonl"


def meta_path(path: Path) -> Path:
    """The sidecar of an output file."""
    return path.with_suffix(".meta.json")


def read_meta(path: Path) -> dict | None:
    """Sidecar contents, or None."""
    sidecar = meta_path(path)
    return json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else None


def family(model: str) -> str:
    """"t5" or "bart"."""
    return "t5" if model.startswith("t5") else "bart"


def model_location(cfg: dict, model: str) -> str:
    """Configured model ID or folder, with PROJECT_DIR/ resolved."""
    location = cfg["models"]["summarizers"][model]
    if location.startswith("PROJECT_DIR/"):
        location = str(Path(cfg["paths"]["project_dir"]) / location[len("PROJECT_DIR/"):])
    return location


def finetuned_info(cfg: dict) -> dict | None:
    """train_info.json of the fine-tuned T5, or None if it has not been trained."""
    path = Path(model_location(cfg, FINETUNED)) / "train_info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def model_stamp(cfg: dict, model: str) -> str:
    """Identifies the weights, so old outputs are not mixed with a retrained model."""
    if model == FINETUNED:
        return (finetuned_info(cfg) or {}).get("timestamp", "missing")
    return "" if model == LEAD else model_location(cfg, model)


def split_digest(records: list[dict]) -> str:
    """ids_sha256 of a loaded split (load_split has already checked it against the manifest)."""
    return ids_digest([r["id"] for r in records])


def done_count(cfg: dict, dataset: str, model: str, split: str, records: list[dict]) -> int:
    """How many ids of the split are already in the output file."""
    done = load_done_ids(output_path(cfg, dataset, model, split))
    return sum(r["id"] in done for r in records)


# ---------------------------------------------------------------- lead baseline

def lead_summary(source: str, dataset: str) -> str:
    """First sentence (XSum) or first three sentences (CNN/DM) of the source."""
    import nltk

    try:
        sentences = nltk.sent_tokenize(source)
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
        sentences = nltk.sent_tokenize(source)
    return " ".join(" ".join(sentences[:LEAD_SENTENCES[dataset]]).split())


# ---------------------------------------------------------------- generation

def prepare_job(cfg: dict, dataset: str, model: str, split: str, force: bool = False,
                limit: int | None = None, check_settings: bool = True) -> tuple[list, list]:
    """Load the split and return (records_in_scope, pending_records).

    Refuses to continue an output file that was made with other settings or weights.
    """
    records = load_split(dataset, split)
    path = output_path(cfg, dataset, model, split)
    if force:
        for old in (path, meta_path(path)):
            old.unlink(missing_ok=True)
    meta = read_meta(path)
    if meta and path.exists() and check_settings:
        expected = {"split_ids_sha256": split_digest(records),
                    "model_stamp": model_stamp(cfg, model),
                    "generation": None if model == LEAD else cfg["baselines"]["generation"][dataset]}
        changed = [k for k, v in expected.items() if meta.get(k) != v]
        if changed:
            raise RuntimeError(f"{path.name} was made with a different {', '.join(changed)}. "
                               "Re-run with --force (generate_baselines.py) to replace it.")
    scope = records[:limit] if limit else records
    done = load_done_ids(path)
    return records, [r for r in scope if r["id"] not in done]


def write_meta(cfg: dict, dataset: str, model: str, split: str, records: list[dict],
               extra: dict) -> None:
    """Write the sidecar file of a job."""
    path = output_path(cfg, dataset, model, split)
    meta = {
        "dataset": dataset, "model": model, "split": split,
        "model_location": None if model == LEAD else model_location(cfg, model),
        "model_stamp": model_stamp(cfg, model),
        "generation": None if model == LEAD else cfg["baselines"]["generation"][dataset],
        "input_limit": None if model == LEAD else cfg["models"]["max_input_tokens"][family(model)],
        "split_ids_sha256": split_digest(records),
        "num_examples": len(load_done_ids(path)),
        "versions": {"transformers": version("transformers"), "torch": version("torch")},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    atomic_write_json(meta_path(path), meta)


def run_lead(cfg: dict, dataset: str, split: str, force: bool = False) -> int:
    """Write the lead baseline for one split. Returns the number of new records."""
    from src.splits import _tokenizer

    records, pending = prepare_job(cfg, dataset, LEAD, split, force)
    path = output_path(cfg, dataset, LEAD, split)
    if not pending and read_meta(path):
        return 0
    tokenizer = _tokenizer(cfg["splits"]["tokenizers"]["bart"]) if pending else None
    for record in pending:
        summary = lead_summary(record["source"], dataset)
        append_jsonl(path, {
            "id": record["id"], "dataset": dataset, "split": split, "model": LEAD,
            "summary": summary,
            "summary_tokens": len(tokenizer(summary, add_special_tokens=False,
                                            verbose=False)["input_ids"]),
            "beam_score": None, "input_truncated": False})
    write_meta(cfg, dataset, LEAD, split, records, {})
    return len(pending)


def generate_batch(model_key: str, model: Any, tokenizer: Any, batch: list[dict],
                   limit: int, generation: dict) -> list[tuple[str, float]]:
    """(summary, beam score) for each record. Halves the batch on CUDA out-of-memory."""
    import torch

    from src.models import prepare_inputs

    try:
        inputs = prepare_inputs(model_key, [r["source"] for r in batch], tokenizer,
                                limit).to(model.device)
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            output = model.generate(**inputs, **generation, do_sample=False,
                                    num_return_sequences=1, return_dict_in_generate=True,
                                    output_scores=True)
        texts = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
        scores = output.sequences_scores.float().cpu().tolist()
        return [(t.strip(), s) for t, s in zip(texts, scores)]
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        pass  # leave the except block first, so the failed tensors can be freed
    inputs = output = None
    gc.collect()
    torch.cuda.empty_cache()
    half = len(batch) // 2
    print(f"  [WARN] CUDA out of memory: retrying a batch of {len(batch)} as "
          f"{half} + {len(batch) - half}", flush=True)
    return (generate_batch(model_key, model, tokenizer, batch[:half], limit, generation)
            + generate_batch(model_key, model, tokenizer, batch[half:], limit, generation))


def run_generation(cfg: dict, dataset: str, model_key: str, split: str,
                   loader: Callable[[], tuple], batch_size: int | None = None,
                   force: bool = False, limit: int | None = None,
                   check_settings: bool = True) -> dict:
    """Generate the missing summaries of one job. `loader()` returns (model, tokenizer)
    and is only called if there is something to do."""
    records, pending = prepare_job(cfg, dataset, model_key, split, force, limit, check_settings)
    path = output_path(cfg, dataset, model_key, split)
    meta = read_meta(path)
    if not pending and meta and meta.get("complete") == (
            done_count(cfg, dataset, model_key, split, records) == len(records)):
        return {"new": 0, "total": len(load_done_ids(path)), "seconds": 0.0}

    import torch

    model, tokenizer = loader()
    if family(model_key) == "t5" and model.dtype != torch.float32:
        raise RuntimeError(f"{model_key} loaded as {model.dtype}; T5 must run in fp32. "
                           "Check runtime.fp32_models in the config.")
    info = {"dtype": str(model.dtype).replace("torch.", ""),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    write_meta(cfg, dataset, model_key, split, records, {**info, "complete": False})
    generation = cfg["baselines"]["generation"][dataset]
    input_limit = cfg["models"]["max_input_tokens"][family(model_key)]
    size = batch_size or cfg["baselines"]["batch_size"][family(model_key)]
    length_field = f"src_tokens_{family(model_key)}"
    flag = "over_512_t5" if family(model_key) == "t5" else "over_1024_bart"
    pending.sort(key=lambda r: (-r[length_field], r["id"]))  # longest first: OOM shows early
    start = time.time()
    for first in range(0, len(pending), size):
        batch = pending[first:first + size]
        results = generate_batch(model_key, model, tokenizer, batch, input_limit, generation)
        for record, (summary, score) in zip(batch, results):
            append_jsonl(path, {
                "id": record["id"], "dataset": dataset, "split": split, "model": model_key,
                "summary": summary,
                "summary_tokens": len(tokenizer(summary, add_special_tokens=False)["input_ids"]),
                "beam_score": round(score, 6), "input_truncated": record[flag]})
        done = first + len(batch)
        if done == len(pending) or (first // size) % 10 == 0:
            print(f"  {done}/{len(pending)} ({done / (time.time() - start):.2f} examples/s)",
                  flush=True)
    seconds = time.time() - start
    complete = done_count(cfg, dataset, model_key, split, records) == len(records)
    write_meta(cfg, dataset, model_key, split, records, {
        **info, "complete": complete, "examples_this_run": len(pending),
        "seconds_this_run": round(seconds, 1),
        "examples_per_second": round(len(pending) / seconds, 3) if pending else None})
    return {"new": len(pending), "total": len(load_done_ids(path)), "seconds": seconds}


# ---------------------------------------------------------------- metrics

def words(text: str) -> list[str]:
    """Lowercased words."""
    return WORD_RE.findall(text.lower())


def novel_bigram_pct(source: str, summary: str) -> float | None:
    """Percentage of summary word bigrams that do not occur in the source.
    None if the summary has fewer than two words."""
    summary_words, source_words = words(summary), words(source)
    bigrams = list(zip(summary_words, summary_words[1:]))
    if not bigrams:
        return None
    seen = set(zip(source_words, source_words[1:]))
    return 100 * sum(b not in seen for b in bigrams) / len(bigrams)


def load_outputs(path: Path) -> dict[str, dict]:
    """Output records keyed by id."""
    return {r["id"]: r for r in read_jsonl(path)}
