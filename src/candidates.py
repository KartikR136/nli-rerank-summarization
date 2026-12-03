"""Phase 3 shared code: candidate strategies, teacher-forced likelihood, resumable jobs, pools.

A *candidate file* holds, for one (dataset, model, split, strategy), one record per example with
all candidate summaries of that strategy. A *pool* merges the candidate files of all strategies
of one (dataset, model, split) into unique candidates (see build_pool).
"""
from __future__ import annotations

import gc
import hashlib
import math
import re
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

from src.baselines import family, load_outputs, meta_path, model_location, model_stamp, read_meta
from src.baselines import output_path as baseline_output_path
from src.io_utils import (append_jsonl, atomic_write_json, atomic_write_jsonl, load_done_ids,
                          read_jsonl)
from src.models import free_model, prepare_inputs
from src.splits import ids_digest, load_split, manifest_path, read_manifest

STRATEGIES = ("baseline", "beam", "diverse", "sample")
HUB_GROUP_BEAM = "transformers-community/group-beam-search"
PUNCT_RE = re.compile(r"\s+([.,;:!?])")
MIN_BASELINE_MATCH_PCT = 95.0


# ---------------------------------------------------------------- paths and runtime file

def candidates_dir(cfg: dict) -> Path:
    """<outputs_dir>/candidates"""
    return Path(cfg["paths"]["outputs_dir"]) / "candidates"


def pools_dir(cfg: dict) -> Path:
    """<outputs_dir>/pools"""
    return Path(cfg["paths"]["outputs_dir"]) / "pools"


def candidate_path(cfg: dict, dataset: str, model: str, split: str, strategy: str) -> Path:
    """<outputs_dir>/candidates/<dataset>_<model>_<split>_<strategy>.jsonl"""
    return candidates_dir(cfg) / f"{dataset}_{model}_{split}_{strategy}.jsonl"


def pool_path(cfg: dict, dataset: str, model: str, split: str) -> Path:
    """<outputs_dir>/pools/<dataset>_<model>_<split>.jsonl"""
    return pools_dir(cfg) / f"{dataset}_{model}_{split}.jsonl"


def runtime_path(cfg: dict) -> Path:
    """<data_dir>/candidate_runtime.json (written by check_generation_modes.py)."""
    return Path(cfg["paths"]["data_dir"]) / "candidate_runtime.json"


def read_runtime(cfg: dict) -> dict | None:
    """Contents of candidate_runtime.json, or None if the check was never run."""
    import json

    path = runtime_path(cfg)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def disabled_strategies(cfg: dict) -> set[str]:
    """Strategies disabled by the config or by the runtime file."""
    runtime = read_runtime(cfg) or {}
    return set(cfg["candidates"].get("disabled_strategies") or []) | set(
        runtime.get("disabled_strategies") or [])


def enabled_strategies(cfg: dict, requested: list[str] | None = None) -> list[str]:
    """Requested (or configured) strategies, in the fixed order, minus disabled ones."""
    wanted = requested or cfg["candidates"]["strategies"]
    off = disabled_strategies(cfg)
    return [s for s in STRATEGIES if s in wanted and s not in off]


def diverse_impl(cfg: dict) -> str:
    """"native" or "hub": which group-beam-search implementation the check found."""
    return (read_runtime(cfg) or {}).get("diverse_impl") or "native"


# ---------------------------------------------------------------- settings

def strategy_kwargs(cfg: dict, dataset: str, strategy: str) -> dict:
    """generate() kwargs: the Phase 2 dataset settings merged with the strategy's (decision F2)."""
    params = dict(cfg["candidates"]["strategy_params"][strategy])
    drop = params.pop("drop", None) or []
    kwargs = {**cfg["baselines"]["generation"][dataset], **params}
    for key in drop:
        kwargs.pop(key, None)
    kwargs.setdefault("do_sample", False)
    if strategy == "baseline":
        kwargs.setdefault("num_return_sequences", 1)
    return kwargs


def check_kwargs(strategy: str, kwargs: dict) -> None:
    """Fail early on settings that generate() would reject."""
    n, beams = kwargs["num_return_sequences"], kwargs.get("num_beams", 1)
    if kwargs["do_sample"]:
        if beams != 1:
            raise ValueError(f"{strategy}: sampling needs num_beams=1, got {beams}")
    elif n > beams:
        raise ValueError(f"{strategy}: num_return_sequences ({n}) > num_beams ({beams})")
    groups = kwargs.get("num_beam_groups", 1)
    if beams % groups:
        raise ValueError(f"{strategy}: num_beams ({beams}) not divisible by groups ({groups})")


def expected_count(cfg: dict, dataset: str, strategy: str) -> int:
    """Candidates per example that a strategy must produce."""
    return strategy_kwargs(cfg, dataset, strategy)["num_return_sequences"]


def batch_size_for(cfg: dict, model: str, strategy: str) -> int:
    """Configured examples per generate() call."""
    return cfg["candidates"]["batch_size"][strategy][family(model)]


def normalize_text(text: str) -> str:
    """Lowercase, collapsed whitespace, no space before . , ; : ! ?  (used for deduplication)."""
    return PUNCT_RE.sub(r"\1", " ".join(text.lower().split()))


def manifest_ids_sha(cfg: dict, dataset: str, split: str) -> str | None:
    """ids_sha256 of a split as recorded in the manifest."""
    manifest = read_manifest(manifest_path(cfg)) or {}
    entry = manifest.get("datasets", {}).get(dataset, {}).get("splits", {}).get(split)
    return entry["ids_sha256"] if entry else None


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties); nan if it is undefined."""
    import numpy as np

    def ranks(values: list[float]) -> Any:
        arr = np.asarray(values, dtype=float)
        order = arr.argsort(kind="mergesort")
        out = np.empty(len(arr))
        out[order] = np.arange(len(arr))
        for value in np.unique(arr):  # average the ranks of ties
            tied = arr == value
            out[tied] = out[tied].mean()
        return out

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- generation and scoring

def generate_sequences(model: Any, inputs: Any, kwargs: dict, impl: str = "native",
                       seed: int | None = None, extra: dict | None = None) -> Any:
    """Run generate() under inference_mode. impl="hub" uses the Hub group-beam-search code."""
    import torch

    call = {**kwargs, **(extra or {})}
    if seed is not None:
        torch.manual_seed(seed)
    with torch.inference_mode():
        if impl == "hub":  # the Hub implementation returns a plain tensor of ids
            return model.generate(**inputs, **call, custom_generate=HUB_GROUP_BEAM,
                                  trust_remote_code=True)
        return model.generate(**inputs, **call, return_dict_in_generate=True)


def sequences_of(output: Any) -> Any:
    """The (batch * n, length) tensor of generated ids, whatever generate() returned."""
    return output.sequences if hasattr(output, "sequences") else output


def teacher_forced_scores(model: Any, input_ids: Any, attention_mask: Any, sequences: Any,
                          chunk: int = 16) -> list[tuple[float, int]]:
    """(logprob_sum, num_tokens) of each generated sequence of ONE example (decision F3).

    `sequences` are the generated ids including the decoder start token. The decoder reads
    sequences[:, :-1] and predicts sequences[:, 1:]; padding positions are ignored. The sum
    includes the end-of-sequence token and excludes the decoder start token.
    """
    import torch
    from transformers.modeling_outputs import BaseModelOutput

    pad = model.config.pad_token_id
    results: list[tuple[float, int]] = []
    with torch.inference_mode():
        hidden = model.get_encoder()(input_ids=input_ids,
                                     attention_mask=attention_mask).last_hidden_state
        for first in range(0, len(sequences), chunk):
            rows = sequences[first:first + chunk]
            n = rows.shape[0]
            labels = rows[:, 1:]
            mask = labels != pad
            logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden.repeat(n, 1, 1)),
                           attention_mask=attention_mask.repeat(n, 1),
                           decoder_input_ids=rows[:, :-1]).logits.float()
            picked = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            logprobs = (picked - logits.logsumexp(-1)).masked_fill(~mask, 0.0)
            results += list(zip(logprobs.sum(1).tolist(), mask.sum(1).tolist()))
            del logits, picked, logprobs
    return results


def _generate_once(model_key: str, model: Any, tokenizer: Any, batch: list[dict], limit: int,
                   kwargs: dict, impl: str, seed: int | None, chunk: int) -> list[dict]:
    """One generate() call for the batch, then decode and score every candidate."""
    inputs = prepare_inputs(model_key, [r["source"] for r in batch], tokenizer,
                            limit).to(model.device)
    inputs.pop("token_type_ids", None)
    sequences = sequences_of(generate_sequences(model, inputs, kwargs, impl, seed))
    n = kwargs["num_return_sequences"]
    if sequences.shape[0] != len(batch) * n:
        raise RuntimeError(f"generate() returned {sequences.shape[0]} rows for "
                           f"{len(batch)} examples x {n} candidates")
    texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    results = []
    for i in range(len(batch)):
        rows = sequences[i * n:(i + 1) * n]
        scores = teacher_forced_scores(model, inputs["input_ids"][i:i + 1],
                                       inputs["attention_mask"][i:i + 1], rows, chunk)
        seen: set[str] = set()
        candidates = []
        for rank, (text, (total, count)) in enumerate(zip(texts[i * n:(i + 1) * n], scores)):
            key = normalize_text(text)
            candidates.append({"rank": rank, "text": text, "num_tokens": int(count),
                               "logprob_sum": round(total, 6), "is_duplicate": key in seen})
            seen.add(key)
        if any(not math.isfinite(c["logprob_sum"]) for c in candidates):
            results.append({"error": "non-finite log-probability (fp16 overflow?)",
                            "candidates": []})
        else:
            results.append({"error": None, "candidates": candidates})
    return results


def generate_batch(model_key: str, model: Any, tokenizer: Any, batch: list[dict], limit: int,
                   kwargs: dict, impl: str = "native", seed: int | None = None,
                   chunk: int = 16, quiet: bool = False) -> list[dict]:
    """Per-example results {"error", "candidates"} for a batch; never raises.

    CUDA out-of-memory halves the batch. "probability tensor" errors (NaN/Inf while sampling)
    are retried once with remove_invalid_values=True. Any other failure splits the batch, so a
    single bad example ends up as an error record instead of stopping the run.
    """
    import torch

    args = (model_key, model, tokenizer, batch, limit)
    problem = None
    try:
        return _generate_once(*args, kwargs, impl, seed, chunk)
    except torch.cuda.OutOfMemoryError:
        problem = "CUDA out of memory"
    except Exception as exc:  # noqa: BLE001 - see docstring
        problem = f"{type(exc).__name__}: {exc}"
        if "probability tensor" in str(exc):
            print("  [WARN] invalid probabilities while sampling; retrying with "
                  "remove_invalid_values=True", flush=True)
            try:
                return _generate_once(*args, {**kwargs, "remove_invalid_values": True}, impl,
                                      seed, chunk)
            except torch.cuda.OutOfMemoryError:
                problem = "CUDA out of memory"
            except Exception as exc2:  # noqa: BLE001
                problem = f"{type(exc2).__name__}: {exc2}"
    gc.collect()  # leave the except block first, so the failed tensors can be freed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if len(batch) == 1:
        return [{"error": problem[:300], "candidates": []}]
    half = len(batch) // 2
    if not quiet:  # one line per failing top-level batch, not one per split
        print(f"  [WARN] {problem[:120]}: retrying a batch of {len(batch)} in smaller pieces",
              flush=True)
    hush = quiet or problem != "CUDA out of memory"
    return (generate_batch(*args[:3], batch[:half], limit, kwargs, impl, seed, chunk, hush)
            + generate_batch(*args[:3], batch[half:], limit, kwargs, impl, seed, chunk, hush))


def make_batches(records: list[dict], model_key: str, size: int) -> list[tuple[int, list[dict]]]:
    """(batch_index, records) over the full split in the fixed order of decision F7:
    descending source length in tokens, ties by id."""
    field = f"src_tokens_{family(model_key)}"
    ordered = sorted(records, key=lambda r: (-r[field], r["id"]))
    return [(i, ordered[first:first + size])
            for i, first in enumerate(range(0, len(ordered), size))]


class LazyModel:
    """Loads a summarizer on first use and frees it on request (one load per model)."""

    def __init__(self, key: str) -> None:
        self.key, self.model, self.tokenizer = key, None, None

    def __call__(self) -> tuple[Any, Any]:
        if self.model is None:
            from src.models import load_summarizer

            self.model, self.tokenizer = load_summarizer(self.key)
        return self.model, self.tokenizer

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def free(self) -> None:
        """Release the GPU memory."""
        if self.model is not None:
            model = self.model
            self.model = self.tokenizer = None
            free_model(model)
            del model
            free_model()


# ---------------------------------------------------------------- one job

def baseline_integrity(cfg: dict, dataset: str, model_key: str, split: str,
                       path: Path) -> float | None:
    """Percentage of regenerated baselines equal to the Phase 2 summary (None if no Phase 2
    file). Reads the Phase 2 file only."""
    old = load_outputs(baseline_output_path(cfg, dataset, model_key, split))
    pairs = [(r["candidates"][0]["text"], old[r["id"]]["summary"])
             for r in read_jsonl(path) if r.get("candidates") and r["id"] in old]
    if not pairs:
        return None
    return round(100 * sum(a.strip() == b.strip() for a, b in pairs) / len(pairs), 2)


def _write_meta(cfg: dict, dataset: str, model_key: str, split: str, strategy: str,
                records: list[dict], kwargs: dict, extra: dict) -> None:
    """Write (or refresh) the sidecar of a candidate file."""
    path = candidate_path(cfg, dataset, model_key, split, strategy)
    rows = read_jsonl(path)
    old = read_meta(path) or {}
    meta = {
        "dataset": dataset, "model": model_key, "split": split, "strategy": strategy,
        "model_location": model_location(cfg, model_key),
        "model_stamp": model_stamp(cfg, model_key),
        "generation": kwargs,
        "diverse_impl": diverse_impl(cfg) if strategy == "diverse" else None,
        "input_limit": cfg["models"]["max_input_tokens"][family(model_key)],
        "split_ids_sha256": manifest_ids_sha(cfg, dataset, split)
                            or ids_digest([r["id"] for r in records]),
        "num_examples": len({r["id"] for r in rows}),
        "num_errors": sum(1 for r in rows if r.get("error")),
        "versions": {"transformers": version("transformers"), "torch": version("torch")},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_match_pct": old.get("baseline_match_pct"),
        "total_seconds": old.get("total_seconds", 0.0),
        "dtype": old.get("dtype"), "gpu": old.get("gpu"),
        **extra,
    }
    atomic_write_json(meta_path(path), meta)


def run_candidate_job(cfg: dict, dataset: str, model_key: str, split: str, strategy: str,
                      loader: Callable[[], tuple], batch_size: int | None = None,
                      limit: int | None = None, retry_failed: bool = False,
                      force: bool = False) -> dict:
    """Generate the missing candidates of one (dataset, model, split, strategy), resumably.

    `loader()` returns (model, tokenizer) and is only called if there is work to do.
    Returns {"new", "errors", "total", "seconds", "status", "baseline_match_pct"}.
    """
    records = load_split(dataset, split, cfg)
    path = candidate_path(cfg, dataset, model_key, split, strategy)
    kwargs = strategy_kwargs(cfg, dataset, strategy)
    check_kwargs(strategy, kwargs)
    if force:
        for old in (path, meta_path(path)):
            old.unlink(missing_ok=True)
    meta = read_meta(path)
    if meta and path.exists():
        expected = {"generation": kwargs, "model_stamp": model_stamp(cfg, model_key),
                    "split_ids_sha256": manifest_ids_sha(cfg, dataset, split)}
        changed = [k for k, v in expected.items() if v is not None and meta.get(k) != v]
        if changed:
            raise RuntimeError(f"{path.name} was made with different {', '.join(changed)}. "
                               "Re-run with --force to replace it.")
    if retry_failed and path.exists():
        rows = read_jsonl(path)
        good = [r for r in rows if not r.get("error")]
        if len(good) != len(rows):
            atomic_write_jsonl(path, good)  # drop the error records, so the ids are redone
            print(f"  retrying {len(rows) - len(good)} failed example(s)", flush=True)

    scope = records[:limit] if limit else records
    done = load_done_ids(path)
    scope_ids = {r["id"] for r in scope}
    batches = [(i, b) for i, b in make_batches(scope, model_key, batch_size or
                                               batch_size_for(cfg, model_key, strategy))
               if any(r["id"] not in done for r in b)]
    total_done = len(done & {r["id"] for r in records})
    if not batches:
        errors = sum(1 for r in read_jsonl(path) if r.get("error"))
        if path.exists() and not meta:
            _write_meta(cfg, dataset, model_key, split, strategy, records, kwargs,
                        {"complete": total_done == len(records)})
        return {"new": 0, "errors": errors, "total": total_done, "seconds": 0.0,
                "status": "already finished", "baseline_match_pct": (meta or {}).get(
                    "baseline_match_pct")}

    import torch

    model, tokenizer = loader()
    if family(model_key) == "t5" and model.dtype != torch.float32:
        raise RuntimeError(f"{model_key} loaded as {model.dtype}; T5 must run in fp32. "
                           "Check runtime.fp32_models in the config.")
    info = {"dtype": str(model.dtype).replace("torch.", ""),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    previous_seconds = (meta or {}).get("total_seconds", 0.0)
    _write_meta(cfg, dataset, model_key, split, strategy, records, kwargs,
                {**info, "complete": False, "total_seconds": previous_seconds})
    impl = diverse_impl(cfg) if strategy == "diverse" else "native"
    limit_tokens = cfg["models"]["max_input_tokens"][family(model_key)]
    flag = "over_512_t5" if family(model_key) == "t5" else "over_1024_bart"
    chunk, seed0 = cfg["candidates"]["scoring_chunk"], cfg["candidates"]["seed"] * 1_000_003
    start, new, new_errors = time.time(), 0, 0
    pending_total = len(scope_ids - done)
    for position, (index, batch) in enumerate(batches):
        results = generate_batch(model_key, model, tokenizer, batch, limit_tokens, kwargs, impl,
                                 seed0 + index, chunk)  # the whole batch: keeps the draws fixed
        for record, result in zip(batch, results):
            if record["id"] in done:
                continue
            append_jsonl(path, {
                "id": record["id"], "dataset": dataset, "split": split, "model": model_key,
                "strategy": strategy, "input_truncated": record[flag],
                "error": result["error"], "candidates": result["candidates"]})
            done.add(record["id"])
            new += 1
            new_errors += bool(result["error"])
        elapsed = time.time() - start
        if position == 0:
            minutes = elapsed * len(batches) / 60
            eta = f"{minutes:.0f} minutes" if minutes >= 2 else f"{minutes * 60:.0f} seconds"
            print(f"  first batch took {elapsed:.0f}s: about {eta} for this strategy "
                  f"(an overestimate, the first batch has the longest inputs)", flush=True)
        elif position == len(batches) - 1 or position % 10 == 0:
            print(f"  {new}/{pending_total} ({new / elapsed:.2f} examples/s)", flush=True)
    seconds = time.time() - start
    match = None
    if strategy == "baseline":
        match = baseline_integrity(cfg, dataset, model_key, split, path)
        if match is None:
            print("  [WARN] no Phase 2 file to compare the regenerated baselines with")
        elif match < MIN_BASELINE_MATCH_PCT:
            print(f"  [WARN] only {match:.1f}% of the regenerated baselines equal the Phase 2 "
                  f"summaries (expected at least {MIN_BASELINE_MATCH_PCT:.0f}%): check that the "
                  "settings did not drift")
        else:
            print(f"  baseline integrity: {match:.1f}% identical to the Phase 2 summaries")
    total = len(load_done_ids(path) & {r["id"] for r in records})
    _write_meta(cfg, dataset, model_key, split, strategy, records, kwargs, {
        **info, "complete": total == len(records), "baseline_match_pct": match,
        "total_seconds": round(previous_seconds + seconds, 1),
        "examples_this_run": new, "seconds_this_run": round(seconds, 1),
        "examples_per_second": round(new / seconds, 3) if seconds else None})
    return {"new": new, "errors": new_errors, "total": total, "seconds": seconds,
            "status": "ok" if not new_errors else "ok, with errors", "baseline_match_pct": match}


# ---------------------------------------------------------------- pools

def merge_pool(per_strategy: dict[str, dict]) -> tuple[list[dict], dict[str, int]]:
    """Merge the candidate records of one example (strategy -> record, in the fixed strategy
    order) into unique candidates. Returns (candidates, duplicates removed per strategy).

    The first strategy (baseline) comes first, so its candidate gets index 0.
    """
    pool: list[dict] = []
    index: dict[str, dict] = {}
    removed = {s: 0 for s in per_strategy}
    for strategy, record in per_strategy.items():
        for cand in record["candidates"]:
            key = normalize_text(cand["text"])
            source = {"strategy": strategy, "rank": cand["rank"]}
            if key in index:
                index[key]["sources"].append(source)
                removed[strategy] += 1
                continue
            entry = {"cand_id": f"{record['id']}#{len(pool)}", "text": cand["text"],
                     "num_tokens": cand["num_tokens"], "logprob_sum": cand["logprob_sum"],
                     "is_baseline": not pool, "sources": [source]}
            pool.append(entry)
            index[key] = entry
    return pool, removed


def pool_inputs_ready(cfg: dict, dataset: str, model_key: str, split: str,
                      strategies: list[str]) -> bool:
    """True if every strategy file exists and has a record for every split id."""
    ids = {r["id"] for r in load_split(dataset, split, cfg)}
    return all(candidate_path(cfg, dataset, model_key, split, s).exists()
               and ids <= load_done_ids(candidate_path(cfg, dataset, model_key, split, s))
               for s in strategies)


def build_pool(cfg: dict, dataset: str, model_key: str, split: str,
               force: bool = False) -> dict:
    """Build <outputs_dir>/pools/<dataset>_<model>_<split>.jsonl (+ .meta.json).

    Examples with an error record in any strategy are skipped and listed in the sidecar.
    Returns {"status": "built" | "up to date", "examples": n, "skipped": n}.
    """
    records = load_split(dataset, split, cfg)
    strategies = enabled_strategies(cfg)
    if "baseline" not in strategies:
        raise RuntimeError("The baseline strategy must be enabled to build pools")
    if not pool_inputs_ready(cfg, dataset, model_key, split, strategies):
        raise RuntimeError(f"{dataset}_{model_key}_{split}: not every strategy file is complete")
    path = pool_path(cfg, dataset, model_key, split)
    hashes = {s: file_sha256(candidate_path(cfg, dataset, model_key, split, s))
              for s in strategies}
    old = read_meta(path)
    if not force and path.exists() and old and old.get("input_sha256") == hashes:
        return {"status": "up to date", "examples": old["num_pool_records"],
                "skipped": len(old["skipped_ids"])}
    by_strategy = {s: {r["id"]: r for r in read_jsonl(candidate_path(
        cfg, dataset, model_key, split, s))} for s in strategies}
    pools, skipped = [], []
    counts = {s: {"candidates": 0, "duplicates_removed": 0, "errors": 0} for s in strategies}
    for record in records:
        rows = {s: by_strategy[s][record["id"]] for s in strategies}
        for s, row in rows.items():
            counts[s]["errors"] += bool(row.get("error"))
        if any(row.get("error") or not row.get("candidates") for row in rows.values()):
            skipped.append(record["id"])
            continue
        cands, removed = merge_pool(rows)
        for s in strategies:
            counts[s]["candidates"] += len(rows[s]["candidates"])
            counts[s]["duplicates_removed"] += removed[s]
        pools.append({"id": record["id"], "dataset": dataset, "split": split,
                      "model": model_key,
                      "input_truncated": rows["baseline"]["input_truncated"],
                      "candidates": cands})
    atomic_write_jsonl(path, pools)
    sizes = [len(p["candidates"]) for p in pools]
    atomic_write_json(meta_path(path), {
        "dataset": dataset, "model": model_key, "split": split,
        "strategies_used": strategies,
        "strategies_disabled": sorted(disabled_strategies(cfg)),
        "split_ids_sha256": manifest_ids_sha(cfg, dataset, split)
                            or ids_digest([r["id"] for r in records]),
        "num_examples": len(records), "num_pool_records": len(pools),
        "skipped_ids": skipped, "strategy_counts": counts,
        "mean_pool_size": round(sum(sizes) / len(sizes), 3) if sizes else None,
        "input_sha256": hashes,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return {"status": "built", "examples": len(pools), "skipped": len(skipped)}
