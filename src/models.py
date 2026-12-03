"""Loaders for summarizers and NLI models, plus batched NLI scoring."""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.utils import get_device, load_config

CANONICAL_LABELS = ("contradiction", "neutral", "entailment")
log = logging.getLogger(__name__)


def _candidate_ids(cfg: dict, group: str, key: str) -> list[str]:
    """Primary model ID followed by its fallback, if any."""
    models = cfg["models"]
    if key not in models[group]:
        raise KeyError(f"Unknown {group} key '{key}'. Choose from {list(models[group])}.")
    ids = [models[group][key]]
    fallback = models.get("fallbacks", {}).get(key)
    if fallback:
        ids.append(fallback)
    prefix = "PROJECT_DIR/"
    ids = [str(Path(cfg["paths"]["project_dir"]) / i[len(prefix):]) if i.startswith(prefix) else i
           for i in ids]
    return ids


def _load(model_class: Any, cfg: dict, group: str, key: str) -> tuple[Any, Any]:
    """Load (model, tokenizer), trying the primary ID and then the fallback."""
    import torch
    from transformers import AutoTokenizer

    device = get_device()
    # Some checkpoints break in fp16 (DeBERTa-v1: "expected Float but found Half"),
    # so keys listed under runtime.fp32_models in config.yaml are always loaded in fp32.
    force_fp32 = key in cfg["runtime"].get("fp32_models", [])
    use_fp16 = device == "cuda" and cfg["runtime"].get("fp16", True) and not force_fp32
    dtype = torch.float16 if use_fp16 else torch.float32
    errors = []
    for model_id in _candidate_ids(cfg, group, key):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = model_class.from_pretrained(model_id, torch_dtype=dtype)
        except Exception as exc:  # network, missing repo, bad files: try the next ID
            errors.append(f"{model_id}: {type(exc).__name__}: {exc}")
            log.warning("Could not load %s (%s)", model_id, type(exc).__name__)
            continue
        print(f"  loaded '{key}' from {model_id} ({'fp16' if use_fp16 else 'fp32'}, {device})")
        return model.to(device).eval(), tokenizer
    raise RuntimeError(f"Could not load '{key}':\n" + "\n".join(errors))


def load_summarizer(key: str) -> tuple[Any, Any]:
    """Return (model, tokenizer), on the right device, fp16 if CUDA, eval mode."""
    cfg = load_config()  # sets HF_HOME before transformers is imported
    from transformers import AutoModelForSeq2SeqLM

    return _load(AutoModelForSeq2SeqLM, cfg, "summarizers", key)


def build_label_map(id2label: dict) -> dict[str, int]:
    """Map each canonical label to the model's output index, using config.id2label."""
    found = {str(name).lower(): int(index) for index, name in id2label.items()}
    missing = [label for label in CANONICAL_LABELS if label not in found]
    if missing:
        raise ValueError(f"Cannot map NLI labels: id2label={id2label} lacks {missing}")
    return {label: found[label] for label in CANONICAL_LABELS}


def load_nli(key: str) -> tuple[Any, Any, dict[str, int]]:
    """Return (model, tokenizer, label_map), on the right device, fp16 if CUDA, eval mode."""
    cfg = load_config()
    from transformers import AutoModelForSequenceClassification

    model, tokenizer = _load(AutoModelForSequenceClassification, cfg, "nli", key)
    return model, tokenizer, build_label_map(model.config.id2label)


def prepare_inputs(key: str, texts: list[str], tokenizer: Any, max_length: int) -> Any:
    """Add the 'summarize: ' prefix for T5 keys only, tokenize with truncation, return tensors."""
    if key.lower().startswith("t5"):
        texts = [f"summarize: {t}" for t in texts]
    return tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                     return_token_type_ids=False,  # seq2seq generate() rejects them
                     return_tensors="pt")


def free_model(*objs: Any) -> None:
    """Drop references, run gc.collect() and torch.cuda.empty_cache().

    Python only frees memory once NO references remain, so also `del` your own variables
    before calling this (or call free_model() with no arguments right after `del`).
    Models passed in are first moved to the CPU, which releases their GPU memory anyway.
    """
    import torch

    for obj in objs:
        if isinstance(obj, torch.nn.Module):
            obj.to("cpu")
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def nli_probs(model: Any, tokenizer: Any, label_map: dict[str, int], premises: list[str],
              hypotheses: list[str], batch_size: int = 16, max_length: int = 512) -> np.ndarray:
    """Return array of shape (N, 3) with columns [contradiction, neutral, entailment].

    Batched, device-aware, uses torch.no_grad(). Long premises are truncated.
    """
    import torch

    if len(premises) != len(hypotheses):
        raise ValueError(f"{len(premises)} premises but {len(hypotheses)} hypotheses")
    order = [label_map[label] for label in CANONICAL_LABELS]
    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        for start in range(0, len(premises), batch_size):
            batch = tokenizer(
                premises[start:start + batch_size], hypotheses[start:start + batch_size],
                padding=True, truncation="longest_first", max_length=max_length,
                return_tensors="pt",
            ).to(device)
            probs = torch.softmax(model(**batch).logits.float(), dim=-1)
            chunks.append(probs[:, order].cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)
