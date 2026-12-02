"""Shared utilities: config and paths, seeding, logging, PASS/WARN/FAIL reporting, metrics."""
from __future__ import annotations

import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DRIVE_ROOT = Path("/content/drive")
COLAB_PROJECT_DIR = COLAB_DRIVE_ROOT / "MyDrive" / "nli_project"
SUBDIRS = ("outputs", "data", "logs")

NUMBER_RE = re.compile(r"\b\d[\d,\.]*\b")
CAPITALIZED_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*\b")


def is_colab() -> bool:
    """True inside Colab, including `!python script.py` subprocesses."""
    return (
        "google.colab" in sys.modules
        or "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
    )


def load_config(path: str = "configs/config.yaml") -> dict:
    """Load the YAML config and resolve paths (env var > config file > default).

    Also sets HF_HOME, so call this BEFORE importing transformers, datasets or evaluate.
    """
    config_path = Path(path)
    if not config_path.exists():
        config_path = REPO_ROOT / path
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.setdefault("paths", {})
    project_dir = os.environ.get("NLI_PROJECT_DIR") or paths.get("project_dir")
    if not project_dir:
        if is_colab() and (COLAB_DRIVE_ROOT / "MyDrive").is_dir():
            project_dir = str(COLAB_PROJECT_DIR)
        else:
            project_dir = "./nli_project_local"
    project = Path(project_dir).expanduser().resolve()
    paths["project_dir"] = str(project)
    for sub in SUBDIRS:
        paths[f"{sub}_dir"] = str(project / sub)

    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        configured = paths.get("hf_cache")
        # The default /content path only makes sense on Colab.
        if configured and (is_colab() or not str(configured).startswith("/content")):
            hf_home = str(Path(configured).expanduser())
            os.environ["HF_HOME"] = hf_home
    paths["hf_cache"] = hf_home or str(Path.home() / ".cache" / "huggingface")
    return cfg


def drive_problem(path: str) -> str | None:
    """Return a hint if `path` points into Drive but Drive is not really mounted."""
    if not is_colab():
        return None
    target = Path(path).resolve()
    if COLAB_DRIVE_ROOT not in target.parents:
        return (f"{target} is not on Google Drive, so results would be lost on reset. "
                "Re-run Cell 2 of the notebook.")
    if not os.path.ismount(COLAB_DRIVE_ROOT):
        return "Google Drive is not mounted. Re-run Cell 2 of the notebook."
    return None


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and GPU) and set PYTHONHASHSEED."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    """Return "cuda" if a GPU is available, else "cpu"."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Console logger, plus a file under NLI_PROJECT_DIR/logs if `log_file` is given."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file:
        log_dir = Path(load_config()["paths"]["logs_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


class Reporter:
    """Print PASS / WARN / FAIL lines and turn them into an exit code."""

    def __init__(self) -> None:
        self.warnings = 0
        self.failures = 0

    def ok(self, message: str) -> None:
        print(f"[PASS] {message}", flush=True)

    def warn(self, message: str, hint: str = "") -> None:
        self.warnings += 1
        print(f"[WARN] {message}" + (f" -> {hint}" if hint else ""), flush=True)

    def fail(self, message: str, hint: str = "") -> None:
        self.failures += 1
        print(f"[FAIL] {message}" + (f" -> {hint}" if hint else ""), flush=True)

    def finish(self) -> int:
        """Print the final verdict and return the process exit code."""
        if self.failures:
            print(f"\n{self.failures} CHECK(S) FAILED ({self.warnings} warning(s))", flush=True)
            return 1
        print(f"\nALL CHECKS PASSED ({self.warnings} warning(s))", flush=True)
        return 0


def entity_precision(source: str, summary: str) -> float:
    """Fraction of numbers and capitalized word spans in `summary` that also appear in `source`.

    Returns 1.0 if the summary contains none. This is a cheap, rough signal: a capitalized
    word at the start of a sentence (e.g. "The") is counted like any other span.
    """
    source_numbers = {n.replace(",", "") for n in NUMBER_RE.findall(source)}
    found = [n.replace(",", "") in source_numbers for n in NUMBER_RE.findall(summary)]
    for span in CAPITALIZED_RE.findall(summary):
        found.append(re.search(rf"\b{re.escape(span)}\b", source) is not None)
    return sum(found) / len(found) if found else 1.0


def count_tokens(texts: list[str], tokenizer: Any) -> list[int]:
    """Token length of each text, without truncation (and without length warnings)."""
    return [len(tokenizer(t, truncation=False, verbose=False)["input_ids"]) for t in texts]
