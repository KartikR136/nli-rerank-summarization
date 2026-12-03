"""Check the baseline output files (reads files only; no GPU)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config  # noqa: E402

CFG = load_config()

from src.baselines import (FINETUNED, LEAD, finetuned_info, model_stamp, output_path,  # noqa: E402
                           read_meta)
from src.io_utils import read_jsonl  # noqa: E402
from src.splits import load_split, manifest_path, read_manifest  # noqa: E402


def degenerate(summary: str) -> str | None:
    """Why a summary is unusable, or None."""
    tokens = summary.lower().split()
    if not tokens:
        return "empty"
    if "<unk>" in summary:
        return "contains <unk>"
    if len(tokens) < 3:
        return "under 3 words"
    if len(set(tokens)) / len(tokens) < 0.3:
        return "repetitive"
    return None


def verify_job(dataset: str, model: str, split: str, manifest: dict, report: Reporter) -> None:
    """All checks for one output file."""
    name = f"{dataset}_{model}_{split}"
    path = output_path(CFG, dataset, model, split)
    if not path.exists():
        report.fail(f"{name}: output missing", "run: python scripts/run_baselines.py")
        return
    records = {r["id"]: r for r in load_split(dataset, split)}
    made = read_jsonl(path)
    ids = [r["id"] for r in made]
    missing, extra = len(set(records) - set(ids)), len(set(ids) - set(records))
    duplicates = len(ids) - len(set(ids))
    problems = []
    if missing or extra or duplicates:
        problems.append(f"{missing} missing, {extra} extra, {duplicates} duplicate ids")

    bad: dict[str, list[str]] = {}
    copies, prefixed = [], []
    for row in made:
        reason = degenerate(row["summary"])
        if reason:
            bad.setdefault(reason, []).append(row["id"])
        record = records.get(row["id"])
        if record and row["summary"].strip() in (record["source"].strip(),
                                                 record["reference"].strip()):
            copies.append(row["id"])
        if model.startswith("t5") and row["summary"].lower().startswith("summarize"):
            prefixed.append(row["id"])
    notes = [f"{len(v)} {k} (e.g. {v[0]})" for k, v in bad.items()]
    if copies:
        notes.append(f"{len(copies)} identical to source or reference (e.g. {copies[0]})")
    if notes and model == LEAD:  # extractive: these come from the article itself
        report.warn(f"{name}: " + "; ".join(notes))
    else:
        problems += notes
    if prefixed:
        problems.append(f"{len(prefixed)} start with 'summarize' (prefix bug)")

    meta = read_meta(path)
    entry = manifest["datasets"][dataset]["splits"][split]
    if meta is None:
        problems.append("sidecar .meta.json missing")
    else:
        expected = None if model == LEAD else CFG["baselines"]["generation"][dataset]
        if meta["generation"] != expected:
            problems.append("generation settings differ from the config")
        if meta["split_ids_sha256"] != entry["ids_sha256"]:
            problems.append("split hash differs from the manifest")
        if meta["model_stamp"] != model_stamp(CFG, model):
            problems.append("made with other model weights")
    if problems:
        report.fail(f"{name}: " + "; ".join(problems),
                    f"fix the cause, then regenerate this file with generate_baselines.py "
                    f"--force")
    else:
        report.ok(f"{name}: {len(made)} records")


def main() -> int:
    base = CFG["baselines"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=base["splits"])
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot read outputs", problem)
        return report.finish()
    manifest = read_manifest(manifest_path(CFG))
    if manifest is None:
        report.fail("Split manifest not found", "finish Phase 1 first")
        return report.finish()
    if finetuned_info(CFG):
        report.ok("final/train_info.json exists")
    else:
        report.fail("final/train_info.json missing", "run: python scripts/finetune_t5_xsum.py")
    for dataset, models in base["matrix"].items():
        extras = [m for m in base.get("extras", {}).get(dataset, [])
                  if any(output_path(CFG, dataset, m, s).exists() for s in args.splits)]
        for model in [LEAD, *models, *extras]:
            for split in args.splits:
                try:
                    verify_job(dataset, model, split, manifest, report)
                except Exception as exc:
                    report.fail(f"{dataset}_{model}_{split}: {type(exc).__name__}: {exc}",
                                "check the split files with verify_splits.py")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
