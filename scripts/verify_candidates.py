"""Check the Phase 3 candidate files and pools (reads files only; no GPU)."""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config  # noqa: E402

CFG = load_config()

from src.baselines import output_path as baseline_path  # noqa: E402
from src.baselines import read_meta  # noqa: E402
from src.candidates import (MIN_BASELINE_MATCH_PCT, candidate_path, enabled_strategies,  # noqa: E402
                            expected_count, manifest_ids_sha, normalize_text, pool_path,
                            read_runtime, strategy_kwargs)
from src.io_utils import read_jsonl  # noqa: E402
from src.splits import load_split, manifest_path, read_manifest  # noqa: E402


def example(items: list[str], limit: int = 3) -> str:
    """"n example(s) (e.g. id1, id2)" for a list of offending ids (repeats are merged)."""
    unique = list(dict.fromkeys(items))
    return f"{len(unique)} example(s) (e.g. {', '.join(unique[:limit])})"


def check_candidate_file(dataset: str, model: str, split: str, strategy: str,
                         records: dict[str, dict], report: Reporter,
                         hints: list[str]) -> None:
    """Checks 1 to 7 for one candidate file."""
    name = f"{dataset}_{model}_{split}_{strategy}"
    path = candidate_path(CFG, dataset, model, split, strategy)
    command = (f"python scripts/generate_candidates.py --dataset {dataset} --model {model} "
               f"--split {split} --strategies {strategy}")
    if not path.exists():
        report.fail(f"{name}: file missing", "run: python scripts/run_candidates.py")
        hints.append(command)
        return
    rows = read_jsonl(path)
    ids = [r["id"] for r in rows]
    problems, hint = [], ""
    missing, extra = set(records) - set(ids), set(ids) - set(records)
    duplicated = len(ids) - len(set(ids))
    if missing or extra or duplicated:
        problems.append(f"{len(missing)} missing, {len(extra)} extra, {duplicated} duplicate ids")
        hint = "re-run run_candidates.py (missing ids are generated; delete the file for extras)"
        hints.append(command)

    errors = [r["id"] for r in rows if r.get("error")]
    if errors:
        problems.append(f"{example(errors)} with errors")
        hint = f"run: {command} --retry-failed"
        hints.append(command + " --retry-failed")
    expected = expected_count(CFG, dataset, strategy)
    max_tokens = CFG["baselines"]["generation"][dataset]["max_new_tokens"]
    wrong_count, bad, copies = [], {}, []
    for row in rows:
        if row.get("error"):
            continue
        cands = row["candidates"]
        if len(cands) != expected:
            wrong_count.append(row["id"])
        source = records.get(row["id"], {}).get("source", "").strip()
        for cand in cands:
            text = cand["text"]
            reason = None
            if not text.strip():
                reason = "that is empty"
            elif "<unk>" in text:
                reason = "containing <unk>"
            elif len(text.split()) < 3:
                reason = "of under 3 words"
            elif not math.isfinite(cand["logprob_sum"]):
                reason = "with a non-finite logprob_sum"
            elif not 1 <= cand["num_tokens"] <= max_tokens + 1:
                reason = "with num_tokens out of range"
            if reason:
                bad.setdefault(reason, []).append(row["id"])
            if source and text.strip() == source:
                copies.append(row["id"])
    if wrong_count:
        problems.append(f"{example(wrong_count)} without exactly {expected} candidates")
    problems += [f"{example(v)} with a candidate {k}" for k, v in bad.items()]
    if copies:
        problems.append(f"{example(copies)} with a candidate equal to the source")

    meta = read_meta(path)
    if meta is None:
        problems.append("sidecar .meta.json missing")
    else:
        if meta.get("generation") != strategy_kwargs(CFG, dataset, strategy):
            problems.append("generation settings differ from the config")
            hint = hint or f"restore the config or regenerate with {command} --force"
        sha = manifest_ids_sha(CFG, dataset, split)
        if sha and meta.get("split_ids_sha256") != sha:
            problems.append("split hash differs from the manifest")
        match = meta.get("baseline_match_pct")
        if strategy == "baseline" and match is not None and match < MIN_BASELINE_MATCH_PCT:
            report.warn(f"{name}: only {match}% of the regenerated baselines equal the Phase 2 "
                        f"summaries", "small fp16 differences are fine; check for settings drift")
    if problems:
        report.fail(f"{name}: " + "; ".join(problems), hint)
    else:
        report.ok(f"{name}: {len(rows)} records")


def check_pool_file(dataset: str, model: str, split: str, records: dict[str, dict],
                    report: Reporter, hints: list[str]) -> None:
    """Check 8 for one pool file."""
    name = f"pool {dataset}_{model}_{split}"
    path = pool_path(CFG, dataset, model, split)
    if not path.exists():
        report.fail(f"{name}: file missing", "run: python scripts/build_pools.py")
        hints.append(f"python scripts/build_pools.py --dataset {dataset} --model {model} "
                     f"--split {split}")
        return
    rows, meta = read_jsonl(path), read_meta(path) or {}
    ids = [r["id"] for r in rows]
    skipped = set(meta.get("skipped_ids", []))
    problems = []
    missing = set(records) - set(ids) - skipped
    if missing or len(ids) != len(set(ids)) or set(ids) - set(records):
        problems.append(f"{len(missing)} ids missing, {len(ids) - len(set(ids))} duplicated, "
                        f"{len(set(ids) - set(records))} extra")
    if skipped:
        problems.append(f"{example(sorted(skipped))} left out of the pool because of errors")
        hints.append("python scripts/run_candidates.py --retry-failed")
    not_unique, no_baseline, no_sources, bad_logprob = [], [], [], []
    for row in rows:
        cands = row["candidates"]
        keys = [normalize_text(c["text"]) for c in cands]
        if len(set(keys)) != len(keys):
            not_unique.append(row["id"])
        if not cands or not cands[0].get("is_baseline") or any(
                c.get("is_baseline") for c in cands[1:]):
            no_baseline.append(row["id"])
        if any(not c.get("sources") for c in cands):
            no_sources.append(row["id"])
        if any(not math.isfinite(c["logprob_sum"]) for c in cands):
            bad_logprob.append(row["id"])
    for ids_, text in ((not_unique, "with duplicate texts"),
                       (no_baseline, "where candidate 0 is not the baseline"),
                       (no_sources, "with a candidate without sources"),
                       (bad_logprob, "with a non-finite logprob_sum")):
        if ids_:
            problems.append(f"{example(ids_)} {text}")
    if problems:
        report.fail(f"{name}: " + "; ".join(problems), "re-run: python scripts/build_pools.py --force")
    else:
        report.ok(f"{name}: {len(rows)} records")


def main() -> int:
    cand = CFG["candidates"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=cand["splits"])
    parser.add_argument("--retry-hint", action="store_true",
                        help="print the exact commands that repair the failures")
    args = parser.parse_args()
    report, hints = Reporter(), []
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot read outputs", problem)
        return report.finish()
    manifest = read_manifest(manifest_path(CFG))
    if manifest is None:
        report.fail("Split manifest not found", "finish Phase 1 first")
        return report.finish()
    runtime = read_runtime(CFG)
    if runtime is None:
        report.fail("candidate_runtime.json missing", "run scripts/check_generation_modes.py")
        return report.finish()
    strategies = enabled_strategies(CFG)
    skipped = sorted(set(cand["strategies"]) - set(strategies))
    if skipped:
        report.warn(f"strategies disabled and not checked: {', '.join(skipped)}")
    for pair in cand["run_order"]:
        dataset, model = pair["dataset"], pair["model"]
        for split in args.splits:
            try:
                records = {r["id"]: r for r in load_split(dataset, split, CFG)}
            except Exception as exc:  # noqa: BLE001
                report.fail(f"{dataset}_{split}: {type(exc).__name__}: {exc}",
                            "check the splits with verify_splits.py; do not use --force")
                continue
            # 9. frozen splits and Phase 2 files untouched
            entry = manifest["datasets"][dataset]["splits"][split]
            phase2 = baseline_path(CFG, dataset, model, split)
            phase2_rows = read_jsonl(phase2)
            if len(phase2_rows) != len(records):
                report.fail(f"Phase 2 file {phase2.name}: {len(phase2_rows)} records, "
                            f"expected {len(records)}", "restore it; Phase 3 never changes it")
            elif len(records) != entry["n"]:
                report.fail(f"{dataset}_{split}: {len(records)} records, manifest says "
                            f"{entry['n']}")
            for strategy in strategies:
                check_candidate_file(dataset, model, split, strategy, records, report, hints)
            check_pool_file(dataset, model, split, records, report, hints)
    if args.retry_hint and hints:
        print("\nTo repair the failures run:")
        for command in dict.fromkeys(hints):
            print(f"  {command}")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
