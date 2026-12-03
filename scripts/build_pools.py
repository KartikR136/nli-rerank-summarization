"""Merge the candidate files of all strategies into one pool per (dataset, model, split)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config  # noqa: E402

CFG = load_config()

from src.candidates import build_pool, enabled_strategies, pool_inputs_ready  # noqa: E402


def main() -> int:
    cand = CFG["candidates"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["xsum", "cnn_dm"])
    parser.add_argument("--model", choices=list(CFG["models"]["summarizers"]))
    parser.add_argument("--split", choices=cand["splits"])
    parser.add_argument("--force", action="store_true", help="rebuild pools that are up to date")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot write outputs", problem)
        return report.finish()
    strategies = enabled_strategies(CFG)
    built = 0
    for pair in cand["run_order"]:
        if (args.dataset and pair["dataset"] != args.dataset) or (
                args.model and pair["model"] != args.model):
            continue
        for split in [args.split] if args.split else cand["splits"]:
            name = f"{pair['dataset']} / {pair['model']} / {split}"
            try:
                if not pool_inputs_ready(CFG, pair["dataset"], pair["model"], split, strategies):
                    if args.dataset and args.model and args.split:
                        report.fail(f"{name}: strategy files missing or incomplete",
                                    "run scripts/run_candidates.py first")
                    else:
                        print(f"  skipped {name}: not every strategy file is complete")
                    continue
                result = build_pool(CFG, pair["dataset"], pair["model"], split, args.force)
            except Exception as exc:  # noqa: BLE001
                report.fail(f"{name}: {type(exc).__name__}: {exc}")
                continue
            built += 1
            note = f", {result['skipped']} example(s) skipped (errors)" if result["skipped"] else ""
            report.ok(f"{name}: pool {result['status']}, {result['examples']} examples{note}")
    if not built and not report.failures:
        report.warn("no pool could be built", "run scripts/run_candidates.py first")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
