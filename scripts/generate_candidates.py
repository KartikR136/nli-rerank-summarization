"""Generate candidate summaries for one dataset, model and split (resumable)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.baselines import FINETUNED, finetuned_info  # noqa: E402
from src.candidates import (LazyModel, STRATEGIES, enabled_strategies,  # noqa: E402
                            read_runtime, run_candidate_job)


def main() -> int:
    cand = CFG["candidates"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["xsum", "cnn_dm"], required=True)
    parser.add_argument("--model", choices=list(CFG["models"]["summarizers"]), required=True)
    parser.add_argument("--split", choices=cand["splits"], required=True)
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES),
                        default=cand["strategies"], help="default: from the config")
    parser.add_argument("--batch-size", type=int,
                        help="examples per generate() call, for all strategies (default: config)")
    parser.add_argument("--limit", type=int, help="debug: only the first N examples")
    parser.add_argument("--retry-failed", action="store_true",
                        help="redo the examples whose record has an error")
    parser.add_argument("--force", action="store_true", help="discard existing output")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot write outputs", problem)
        return report.finish()
    if read_runtime(CFG) is None:
        report.warn("candidate_runtime.json not found: assuming native diverse beam search",
                    "run scripts/check_generation_modes.py first")
    if args.model == FINETUNED and finetuned_info(CFG) is None:
        report.fail("The fine-tuned T5 was not found", "Run scripts/finetune_t5_xsum.py first")
        return report.finish()
    strategies = enabled_strategies(CFG, args.strategies)
    for skipped in set(args.strategies) - set(strategies):
        report.warn(f"strategy '{skipped}' is disabled (candidate_runtime.json): skipped")
    set_seed(CFG["seed"])
    model = LazyModel(args.model)
    for strategy in strategies:
        name = f"{args.dataset} / {args.model} / {args.split} / {strategy}"
        print(f"\n=== {name} ===", flush=True)
        try:
            result = run_candidate_job(CFG, args.dataset, args.model, args.split, strategy,
                                       model, args.batch_size, args.limit, args.retry_failed,
                                       args.force)
        except Exception as exc:  # noqa: BLE001 - report and carry on with the next strategy
            report.fail(f"{name}: {type(exc).__name__}: {exc}",
                        "fix the cause and re-run; finished work is kept")
            continue
        if result["status"] == "already finished":
            report.ok(f"{name}: already finished ({result['total']} examples), nothing to do")
        else:
            rate = result["new"] / result["seconds"] if result["seconds"] else 0.0
            line = (f"{name}: {result['new']} new, {result['total']} total "
                    f"({rate:.2f} examples/s)")
            if result["errors"]:
                report.fail(f"{line}, {result['errors']} with errors",
                            "re-run with --retry-failed")
            else:
                report.ok(line)
    model.free()
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
