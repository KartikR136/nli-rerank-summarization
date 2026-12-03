"""Run all candidate jobs pair by pair, then build the pools. Safe to re-run after a disconnect."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.baselines import FINETUNED, finetuned_info  # noqa: E402
from src.candidates import (LazyModel, STRATEGIES, build_pool, enabled_strategies,  # noqa: E402
                            pool_inputs_ready, read_runtime, run_candidate_job)


def main() -> int:
    cand = CFG["candidates"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=cand["splits"], choices=cand["splits"])
    parser.add_argument("--only-pair", metavar="DATASET:MODEL", help="e.g. xsum:bart_xsum")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES),
                        default=cand["strategies"])
    parser.add_argument("--skip-build", action="store_true", help="do not build the pools")
    parser.add_argument("--retry-failed", action="store_true",
                        help="redo the examples whose record has an error")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot write outputs", problem)
        return report.finish()
    runtime = read_runtime(CFG)
    if runtime is None or not runtime.get("core_ok", False):
        report.fail("The generation-mode check has not passed",
                    "run scripts/check_generation_modes.py (Cell 16) first")
        return report.finish()
    pairs = [p for p in cand["run_order"]
             if not args.only_pair or f"{p['dataset']}:{p['model']}" == args.only_pair]
    if not pairs:
        report.fail(f"--only-pair {args.only_pair}: not in candidates.run_order")
        return report.finish()
    strategies = enabled_strategies(CFG, args.strategies)
    for skipped in set(args.strategies) - set(strategies):
        print(f"[WARN] strategy '{skipped}' is disabled (candidate_runtime.json): skipped")
    set_seed(CFG["seed"])
    table = []
    for pair in pairs:
        dataset, model_key = pair["dataset"], pair["model"]
        print(f"\n######## {dataset} / {model_key} ########", flush=True)
        if model_key == FINETUNED and finetuned_info(CFG) is None:
            report.fail(f"{dataset}/{model_key}: fine-tuned model not found",
                        "Run scripts/finetune_t5_xsum.py first")
            continue
        model = LazyModel(model_key)  # one load per model, shared by all splits and strategies
        for split in args.splits:
            for strategy in strategies:
                job = f"{dataset}/{model_key}/{split}/{strategy}"
                print(f"\n=== {job} ===", flush=True)
                try:
                    result = run_candidate_job(CFG, dataset, model_key, split, strategy, model,
                                               retry_failed=args.retry_failed)
                except Exception as exc:  # noqa: BLE001 - keep going with the other jobs
                    report.fail(f"{job}: {type(exc).__name__}: {exc}",
                                "fix the cause and re-run; finished work is kept")
                    table.append((job, 0, 0, 0.0, "FAILED"))
                    continue
                print(f"  {result['status']}: {result['new']} new")
                if result["errors"]:
                    report.fail(f"{job}: {result['errors']} example(s) with errors",
                                "re-run with --retry-failed")
                table.append((job, result["new"], result["errors"], result["seconds"],
                              result["status"]))
        model.free()
        if not args.skip_build:
            for split in args.splits:
                if len(args.strategies) < len(cand["strategies"]):
                    break  # a partial strategy list cannot make a complete pool
                try:
                    if pool_inputs_ready(CFG, dataset, model_key, split, enabled_strategies(CFG)):
                        result = build_pool(CFG, dataset, model_key, split)
                        print(f"  pool {dataset}/{model_key}/{split}: {result['status']}, "
                              f"{result['examples']} examples, {result['skipped']} skipped")
                    else:
                        print(f"  pool {dataset}/{model_key}/{split}: waiting for strategy files")
                except Exception as exc:  # noqa: BLE001
                    report.fail(f"pool {dataset}/{model_key}/{split}: "
                                f"{type(exc).__name__}: {exc}")

    print(f"\n{'job':<44}{'new':>6}{'errors':>8}{'seconds':>10}  status")
    for job, new, errors, seconds, status in table:
        print(f"{job:<44}{new:>6}{errors:>8}{seconds:>10.1f}  {status}")
    if not report.failures:
        report.ok(f"{len(table)} jobs complete")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
