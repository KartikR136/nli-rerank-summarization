"""Run the whole baseline matrix (plus the lead baseline). Safe to re-run after a disconnect."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.baselines import (FINETUNED, LEAD, done_count, finetuned_info,  # noqa: E402
                           run_generation, run_lead)
from src.models import free_model, load_summarizer  # noqa: E402
from src.splits import load_split  # noqa: E402


def main() -> int:
    base = CFG["baselines"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=base["splits"],
                        choices=["tiny", "dev", "test_500", "test_1000"])
    parser.add_argument("--datasets", nargs="+", default=list(base["matrix"]),
                        choices=list(base["matrix"]))
    parser.add_argument("--models", nargs="+", choices=list(CFG["models"]["summarizers"]),
                        help="override the model matrix")
    parser.add_argument("--include-extras", action="store_true",
                        help="also run the optional models (zero-shot T5 on XSum)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip finished jobs without checking the settings they used")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot write outputs", problem)
        return report.finish()
    set_seed(CFG["seed"])
    table = []

    def finished(dataset: str, model: str, split: str) -> bool:
        records = load_split(dataset, split)
        return done_count(CFG, dataset, model, split, records) == len(records)

    for dataset in args.datasets:
        for split in args.splits:
            try:
                new = run_lead(CFG, dataset, split)
                table.append((f"{dataset}/lead/{split}", new, 0.0, "ok"))
            except Exception as exc:
                report.fail(f"{dataset}/{LEAD}/{split}: {type(exc).__name__}: {exc}",
                            "run Cell 4, check the splits, then re-run")
        models = args.models or list(base["matrix"][dataset])
        if args.include_extras and not args.models:
            models += base.get("extras", {}).get(dataset, [])
        for model_key in models:
            if model_key == FINETUNED and finetuned_info(CFG) is None:
                report.fail(f"{dataset}/{model_key}: fine-tuned model not found",
                            "Run scripts/finetune_t5_xsum.py first")
                continue
            loaded: dict = {}

            def loader() -> tuple:
                if not loaded:  # one load per model, shared by all its splits
                    loaded["model"], loaded["tokenizer"] = load_summarizer(model_key)
                return loaded["model"], loaded["tokenizer"]

            for split in args.splits:
                job = f"{dataset}/{model_key}/{split}"
                print(f"\n=== {job} ===", flush=True)
                try:
                    if args.skip_existing and finished(dataset, model_key, split):
                        table.append((job, 0, 0.0, "skipped"))
                        continue
                    result = run_generation(CFG, dataset, model_key, split, loader)
                    status = "ok" if result["new"] else "already done"
                    print(f"  {status}: {result['new']} new")
                    table.append((job, result["new"], result["seconds"], status))
                except Exception as exc:
                    report.fail(f"{job}: {type(exc).__name__}: {exc}",
                                "fix the cause and re-run; finished work is kept")
                    table.append((job, 0, 0.0, "FAILED"))
            if loaded:
                model = loaded.pop("model")
                loaded.clear()
                free_model(model)
                del model
                free_model()

    print(f"\n{'job':<34}{'new':>6}{'seconds':>10}  status")
    for job, new, seconds, status in table:
        print(f"{job:<34}{new:>6}{seconds:>10.1f}  {status}")
    if not report.failures:
        report.ok(f"{len(table)} jobs complete")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
