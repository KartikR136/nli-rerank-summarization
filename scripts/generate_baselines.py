"""Generate beam-search summaries for one dataset, model and split (resumable)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.baselines import FINETUNED, finetuned_info, run_generation  # noqa: E402
from src.models import free_model, load_summarizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["xsum", "cnn_dm"], required=True)
    parser.add_argument("--model", choices=list(CFG["models"]["summarizers"]), required=True)
    parser.add_argument("--split", choices=["tiny", "dev", "test_500", "test_1000"],
                        required=True)
    parser.add_argument("--batch-size", type=int, help="default: from the config")
    parser.add_argument("--limit", type=int, help="debug: only the first N examples")
    parser.add_argument("--force", action="store_true", help="discard existing output")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot write outputs", problem)
        return report.finish()
    if args.model == FINETUNED and finetuned_info(CFG) is None:
        report.fail("The fine-tuned T5 was not found", "Run scripts/finetune_t5_xsum.py first")
        return report.finish()
    set_seed(CFG["seed"])
    loaded: list = []

    def loader() -> tuple:
        loaded.extend(load_summarizer(args.model))
        return tuple(loaded)

    name = f"{args.dataset} / {args.model} / {args.split}"
    try:
        result = run_generation(CFG, args.dataset, args.model, args.split, loader,
                                args.batch_size, args.force, args.limit)
        if result["new"]:
            report.ok(f"{name}: {result['new']} new, {result['total']} total "
                      f"({result['new'] / result['seconds']:.2f} examples/s)")
        else:
            report.ok(f"{name}: already finished ({result['total']} examples), nothing to do")
    except Exception as exc:
        report.fail(f"{name}: {type(exc).__name__}: {exc}",
                    "on out-of-memory try a smaller --batch-size; then re-run to resume")
    if loaded:
        model = loaded[0]
        loaded.clear()
        free_model(model)
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
