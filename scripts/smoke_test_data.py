"""Load a small slice of each dataset, show samples and measure token lengths."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, count_tokens, drive_problem, load_config  # noqa: E402

CFG = load_config()  # sets HF_HOME before datasets / transformers are imported

import numpy as np  # noqa: E402

from src.data import load_summarization_dataset  # noqa: E402
from src.io_utils import atomic_write_json  # noqa: E402

LIMITS = {"bart": CFG["models"]["max_input_tokens"]["bart"],
          "t5_nli": CFG["models"]["max_input_tokens"]["t5"]}


def length_stats(lengths: list[int]) -> dict:
    """Mean, median, 95th percentile and max."""
    return {"mean": round(float(np.mean(lengths)), 1), "median": float(np.median(lengths)),
            "p95": round(float(np.percentile(lengths, 95)), 1), "max": int(max(lengths))}


def analyse(records: list[dict], tokenizer) -> dict:
    """Token-length statistics for one dataset slice."""
    source = count_tokens([r["source"] for r in records], tokenizer)
    reference = count_tokens([r["reference"] for r in records], tokenizer)
    stats = {"num_examples": len(records), "source_tokens": length_stats(source),
             "reference_tokens": length_stats(reference)}
    for limit in LIMITS.values():
        stats[f"pct_sources_over_{limit}"] = round(
            100 * sum(n > limit for n in source) / len(source), 1)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=CFG["runtime"]["smoke_test_examples"],
                        help="examples per dataset (default: %(default)s)")
    parser.add_argument("--split", default="test", help="dataset split (default: %(default)s)")
    parser.add_argument("--only", choices=list(CFG["datasets"]), help="test one dataset")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")

    report = Reporter()
    project = CFG["paths"]["project_dir"]
    problem = drive_problem(project)
    if problem:
        report.fail("Cannot save statistics", problem)
        return report.finish()

    try:
        from transformers import AutoTokenizer

        tokenizer_id = CFG["models"]["summarizers"]["bart_xsum"]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    except Exception as exc:
        report.fail(f"Cannot load the BART tokenizer: {exc}",
                    "check the internet connection and run Cell 4")
        return report.finish()

    out_path = Path(CFG["paths"]["outputs_dir"]) / "phase0_dataset_stats.json"
    results = {}
    for name in ([args.only] if args.only else list(CFG["datasets"])):
        print(f"\n=== {name} ===", flush=True)
        try:
            records = load_summarization_dataset(name, args.split, n=args.n)
        except Exception as exc:
            report.fail(str(exc), "run check_env.py (datasets must be < 4.0) and retry")
            continue
        for record in records[:2]:
            print(f"  id: {record['id']}\n  source: {record['source'][:300]}...\n"
                  f"  reference: {record['reference']}\n")
        stats = {"split": args.split, "tokenizer": tokenizer_id,
                 **analyse(records, tokenizer)}
        for key, value in stats.items():
            print(f"  {key}: {value}")
        results[name] = stats
        report.ok(f"{name}: {len(records)} unified records")

    if results:
        try:
            if args.only and out_path.exists():  # keep the other dataset's numbers
                import json

                results = {**json.loads(out_path.read_text(encoding="utf-8")), **results}
            atomic_write_json(out_path, results)
            report.ok(f"Statistics saved to {out_path}")
        except (OSError, ValueError) as exc:
            report.fail(f"Could not save {out_path}: {exc}", "re-run Cell 2")
    return report.finish()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Exit without interpreter teardown: abandoned streaming iterators can crash there.
    os._exit(code)
