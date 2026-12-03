"""Statistics, a Markdown table and a length histogram for the frozen splits."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, entity_precision, load_config  # noqa: E402

CFG = load_config()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.io_utils import atomic_write_json  # noqa: E402
from src.splits import DATASETS, SPLIT_NAMES, load_split  # noqa: E402

TITLES = {"xsum": "XSum", "cnn_dm": "CNN/DailyMail"}
COLUMNS = [("n", "n"), ("src_tokens_mean", "src tokens mean"),
           ("src_tokens_median", "median"), ("src_tokens_p95", "p95"),
           ("src_tokens_max", "max"), ("ref_tokens_mean", "ref tokens mean"),
           ("compression_ratio", "compression ratio"),
           ("pct_over_1024_bart", "% over 1024 (BART)"),
           ("pct_over_512_t5", "% over 512 (T5)"), ("pct_over_512_nli", "% over 512 (NLI)"),
           ("reference_entity_precision", "reference entity precision")]


def statistics(records: list[dict]) -> dict:
    """All table values for one split."""
    source = np.array([r["src_tokens_bart"] for r in records])
    reference = np.array([r["ref_tokens_bart"] for r in records])

    def percent(flag: str) -> float:
        return round(100 * float(np.mean([r[flag] for r in records])), 1)

    return {
        "n": len(records),
        "src_tokens_mean": round(float(source.mean()), 1),
        "src_tokens_median": float(np.median(source)),
        "src_tokens_p95": round(float(np.percentile(source, 95)), 1),
        "src_tokens_max": int(source.max()),
        "ref_tokens_mean": round(float(reference.mean()), 1),
        "compression_ratio": round(float(np.mean(source / np.maximum(reference, 1))), 1),
        "pct_over_1024_bart": percent("over_1024_bart"),
        "pct_over_512_t5": percent("over_512_t5"),
        "pct_over_512_nli": percent("over_512_nli"),
        "reference_entity_precision": round(float(np.mean(
            [entity_precision(r["source"], r["reference"]) for r in records])), 3),
    }


def markdown_table(stats: dict) -> str:
    """One row per (dataset, split)."""
    header = ["dataset", "split"] + [title for _, title in COLUMNS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for dataset, splits in stats.items():
        for name, values in splits.items():
            row = [TITLES[dataset], name] + [str(values[key]) for key, _ in COLUMNS]
            lines.append("| " + " | ".join(row) + " |")
    note = ("\nToken counts use the BART tokenizer (T5 flag: T5 tokenizer, without the "
            "`summarize: ` prefix). Compression ratio is the mean of source / reference tokens. "
            "Reference entity precision is a rough, regex-based estimate of how much of each "
            "gold summary appears in its source.\n")
    return "\n".join(lines) + "\n" + note


def histogram(lengths: dict, path: Path) -> None:
    """Two panels of source lengths with the 512 and 1024 token limits."""
    limits = CFG["splits"]["limits"]
    figure, axes = plt.subplots(1, len(lengths), figsize=(11, 4), squeeze=False)
    for axis, (dataset, values) in zip(axes[0], lengths.items()):
        axis.hist(values, bins=40, color="#4c72b0", edgecolor="white")
        for limit, colour in ((limits["t5_input"], "#dd8452"), (limits["bart_input"], "#c44e52")):
            axis.axvline(limit, linestyle="--", color=colour, label=f"{limit} tokens")
        axis.set_title(f"{TITLES[dataset]} (test_1000)")
        axis.set_xlabel("source length (BART tokens)")
        axis.set_ylabel("number of articles")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def compare_phase0(outputs: Path, stats: dict) -> None:
    """Informational: Phase 0 (first 500) mean source length next to the random samples."""
    path = outputs / "phase0_dataset_stats.json"
    if not path.exists():
        return
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        print("\nMean source tokens (information only):")
        for dataset in stats:
            if dataset in old:
                print(f"  {dataset}: Phase 0 first {old[dataset]['num_examples']} = "
                      f"{old[dataset]['source_tokens']['mean']} | Phase 1 test_500 = "
                      f"{stats[dataset]['test_500']['src_tokens_mean']} | test_1000 = "
                      f"{stats[dataset]['test_1000']['src_tokens_mean']}")
    except (ValueError, KeyError) as exc:
        print(f"Could not read {path.name} ({type(exc).__name__}); skipping the comparison")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = Reporter()
    outputs = Path(CFG["paths"]["outputs_dir"])
    problem = drive_problem(str(outputs))
    if problem:
        report.fail("Cannot write statistics", problem)
        return report.finish()
    stats, lengths = {}, {}
    try:
        for dataset in DATASETS:
            stats[dataset] = {}
            for name in SPLIT_NAMES:
                records = load_split(dataset, name, CFG)
                stats[dataset][name] = statistics(records)
                if name == "test_1000":
                    lengths[dataset] = [r["src_tokens_bart"] for r in records]
    except (FileNotFoundError, RuntimeError) as exc:
        report.fail(str(exc), "run make_splits.py, then verify_splits.py")
        return report.finish()
    outputs.mkdir(parents=True, exist_ok=True)
    table = markdown_table(stats)
    atomic_write_json(outputs / "phase1_split_stats.json", stats)
    (outputs / "phase1_split_stats.md").write_text(table, encoding="utf-8")
    histogram(lengths, outputs / "phase1_source_length_hist.png")
    print(table)
    compare_phase0(outputs, stats)
    report.ok(f"Wrote phase1_split_stats.json, .md and phase1_source_length_hist.png to {outputs}")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
