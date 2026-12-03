"""Score every baseline output: ROUGE with bootstrap CIs, length, entity precision, novelty."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, count_tokens, drive_problem, entity_precision, load_config  # noqa: E402

CFG = load_config()

import numpy as np  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

from src.baselines import (FINETUNED, LEAD, baseline_dir, load_outputs,  # noqa: E402
                           novel_bigram_pct)
from src.io_utils import atomic_write_json, atomic_write_jsonl, read_jsonl  # noqa: E402
from src.splits import DATASETS, _tokenizer, load_split  # noqa: E402

ROUGE = ("rouge1", "rouge2", "rougeL")
TITLES = {"xsum": "XSum", "cnn_dm": "CNN/DailyMail"}
SPLIT_ORDER = ["tiny", "dev", "test_500", "test_1000"]
RESAMPLES = 1000
MIN_STRATUM = 20


def mean(values: list) -> float | None:
    """Mean of the values that are not None."""
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 2) if values else None


def bootstrap_ci(values: list[float]) -> list[float]:
    """95% percentile bootstrap interval of the mean (seed 42)."""
    data = np.asarray(values)
    picks = np.random.default_rng(42).integers(0, len(data), (RESAMPLES, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return [round(float(low), 2), round(float(high), 2)]


def score(summary: str, record: dict, scorer, bart, with_rouge: bool = True) -> dict:
    """Per-example metrics."""
    row = {
        "entity_precision": entity_precision(record["source"], summary),
        "novel_bigram_pct": novel_bigram_pct(record["source"], summary),
        "tokens": count_tokens([summary], bart)[0],
        "words": len(summary.split()),
    }
    if with_rouge:
        result = scorer.score(record["reference"], summary)
        row.update({k: 100 * result[k].fmeasure for k in ROUGE})
    return row


def summarize(rows: list[dict], with_ci: bool) -> dict:
    """Averages over a group of examples."""
    result = {"n": len(rows), "entity_precision": mean([r["entity_precision"] for r in rows]),
              "novel_bigram_pct": mean([r["novel_bigram_pct"] for r in rows])}
    if "rouge1" in rows[0]:
        result["tokens"] = mean([r["tokens"] for r in rows])
        result["words"] = mean([r["words"] for r in rows])
        for key in ROUGE:
            result[key] = mean([r[key] for r in rows])
            if with_ci:
                result[f"{key}_ci"] = bootstrap_ci([r[key] for r in rows])
    return result


def cell(values: dict, key: str) -> str:
    """One table cell, with the confidence interval if there is one."""
    if values.get(key) is None:
        return "-"
    text = f"{values[key]:.2f}"
    if f"{key}_ci" in values:
        text += " [{:.2f}, {:.2f}]".format(*values[f"{key}_ci"])
    return text


def markdown(results: list[dict]) -> str:
    """One table per dataset."""
    blocks = []
    for dataset in DATASETS:
        rows = [r for r in results if r["dataset"] == dataset]
        if not rows:
            continue
        order = {LEAD: 0, "reference": 9}
        rows.sort(key=lambda r: (order.get(r["model"], 1), r["model"],
                                 SPLIT_ORDER.index(r["split"]), r["stratum"]))
        lines = [f"## {TITLES[dataset]}", "",
                 "| model | split | n | R1 | R2 | RL | tokens | entity prec. (rough) "
                 "| novel bigram % |", "|" + "---|" * 9]
        for r in rows:
            split = r["split"] + (f" ({r['stratum']})" if r["stratum"] else "")
            values = [r["model"], split, str(r["n"])] + [
                cell(r, k) for k in (*ROUGE, "tokens", "entity_precision", "novel_bigram_pct")]
            lines.append("| " + " | ".join(values) + " |")
        blocks.append("\n".join(lines))
    note = ("ROUGE is F1 x 100 with stemming; brackets are 95% bootstrap intervals (test_500). "
            "Tokens are BART tokens. Entity precision is rough and regex-based (sentence-opening "
            "words count as names). Entity precision and novel bigrams compare with the full "
            "source, although models only saw its truncated start. `truncated` means the source "
            "exceeded that model's input limit, so strata differ between BART and T5.")
    return "\n\n".join(blocks) + "\n\n" + note + "\n"


def guard_rails(results: list[dict], report: Reporter) -> None:
    """WARN (never FAIL) when test_500 numbers look wrong."""
    bands = CFG["baselines"]["sanity_bands"]
    main = {(r["dataset"], r["model"]): r for r in results
            if r["split"] == "test_500" and not r["stratum"] and "rouge1" in r}
    for (dataset, model), r in main.items():
        key = "t5_base_cnn_dm" if (dataset, model) == ("cnn_dm", "t5_base") else model
        band = bands.get(key) if key != "t5_base" else None
        if band and not band[0] <= r["rouge1"] <= band[1]:
            report.warn(f"{dataset}/{model}: ROUGE-1 {r['rouge1']} outside {band}",
                        "check prefix, lengths, truncation and precision")
        if model == FINETUNED and r["rouge1"] < bands["t5_xsum_ft_min"]:
            report.warn(f"{dataset}/{model}: ROUGE-1 {r['rouge1']} below "
                        f"{bands['t5_xsum_ft_min']}", "check the fine-tuning loss history")
        lead = main.get((dataset, LEAD))
        if lead and model != LEAD and r["rouge1"] < lead["rouge1"]:
            report.warn(f"{dataset}/{model}: ROUGE-1 {r['rouge1']} below lead ({lead['rouge1']})",
                        "expected for zero-shot T5 on XSum; otherwise check the pipeline")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = Reporter()
    outputs = Path(CFG["paths"]["outputs_dir"])
    problem = drive_problem(str(outputs))
    if problem:
        report.fail("Cannot read outputs", problem)
        return report.finish()
    files = sorted(baseline_dir(CFG).glob("*.jsonl"))
    if not files:
        report.fail("No baseline outputs found", "run: python scripts/run_baselines.py")
        return report.finish()
    scorer = rouge_scorer.RougeScorer(list(ROUGE), use_stemmer=True)
    bart = _tokenizer(CFG["splits"]["tokenizers"]["bart"])
    results, per_example, references = [], [], {}
    for path in files:
        first = read_jsonl(path)[:1]
        if not first:
            report.warn(f"{path.name} is empty", "re-run run_baselines.py")
            continue
        dataset, model, split = (first[0][k] for k in ("dataset", "model", "split"))
        records, made = load_split(dataset, split), load_outputs(path)
        if any(r["id"] not in made for r in records):
            report.warn(f"{path.name} is incomplete; not scored", "re-run run_baselines.py")
            continue
        rows = []
        for record in records:
            row = score(made[record["id"]]["summary"], record, scorer, bart)
            row["truncated"] = made[record["id"]]["input_truncated"]
            rows.append(row)
            per_example.append({"dataset": dataset, "model": model, "split": split,
                                "id": record["id"], "rouge1": row["rouge1"],
                                "rougeL": row["rougeL"],
                                "entity_precision": row["entity_precision"],
                                "novel_bigram_pct": row["novel_bigram_pct"],
                                "input_truncated": row["truncated"]})
        ci = split == "test_500"
        results.append({"dataset": dataset, "model": model, "split": split, "stratum": "",
                        **summarize(rows, ci)})
        if split == "test_500" and model != LEAD:
            for flag, name in ((True, "truncated"), (False, "untruncated")):
                group = [r for r in rows if r["truncated"] == flag]
                if len(group) >= MIN_STRATUM:
                    results.append({"dataset": dataset, "model": model, "split": split,
                                    "stratum": name, **summarize(group, ci)})
        if (dataset, split) not in references:
            references[dataset, split] = summarize(
                [score(r["reference"], r, scorer, bart, with_rouge=False) for r in records], False)
        print(f"  scored {path.name}")
    results += [{"dataset": d, "model": "reference", "split": s, "stratum": "", **values}
                for (d, s), values in references.items()]
    text = markdown(results)
    atomic_write_json(outputs / "phase2_baseline_metrics.json", results)
    (outputs / "phase2_baseline_metrics.md").write_text(text, encoding="utf-8")
    atomic_write_jsonl(outputs / "phase2_per_example_metrics.jsonl", per_example)
    print("\n" + text)
    guard_rails(results, report)
    if results:
        report.ok(f"Metrics written to {outputs}")
    else:
        report.fail("Nothing could be scored", "finish run_baselines.py first")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
