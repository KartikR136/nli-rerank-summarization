"""Pool statistics and cheap headroom (oracle) measurements. Reads files only; no GPU.

Writes phase3_pool_stats.json and phase3_pool_stats.md to <outputs_dir>.
"""
import statistics
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, entity_precision, load_config  # noqa: E402

CFG = load_config()

from rouge_score import rouge_scorer  # noqa: E402

from src.baselines import read_meta  # noqa: E402
from src.candidates import STRATEGIES, candidate_path, pool_path  # noqa: E402
from src.io_utils import atomic_write_json, read_jsonl  # noqa: E402
from src.splits import load_split  # noqa: E402

TITLES = {"xsum": "XSum", "cnn_dm": "CNN/DailyMail"}
SAMPLE_DUPLICATE_WARN = 0.80


class RougeL:
    """ROUGE-L F1 (stemmed, as in Phase 2) with cached tokenization."""

    def __init__(self) -> None:
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.cache: dict[str, list[str]] = {}

    def tokens(self, text: str) -> list[str]:
        if text not in self.cache:
            self.cache[text] = self.scorer._tokenizer.tokenize(text)
        return self.cache[text]

    def f1(self, reference: str, prediction: str) -> float:
        return rouge_scorer._score_lcs(self.tokens(reference), self.tokens(prediction)).fmeasure


def mean(values: list[float], digits: int = 3) -> float | None:
    """Mean, or None for an empty list."""
    return round(statistics.fmean(values), digits) if values else None


def stats_for(dataset: str, model: str, split: str, rouge: RougeL) -> dict | None:
    """All statistics of one (dataset, model, split), or None if the pool does not exist."""
    pools = read_jsonl(pool_path(CFG, dataset, model, split))
    if not pools:
        return None
    meta = read_meta(pool_path(CFG, dataset, model, split))
    strategies = meta["strategies_used"]
    split_records = {r["id"]: r for r in load_split(dataset, split, CFG)}
    pools = sorted((p for p in pools if p["id"] in split_records), key=lambda p: p["id"])
    by_strategy = {s: {r["id"]: r for r in read_jsonl(candidate_path(CFG, dataset, model, split, s))}
                   for s in strategies}
    n = len(pools)
    result: dict = {"dataset": dataset, "model": model, "split": split, "examples": n,
                    "strategies": strategies, "skipped_examples": len(meta["skipped_ids"])}

    # pool size and duplicates
    sizes = [len(p["candidates"]) for p in pools]
    result["pool_size_mean"], result["pool_size_median"] = mean(sizes, 2), statistics.median(sizes)
    result["duplicates_removed_per_example"] = {
        s: round(meta["strategy_counts"][s]["duplicates_removed"] / n, 3) for s in strategies}
    within = {}
    for s in strategies:
        cands = [c for r in by_strategy[s].values() if not r.get("error") for c in r["candidates"]]
        within[s] = round(sum(c["is_duplicate"] for c in cands) / len(cands), 3) if cands else None
    result["duplicate_share_within_strategy"] = within

    # per-example scores of every pool candidate
    best_rouge, base_rouge, mean_rouge = [], [], []
    best_ep, base_ep, mean_ep, potential = [], [], [], 0
    per_strategy: dict[str, dict[str, list[float]]] = {
        s: {k: [] for k in ("first_rouge", "first_ep", "first_len", "all_rouge", "all_ep",
                            "all_len")} for s in strategies}
    for pool in pools:
        record = split_records[pool["id"]]
        scores: dict[str, tuple[float, float]] = {}   # each raw text is scored once

        def score(text: str) -> tuple[float, float]:
            if text not in scores:
                scores[text] = (rouge.f1(record["reference"], text),
                                entity_precision(record["source"], text))
            return scores[text]

        cands = pool["candidates"]
        rouges = [score(c["text"])[0] for c in cands]
        eps = [score(c["text"])[1] for c in cands]
        best_rouge.append(max(rouges))
        base_rouge.append(rouges[0])
        mean_rouge.append(statistics.fmean(rouges))
        best_ep.append(max(eps))
        base_ep.append(eps[0])
        mean_ep.append(statistics.fmean(eps))
        potential += max(eps) > eps[0]
        for s in strategies:
            row = by_strategy[s][pool["id"]]["candidates"]
            vals = [score(c["text"]) for c in row]
            lens = [c["num_tokens"] for c in row]
            acc = per_strategy[s]
            acc["first_rouge"].append(vals[0][0])
            acc["first_ep"].append(vals[0][1])
            acc["first_len"].append(lens[0])
            acc["all_rouge"] += [v[0] for v in vals]
            acc["all_ep"] += [v[1] for v in vals]
            acc["all_len"] += lens
    result["rouge_l"] = {"baseline": mean([100 * v for v in base_rouge], 2),
                         "pool_mean": mean([100 * v for v in mean_rouge], 2),
                         "oracle": mean([100 * v for v in best_rouge], 2)}
    result["entity_precision"] = {"baseline": mean(base_ep), "pool_mean": mean(mean_ep),
                                  "oracle": mean(best_ep),
                                  "examples_with_potential_pct": round(100 * potential / n, 1)}
    result["per_strategy"] = {s: {
        "first_rouge_l": mean([100 * v for v in a["first_rouge"]], 2),
        "first_entity_precision": mean(a["first_ep"]), "first_tokens": mean(a["first_len"], 1),
        "all_rouge_l": mean([100 * v for v in a["all_rouge"]], 2),
        "all_entity_precision": mean(a["all_ep"]), "all_tokens": mean(a["all_len"], 1),
    } for s, a in per_strategy.items()}

    # diversity: mean pairwise 1 - ROUGE-L F1 among the unique candidates
    limit = CFG["candidates"]["diversity_sample_examples"]
    diversities = []
    for pool in pools[:limit]:
        texts = [c["text"] for c in pool["candidates"]]
        pair_scores = [1 - rouge.f1(a, b) for a, b in combinations(texts, 2)]
        if pair_scores:
            diversities.append(statistics.fmean(pair_scores))
    result["diversity"] = {"examples_used": len(diversities), "mean_1_minus_rougeL": mean(diversities)}
    return result


def markdown(results: list[dict]) -> str:
    """One headroom table and one per-strategy table per dataset, plus the footnote."""
    lines = ["# Phase 3: candidate pool statistics", ""]
    for dataset in TITLES:
        rows = [r for r in results if r["dataset"] == dataset]
        if not rows:
            continue
        lines += [f"## {TITLES[dataset]}", "",
                  "| Model | Split | N | Pool mean | Pool median | Diversity | ROUGE-L base | "
                  "ROUGE-L pool mean | ROUGE-L oracle | Ent. prec. base | Ent. prec. pool mean | "
                  "Ent. prec. oracle | With potential (%) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(
                f"| {r['model']} | {r['split']} | {r['examples']} | {r['pool_size_mean']} | "
                f"{r['pool_size_median']} | {r['diversity']['mean_1_minus_rougeL']} | "
                f"{r['rouge_l']['baseline']} | {r['rouge_l']['pool_mean']} | "
                f"{r['rouge_l']['oracle']} | {r['entity_precision']['baseline']} | "
                f"{r['entity_precision']['pool_mean']} | {r['entity_precision']['oracle']} | "
                f"{r['entity_precision']['examples_with_potential_pct']} |")
        lines += ["", f"### {TITLES[dataset]}: by strategy", "",
                  "| Model | Split | Strategy | Duplicates in strategy (%) | Removed per example | "
                  "Tokens (all) | ROUGE-L (rank 0) | ROUGE-L (all) | Ent. prec. (rank 0) | "
                  "Ent. prec. (all) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            for s in STRATEGIES:
                if s not in r["per_strategy"]:
                    continue
                p, share = r["per_strategy"][s], r["duplicate_share_within_strategy"][s]
                pct = "-" if share is None else f"{100 * share:.1f}"
                lines.append(
                    f"| {r['model']} | {r['split']} | {s} | {pct} | "
                    f"{r['duplicates_removed_per_example'][s]} | {p['all_tokens']} | "
                    f"{p['first_rouge_l']} | {p['all_rouge_l']} | "
                    f"{p['first_entity_precision']} | {p['all_entity_precision']} |")
        lines.append("")
    lines += ["---", "",
              "*Oracles pick the best candidate using the reference summary (ROUGE-L) or a rough "
              "regex-based entity precision against the source. They are upper bounds that show "
              "how much room reranking has, not results: they are never used to select "
              "summaries. The NLI-based oracle comes in Phase 4. \"Rank 0\" is the top beam "
              "(or the first draw for sampling). Diversity is the mean pairwise 1 - ROUGE-L F1 "
              "between the unique candidates of an example (first "
              f"{CFG['candidates']['diversity_sample_examples']} examples by id). "
              "\"With potential\" is the share of examples where some candidate has strictly "
              "higher rough entity precision than the baseline.*", ""]
    return "\n".join(lines)


def main() -> int:
    report = Reporter()
    problem = drive_problem(CFG["paths"]["outputs_dir"])
    if problem:
        report.fail("Cannot read outputs", problem)
        return report.finish()
    rouge, results = RougeL(), []
    for pair in CFG["candidates"]["run_order"]:
        for split in CFG["candidates"]["splits"]:
            name = f"{pair['dataset']}_{pair['model']}_{split}"
            try:
                result = stats_for(pair["dataset"], pair["model"], split, rouge)
            except Exception as exc:  # noqa: BLE001
                report.fail(f"{name}: {type(exc).__name__}: {exc}")
                continue
            if result is None:
                report.warn(f"{name}: no pool yet, skipped", "run scripts/run_candidates.py")
                continue
            results.append(result)
            share = result["duplicate_share_within_strategy"].get("sample")
            if share is not None and share > SAMPLE_DUPLICATE_WARN:
                report.warn(f"{name}: {100 * share:.0f}% of the sampled candidates are duplicates",
                            "the temperature is too low for this dataset")
            if result["skipped_examples"]:
                report.warn(f"{name}: {result['skipped_examples']} example(s) left out (errors)",
                            "re-run run_candidates.py with --retry-failed")
            report.ok(f"{name}: {result['examples']} examples, mean pool size "
                      f"{result['pool_size_mean']}")
    if not results:
        report.fail("No pools found", "run scripts/run_candidates.py first")
        return report.finish()
    out = Path(CFG["paths"]["outputs_dir"])
    atomic_write_json(out / "phase3_pool_stats.json", results)
    (out / "phase3_pool_stats.md").write_text(markdown(results), encoding="utf-8")
    print(f"wrote {out / 'phase3_pool_stats.md'} and phase3_pool_stats.json")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
