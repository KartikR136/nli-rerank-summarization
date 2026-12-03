"""Check the frozen splits: sizes, schema, leakage, nesting, hashes and flags."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config  # noqa: E402

CFG = load_config()

from src.io_utils import read_jsonl  # noqa: E402
from src.splits import (DATASETS, ROOT_MANIFEST, SCHEMA, SPLIT_NAMES, build_dev_splits,  # noqa: E402
                        build_test_splits, file_digest, ids_digest, length_flags, load_pool,
                        manifest_path, read_manifest, source_hash, split_dir, split_path)


def check(report: Reporter, good: bool, message: str, hint: str) -> None:
    """One PASS or FAIL line."""
    if good:
        report.ok(message)
    else:
        report.fail(message, hint)


def schema_errors(records: list[dict], dataset: str) -> int:
    """Number of records with a missing field, wrong type, empty text or wrong dataset."""
    bad = 0
    for r in records:
        typed = all(type(r.get(field)) is kind for field, kind in SCHEMA.items())
        bad += not (typed and r["source"].strip() and r["reference"].strip()
                    and r["dataset"] == dataset)
    return bad


def overlap(a: list[dict], b: list[dict]) -> tuple[int, int]:
    """(shared ids, shared normalized source texts)."""
    return (len({r["id"] for r in a} & {r["id"] for r in b}),
            len({source_hash(r["source"]) for r in a} & {source_hash(r["source"]) for r in b}))


def verify_dataset(dataset: str, manifest: dict, report: Reporter) -> dict:
    """Run checks 1-7 and 9 for one dataset. Returns the loaded splits."""
    sizes, limits = CFG["splits"]["sizes"], CFG["splits"]["limits"]
    entries = manifest.get("datasets", {}).get(dataset, {}).get("splits", {})
    train = sorted(p.stem[len(dataset) + 1:]
                   for p in split_dir(CFG).glob(f"{dataset}_train_*.jsonl"))
    splits = {}
    for name in SPLIT_NAMES + train:
        label = f"{dataset}_{name}"
        path = split_path(dataset, name, CFG)
        records = read_jsonl(path)
        if not records:
            report.fail(f"{label}: missing or empty", "run: python scripts/make_splits.py")
            continue
        expected = sizes.get(name) or int(name.split("_")[1])
        check(report, len(records) == expected, f"{label}: {len(records)} rows "
              f"(expected {expected})", "the file is incomplete or the config sizes changed")
        bad = schema_errors(records, dataset)
        if bad:
            report.fail(f"{label}: {bad} record(s) break the schema", "restore the frozen file")
            continue
        splits[name] = records
        ids = [r["id"] for r in records]
        check(report, len(set(ids)) == len(ids), f"{label}: ids are unique",
              "restore the frozen file")
        entry = entries.get(name)
        check(report, bool(entry) and entry["ids_sha256"] == ids_digest(ids)
              and entry["ids"] == ids and entry["file_sha256"] == file_digest(path),
              f"{label}: hashes match the manifest", "the file changed after it was frozen")
        wrong = sum(
            {k: r[k] for k in ("over_1024_bart", "over_512_t5", "over_512_nli")}
            != length_flags(r["src_tokens_bart"], r["src_tokens_t5"], limits) for r in records)
        check(report, wrong == 0, f"{label}: length flags consistent ({wrong} wrong)",
              "the limits in the config changed since the splits were made")

    if all(n in splits for n in SPLIT_NAMES):
        ids = {n: [r["id"] for r in splits[n]] for n in SPLIT_NAMES}
        shared_ids, shared_text = overlap(splits["dev"], splits["test_1000"])
        check(report, not (shared_ids or shared_text),
              f"{dataset}: dev / test_1000 leakage: {shared_ids} ids, {shared_text} texts",
              "dev and test must be disjoint")
        for name, good in [
            ("tiny is a prefix of dev", ids["dev"][:len(ids["tiny"])] == ids["tiny"]),
            ("test_500 is the start of test_1000",
             ids["test_1000"][:len(ids["test_500"])] == ids["test_500"]),
            ("human_60 is inside test_500", set(ids["human_60"]) <= set(ids["test_500"])),
        ]:
            check(report, good, f"{dataset}: {name}", "restore the frozen files")
    for name in train:
        if name in splits:
            for other in ("dev", "test_1000"):
                shared_ids, shared_text = overlap(splits[name], splits.get(other, []))
                check(report, not (shared_ids or shared_text),
                      f"{dataset}: {name} / {other} overlap: {shared_ids} ids, "
                      f"{shared_text} texts", "rebuild the train subset with --force")
    return splits


def deep_check(dataset: str, seed: int, splits: dict, report: Reporter) -> None:
    """Recompute dev and test splits from the Hugging Face data and compare."""
    sizes = CFG["splits"]["sizes"]
    test_pool, _ = load_pool(dataset, CFG["splits"]["test_source_split"], CFG)
    dev_pool, _ = load_pool(dataset, CFG["splits"]["dev_source_split"], CFG)
    rebuilt = build_test_splits(test_pool, dataset, seed, sizes)
    rebuilt.update(build_dev_splits(dev_pool, test_pool, dataset, seed, sizes)[0])
    for name in SPLIT_NAMES:
        old = splits.get(name, [])
        same = [(r["id"], r["source"], r["reference"]) for r in old] == [
            (r["id"], r["source"], r["reference"]) for r in rebuilt[name]]
        same_ids = [r["id"] for r in old] == [r["id"] for r in rebuilt[name]]
        detail = "" if same else (" (ids match, text differs)" if same_ids else " (ids differ)")
        check(report, same, f"{dataset}_{name}: reproduced from scratch{detail}",
              "the dataset revision, loading path or config changed; keep the frozen files")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", action="store_true",
                        help="re-download the data and recompute the splits")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["data_dir"])
    if problem:
        report.fail("Cannot read splits", problem)
        return report.finish()
    manifest = read_manifest(manifest_path(CFG))
    if manifest is None:
        report.fail("manifest.json not found on Drive", "run: python scripts/make_splits.py")
        return report.finish()
    check(report, manifest == read_manifest(ROOT_MANIFEST),
          "repo copy splits_manifest.json equals the Drive manifest",
          "run make_splits.py to restore a missing copy; if they differ, find out why first")
    for dataset in DATASETS:
        print(f"\n=== {dataset} ===", flush=True)
        splits = verify_dataset(dataset, manifest, report)
        if args.deep:
            try:
                deep_check(dataset, manifest["seed"], splits, report)
            except Exception as exc:
                report.fail(f"{dataset}: deep check failed: {type(exc).__name__}: {exc}",
                            "check the internet connection and retry")
    return report.finish()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
