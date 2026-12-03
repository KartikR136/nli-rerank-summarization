"""Create the frozen dev / test splits on Drive. Existing files are never overwritten
unless --force is given."""
import argparse
import gc
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config  # noqa: E402

CFG = load_config()  # sets HF_HOME before datasets / transformers are imported

from src.io_utils import atomic_write_json, atomic_write_jsonl, read_jsonl  # noqa: E402
from src.splits import (DATASETS, DEV_SIDE, ROOT_MANIFEST, TEST_SIDE, annotate,  # noqa: E402
                        build_dev_splits, build_test_splits, file_digest, ids_digest, load_pool,
                        load_split, manifest_path, order_by_hash, read_manifest,
                        select_train_subset, split_path)

DECISIONS = {
    "D1": "dev from the validation split, test from the test split",
    "D2": "seed 42, stored in config and manifest",
    "D3": "order by sha256(seed:dataset:id); splits are prefixes of that order",
    "D4": "tiny in dev; test_500 = first 500 of test_1000; human_60 = salted order of test_500",
    "D5": "drop empty, short, duplicate-id and duplicate-source examples before sampling; "
          "also drop dev-pool examples that appear in the test pool",
    "D6": "long sources are flagged, not filtered",
    "D7": "full source stored; summarizers truncate, NLI chunks the full source",
    "D8": "text stored in split files; ids and hashes in the manifest",
    "D9": "frozen after creation; --force needed to overwrite",
    "D10": "gold references used for ROUGE only",
}


class Frozen(RuntimeError):
    """A rebuilt split does not match what was frozen earlier."""


def new_manifest(seed: int) -> dict:
    """An empty manifest."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "libraries": {"datasets": version("datasets"), "transformers": version("transformers"),
                      "python": platform.python_version()},
        "decisions": DECISIONS,
        "truncation_policy": "full source stored; models truncate at input time; "
                             "NLI uses full source via chunking",
        "filters": CFG["splits"]["filters"],
        "datasets": {},
    }


def manifest_entry(path: Path) -> dict:
    """Manifest description of one split file."""
    ids = [r["id"] for r in read_jsonl(path)]
    return {"n": len(ids), "ids_sha256": ids_digest(ids),
            "file_sha256": file_digest(path), "ids": ids}


def lookup(manifest: dict | None, dataset: str, name: str) -> dict | None:
    """The manifest entry for a split, if there is one."""
    return (manifest or {}).get("datasets", {}).get(dataset, {}).get("splits", {}).get(name)


def check_frozen(dataset: str, name: str, records: list[dict], previous: list[dict]) -> None:
    """Refuse records whose ids differ from an earlier frozen version of the split."""
    digest = ids_digest([r["id"] for r in records])
    for manifest in previous:
        entry = lookup(manifest, dataset, name)
        if entry and entry["ids_sha256"] != digest:
            raise Frozen(f"{dataset}_{name}: the rebuilt ids differ from the frozen manifest")


def process(dataset: str, seed: int, force: bool, previous: list[dict],
            report: Reporter) -> tuple[dict, list[str]]:
    """Create whatever is missing for one dataset. Returns (pool_counts, written names)."""
    sizes = CFG["splits"]["sizes"]
    exists = {n: split_path(dataset, n, CFG).exists() for n in DEV_SIDE + TEST_SIDE}
    todo = [n for n in exists if force or not exists[n]]
    for name in exists:
        if name not in todo:
            report.warn(f"{dataset}_{name} already exists: frozen, skipped",
                        "use --force to overwrite")
    if not todo:
        return {}, []

    # A missing child is cut from its frozen parent; only a missing parent needs a download.
    need_dev = "dev" in todo
    need_test = "test_1000" in todo
    counts, built, test_pool = {}, {}, None
    if need_dev or need_test:
        test_pool, counts["test"] = load_pool(dataset, CFG["splits"]["test_source_split"], CFG)
    if need_test:
        built.update(build_test_splits(test_pool, dataset, seed, sizes))
    elif any(n in todo for n in TEST_SIDE):
        parent = load_split(dataset, "test_1000", CFG)
        test_500 = (load_split(dataset, "test_500", CFG) if "test_500" not in todo
                    else parent[:sizes["test_500"]])
        built.update({"test_500": test_500,
                      "human_60": order_by_hash(test_500, seed, dataset,
                                                salt="human")[:sizes["human_60"]]})
    if need_dev:
        dev_pool, counts["dev"] = load_pool(dataset, CFG["splits"]["dev_source_split"], CFG)
        dev_splits, overlap = build_dev_splits(dev_pool, test_pool, dataset, seed, sizes)
        counts["dev"]["overlap_with_test"] = overlap
        built.update(dev_splits)
        del dev_pool
    elif "tiny" in todo:
        built["tiny"] = load_split(dataset, "dev", CFG)[:sizes["tiny"]]
    test_pool = None
    gc.collect()

    for name in todo:
        records = built[name]
        if len(records) != sizes[name]:
            raise RuntimeError(f"{dataset}_{name}: only {len(records)} of {sizes[name]} "
                               "examples available")
    # Tokenize each distinct record once (children are subsets of their parents).
    unique = {}
    for name in todo:
        for record in built[name]:
            unique.setdefault((name in DEV_SIDE, record["id"]), record)
    print(f"  tokenizing {len(unique)} examples...", flush=True)
    annotated = dict(zip(unique, annotate(list(unique.values()), dataset, CFG)))
    for name in todo:  # check everything before writing anything
        check_frozen(dataset, name, built[name], previous)
    for name in todo:
        atomic_write_jsonl(split_path(dataset, name, CFG),
                           [annotated[(name in DEV_SIDE, r["id"])] for r in built[name]])
    return counts, todo


def save_manifest(manifest: dict) -> None:
    """Write the manifest to Drive and copy it to the repo root."""
    atomic_write_json(manifest_path(CFG), manifest)
    atomic_write_json(ROOT_MANIFEST, manifest)


def make_train_subset(dataset: str, n: int, seed: int, force: bool, manifest: dict,
                      previous: list[dict], report: Reporter) -> bool:
    """Optional training subset (Task 3.8). Returns True if a file was written."""
    name = f"train_{n}"
    path = split_path(dataset, name, CFG)
    if path.exists() and not force:
        report.warn(f"{dataset}_{name} already exists: frozen, skipped",
                    "use --force to overwrite")
        return False
    held_out = load_split(dataset, "dev", CFG) + load_split(dataset, "test_1000", CFG)
    records, read = select_train_subset(dataset, n, seed, CFG, held_out)
    if len(records) != n:
        raise RuntimeError(f"only {len(records)} of {n} training examples available")
    check_frozen(dataset, name, records, previous)
    atomic_write_jsonl(path, annotate(records, dataset, CFG))
    section = manifest["datasets"][dataset]
    section["splits"][name] = manifest_entry(path)
    section["pool_counts"]["train"] = {"input": read, "kept": n}
    report.ok(f"{dataset}_{name}: {n} records")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=DATASETS, help="process one dataset")
    parser.add_argument("--force", action="store_true", help="overwrite frozen split files")
    parser.add_argument("--seed", type=int, default=CFG["splits"]["seed"])
    parser.add_argument("--train-subset", type=int, default=0, metavar="N",
                        help="also build an XSum training subset of N examples")
    args = parser.parse_args()
    if args.train_subset < 0:
        parser.error("--train-subset must be positive")

    report = Reporter()
    problem = drive_problem(CFG["paths"]["data_dir"])
    if problem:
        report.fail("Cannot write splits", problem)
        return report.finish()
    if args.seed != CFG["splits"]["seed"]:
        print("!" * 70 + f"\nWARNING: seed {args.seed} differs from the config seed "
              f"{CFG['splits']['seed']}. This changes EVERY split.\n" + "!" * 70)

    drive = read_manifest(manifest_path(CFG))
    root = read_manifest(ROOT_MANIFEST)
    targets = [args.only] if args.only else DATASETS
    # Without --force, earlier manifests (Drive and the committed copy) are binding.
    previous = [] if args.force else [m for m in (drive, root) if m]
    existing = drive or (None if args.force else root)
    frozen_seeds = {m["seed"] for m in previous}
    if drive and args.force and set(drive["datasets"]) - set(targets):
        frozen_seeds.add(drive["seed"])  # other datasets keep their old seed
    if frozen_seeds - {args.seed}:
        report.fail(f"Existing splits use seed {sorted(frozen_seeds)}, not {args.seed}",
                    "use the same seed, or --force without --only to rebuild everything")
        return report.finish()

    manifest = json.loads(json.dumps(existing)) if existing else new_manifest(args.seed)
    manifest["seed"] = args.seed
    changed = False
    for dataset in targets:
        print(f"\n=== {dataset} ===", flush=True)
        try:
            counts, written = process(dataset, args.seed, args.force, previous, report)
            section = manifest["datasets"].setdefault(
                dataset, {"hf_id": CFG["datasets"][dataset]["hf_id"],
                          "pool_counts": {}, "splits": {}})
            # Pool counts only change when that side's parent split was (re)built.
            if "test_1000" in written:
                section["pool_counts"]["test"] = counts["test"]
                changed = True
            if "dev" in written:
                section["pool_counts"]["dev"] = counts["dev"]
                changed = True
            for name in DEV_SIDE + TEST_SIDE:
                if name in written or name not in section["splits"]:
                    section["splits"][name] = manifest_entry(split_path(dataset, name, CFG))
                    changed = True
                else:
                    load_split(dataset, name, CFG)  # raises if a frozen file was edited
            if written:
                report.ok(f"{dataset}: wrote {', '.join(written)}")
            if changed or drive is None:
                save_manifest(manifest)  # before the optional (slow) train subset
            if args.train_subset:
                if dataset == "xsum":
                    changed |= make_train_subset(dataset, args.train_subset, args.seed,
                                                 args.force, manifest, previous, report)
                else:
                    print("  --train-subset applies to XSum only")
        except Frozen as exc:
            report.fail(str(exc), "the dataset or config changed; restore the original files, "
                                  "or use --force only if Phase 2 has not started")
            continue
        except Exception as exc:
            report.fail(f"{dataset}: {type(exc).__name__}: {exc}",
                        "read the message above, run check_env.py, then run this script again")
            continue
        for side, c in section["pool_counts"].items():
            removed = ", ".join(f"{k}={v}" for k, v in c.items() if k not in ("input", "kept"))
            print(f"  {side} pool: {c['input']} -> {c['kept']}" +
                  (f" (removed: {removed})" if removed else ""))
        for name, entry in section["splits"].items():
            print(f"  {name}: {entry['n']} records")
        if changed or drive is None:
            save_manifest(manifest)  # after each dataset, so a disconnect loses little
        gc.collect()

    if manifest["datasets"]:
        if not manifest_path(CFG).exists():
            atomic_write_json(manifest_path(CFG), manifest)
        if not ROOT_MANIFEST.exists():
            atomic_write_json(ROOT_MANIFEST, read_manifest(manifest_path(CFG)))
        if read_manifest(ROOT_MANIFEST) != read_manifest(manifest_path(CFG)):
            report.warn(f"{ROOT_MANIFEST} differs from the Drive manifest",
                        f"if Drive is correct: copy {manifest_path(CFG)} over it")
        print(f"\nManifest: {manifest_path(CFG)}\nCopy to commit to GitHub: {ROOT_MANIFEST}"
              + ("" if changed else "\nNothing changed."))
    return report.finish()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # skip interpreter teardown: abandoned streams can crash there
