"""Check that the project folder is writable and that the resume pattern works."""
import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import append_jsonl, load_done_ids, read_jsonl  # noqa: E402
from src.utils import SUBDIRS, Reporter, drive_problem, is_colab, load_config  # noqa: E402


def run_job(path: Path, ids: list[str]) -> int:
    """Simulated long job: process every ID not already in the file. Returns how many ran."""
    done = load_done_ids(path)
    todo = [i for i in ids if i not in done]
    for item in todo:
        append_jsonl(path, {"id": item, "value": len(item)})
    return len(todo)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = Reporter()
    cfg = load_config()
    project = Path(cfg["paths"]["project_dir"])

    problem = drive_problem(str(project))
    if problem:
        report.fail("Project folder is not on a mounted Drive", problem)
        return report.finish()
    if not is_colab():
        for sub in SUBDIRS:
            (project / sub).mkdir(parents=True, exist_ok=True)
    if not project.is_dir():
        report.fail(f"{project} does not exist", "run Cell 2 of the notebook")
        return report.finish()

    token = uuid.uuid4().hex[:8]  # unique names, so members sharing a folder do not collide
    probe = project / f".write_test_{token}"
    test_file = project / "outputs" / f"resume_test_{token}.jsonl"
    ids = [f"example-{i}" for i in range(5)]
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        report.ok(f"{project} exists and is writable")

        first = run_job(test_file, ids)
        found = load_done_ids(test_file)  # what a restarted job would see
        second = run_job(test_file, ids)
        if first == 5 and found == set(ids) and second == 0 and len(read_jsonl(test_file)) == 5:
            report.ok("Resume pattern works: a restarted job will skip completed examples")
        else:
            report.fail(f"Resume pattern broken (first={first}, found={len(found)}, "
                        f"second={second})", "check src/io_utils.py")
    except OSError as exc:
        report.fail(f"Cannot write to {project}: {exc}",
                    "re-mount Drive (Cell 2) and check that your Drive is not full")
    finally:
        for path in (probe, test_file):
            if path.exists():
                path.unlink()
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
