"""Check the Python environment, GPU, memory, disk and network."""
import argparse
import importlib
import platform
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import COLAB_DRIVE_ROOT, Reporter, is_colab, load_config  # noqa: E402

PACKAGES = ("torch", "transformers", "datasets", "evaluate", "rouge_score", "bert_score",
            "nltk", "sentencepiece")
FIX = "run Cell 4 of notebooks/colab_setup.ipynb (or pip install -r requirements.txt)"
GB = 1024 ** 3


def check_packages(report: Reporter) -> None:
    """Import each required package and check version limits."""
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            report.fail(f"{name} cannot be imported ({type(exc).__name__})", FIX)
            continue
        try:
            version = importlib.metadata.version(name.replace("_", "-"))
        except importlib.metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "unknown")
        major = int(version.split(".")[0]) if version[:1].isdigit() else 0
        if name == "datasets" and major >= 4:
            report.fail(f"datasets {version} installed",
                        'run: pip install "datasets<4.0" and restart the session')
        elif name == "transformers" and major >= 5:
            report.fail(f"transformers {version} installed",
                        'run: pip install "transformers<5.0" and restart the session')
        else:
            report.ok(f"{name} {version}")


def check_gpu(report: Reporter) -> None:
    """Report GPU name and memory."""
    try:
        import torch
    except Exception:
        return  # already reported by check_packages
    if not torch.cuda.is_available():
        report.warn("No GPU found (scripts will run slowly on CPU)",
                    "Colab: Runtime > Change runtime type > T4 GPU")
        return
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / GB
    report.ok(f"GPU: {props.name} ({vram:.1f} GB VRAM)")
    if vram < 12:
        report.warn(f"VRAM is under 12 GB ({vram:.1f} GB)", "use a T4 GPU runtime")


def check_resources(report: Reporter, cfg: dict) -> None:
    """Report RAM, disk space, the model cache location, NLTK data and network."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        report.ok(f"System RAM: {memory.total / GB:.1f} GB total, "
                  f"{memory.available / GB:.1f} GB available")
    except ImportError:
        report.warn("psutil not installed, skipping the RAM check", "pip install psutil")

    local = Path("/content") if is_colab() else Path.cwd()
    if local.exists():
        free = shutil.disk_usage(local).free / GB
        message = f"Free disk on {local}: {free:.1f} GB"
        if free < 20:
            report.warn(message, "model downloads need about 10 GB; reset the runtime if full")
        else:
            report.ok(message)

    project = Path(cfg["paths"]["project_dir"])
    if project.exists():
        report.ok(f"Project folder {project}: {shutil.disk_usage(project).free / GB:.1f} GB free")
    else:
        report.warn(f"Project folder {project} does not exist yet",
                    "on Colab run Cell 2; locally, check_storage.py creates it")

    cache = Path(cfg["paths"]["hf_cache"]).resolve()
    if COLAB_DRIVE_ROOT in cache.parents:
        report.warn("HF_HOME is on Drive -> models will use ~10 GB of your Drive",
                    "recommended: /content/hf_cache")
    else:
        report.ok(f"HF_HOME: {cache}")

    try:
        import nltk

        for resource in ("punkt", "punkt_tab"):
            nltk.data.find(f"tokenizers/{resource}")
        report.ok("NLTK punkt and punkt_tab available")
    except ImportError:
        pass
    except LookupError:
        report.warn("NLTK punkt data missing",
                    "python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\"")

    try:
        request = urllib.request.Request("https://huggingface.co", method="HEAD")
        urllib.request.urlopen(request, timeout=8).close()
        report.ok("huggingface.co is reachable")
    except Exception as exc:
        report.warn(f"huggingface.co is not reachable ({type(exc).__name__})",
                    "check the internet connection; model downloads will fail without it")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = Reporter()
    cfg = load_config()
    message = f"Python {platform.python_version()} | Colab: {is_colab()}"
    if sys.version_info < (3, 10):
        report.warn(message, "Python 3.10 or newer is recommended")
    else:
        report.ok(message)
    check_packages(report)
    check_gpu(report)
    check_resources(report, cfg)
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
