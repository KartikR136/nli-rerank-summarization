"""Load each model, run one tiny forward pass, then free it before loading the next."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.models import (CANONICAL_LABELS, free_model, load_nli, load_summarizer,  # noqa: E402
                        nli_probs, prepare_inputs)

ARTICLE = (
    "The city council voted on Tuesday to approve a new cycling network after two years of "
    "public consultation. The plan adds 40 kilometres of protected lanes, with construction "
    "due to start in April. Supporters say it will cut congestion and improve road safety, "
    "while some shop owners are worried about losing parking spaces outside their businesses."
)
PREMISE = "A man is playing a guitar on stage."
NLI_CASES = [
    ("A man is performing music.", "entailment"),
    ("The man is sleeping at home.", "contradiction"),
    ("The man is a famous singer.", "neutral"),
]


def memory_note() -> str:
    """GPU memory currently in use, as text."""
    import torch

    if not torch.cuda.is_available():
        return "CPU"
    return f"GPU memory {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB"


def test_summarizer(key: str, report: Reporter) -> None:
    """Generate one summary and check that it is not empty."""
    import torch

    start = time.time()
    model, tokenizer = load_summarizer(key)
    load_time = time.time() - start
    family = "t5" if key.startswith("t5") else "bart"
    inputs = prepare_inputs(key, [ARTICLE], tokenizer,
                            CFG["models"]["max_input_tokens"][family]).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, **CFG["generation_defaults"])
    summary = tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
    print(f"  summary: {summary}")
    message = f"{key}: loaded in {load_time:.1f}s | {memory_note()}"
    if summary:
        report.ok(message)
    else:
        report.fail(f"{key}: empty summary", "retry with fp16: false in configs/config.yaml")


def test_nli(key: str, report: Reporter) -> None:
    """Check the label mapping on three pairs with known answers."""
    start = time.time()
    model, tokenizer, label_map = load_nli(key)
    load_time = time.time() - start
    print(f"  id2label: {model.config.id2label}")
    print(f"  mapping to {list(CANONICAL_LABELS)}: {label_map}")
    probs = nli_probs(model, tokenizer, label_map, [PREMISE] * len(NLI_CASES),
                      [h for h, _ in NLI_CASES], max_length=CFG["models"]["max_input_tokens"]["nli"])
    wrong = 0
    for (hypothesis, expected), row in zip(NLI_CASES, probs):
        predicted = CANONICAL_LABELS[int(row.argmax())]
        wrong += predicted != expected
        scores = " ".join(f"{label[:4]}={p:.3f}" for label, p in zip(CANONICAL_LABELS, row))
        print(f"  '{hypothesis}' expected {expected}, got {predicted} ({scores})")
    message = f"{key}: loaded in {load_time:.1f}s | {memory_note()}"
    if wrong:
        report.fail(f"{key}: {wrong} of {len(NLI_CASES)} NLI pairs wrong",
                    "check the label mapping printed above against the model card")
    else:
        report.ok(message)


def main() -> int:
    summarizers, nli_models = CFG["models"]["summarizers"], CFG["models"]["nli"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=[*summarizers, *nli_models], help="test one model")
    args = parser.parse_args()
    set_seed(CFG["seed"])

    report = Reporter()
    jobs = [(k, test_summarizer) for k in summarizers] + [(k, test_nli) for k in nli_models]
    for key, test in jobs:
        if args.only and key != args.only:
            continue
        print(f"\n=== {key} ===", flush=True)
        try:
            test(key, report)  # model variables are local, so they are released on return
        except Exception as exc:
            report.fail(f"{key}: {type(exc).__name__}: {exc}",
                        "check the internet connection and disk space; on out-of-memory, "
                        f"restart the session and run with --only {key}")
        free_model()  # outside the except block, so the traceback no longer holds the model
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
