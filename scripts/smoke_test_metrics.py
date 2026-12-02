"""Run ROUGE, BERTScore (optional) and entity precision on toy examples."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, entity_precision, load_config  # noqa: E402

load_config()  # sets HF_HOME before evaluate is imported

PREDICTIONS = ["The council approved a new cycling plan on Tuesday.",
               "Heavy rain flooded several villages in the north."]
REFERENCES = ["City council approves cycling network on Tuesday.",
              "Floods hit northern villages after heavy rain."]

SOURCE = ("Maria Lopez opened the Riverside Library in Leeds on 12 May. "
          "The building cost 4,500,000 pounds and holds 30,000 books.")
FAITHFUL = "Maria Lopez opened Riverside Library in Leeds, which holds 30,000 books."
HALLUCINATED = "John Smith opened Central Museum in London, which holds 90,000 paintings."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bertscore", action="store_true",
                        help="do not run BERTScore (it downloads roberta-large, about 1.4 GB)")
    args = parser.parse_args()
    report = Reporter()

    try:
        import evaluate

        scores = evaluate.load("rouge").compute(predictions=PREDICTIONS, references=REFERENCES)
        text = ", ".join(f"{k}={scores[k]:.3f}" for k in ("rouge1", "rouge2", "rougeL"))
        report.ok(f"ROUGE: {text}")
    except Exception as exc:
        report.fail(f"ROUGE failed: {type(exc).__name__}: {exc}",
                    "pip install evaluate rouge-score and check the internet connection")

    if args.skip_bertscore:
        print("BERTScore skipped (--skip-bertscore)")
    else:
        try:
            import evaluate

            result = evaluate.load("bertscore").compute(
                predictions=PREDICTIONS, references=REFERENCES, lang="en")
            report.ok("BERTScore F1: " + ", ".join(f"{v:.3f}" for v in result["f1"]))
        except Exception as exc:
            report.fail(f"BERTScore failed: {type(exc).__name__}: {exc}",
                        "check disk space and internet, or use --skip-bertscore")

    faithful = entity_precision(SOURCE, FAITHFUL)
    hallucinated = entity_precision(SOURCE, HALLUCINATED)
    message = f"entity_precision: faithful={faithful:.2f}, hallucinated={hallucinated:.2f}"
    if faithful > hallucinated:
        report.ok(message)
    else:
        report.fail(message, "check entity_precision() in src/utils.py")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
