"""Fine-tune t5-base on the XSum training subset (fp32, Adafactor, resumable)."""
import argparse
import inspect
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

import datasets  # noqa: E402
import torch  # noqa: E402
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,  # noqa: E402
                          DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          TrainerCallback)
from transformers.optimization import Adafactor  # noqa: E402

from src.baselines import FINETUNED, generate_batch, model_location  # noqa: E402
from src.io_utils import atomic_write_json  # noqa: E402
from src.models import load_summarizer  # noqa: E402
from src.splits import ids_digest, load_split, load_train_subset  # noqa: E402

FT = CFG["finetune_t5_xsum"]
CHECKPOINT_FILES = ("model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json",
                    "rng_state.pth")


class EndAndClock(TrainerCallback):
    """Evaluate and save on the very last step, and record training time across resumes."""

    def __init__(self, clock: Path) -> None:
        self.clock = clock
        self.before = json.loads(clock.read_text())["seconds"] if clock.exists() else 0.0
        self.start = time.time()

    def total(self) -> float:
        return self.before + time.time() - self.start

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:  # otherwise the last steps are never scored
            control.should_evaluate = control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        atomic_write_json(self.clock, {"seconds": self.total()})
        print(f"  checkpoint saved at step {state.global_step}", flush=True)


def latest_checkpoint(folder: Path) -> Path | None:
    """Newest complete checkpoint. Half-written ones (disconnect during save) are removed."""
    found = sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]),
                   reverse=True)
    for path in found:
        if all((path / name).exists() for name in CHECKPOINT_FILES):
            return path
        print(f"  [WARN] removing incomplete checkpoint {path.name}")
        shutil.rmtree(path)
    return None


def tokenize(records: list[dict], tokenizer) -> datasets.Dataset:
    """Inputs with the 'summarize: ' prefix; labels are the references."""
    rows = []
    for record in records:
        row = dict(tokenizer("summarize: " + record["source"], truncation=True,
                             max_length=FT["max_source_tokens"]))
        row["labels"] = tokenizer(text_target=record["reference"], truncation=True,
                                  max_length=FT["max_target_tokens"])["input_ids"]
        row.pop("token_type_ids", None)
        rows.append(row)
    return datasets.Dataset.from_list(rows)


def training_arguments(output: Path, args: argparse.Namespace,
                       eval_steps: int) -> Seq2SeqTrainingArguments:
    """Settings from E4/E5, tolerant of renamed arguments."""
    settings = dict(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        lr_scheduler_type="constant",  # the default would decay the learning rate
        fp16=False, bf16=False, gradient_checkpointing=FT["gradient_checkpointing"],
        group_by_length=True, eval_strategy="steps", eval_steps=eval_steps,
        save_strategy="steps", save_steps=eval_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, predict_with_generate=False, logging_steps=min(25, eval_steps),
        report_to="none", seed=CFG["seed"], data_seed=CFG["seed"], dataloader_num_workers=2)
    accepted = inspect.signature(Seq2SeqTrainingArguments).parameters
    if "eval_strategy" not in accepted:
        settings["evaluation_strategy"] = settings.pop("eval_strategy")
    if "group_by_length" not in accepted:
        settings.pop("group_by_length")
        settings["train_sampling_strategy"] = "group_by_length"
    return Seq2SeqTrainingArguments(**settings)


def check_final(final: Path, smoke: bool, example: dict, report: Reporter) -> None:
    """The saved model must load and produce a summary."""
    try:
        if smoke:
            tokenizer = AutoTokenizer.from_pretrained(final)
            model = AutoModelForSeq2SeqLM.from_pretrained(final, torch_dtype=torch.float32)
            model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        else:
            model, tokenizer = load_summarizer(FINETUNED)
        summary = generate_batch(FINETUNED, model, tokenizer, [example], FT["max_source_tokens"],
                                 CFG["baselines"]["generation"]["xsum"])[0][0]
        print(f"\nExample summary ({example['id']}): {summary}\nReference: {example['reference']}")
        if summary:
            report.ok("The saved model loads and generates a summary")
        else:
            report.fail("The saved model produced an empty summary", "check the loss history")
    except Exception as exc:
        report.fail(f"Cannot use the saved model: {type(exc).__name__}: {exc}",
                    "retrain with --no-resume")


def train(args: argparse.Namespace, report: Reporter) -> None:
    """Train (or resume), save the best model and check it."""
    smoke = args.max_steps > 0
    root = Path(CFG["paths"]["project_dir"]) / FT["output_subdir"]
    base = root / "smoke" if smoke else root
    checkpoints = base / "checkpoints"
    final = base / "final" if smoke else Path(model_location(CFG, FINETUNED))
    dev = load_split("xsum", "dev")

    if not smoke and (final / "train_info.json").exists() and not args.no_resume:
        report.ok(f"Already trained: {final} (use --no-resume to train again)")
        check_final(final, smoke, dev[0], report)
        return
    if smoke or args.no_resume:
        shutil.rmtree(checkpoints, ignore_errors=True)

    n = FT["train_subset_n"]
    records = load_train_subset("xsum", n)  # includes the leakage check
    tokenizer = AutoTokenizer.from_pretrained(FT["base_model"])
    model = AutoModelForSeq2SeqLM.from_pretrained(FT["base_model"], torch_dtype=torch.float32)
    model.config.use_cache = False  # incompatible with gradient checkpointing
    print(f"Tokenizing {len(records)} training and {len(dev)} dev examples...", flush=True)
    train_data, dev_data = tokenize(records, tokenizer), tokenize(dev, tokenizer)

    checkpoints.mkdir(parents=True, exist_ok=True)
    resume = latest_checkpoint(checkpoints)
    if resume:
        print(f"Resuming from step {resume.name.split('-')[1]}", flush=True)
    eval_steps = max(1, min(FT["eval_steps"], args.max_steps // 2)) if smoke else FT["eval_steps"]
    training = training_arguments(checkpoints, args, eval_steps)
    optimizer = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False,
                          relative_step=False, warmup_init=False)
    clock = EndAndClock(checkpoints / "elapsed.json")
    extra = {"processing_class": tokenizer} if "processing_class" in inspect.signature(
        Seq2SeqTrainer.__init__).parameters else {"tokenizer": tokenizer}
    trainer = Seq2SeqTrainer(
        model=model, args=training, train_dataset=train_data, eval_dataset=dev_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        optimizers=(optimizer, None), callbacks=[clock], **extra)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    history = [(h["step"], h["eval_loss"]) for h in trainer.state.log_history if "eval_loss" in h]
    print("\nstep   eval loss")
    for step, loss in history:
        print(f"{step:>4}   {loss:.4f}")
    if not history or not all(math.isfinite(loss) for _, loss in history):
        report.fail("Eval loss is missing or not finite", "retrain with --no-resume")
        return
    best_step, best_loss = min(history, key=lambda h: h[1])

    model.config.use_cache = True
    temporary = final.with_name("final.tmp")  # rename at the end: "final" is always complete
    shutil.rmtree(temporary, ignore_errors=True)
    trainer.save_model(str(temporary))
    tokenizer.save_pretrained(temporary)
    train_file = f"xsum_train_{n}.jsonl"
    atomic_write_json(temporary / "train_info.json", {
        "base_model": FT["base_model"],
        "hyperparameters": {
            "epochs": args.epochs, "max_steps": args.max_steps, "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum, "learning_rate": args.lr,
            "optimizer": "Adafactor (constant lr)", "precision": "fp32",
            "max_source_tokens": FT["max_source_tokens"],
            "max_target_tokens": FT["max_target_tokens"], "eval_steps": eval_steps},
        "seed": CFG["seed"], "train_file": train_file,
        "train_ids_sha256": ids_digest([r["id"] for r in records]),
        "num_train_examples": len(records), "best_step": best_step, "best_eval_loss": best_loss,
        "eval_history": history, "total_training_seconds": round(clock.total(), 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {p: version(p) for p in ("torch", "transformers", "datasets")},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    shutil.rmtree(final, ignore_errors=True)
    temporary.rename(final)
    report.ok(f"Best step {best_step} (eval loss {best_loss:.4f}); saved to {final}")
    print(f"Training time: {clock.total() / 60:.1f} minutes")
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB")
    del trainer, model, optimizer
    torch.cuda.empty_cache()
    check_final(final, smoke, dev[0], report)
    if smoke:
        shutil.rmtree(base, ignore_errors=True)
        print("Smoke test folder deleted.")
    elif not args.keep_checkpoints and not report.failures:
        shutil.rmtree(checkpoints, ignore_errors=True)
        print("Checkpoints deleted. Empty the Drive trash to get the space back.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=float, default=FT["epochs"])
    parser.add_argument("--batch-size", type=int, default=FT["per_device_batch_size"])
    parser.add_argument("--grad-accum", type=int, default=FT["gradient_accumulation_steps"])
    parser.add_argument("--lr", type=float, default=float(FT["learning_rate"]))
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke test (default: full)")
    parser.add_argument("--no-resume", action="store_true", help="start again from scratch")
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()
    report = Reporter()
    problem = drive_problem(CFG["paths"]["project_dir"])
    if problem:
        report.fail("Cannot save the model", problem)
        return report.finish()
    set_seed(CFG["seed"])
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)} ({free / 1024 ** 3:.1f} of "
              f"{total / 1024 ** 3:.1f} GB free). Training in fp32 (no fp16, no bf16).")
    else:
        report.warn("NO GPU: training on CPU is impractical",
                    "Runtime > Change runtime type > T4 GPU")
    try:
        train(args, report)
    except FileNotFoundError as exc:
        report.fail(str(exc), "run Cell 11 first")
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            report.fail(f"{type(exc).__name__}: {exc}", "see the message above")
        else:
            report.fail("CUDA ran out of memory",
                        "restart the session and re-run with --batch-size 4 --grad-accum 8")
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
