"""Check that every generation strategy works (run this first; takes a few minutes, needs a GPU).

Also records which diverse-beam implementation works (or that the strategy is disabled) in
<data_dir>/candidate_runtime.json. Every later Phase 3 script reads that file.
"""
import math
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import Reporter, drive_problem, load_config, set_seed  # noqa: E402

CFG = load_config()  # sets HF_HOME before transformers is imported

from src.baselines import family  # noqa: E402
from src.candidates import (check_kwargs, expected_count, generate_sequences,  # noqa: E402
                            read_runtime, runtime_path, sequences_of, spearman,
                            strategy_kwargs, teacher_forced_scores)
from src.io_utils import atomic_write_json  # noqa: E402
from src.models import free_model, load_summarizer, prepare_inputs  # noqa: E402
from src.splits import load_split  # noqa: E402

DATASET, MODEL, N_EXAMPLES = "xsum", "bart_xsum", 2
MIN_SPEARMAN = 0.8


def try_generate(model, inputs, kwargs, impl, extra=None):
    """(sequences output, None) or (None, error text); deprecation warnings are printed."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            output = generate_sequences(model, inputs, kwargs, impl, seed=CFG["seed"], extra=extra)
        except Exception as exc:  # noqa: BLE001 - the whole point is to survive any failure
            return None, f"{type(exc).__name__}: {str(exc)[:300]}"
    for item in caught:
        if "beam" in str(item.message).lower() or "deprecat" in str(item.message).lower():
            print(f"    (library warning: {str(item.message)[:200]})")
            break
    return output, None


def score_examples(model, inputs, count, sequences, n, chunk):
    """Teacher-forced (logprob_sum, num_tokens) lists, one list per example."""
    return [teacher_forced_scores(model, inputs["input_ids"][i:i + 1],
                                  inputs["attention_mask"][i:i + 1],
                                  sequences[i * n:(i + 1) * n], chunk) for i in range(count)]


def show(tokenizer, sequences, n):
    """Print the first two candidates of every example."""
    texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
    for i in range(len(texts) // n):
        for k in range(min(2, n)):
            print(f"    ex{i} cand{k}: {texts[i * n + k]}")


def main() -> int:
    report = Reporter()
    problem = drive_problem(CFG["paths"]["data_dir"])
    if problem:
        report.fail("Cannot write the runtime file", problem)
        return report.finish()
    set_seed(CFG["seed"])
    records = load_split(DATASET, "tiny", CFG)[:N_EXAMPLES]
    model, tokenizer = load_summarizer(MODEL)
    inputs = prepare_inputs(MODEL, [r["source"] for r in records], tokenizer,
                            CFG["models"]["max_input_tokens"][family(MODEL)]).to(model.device)
    inputs.pop("token_type_ids", None)
    chunk = CFG["candidates"]["scoring_chunk"]
    scored: dict[str, list] = {}   # strategy -> list of (logprob_sum, num_tokens) per example
    core_ok = True
    beam_scores = None
    beam_sequences = None

    # 1. the three core strategies
    for strategy in ("baseline", "beam", "sample"):
        kwargs = strategy_kwargs(CFG, DATASET, strategy)
        n = expected_count(CFG, DATASET, strategy)
        print(f"\n--- {strategy}: {kwargs}")
        try:
            check_kwargs(strategy, kwargs)
        except ValueError as exc:
            report.fail(f"{strategy}: bad configuration", str(exc))
            core_ok = False
            continue
        extra = {"output_scores": True} if strategy == "beam" else None
        output, error = try_generate(model, inputs, kwargs, "native", extra)
        if error:
            report.fail(f"{strategy}: generate() failed", error)
            core_ok = False
            continue
        sequences = sequences_of(output)
        show(tokenizer, sequences, n)
        if sequences.shape[0] == len(records) * n:
            report.ok(f"{strategy}: {n} candidates per example")
        else:
            report.fail(f"{strategy}: got {sequences.shape[0]} rows, expected "
                        f"{len(records) * n}", "check num_return_sequences in the config")
            core_ok = False
            continue
        scored[strategy] = score_examples(model, inputs, len(records), sequences, n, chunk)
        if strategy == "beam":
            beam_sequences = sequences
        if strategy == "beam" and getattr(output, "sequences_scores", None) is not None:
            beam_scores = (output.sequences_scores.float().cpu().tolist(), n, kwargs)

    # 2. diverse beam search: native, then the Hub implementation, then disable it
    kwargs = strategy_kwargs(CFG, DATASET, "diverse")
    n = expected_count(CFG, DATASET, "diverse")
    print(f"\n--- diverse: {kwargs}")
    diverse_impl, tried = None, []
    for impl, label in (("native", "native generate(num_beam_groups=...)"),
                        ("hub", f"Hub custom_generate ({'transformers-community/group-beam-search'})")):
        output, error = try_generate(model, inputs, kwargs, impl)
        if error:
            tried.append(f"{label}: {error}")
            print(f"    {label} failed: {error}")
            continue
        sequences = sequences_of(output)
        if sequences.shape[0] != len(records) * n:
            tried.append(f"{label}: returned {sequences.shape[0]} rows, expected "
                         f"{len(records) * n}")
            continue
        show(tokenizer, sequences, n)
        diverse_impl = impl
        scored["diverse"] = score_examples(model, inputs, len(records), sequences, n, chunk)
        distinct = [len(set(t)) for t in (
            tokenizer.batch_decode(sequences[i * n:(i + 1) * n], skip_special_tokens=True)
            for i in range(len(records)))]
        report.ok(f"diverse: {n} candidates per example via the {label}")
        if min(distinct) < 2:
            report.warn("diverse: an example got identical candidates in all groups",
                        "the diversity penalty may not be active")
        break
    if diverse_impl is None:
        report.warn("diverse beam search is not available in this environment: strategy "
                    "'diverse' will be skipped and the run continues with three strategies",
                    " | ".join(tried))

    # 3 + 4. likelihood sanity checks
    nonfinite = [s for s, per_example in scored.items()
                 for example in per_example for total, _ in example if not math.isfinite(total)]
    if nonfinite:
        report.fail(f"non-finite teacher-forced log-probabilities for: {sorted(set(nonfinite))}",
                    "BART fp16 overflow: set bart in runtime.fp32_models")
        core_ok = False
    elif scored:
        report.ok("all teacher-forced log-probabilities are finite")
    if beam_sequences is not None and "beam" in scored:
        # independent check of the label alignment: the model's own loss, which shifts the
        # labels itself, must equal our teacher-forced sum (an off-by-one would show here)
        import torch

        labels = beam_sequences[:1, 1:].clone()
        labels[labels == model.config.pad_token_id] = -100
        with torch.inference_mode():
            loss = model(input_ids=inputs["input_ids"][:1],
                         attention_mask=inputs["attention_mask"][:1], labels=labels).loss
        theirs = -loss.float().item() * int((labels != -100).sum())
        ours = scored["beam"][0][0][0]
        if abs(theirs - ours) <= 0.05 + 0.01 * abs(ours):
            report.ok(f"teacher-forced log-probability equals the model's own loss "
                      f"({ours:.3f} vs {theirs:.3f}): labels are aligned")
        else:
            report.fail(f"teacher-forced log-probability ({ours:.3f}) differs from the model's "
                        f"own loss ({theirs:.3f})", "off-by-one in the labels or decoder inputs")
            core_ok = False
    if beam_scores and "beam" in scored:
        flat, n, kwargs = beam_scores
        penalty = kwargs.get("length_penalty", 1.0)
        correlations = []
        for i, example in enumerate(scored["beam"]):
            theirs = flat[i * n:(i + 1) * n]
            ours = [total / (count ** penalty) for total, count in example]
            correlations.append(spearman(theirs, ours))
        valid = [c for c in correlations if not math.isnan(c)]
        mean = sum(valid) / len(valid) if valid else float("nan")
        text = ", ".join(f"{c:.3f}" for c in correlations)
        if valid and mean >= MIN_SPEARMAN:
            report.ok(f"Spearman between beam scores and teacher-forced scores: {text}")
        else:
            report.warn(f"Spearman between beam scores and teacher-forced scores is low "
                        f"({text})", "if the label check above passed, the gap comes from the forced "
                        "first and last tokens, which beam search scores as 0; otherwise suspect "
                        "an off-by-one in the labels")
    else:
        report.warn("could not compare beam scores with teacher-forced scores",
                    "generate() returned no sequences_scores")

    # record the outcome for every later script
    runtime = {"diverse_impl": diverse_impl,
               "disabled_strategies": [] if diverse_impl else ["diverse"],
               "core_ok": core_ok,
               "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "transformers": version("transformers")}
    if tried and not diverse_impl:
        runtime["diverse_errors"] = tried
    old = read_runtime(CFG)
    atomic_write_json(runtime_path(CFG), runtime)
    print(f"\nwrote {runtime_path(CFG)}" + (" (updated)" if old else ""))

    # 5. free the model
    del inputs
    free_model(model)
    del model
    free_model()
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
