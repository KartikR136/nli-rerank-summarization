# Reducing Hallucination in Abstractive Summarization through BART and T5 via NLI-Based Candidate Reranking

Abstractive summarizers can produce fluent summaries that state things the source article does not support. In this student NLP project we generate several candidate summaries with BART and T5, score each candidate against the source with off-the-shelf Natural Language Inference (NLI) models, and select the candidate with the strongest support, without any fine-tuning. We then study what this gains in faithfulness and what it costs in ROUGE and fluency on XSum and CNN/DailyMail. This repository currently contains **Phase 0**: environment setup, smoke tests and literature review templates.

## Quick start on Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KartikR136/nli-rerank-summarization/blob/main/notebooks/colab_setup.ipynb)

_Replace `<ORG_OR_USER>` in this badge link and in Cell 3 of the notebook._

1. Open `notebooks/colab_setup.ipynb` in Google Colab with **your own** Google account.
2. Runtime > Change runtime type > **T4 GPU**.
3. Edit `REPO_URL` in Cell 3 once; run Cells 1 to 5 in order. If Colab asks you to restart the session, restart, re-run Cells 2 and 3, then continue with Cell 5.
4. Run Cell 7 (smoke tests). Every script should end with `ALL CHECKS PASSED`.
5. Paste your `check_env.py` output into the shared team doc.
6. Start your assigned papers from `literature/papers.csv`.

Expected: every script exits with code 0.

## Scripts

Run from the repository root.

| Script                                 | What it checks                                     | Useful flags                                   |
| -------------------------------------- | -------------------------------------------------- | ---------------------------------------------- |
| `python scripts/check_env.py`          | Versions, GPU, RAM, disk, cache location, network  |                                                |
| `python scripts/check_storage.py`      | Project folder is writable; resume pattern works   |                                                |
| `python scripts/smoke_test_models.py`  | Summarizers generate; NLI label mapping is correct | `--only <key>`                                 |
| `python scripts/smoke_test_data.py`    | Datasets load; token-length statistics             | `--n 100`, `--only xsum`, `--split validation` |
| `python scripts/smoke_test_metrics.py` | ROUGE, BERTScore, entity precision                 | `--skip-bertscore`                             |

BERTScore downloads `roberta-large` (about 1.4 GB). The notebook skips it; run without the flag at the end of the project if time allows.

## Where things live

| Thing                                                | Location                              | Notes                                                                                               |
| ---------------------------------------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Code                                                 | GitHub repo (shared)                  | Cloned into `/content/nli-rerank-summarization` on each Colab session                               |
| Results (candidates, scores, final summaries, stats) | Google Drive: `MyDrive/nli_project/`  | Small text files; survive resets                                                                    |
| Model weights (BART, T5, NLI)                        | Colab local disk: `/content/hf_cache` | Temporary; re-downloaded per session. Optional: move to Drive only if you have more than 15 GB free |
| Report, slides, analysis                             | Laptop                                | Pull result files from Drive                                                                        |

Paths are resolved by `load_config()` in this order: environment variables `NLI_PROJECT_DIR` and `HF_HOME`, then `configs/config.yaml`, then defaults (the Drive folder on Colab, otherwise `./nli_project_local`).

## If Colab disconnects

- Re-run **Cells 2 to 5**.
- Results on Drive are safe. Drive uploads in the background, so the last few seconds of writes before a hard disconnect may be missing; the resume pattern simply redoes them.
- Models re-download automatically (a few minutes).
- Code edits made inside Colab are lost unless you pushed them.

## Writing long jobs (Phases 3 and 4)

```python
from src.io_utils import append_jsonl, load_done_ids

done = load_done_ids(out_path)
for ex in examples:
    if ex["id"] in done:
        continue
    append_jsonl(out_path, {"id": ex["id"], "summary": summarize(ex["source"])})
```

## Git workflow

- One shared GitHub repo; each member works on a branch named `member-name/task`.
- Commit messages in the form `phaseX: short description`.
- Never commit model weights, result files, or tokens.
- Result files stay on Drive; share the Drive folder with the group (edit access) or have each member keep their own `nli_project` folder and share the link. A folder shared _with_ you must be added to your My Drive as a shortcut named `nli_project` before the notebook can use it.
- To push from Colab: create a GitHub personal access token (write access to this repo only), store it in Colab Secrets (key icon in the left sidebar) with the name `GITHUB_TOKEN`, and use Cell 6 of the notebook. Never paste the token into a cell or commit it.
- Division of labor: each member runs their own Colab with their own Google account so that GPU quota is not shared.

## Troubleshooting

| Symptom                                              | Fix                                                                       |
| ---------------------------------------------------- | ------------------------------------------------------------------------- |
| `datasets` 4.x or `transformers` 5.x reported        | Run Cell 4, restart the session, re-run Cells 2 and 3                     |
| No GPU                                               | Runtime > Change runtime type > T4 GPU                                    |
| XSum fails to load                                   | The loader tries several paths and prints each failure; see `src/data.py` |
| Out of memory                                        | Restart the session; test one model with `--only`                         |
| Packages fail to install on the newest Colab runtime | Runtime > Change runtime type > Runtime Version, choose an earlier one    |

XSum may be loaded with `trust_remote_code=True`, which runs the dataset repository's loading script on your machine.

## Appendix: local CPU-only setup (optional)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
python scripts/check_env.py
```

Results go to `./nli_project_local`. Laptops are meant for reading, writing and analysis; run GPU work on Colab.

## Phase 1: frozen data splits

| Split       | Size per dataset | Taken from               | Use                         |
| ----------- | ---------------- | ------------------------ | --------------------------- |
| `tiny`      | 20               | first 20 of `dev`        | debugging in seconds        |
| `dev`       | 200              | `validation`             | tuning (lambda, thresholds) |
| `test_500`  | 500              | first 500 of `test_1000` | main results                |
| `test_1000` | 1000             | `test`                   | extension if time allows    |
| `human_60`  | 60               | chosen from `test_500`   | human evaluation (Phase 5)  |

Datasets: `xsum` and `cnn_dm`. **Splits are frozen; never regenerate after Phase 2 starts.**

### How examples are chosen

- Empty, very short, duplicate-id and duplicate-text examples are removed first. Dev-pool examples whose id or text also occurs in the test pool are removed too, so dev and test cannot overlap.
- The rest are ordered by `sha256("42:<dataset>:<id>")`; no random number generator is used.
- The **full** source is stored. In Phase 3 the summarizers truncate it (BART 1024, T5 512 tokens); in Phase 4 NLI scores the full source in chunks. The `over_*` flags mark long sources. `over_512_t5` does not count the `summarize: ` prefix, so articles just under the limit can still be cut by a few tokens.

### Loading a split (use this in every later phase)

```python
from src.splits import load_split

examples = load_split("xsum", "test_500")   # list of dicts: id, dataset, source, reference, ...
long_ones = [e for e in examples if e["over_1024_bart"]]
```

### How to run Phase 1

1. Open `notebooks/colab_setup.ipynb` in Colab. Optionally switch the runtime to **CPU** to save GPU quota.
2. Run Cells 2 to 5 (Cell 3 pulls the latest code).
3. Run Cell 8 (`make_splits.py`), Cell 9 (`verify_splits.py`), then Cell 10 (`split_stats.py`). Once, also run `python scripts/verify_splits.py --deep`.
4. Download `splits_manifest.json` from the repo folder in Colab (or `manifest.json` from `MyDrive/nli_project/data/splits/`, renamed) and **commit it to your private GitHub repo**. It holds the exact ids and file hashes.
5. If a check fails, read the hint next to `[FAIL]`. Do not use `--force` after Phase 2 has started.

Optional, off by default: `python scripts/make_splits.py --train-subset 5000` also builds `xsum_train_5000.jsonl` by streaming the training split (slow: it reads the whole stream). It excludes anything in dev or test.

## Phase 2: baselines and T5 fine-tuning

Fine-tunes `t5-base` on 5,000 XSum training examples, generates beam-search summaries ("before"
results) and scores them.

| Dataset | BART | T5 | Also |
|---|---|---|---|
| XSum | `bart_xsum` | `t5_xsum_ft` (fine-tuned here) | `lead`; optional zero-shot `t5_base` (`--include-extras`) |
| CNN/DailyMail | `bart_cnn` | `t5_base` | `lead` |

### How to run
1. Confirm `python scripts/verify_splits.py` ends with `ALL CHECKS PASSED`.
2. T4 GPU runtime, run Cells 2 to 5.
3. Cell 11 (training subset, no GPU needed), Cell 12 (20-step smoke test; continue only if it passes).
4. Cell 13 (fine-tune; roughly 40 to 70 minutes, an estimate). After a disconnect, re-run Cells 2 to 5 and Cell 13.
5. Cell 14 (baselines; re-run after any disconnect), then Cell 15 (verify and score). Read every `[WARN]`.
6. Keep `phase2_baseline_metrics.md` and `models/t5_base_xsum_5000/final/train_info.json`.

### Exception: model weights on Drive
The fine-tuned T5 (about 0.9 GB) is saved in `MyDrive/nli_project/models/` because it cannot be
re-downloaded. Training also writes temporary checkpoints there. Deleted files go to the Drive
trash, so empty it afterwards.

### Report limitation
`t5_xsum_ft` saw only 5,000 XSum examples (about 2% of the training split) and t5-base is a smaller
model than bart-large, so a gap between them does not show which architecture is better.
