# Reducing Hallucination in Abstractive Summarization through BART and T5 via NLI-Based Candidate Reranking

Abstractive summarizers can produce fluent summaries that state things the source article does not support. In this student NLP project we generate several candidate summaries with BART and T5, score each candidate against the source with off-the-shelf Natural Language Inference (NLI) models, and select the candidate with the strongest support, without any fine-tuning. We then study what this gains in faithfulness and what it costs in ROUGE and fluency on XSum and CNN/DailyMail. This repository currently contains **Phase 0**: environment setup, smoke tests and literature review templates.

## Quick start on Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<ORG_OR_USER>/nli-rerank-summarization/blob/main/notebooks/colab_setup.ipynb)

*Replace `<ORG_OR_USER>` in this badge link and in Cell 3 of the notebook.*

1. Open `notebooks/colab_setup.ipynb` in Google Colab with **your own** Google account.
2. Runtime > Change runtime type > **T4 GPU**.
3. Edit `REPO_URL` in Cell 3 once; run Cells 1 to 5 in order. If Colab asks you to restart the session, restart, re-run Cells 2 and 3, then continue with Cell 5.
4. Run Cell 7 (smoke tests). Every script should end with `ALL CHECKS PASSED`.
5. Paste your `check_env.py` output into the shared team doc.
6. Start your assigned papers from `literature/papers.csv`.

Expected: every script exits with code 0.

## Scripts

Run from the repository root.

| Script | What it checks | Useful flags |
|---|---|---|
| `python scripts/check_env.py` | Versions, GPU, RAM, disk, cache location, network | |
| `python scripts/check_storage.py` | Project folder is writable; resume pattern works | |
| `python scripts/smoke_test_models.py` | Summarizers generate; NLI label mapping is correct | `--only <key>` |
| `python scripts/smoke_test_data.py` | Datasets load; token-length statistics | `--n 100`, `--only xsum`, `--split validation` |
| `python scripts/smoke_test_metrics.py` | ROUGE, BERTScore, entity precision | `--skip-bertscore` |

BERTScore downloads `roberta-large` (about 1.4 GB). The notebook skips it; run without the flag at the end of the project if time allows.

## Where things live

| Thing | Location | Notes |
|---|---|---|
| Code | GitHub repo (shared) | Cloned into `/content/nli-rerank-summarization` on each Colab session |
| Results (candidates, scores, final summaries, stats) | Google Drive: `MyDrive/nli_project/` | Small text files; survive resets |
| Model weights (BART, T5, NLI) | Colab local disk: `/content/hf_cache` | Temporary; re-downloaded per session. Optional: move to Drive only if you have more than 15 GB free |
| Report, slides, analysis | Laptop | Pull result files from Drive |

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
- Result files stay on Drive; share the Drive folder with the group (edit access) or have each member keep their own `nli_project` folder and share the link. A folder shared *with* you must be added to your My Drive as a shortcut named `nli_project` before the notebook can use it.
- To push from Colab: create a GitHub personal access token (write access to this repo only), store it in Colab Secrets (key icon in the left sidebar) with the name `GITHUB_TOKEN`, and use Cell 6 of the notebook. Never paste the token into a cell or commit it.
- Division of labor: each member runs their own Colab with their own Google account so that GPU quota is not shared.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `datasets` 4.x or `transformers` 5.x reported | Run Cell 4, restart the session, re-run Cells 2 and 3 |
| No GPU | Runtime > Change runtime type > T4 GPU |
| XSum fails to load | The loader tries several paths and prints each failure; see `src/data.py` |
| Out of memory | Restart the session; test one model with `--only` |
| Packages fail to install on the newest Colab runtime | Runtime > Change runtime type > Runtime Version, choose an earlier one |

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
