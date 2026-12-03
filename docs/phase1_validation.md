# Phase 1 – Dataset Pipeline Validation Report

## 1. Overview

Phase 1 focuses on building a reliable, reproducible and verifiable dataset preparation pipeline for the NLI Reranking and Summarization project.

The pipeline prepares dataset subsets from two summarization benchmarks:

- XSum
- CNN/DailyMail

The validation process checks dataset integrity, deterministic split generation, reproducibility, recovery behaviour, configuration consistency and data leakage prevention.

## 2. Dataset Preparation

The pipeline generates the following subsets for each dataset:

| Subset           | Number of Examples |
| ---------------- | -----------------: |
| Tiny             |                 20 |
| Development      |                200 |
| Test (500)       |                500 |
| Test (1000)      |              1,000 |
| Human Evaluation |                 60 |

The deep verification process also loaded the original dataset splits:

| Dataset       | Test Examples | Validation Examples |
| ------------- | ------------: | ------------------: |
| XSum          |        11,334 |              11,332 |
| CNN/DailyMail |        11,490 |              13,368 |

## 3. Validation Methodology

The pipeline was evaluated through the following tests.

### 3.1 Deterministic Split Generation

The source dataset rows were reshuffled and the split-generation process was executed again.

**Result:** The rebuilt split files were byte-identical to the previously generated files.

This confirms that the generated splits are independent of the original source-row ordering.

### 3.2 Idempotency Testing

The pipeline was executed a second time using the same configuration.

**Result:** The second execution produced no changes to the existing split files.

The deep verification command also completed successfully.

### 3.3 Dataset Integrity and Configuration Validation

Three failure scenarios were tested:

- Modification of an existing split file.
- Removal of a required split.
- Modification of the random seed.

**Result:** All three scenarios were rejected with clear error messages.

This confirms that the pipeline detects unexpected changes to generated data and configuration.

### 3.4 Recovery Testing

Previously generated split files were deleted and the pipeline was executed again.

**Result:** The deleted files were regenerated and restored identically to their original contents.

### 3.5 Training Subset Selection

The optional training subset selection mechanism was compared against an independent brute-force selection.

**Result:** Both selection methods produced matching results.

The selected training subset was also verified to have no overlap with the development or test datasets.

## 4. Deep Verification Results

The following checks were performed for both XSum and CNN/DailyMail:

| Validation Check                        | Result              |
| --------------------------------------- | ------------------- |
| Expected subset sizes                   | PASS                |
| Unique example IDs                      | PASS                |
| Hash consistency with manifest          | PASS                |
| Length-flag consistency                 | PASS                |
| Development/test ID leakage             | PASS – Zero overlap |
| Development/test text leakage           | PASS – Zero overlap |
| Tiny subset prefix consistency          | PASS                |
| Test-500/Test-1000 ordering consistency | PASS                |
| Human evaluation subset containment     | PASS                |
| Reproduction from original datasets     | PASS                |

**Final verification output:**

`ALL CHECKS PASSED (0 warning(s))`

## 5. Reproducibility and Integrity

The generated dataset subsets are tracked through a manifest file:

`splits_manifest.json`

The manifest is used to validate generated split files against their expected metadata and hashes.

The validation process demonstrated:

- Reproducible split generation.
- Consistent file contents across repeated executions.
- Detection of modified and missing files.
- Recovery of deleted split files.
- Consistent subset selection.
- Prevention of development/test data leakage.

## 6. Implementation and Verification Commands

The deep verification process was executed using:

```bash
python scripts/verify_splits.py --deep
```

The following scripts are part of the Phase 1 dataset pipeline:

- `scripts/make_splits.py`
- `scripts/split_stats.py`
- `scripts/verify_splits.py`
- `src/splits.py`

## 7. Overall Result

**Phase 1 dataset pipeline validation: SUCCESSFUL**

All reported validation tests passed successfully, with zero warnings during deep verification.

The pipeline demonstrated deterministic behaviour, reproducibility, integrity checking, recovery capability and correct separation of training, development and test subsets.

The dataset preparation stage is therefore validated for progression to the subsequent model development stages.

## 8. Scope and Limitations

This report documents the validation of dataset preparation and split integrity. It does not establish summarization quality, NLI reranking accuracy, factual consistency or model performance.

Those properties will be evaluated during subsequent project phases.

---

**Project:** NLI Reranking and Summarization  
**Phase:** Phase 1 – Dataset Engineering and Validation  
**Validation Status:** Successful  
**Manifest:** `splits_manifest.json`
