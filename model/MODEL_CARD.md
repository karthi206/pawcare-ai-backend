# PawCare AI Model Card (v2.0)

Last verified: 2026-12-23. Machine-readable inventory: `backend/model/manifest.json`. Integrity verifier: `python verify_models.py`. Published evaluation artifacts: `backend/ml/evaluation/split_manifest.csv`, `backend/ml/evaluation/confusion_matrices.json`, and `backend/ml/evaluation/CONFUSION_MATRICES.md`.

Only facts verifiable from this repository, local model/data files, and read-only CPU evaluation are recorded below. Anything missing or unverified is marked **unknown**.

## Intended Use & Clinical Boundary

- Preliminary image-based screening aid for 6 canine skin condition categories, paired with a non-dog rejection gate, Mahalanobis out-of-distribution (OOD) check, and confidence-based abstention.
- Not a clinical diagnosis. Low-confidence, OOD, and critical-severity results require licensed veterinary evaluation.

## Loaded Model & Reference Artifacts

All files live in `backend/model/` and are loaded at startup by `backend/ml.py` (`MODEL_VERSION = "v2.0"`):

| File | Role | Size (bytes) | SHA-256 | Version / ONNX Meta | Source Script / Notebook |
|---|---|---:|---|---|---|
| `pawcare_mobilenetv2_with_features.onnx` | Dual-output disease classifier graph (`input` -> `logits` [B,6], `features` [B,1280]) | 247,600 | `d95aa88573e5551340ac8717fc9fc9008030ceeeca6794a215d1a37436f8d7c1` | `v2.0`; IR 10; opset 18; producer `pytorch 2.11.0+cu128`; external data `pawcare_mobilenetv2_with_features.onnx.data` | **unknown** (ML v2 Google Colab notebook not in repo) |
| `pawcare_mobilenetv2_with_features.onnx.data` | External tensor weights for `pawcare_mobilenetv2_with_features.onnx` (9,160,496 bytes combined) | 8,912,896 | `c110daf91d18a41084b48759ceeb1725a07e5f22f0de2195cd92ffb8260cc23e` | `v2.0` | **unknown** (exported with graph above) |
| `general_imagenet_model.onnx` | ImageNet-1000 dog-detection gate (`input` -> `output` [B,1000]) | 13,992,283 | `034d6cebed49f23864bb10894264c41a29404f305943b60b79c82998b046f9ba` | **unknown**; IR 7; opset 13; producer `pytorch 2.11.0`; self-contained | **unknown** (exact architecture, weight version, and export script not in repo) |
| `class_means.npy` | Per-class feature means for Mahalanobis OOD (`float32`, shape `[6, 1280]`, no NaN/Inf) | 30,848 | `19ead4c55cd1605ddc42619bf00566619ba4f1bcab9cdd5e441939a0ca6c60c1` | `v2.0` | **unknown** (fitting split and script not in repo) |
| `cov_inv.npy` | Shared inverse covariance matrix for Mahalanobis OOD (`float64`, shape `[1280, 1280]`, no NaN/Inf) | 13,107,328 | `131faecfd7c31fd1082dec07a34778231c71b77584944e7d4fba0a273b46ce88` | `v2.0` | **unknown** (fitting split, script, and regularization not in repo) |

Git provenance: `general_imagenet_model.onnx` was added in commit `7d4d3807e415e0778fe468e2f3b8f3d07c482c4a`. The disease model, external weights, and OOD reference arrays were added in commit `f38ec6d3a79a7aef4548db889c83e08de9ec183e`.

Note: `backend/scripts/archive/train_model.py` is explicitly marked **RETIRED** (legacy single-output MobileNetV2 script, `pawcare_model.onnx`, opset 14) and does **not** produce the deployed dual-output `v2.0` model or OOD reference arrays.

## Input Preprocessing & Class Order

- Upload sanitization (`backend/utils/validation.py:strip_metadata_and_save`): EXIF orientation transpose, strip EXIF/GPS metadata, save as JPEG/WEBP (quality 95) or PNG.
- Inference tensor (`backend/model/cnn_model.py:_preprocess`): convert to RGB, resize to `224 x 224` with `PIL.Image.BILINEAR`, scale by `1/255.0`, normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, transpose HWC to CHW, add batch axis (`float32`, NCHW).
- Production runs with `use_tta=False`.
- Disease model class order (indices 0–5):
  0. `Dermatitis`
  1. `Fungal_infections`
  2. `Healthy`
  3. `Hypersensitivity`
  4. `demodicosis`
  5. `ringworm`
- Dog-gate class indices: ImageNet dog range `151..268` inclusive (`range(151, 269)`). Exact ImageNet label map file is not in the repo.

## Runtime Thresholds & Provenance

| Parameter | Default | Env Override | Provenance Note |
|---|---:|---|---|
| Dog gate probability mass | `0.05` | `DOG_GATE_THRESHOLD` | Top-1 dog class, or top-5 dog + mass >= 0.05, or total dog mass >= 0.05 |
| Calibration temperature | `1.5525` | `AI_CALIBRATION_TEMPERATURE` | Documented as fit via LBFGS on validation logits (NLL `0.2309 -> 0.1893`) |
| Confidence rejection threshold | `0.7` | `AI_CONFIDENCE_THRESHOLD` | Documented in `backend/ml/evaluation/RESULTS_REPORT.md` as chosen on test split (test leakage); validation-only candidate (`0.72`) is documented there |
| OOD Mahalanobis threshold | `75.0` | `AI_OOD_THRESHOLD` | Rejects if `ood_distance > 75.0`; documented as chosen near test-set 99th percentile (`74.47`, test leakage); validation 99th percentile is `78.71` |
| Ambiguity margin | `0.15` | None | Flags `is_ambiguous` when top-1 minus top-2 confidence is `< 0.15` |

## Dataset Summary

- **Source:** Kaggle "Dog's Skin Diseases Image Dataset" (local folder `data/`). Exact Kaggle slug/URL, version, download date, and license: **unknown** (not recorded in repo).
- **Verified local split counts:**
  - `train`: 3,022 (`Dermatitis=546`, `Fungal_infections=375`, `Healthy=492`, `Hypersensitivity=230`, `demodicosis=588`, `ringworm=791`)
  - `valid`: 860 (`Dermatitis=175`, `Fungal_infections=97`, `Healthy=139`, `Hypersensitivity=63`, `demodicosis=174`, `ringworm=212`)
  - `test`: 433 (`Dermatitis=66`, `Fungal_infections=54`, `Healthy=69`, `Hypersensitivity=29`, `demodicosis=100`, `ringworm=115`)
  - Clean leak-free test subset (excluding 98 images overlapping train/valid per `pawcare_data_audit/duplicate_clusters.csv`): 335 (`Dermatitis=52`, `Fungal_infections=38`, `Healthy=34`, `Hypersensitivity=17`, `demodicosis=100`, `ringworm=94`; 6 test-only duplicates retained).
- **Split leakage finding:** Phase 1 audit (`pawcare_data_audit/DATASET_AUDIT_REPORT.md`) found 246 duplicate/near-duplicate clusters crossing train/valid/test splits (112 train/test, 89 train/valid, 45 all three).
- **External validation:** Pending. Mendeley multispectral dataset (DOI `10.17632/5dbht54kw7.1`, v1) was audited only; 15 of 62 labeled RGB cases overlap Kaggle.

## Reproducibility Gaps (Unknown / Not in Repo)

- **Training notebook/script:** The ML v2 Google Colab training and export notebook (producing the dual-output model and OOD arrays) is **unknown / missing from the repo**.
- **Random seeds:** **unknown** (archived `train_model.py` sets no random seed in active code; only `rederive_thresholds.py` sets `default_rng(42)` for synthetic noise evaluation).
- **Pinned training dependencies:** **unknown** (no Colab `pip freeze` or training lockfile in repo). Only ONNX producer versions (`pytorch 2.11.0+cu128` and `pytorch 2.11.0`) are embedded in the binaries.
- **Serving vs local env drift:** `backend/requirements.txt` pins `numpy==2.4.6`, `onnxruntime==1.24.4`, and `pillow==12.3.0`. Local verification ran with Python `3.11.9`, `numpy==2.4.4`, `onnxruntime==1.20.1`, `pillow==12.3.0`.
- **Dog-gate provenance:** Exact backbone architecture, pretrained weight revision, and export script for `general_imagenet_model.onnx` are **unknown**.
- **OOD fitting provenance:** Exact split, covariance estimator, and regularization/shrinkage used to build `class_means.npy` and `cov_inv.npy` are **unknown**.
- **Source PyTorch checkpoint (`.pth`):** Not present in repo (retired checkpoint removed in commit `efc772ae`), so PyTorch-vs-ONNX parity cannot be re-verified locally.

## Evaluation Artifacts & Parity (Re-Run 2026-12-23 on CPU)

- **Per-image split manifest (no local absolute paths):** `backend/ml/evaluation/split_manifest.csv` (`4,315` rows; SHA-256 `bc3b06fe26b42ceb4a3bfee26ec2d45510f7a66bf32eddb67143927b73b77ccd`), flagging all `335` clean leak-free test images (`is_clean_test_335=true`, `test_subset_status=clean_335`) and `98` excluded leaked test images (`excluded_train_val_leak`).
- **Confusion matrices (raw & accepted post-rejection for `433`, `335`, and `860`):** `backend/ml/evaluation/confusion_matrices.json` (SHA-256 `59edc3e05c288adc5cfd3cad7b8009bd6d2431ee8fe0d1ad5837ce1cc859324b`) and `backend/ml/evaluation/CONFUSION_MATRICES.md` (SHA-256 `7cf142a0f8a2071089fd1babb9c1f65355b7e4ccf0b64fce58eda83785658f90`).

Re-running the production ONNX inference pipeline (`cnn_model.py`, `use_tta=False`, `T=1.5525`, `conf=0.70`, `OOD=75.0`) on CPU matched all previously reported metrics exactly:

| Split | n | Raw Acc | Raw Macro F1 | OOD Rej | Conf Rej | Accepted (Coverage) | Accepted Acc | Accepted Macro F1 | OOD Range (p99) | NLL T=1.0 -> T=1.5525 | Matches Reported |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Original test | 433 | 96.77% (419/433) | 96.21% | 4 | 24 | 405 (93.53%) | 98.02% (397/405) | 97.68% | 21.42–80.56 (74.47) | 0.1525 -> 0.1402 | Yes (exact) |
| Clean leak-free test | 335 | 97.01% (325/335) | 95.93% | 3 | 20 | 312 (93.13%) | 97.76% (305/312) | 96.90% | 21.42–80.56 (74.46) | 0.1350 -> 0.1293 | Yes (exact) |
| Validation | 860 | 95.23% (819/860) | 94.65% | 15 | 37 | 808 (93.95%) | 96.78% (782/808) | 96.45% | 20.32–103.13 (78.71) | 0.2309 -> 0.1893 | Yes (exact) |

## Limitations

- Single validated dataset source (Kaggle); independent external RGB validation is still pending.
- Small per-class clean test slices (`Hypersensitivity=17`, `Healthy=34`, `Fungal_infections=38`, `Dermatitis=52`).
- Existing `conf=0.70` and `OOD=75.0` defaults reflect test-set inspection; re-derived validation-only thresholds are documented in `backend/ml/evaluation/RESULTS_REPORT.md` but not yet promoted.
- End-to-end retraining reproducibility requires recovering or replacing the missing ML v2 Colab notebook and recording seeds, dataset slug/version/license, and pinned training packages.
