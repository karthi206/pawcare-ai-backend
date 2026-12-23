# PawCare AI Evaluation Artifacts & Confusion Matrices (v2.0)

Generated on 2026-12-23 using the deployed dual-output ONNX model (`backend/model/pawcare_mobilenetv2_with_features.onnx`, SHA-256 `d95aa88573e5551340ac8717fc9fc9008030ceeeca6794a215d1a37436f8d7c1`) and production inference code (`backend/model/cnn_model.py`, `use_tta=False`, `T=1.5525`, `conf=0.70`, `OOD=75.0`).

- Per-image split manifest (no local absolute paths): `backend/ml/evaluation/split_manifest.csv` (`4,315` rows; `train=3022`, `valid=860`, `test=433`, `clean_test_335=335`, `excluded_train_val_leak=98`; SHA-256 `bc3b06fe26b42ceb4a3bfee26ec2d45510f7a66bf32eddb67143927b73b77ccd`).
- Machine-readable confusion matrices: `backend/ml/evaluation/confusion_matrices.json`.

## Summary & Parity Verification

| Split | n | Raw Acc | Raw Macro F1 | OOD Rej | Conf Rej | Accepted (Coverage) | Accepted Acc | Accepted Macro F1 | OOD Range (p99) | NLL T=1.0 -> T=1.5525 | Parity Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full original test | 433 | 96.77% (419/433) | 96.21% | 4 | 24 | 405 (93.53%) | 98.02% (397/405) | 97.68% | 21.42-80.56 (74.47) | 0.1525 -> 0.1402 | Yes |
| Clean leak-free test | 335 | 97.01% (325/335) | 95.93% | 3 | 20 | 312 (93.13%) | 97.76% (305/312) | 96.90% | 21.42-80.56 (74.46) | 0.1350 -> 0.1293 | Yes |
| Validation | 860 | 95.23% (819/860) | 94.65% | 15 | 37 | 808 (93.95%) | 96.78% (782/808) | 96.45% | 20.32-103.13 (78.71) | 0.2309 -> 0.1893 | Yes |

## Confusion Matrices

### Full Original Test Set (`n = 433`)

#### Raw (All 433)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 61 | 2 | 0 | 0 | 0 | 3 |
| `Fungal_infections` | 0 | 52 | 0 | 1 | 1 | 0 |
| `Healthy` | 1 | 1 | 66 | 1 | 0 | 0 |
| `Hypersensitivity` | 1 | 0 | 0 | 28 | 0 | 0 |
| `demodicosis` | 0 | 0 | 0 | 0 | 100 | 0 |
| `ringworm` | 2 | 1 | 0 | 0 | 0 | 112 |

#### Accepted Post-Rejection (405/433)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 55 | 1 | 0 | 0 | 0 | 2 |
| `Fungal_infections` | 0 | 46 | 0 | 0 | 0 | 0 |
| `Healthy` | 0 | 0 | 59 | 1 | 0 | 0 |
| `Hypersensitivity` | 1 | 0 | 0 | 27 | 0 | 0 |
| `demodicosis` | 0 | 0 | 0 | 0 | 100 | 0 |
| `ringworm` | 2 | 1 | 0 | 0 | 0 | 110 |

### Clean Leak-Free Test Subset (`n = 335`)

#### Raw (All 335)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 47 | 2 | 0 | 0 | 0 | 3 |
| `Fungal_infections` | 0 | 37 | 0 | 1 | 0 | 0 |
| `Healthy` | 0 | 0 | 33 | 1 | 0 | 0 |
| `Hypersensitivity` | 1 | 0 | 0 | 16 | 0 | 0 |
| `demodicosis` | 0 | 0 | 0 | 0 | 100 | 0 |
| `ringworm` | 2 | 0 | 0 | 0 | 0 | 92 |

#### Accepted Post-Rejection (312/335)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 41 | 1 | 0 | 0 | 0 | 2 |
| `Fungal_infections` | 0 | 31 | 0 | 0 | 0 | 0 |
| `Healthy` | 0 | 0 | 28 | 1 | 0 | 0 |
| `Hypersensitivity` | 1 | 0 | 0 | 15 | 0 | 0 |
| `demodicosis` | 0 | 0 | 0 | 0 | 100 | 0 |
| `ringworm` | 2 | 0 | 0 | 0 | 0 | 90 |

### Validation Set (`n = 860`)

#### Raw (All 860)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 160 | 4 | 1 | 2 | 2 | 6 |
| `Fungal_infections` | 1 | 84 | 6 | 3 | 1 | 2 |
| `Healthy` | 0 | 3 | 135 | 1 | 0 | 0 |
| `Hypersensitivity` | 0 | 0 | 0 | 63 | 0 | 0 |
| `demodicosis` | 0 | 1 | 0 | 0 | 173 | 0 |
| `ringworm` | 6 | 1 | 0 | 1 | 0 | 204 |

#### Accepted Post-Rejection (808/860)

Rows = True Label, Columns = Predicted Label

| True \ Pred | `Dermatitis` | `Fungal_infections` | `Healthy` | `Hypersensitivity` | `demodicosis` | `ringworm` |
|---|---:|---:|---:|---:|---:|---:|
| `Dermatitis` | 153 | 3 | 1 | 0 | 2 | 3 |
| `Fungal_infections` | 1 | 80 | 2 | 2 | 1 | 2 |
| `Healthy` | 0 | 2 | 122 | 0 | 0 | 0 |
| `Hypersensitivity` | 0 | 0 | 0 | 60 | 0 | 0 |
| `demodicosis` | 0 | 1 | 0 | 0 | 172 | 0 |
| `ringworm` | 4 | 1 | 0 | 1 | 0 | 195 |

## Notes & Limitations

- `is_clean_test_335` excludes the 98 test images that share a duplicate/near-duplicate cluster with `train` or `valid` in the Kaggle audit (`duplicate_clusters.csv`). Six test-only duplicate images across 3 clusters (no train/val overlap) remain marked `clean_335` with `in_test_only_dup_cluster=true`.
- The ML v2 Google Colab training/export notebook is not present in the repository and was not recreated.
- Kaggle remains the only validated dataset source; external validation on independent RGB data is still pending.
