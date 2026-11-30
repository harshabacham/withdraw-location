# Dataset Documentation & Validation Report — SIH26184

**Project:** Cybercrime Cash-Withdrawal Location Forecasting (SIH 2026 — SIH26184)

---

## 1. Provenance & Explicit Synthetic Labeling

Because authentic Indian NCRP (National Cyber Crime Reporting Portal) and I4C case-level banking withdrawal records are restricted law-enforcement data not publicly released, this project maintains two strictly separated, explicitly labeled datasets:

| Dataset | File Path | Status | Rows | Columns | Date Coverage | Role |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **Primary Modeling Prototype** | `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` | **EXPLICITLY SYNTHETIC** (`is_synthetic: true`) | 45,047 | 17 | `2024-01-01` to `2025-12-31` | Supervised ML pipeline development, training, evaluation, and prospective prototype forecasting across 40 Indian districts (10 states). |
| **Real-World Open Reference** | `data/raw/real/chicago_deceptive_practice_2023_2024.csv` | **REAL PUBLIC DATA** (`is_synthetic: false`) | 34,182 | 22 | `2023-01-01` to `2024-12-31` | City of Chicago Data Portal (`ijzp-q8t2`, `DECEPTIVE PRACTICE`). Stress-test reference for real-world spatiotemporal sparsity, ATM/bank location context, and reporting lags. Never mixed into Indian training splits. |

**Mandatory Disclosure:** Model performance on the synthetic Indian prototype validates software engineering, anti-leakage design, and supervised modeling mechanics only; it does **not** prove operational accuracy on live NCRP/I4C data.

---

## 2. Location Semantics & Non-Interchangeability Audit

The schema explicitly distinguishes three non-interchangeable geographic concepts:
1. **Complaint Filing Location:** Where a complainant files a cybercrime complaint (can differ from where cash is withdrawn).
2. **Reported Transaction / Account Metadata:** Bank category, reported amount (INR), and channel metadata recorded at complaint intake.
3. **Withdrawal-Related Event (`is_withdrawal_related == True`):** Only deduplicated records explicitly marked `is_withdrawal_related == True` (`35,900` events) are counted toward geographic withdrawal targets (`future_7d_withdrawal_count` and `high_activity`). The remaining `8,968` non-withdrawal complaints are retained exclusively as a separate lagged contextual feature (`non_withdrawal_complaint_count_30d`).
4. **Spatial Precision:** All forecast coordinates are explicitly tagged `coordinate_precision_level = "district_administrative_centroid"` and matched 1-to-1 with `data/geographic/reference/geographic_master_districts.csv` (`40` districts, `10` states). No fake street addresses or ATM coordinates are fabricated.

---

## 3. Automated Dataset Validation Audit Results (Phase 8)

Verified directly by `Cybercrime_Cash_Withdrawal_Forecasting/tests/test_dataset_and_leakage.py`:

| Artifact | Verified Rows | Verified Cols | Missing Cells | Exact Duplicates | Date / Cutoff Coverage |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `synthetic_india_cybercrime_withdrawals_2024_2025.csv` | 45,047 | 17 | 7,088 (documented realistic missingness) | 179 (documented injected duplicates) | `2024-01-01 00:13:12` to `2025-12-31 21:57:41` |
| `chicago_deceptive_practice_2023_2024.csv` | 34,182 | 22 | 9,815 | 0 | `2023-01-01T00:00:00` to `2024-12-31T23:11:00` |
| `data/interim/cleaned_events_all.csv` | 44,868 | 24 | 2,044 (intentional `Unknown`/imputed markers preserved) | 0 | `2024-01-01` to `2025-12-31` |
| `data/processed/processed_events_withdrawal.csv` | 35,900 | 24 | 1,642 | 0 | `2024-01-01` to `2025-12-31` |
| `data/processed/aggregated_district_weekly_panel.csv` | 3,880 | 66 | 0 | 0 | Weekly Sunday cutoffs (post-embargo) |
| `classification_train.csv` / `regression_train.csv` | 2,600 | 60 | 0 | 0 | `2024-02-04` to `2025-04-27` (65 weeks) |
| `classification_val.csv` / `regression_val.csv` | 680 | 60 | 0 | 0 | `2025-05-11` to `2025-08-31` (17 weeks) |
| `classification_test.csv` / `regression_test.csv` | 600 | 60 | 0 | 0 | `2025-09-14` to `2025-12-21` (15 weeks) |
| `geographic_master_districts.csv` | 40 | 22 | 0 | 0 | Static master reference (10 states) |

---

## 4. Target Variable Validity & Class Imbalance

- **Regression Target (`future_7d_withdrawal_count`):** Exact non-negative integer count of withdrawal events in `(reference_date, reference_date + 7d]`.
  - Train: `min=0`, `median=7.0`, `mean=8.5423`, `var=35.2279` (overdispersion `4.12`), `max=47`, `36` zero-count rows (`1.385%`).
  - Validation: `min=0`, `median=7.0`, `mean=8.2750`, `var=31.8521`, `max=42`, `11` zero-count rows (`1.618%`).
  - Test: `min=0`, `median=8.0`, `mean=9.4900`, `var=45.7695`, `max=45`, `6` zero-count rows (`1.000%`).
- **Classification Target (`high_activity`):** Binary indicator `1 if future_7d_withdrawal_count >= 13 else 0`, where `tau = 13` is the **training-only 80th percentile** (`threshold_fit_partition = "train_only"`).
  - Positive prevalence: Train `21.50%` (`559/2,600`), Validation `16.62%` (`113/680`), Test `25.17%` (`151/600`). Moderate class imbalance is handled explicitly using PR-AUC, F1, Precision@K/Recall@K, and validation-only threshold optimization (`0.42`).

## 5. Privacy & PII Verification

Automated column header audits across all raw, interim, processed, master geographic, and forecast CSV/JSON files confirmed **zero personal identifiable information (PII)**—no victim/suspect names, phone numbers, email addresses, Aadhaar/PAN IDs, bank account numbers, card numbers, or IP addresses exist anywhere in the project.
