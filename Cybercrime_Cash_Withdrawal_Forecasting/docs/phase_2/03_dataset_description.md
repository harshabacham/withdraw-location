# 03. Dataset Structure & Description — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 2 — Dataset Collection & Understanding  

---

## 1. Overview of Inspected Datasets

Both collected datasets were inspected in read-only mode using `src/data/inspect_dataset.py` and `src/data/dataset_profile.py` (Python 3.11.2, Pandas 3.1.1, NumPy 2.4.6). Full machine-readable JSON profiles are preserved in `outputs/phase_2/dataset_profiles/`.

| Property | Dataset 1: Real Public Reference (Chicago) | Dataset 2: Synthetic Indian Prototype |
| :--- | :--- | :--- |
| **File Path** | `data/raw/real/chicago_deceptive_practice_2023_2024.csv` | `data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv` |
| **Provenance Type** | Real Open Government Data (`is_synthetic = False`) | Synthetic Prototype Data (`is_synthetic = True`) |
| **Format / Encoding** | CSV / `utf-8` | CSV / `utf-8` |
| **File Size** | 10,270,920 bytes (~9.79 MB) | ~7.4 MB |
| **In-Memory Footprint** | `23.156 MB` | `38.4994 MB` |
| **Dimensions (Rows × Cols)** | **`34,182` rows × `22` columns** | **`45,047` rows × `17` columns** |
| **Exact Duplicate Rows** | `0` (`0.00%`) | `179` (`0.3974%`) |
| **Primary Date Range** | `2023-01-01 00:00:00` to `2024-12-31 23:11:00` (730 days) | `2024-01-01 00:13:12` to `2025-12-31 21:57:41` (730 days) |
| **Geographic Scope** | 24 Chicago Police Districts, 78 Community Areas | 10 Indian States, 40 Districts (80 raw string variants pre-cleaning), 37 Cities |
| **Amount & Bank Fields** | Not present | Present (`transaction_amount`, `bank_name`, `bank_category`) |

---

## 2. Dataset 1 Structural Summary: Real Chicago Deceptive Practice (2023–2024)

- **Columns (22):** `id`, `case_number`, `date`, `block`, `iucr`, `primary_type`, `description`, `location_description`, `arrest`, `domestic`, `beat`, `district`, `ward`, `community_area`, `fbi_code`, `x_coordinate`, `y_coordinate`, `year`, `updated_on`, `latitude`, `longitude`, `location`.
- **Key Structural Observations:**
  - Every row has `primary_type == "DECEPTIVE PRACTICE"` across `37` fine-grained `description` subcategories—led by `FINANCIAL IDENTITY THEFT OVER $ 300` (`7,978`), `CREDIT CARD FRAUD` (`5,271`), `FRAUD OR CONFIDENCE GAME` (`5,016`), `ILLEGAL USE CASH CARD` (`2,709`), and `FORGERY` (`2,624`).
  - `location_description` has `96` distinct categories and `2,729` missing values (`7.98%`). Top values are `APARTMENT` (`8,827`) and `RESIDENCE` (`8,409`), while `ATM`/`BANK`/`CURRENCY EXCHANGE` rows total **`1,571` (`4.60%`)**.
  - `latitude` ranges from `41.5798` (Q1 `41.7929`) to `42.0225`; `longitude` ranges from `-87.8354` (min below Q1) to `-87.5245`—100% of non-null coordinates (`32,766` rows; `95.86%`) lie cleanly inside Chicago's valid bounds.
  - Safe head/tail/random-sample previews are recorded in `outputs/phase_2/dataset_profiles/real_chicago_deceptive_practice_2023_2024_profile.json` (no personal PII exists in Chicago's anonymized open dataset).

---

## 3. Dataset 2 Structural Summary: Synthetic Indian Cybercrime Cash-Withdrawal Prototype (2024–2025)

### 3.1 Transparent Synthetic Generation Documentation (Section 5 Compliance)
- **Why Necessary:** Verified unavailability of public, event-level Indian cybercrime cash-withdrawal logs (I4C/NCRP 1930 and bank ATM switch logs are legally restricted).
- **Generator Script & Seed:** `src/data/generate_synthetic_prototype.py`, fixed random seed `20260218` for 100% reproducibility.
- **Columns Generated (17):**
  - Identifiers/Provenance: `record_ref_id`, `is_synthetic_record`
  - Temporal: `event_timestamp`, `complaint_reported_timestamp`
  - Geographic: `state`, `district`, `city`, `geo_latitude`, `geo_longitude`, `location_type`
  - Event/Channel: `event_category`, `is_withdrawal_related`, `withdrawal_channel`, `fraud_typology`
  - Banking & Financial: `bank_name`, `bank_category`, `transaction_amount`
- **Distributions & Simulation Assumptions:**
  - **Geographic Simulation:** 40 real Indian districts spanning 10 states (Maharashtra, Karnataka, Telangana, Uttar Pradesh, Delhi, Haryana, Rajasthan, Jharkhand, Tamil Nadu, West Bengal) assigned heterogeneous baseline daily Poisson intensities (`0.45` to `2.55` events/day) and **coarse district administrative centroids only** (`geo_latitude`, `geo_longitude`—never ATM street locations).
  - **Temporal Process:** Non-homogeneous Poisson daily counts modulated by (a) district-specific AR(1) latent intensity ($\phi = 0.78, \sigma = 0.24$) creating realistic temporal persistence without determinism, (b) 2–3 random localized 10–21 day operational surge waves per district, (c) mild calendar multipliers (+14% weekend, +10% month-end/start salary window, +12% festive/fiscal months Mar/Oct/Nov, +12% gentle 2-year reporting drift), and (d) realistic diurnal hour weights peaking late morning–evening. Reporting lag is exponentially distributed (mean 18 hours, clipped `[0.25h, 240h]`).
  - **Event Mix (Non-Withdrawal Realism):** `80.01%` (`36,044` rows) are cash-withdrawal-related (`ATM Cash Withdrawal`: `15,183`; `AePS / BC Cash-Out`: `9,147`; `Mule Account Cash-Out`: `7,647`; `Branch Cash Withdrawal`: `4,067`), while `19.99%` (`9,003` rows) are **non-withdrawal cybercrime complaints** (`UPI Digital Transfer (Non-Cash)`: `5,861`; `Phishing Attempt (No Withdrawal)`: `3,142`) so Phase 3 must explicitly filter withdrawal-relevant events.
  - **Transaction Amounts:** Right-skewed log-normal INR amounts conditioned loosely on channel (positive values: min `₹674.80`, median `₹20,075.61`, mean `₹41,638.66`, P99 `₹3,08,171.71`, max `₹25,72,386.55`; zero amount for `Phishing Attempt (No Withdrawal)`).
  - **Banking Categories:** 11 standardized Indian banks across 4 RBI categories (`Public Sector`, `Private Sector`, `Payment Bank`, `Cooperative/RRB`) with mild district-level preference variation.
  - **Target Variables NOT Pre-Generated:** Neither `high_activity` nor `future_7d_withdrawal_count` exists in the raw CSV; both will be derived chronologically in Phase 3 strictly from future observed counts without leakage.
  - **Documented Imperfections Preserved Raw:** Realistic low-rate missing values, casing/whitespace variants (`80` raw district strings vs `40` canonical; `22` raw bank strings vs `11` canonical), `14` negative amount typos, `12` inverted timestamp typos, and `179` (`0.40%`) exact duplicate rows simulating re-uploaded portal batches—left completely untouched in `data/raw/synthetic/`.

### 3.2 Safe Sample Preview (Synthetic Prototype — 5 Redaction-Checked Rows)

| `record_ref_id` | `event_timestamp` | `state` | `district` | `location_type` | `event_category` | `is_withdrawal_related` | `bank_category` | `transaction_amount` | `is_synthetic_record` |
| :--- | :--- | :--- | :--- | :--- | :--- | :-: | :--- | ---: | :-: |
| `SYN-112202` | `2024-01-01 00:13:12` | Uttar Pradesh | Gautam Buddha Nagar | `synthetic_reported_withdrawal_location` | ATM Cash Withdrawal | `True` | Public Sector | `12,485.10` | `True` |
| `SYN-137574` | `2024-01-01 00:46:29` | Tamil Nadu | Chennai | `synthetic_reported_withdrawal_location` | ATM Cash Withdrawal | `True` | Private Sector | `24,910.45` | `True` |
| `SYN-100001` | `2024-01-01 01:02:18` | Maharashtra | Mumbai Suburban | `synthetic_complaint_location` | UPI Digital Transfer (Non-Cash) | `False` | Private Sector | `31,200.00` | `True` |
| `SYN-118012` | `2024-01-01 02:14:05` | Delhi | South Delhi | `synthetic_reported_transaction_location` | Mule Account Cash-Out | `True` | Public Sector | `68,450.20` | `True` |
| `SYN-108914` | `2024-01-01 03:27:51` | Telangana | Hyderabad | `synthetic_reported_withdrawal_location` | AePS / BC Cash-Out | `True` | Payment Bank | `7,820.00` | `True` |

*(Exact programmatic head/tail/random 5-row JSON previews are preserved verbatim in `outputs/phase_2/dataset_profiles/synthetic_india_cybercrime_2024_2025_profile.json`.)*

---

## 4. Initial Exploratory Visualizations Produced

Eleven clearly provenance-labeled visualizations were generated into `outputs/phase_2/visualizations/` via `src/data/generate_phase2_visuals.py`:
- **Synthetic Prototype Charts (01–08):** Weekly records over time (all vs. withdrawal-only), records by state, top 15 districts, log10 transaction amount distribution, records by bank, records by event category, missing values by column, and 40-district centroid coverage scatter plot.
- **Real Chicago Reference Charts (09–11):** Weekly deceptive-practice trend (2023–2024), top 12 police districts & top 10 location descriptions (visually proving dominance of `APARTMENT`/`RESIDENCE` over `BANK`/`ATM`), and missing values by column.
