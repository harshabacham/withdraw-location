# 01. Problem Understanding — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Executive Summary

Financial cybercrime operations frequently begin with remote digital deception (e.g., phishing, UPI/card fraud, fake investment apps, or impersonation scams) and conclude with **monetization**—often through physical cash withdrawals (ATMs, bank branches, Banking Correspondents/AePS outlets, or mule-account cash-outs). While the initial fraud may occur digitally across state or national borders, physical cash withdrawal introduces a **geographic and temporal footprint**.

**Problem Statement (SIH26184):**  
*Estimate likely geographic withdrawal clusters from cybercrime complaint metadata such as time, amount, bank and geography.*

This document establishes a clear, technically sound, and legally responsible definition of the problem, distinguishes different types of location metadata, identifies real-world constraints, and sets strict boundaries on what the proposed system will—and must not—claim to achieve.

---

## 2. Detailed Problem Analysis

### 2.1 What Cybercrime-Related Cash-Withdrawal Location Forecasting Means

Cybercrime cash-withdrawal location forecasting is the analytical process of using **historical, structured cybercrime complaint metadata** (timestamps, transaction amounts, banking institutions, and coarse geographic attributes) to **estimate future geographic concentrations of reported cash-withdrawal activity** over a defined upcoming time window (e.g., the next 7 days).

In statistical and machine learning terms, forecasting here means:
1. **Risk Classification:** Estimating the probability that a given geographic unit (such as a district or city) will experience *elevated ("high")* reported withdrawal-related activity during a future time horizon.
2. **Volume/Count Regression:** Estimating the *expected count* of reported withdrawal-related events in that geographic unit during the same future time horizon.

Crucially, forecasting operates at the **aggregated geographic-area level supported by the dataset**, NOT at the level of an individual suspect, victim, or unverified street address.

### 2.2 Why Predicting Geographic Activity Patterns Is Useful

Law enforcement agencies, cybercrime coordination units (such as state cyber cells operating alongside I4C/1930 workflows), and banking fraud-risk teams operate under finite staffing, surveillance, and inter-agency coordination budgets. Forecasting geographic patterns supports:

- **Proactive Resource Allocation:** Prioritizing analytical review, banking liaison outreach, and investigative awareness toward districts or cities projected to see a near-term spike in reported cash-out activity.
- **Early Detection of Emerging Corridors:** Identifying geographic shifts when organized mule-account rings relocate cash-out operations from one district to another.
- **Bank–Law Enforcement Coordination:** Highlighting combinations of specific geographic regions and banking networks showing rising reported activity so authorized banking fraud teams can review internal controls.
- **Structured Intelligence Reporting:** Translating raw complaint logs into transparent, evidence-backed briefings with clear uncertainty indicators for senior decision-makers.

### 2.3 Challenges Investigators and Intelligence Analysts Currently Face

1. **Reactive Case-by-Case Investigation:** Complaints are typically processed sequentially after funds have already been layered and withdrawn. By the time an investigator manually connects similar incidents, cash-out operations may have shifted.
2. **High Complaint Volume and Fragmented Metadata:** Cybercrime portals receive thousands of complaints with inconsistent spellings of districts/cities, missing fields, delayed reporting, and multi-hop money trails.
3. **Cross-Jurisdictional Disconnect:** A victim may reside in State A, initiate a transfer to a mule account registered in State B, and the cash may be withdrawn in District C of State B or State C.
4. **Lack of Quantitative Prioritization:** Without systematic spatiotemporal modeling, analysts rely heavily on ad-hoc spreadsheets or intuition to decide which geographic areas warrant immediate attention.
5. **Opacity of Black-Box Tools:** Even when analytics tools exist, unexplainable risk scores cannot be defended in institutional briefings or operational reviews.

### 2.4 How Historical Cybercrime Complaint Metadata Helps Identify Geographic and Temporal Patterns

Historical complaint metadata—even without sensitive personally identifiable information (PII)—contains recurring operational signals:

- **Temporal Regularity:** Fraud rings and mule-network operators often exhibit repeatable rhythms (e.g., weekday vs. weekend cash-out surges, end-of-month salary-cycle spikes, specific hours of operation, and short-term burst persistence where high activity in week $t$ increases the probability of continued activity in week $t+1$).
- **Spatial Persistence and Spillover:** Cash-out hubs often persist in specific districts or urban clusters due to local mule-recruitment networks, ATM/AePS density, or transit connectivity, while occasionally shifting to adjacent areas.
- **Transaction Amount Signatures:** Certain fraud typologies involve structured withdrawal amounts (e.g., splitting amounts below daily ATM limits or specific reporting thresholds).
- **Banking Channel Patterns:** Temporary concentrations of complaints linked to specific bank categories or institutions within a geographic area can reflect compromised merchant terminals, targeted mule-account onboarding, or specific payment-rail abuse.

### 2.5 How Supervised Machine Learning Helps Forecast Future Activity

Supervised machine learning models learn explicit, quantifiable mappings $f(X_t) \rightarrow Y_{t+\Delta}$ from historical labeled examples:

- **Inputs ($X_t$):** Aggregated historical features observed strictly up to a cut-off date $t$ (rolling event counts, lagged volumes, temporal calendar indicators, amount distributions, bank concentration metrics, and historical geographic activity profiles).
- **Targets ($Y_{t+\Delta}$):** Observed outcomes during the strictly subsequent window $(t, t+\Delta]$, such as whether area $g$ exceeds a high-activity threshold (`high_activity` $\in \{0, 1\}$) and the exact count of reported events (`future_7d_withdrawal_count` $\in \mathbb{Z}_{\ge 0}$).

Unlike static descriptive heatmaps (which only show where events happened in the past) or unsupervised clustering (which groups existing records without predicting future outcomes), supervised classification and regression can:
- Combine multiple heterogeneous signals (time, amount, bank, geography) simultaneously.
- Capture non-linear interactions and short-term momentum.
- Be rigorously benchmarked against simple historical baselines on out-of-time test periods.
- Output calibrated probabilities, count estimates, and feature-level explanations.

### 2.6 Limitations of Using Complaint Metadata

Any responsible intelligence system must explicitly recognize the structural limits of complaint metadata:

1. **Under-Reporting and Reporting Bias:** Not all victims report cybercrime; reporting rates vary significantly by urban vs. rural awareness, digital literacy, loss amount, and police station accessibility. Forecasted hotspots reflect *reported* activity, not necessarily total *actual* crime.
2. **Reporting Delay (Lag):** A victim may file a complaint days or weeks after the fraudulent transaction or cash withdrawal occurred.
3. **Not Every Complaint Involves Cash Withdrawal:** Many cybercrime complaints involve pure digital laundering (crypto, gift cards, merchant wallets, overseas transfers) or non-financial cybercrimes. Records must be filtered or explicitly tagged before treating them as withdrawal-related events.
4. **Geographic Ambiguity:** Raw complaint forms often capture where the *victim* filed the report rather than where funds were *withdrawn*.
5. **Concept Drift & Adversarial Adaptation:** Organized fraudsters intentionally change banks, withdrawal amounts, and geographic areas once law enforcement increases scrutiny.
6. **Sparse Counts in Small Geographies:** Many districts or cities have zero or very few reported events in a given 7-day window, creating severe class imbalance and high variance.
7. **Incomplete / Noisy Fields:** Missing bank identifiers, typographical errors in city/district names, and unstandardized timestamps degrade feature quality unless validated and cleaned.

---

## 3. Critical Distinction Between Location Types

A foundational design rule of SIH26184 is to **never conflate different geographic fields**. Four distinct location concepts exist in cybercrime and financial fraud records:

| Location Type | Definition | Typical Data Source | Relationship to Cash-Out Forecasting |
| :--- | :--- | :--- | :--- |
| **1. Cybercrime Complaint Location** | The geographic location where the victim resides or filed the complaint (e.g., complainant's city/district or police station jurisdiction). | National Cybercrime Reporting Portal (NCRP) intake form, local FIR records. | **NOT** a withdrawal location. Often remote from where perpetrators withdraw cash. Useful only as contextual/victim-origin metadata unless explicitly linked. |
| **2. Reported Transaction Location** | The location associated with the digital financial transfer or merchant/branch metadata reported by the victim or initial bank log (e.g., home branch of beneficiary account, POS terminal city, or IP geolocation). | Victim complaint details, preliminary bank transaction statements, IFSC branch mapping. | May differ from actual physical cash-out (e.g., a mule account opened in District A may be used at an ATM in District B, or funds may pass through multiple layers). |
| **3. Reported Cash-Withdrawal Location** | The geographic area (district/city/grid) indicated in complaint follow-ups or bank-assisted metadata as the place where a cash withdrawal (ATM, branch counter, AePS/BC) was *reported* to have occurred. | Enriched complaint metadata, bank dispute logs, preliminary freeze/lien responses. | **Primary target proxy** when available in the dataset—subject to verification caveats and reporting delays. |
| **4. Verified Cash-Withdrawal Location** | A physical cash-withdrawal location confirmed through official bank switch logs (NPCI/NFS), ATM terminal IDs, CCTV corroboration, and formal law-enforcement investigation. | Formal banking forensic disclosures, police charge sheets, verified investigative records. | **Gold-standard ground truth**, rarely available in public or preliminary complaint datasets. Never claim unverified metadata represents verified locations. |

### Operational Precision Rule
- The system **must strictly match its forecast granularity to the geographic precision actually present in the dataset**.
- If the dataset contains only **district-level** reported withdrawal metadata, the system shall output **district-level** forecasts only. It must **never** claim ATM-level, street-level, or building-level prediction.
- If a dataset only contains **complaint location** and lacks withdrawal location fields, that semantic gap must be explicitly flagged during dataset validation and reflected in every chart, map, and report label.

---

## 4. Scope Boundaries: What the System SHOULD Achieve vs. MUST NOT Claim

### 4.1 What the Proposed System Should Achieve
1. **Schema-Validated Ingestion:** Validate uploaded or selected complaint metadata datasets, checking column presence, date integrity, geographic granularity, and PII exclusion.
2. **Leakage-Free Supervised Feature Engineering:** Transform historical complaint records into structured geographic-temporal panel datasets (e.g., `(geo_unit, forecast_reference_date)`) with lagged temporal, transaction, banking, and geographic features.
3. **Dual Supervised Forecasting Core:** Train, tune, and evaluate supervised **classification** models (`high_activity`) and **regression** models (`future_7d_withdrawal_count`) using strict chronological validation.
4. **Honest Baseline Comparison:** Benchmark all ML models against transparent naive baselines (historical average, previous-period count, rolling moving average).
5. **Explainable Geographic Risk Ranking:** Combine classification probabilities and regression count estimates into ranked geographic area forecasts, accompanied by feature-importance/SHAP explanations and uncertainty bounds.
6. **Interactive Geographic Dashboard & Actionable Reports:** Present historical observations separately from model forecasts on geographic maps and generate structured, limitation-aware intelligence reports for authorized users.

### 4.2 What the System Must NOT Claim to Achieve
1. **No Individual Suspect Identification:** The system must never predict, score, or label any individual person, account holder, or citizen as a criminal or suspect.
2. **No ATM- or Street-Level Precision Without Supporting Data:** Do not claim exact ATM terminal or street-corner prediction if the input data is district- or city-level.
3. **No Guarantee of Future Events:** Predicted probabilities and expected counts are statistical estimates with uncertainty—not deterministic guarantees that a withdrawal will occur.
4. **No Legal or Evidentiary Standing:** Model outputs are analytical leads for human review and resource planning; they are never legal proof or probable cause by themselves.
5. **No Claim That All Complaints Are Cash Withdrawals:** Never treat generic cybercrime complaint totals as confirmed cash withdrawals without explicit event-type filtering and documentation.
6. **No Synthetic-as-Real Misrepresentation:** If synthetic data is used in Phase 2–7 for software prototyping due to privacy restrictions on real law-enforcement data, synthetic evaluation metrics must be clearly labeled as prototype validation only—never presented as real-world operational accuracy.

---

## 5. Documented Phase 1 Assumptions

| Assumption ID | Assumption Description | Verification Needed In |
| :--- | :--- | :--- |
| **A-01** | Authorized operational datasets (or partner-provided hackathon datasets) will contain event timestamps, transaction amounts, bank identifiers/categories, and at least district- or city-level geographic metadata. | Phase 2 (Dataset Acquisition & Inspection) |
| **A-02** | Complaint records will include an event/channel indicator (or filterable category) allowing separation of withdrawal-related financial fraud events from non-withdrawal cybercrimes. | Phase 2 (Dataset Inspection) |
| **A-03** | Publicly downloadable Indian datasets with real individual-level cybercrime cash-withdrawal locations are unlikely to exist due to legal privacy and investigative confidentiality; therefore, a documented synthetic prototype dataset may be required for pipeline development alongside authorized institutional data schemas. | Phase 2 (Data Strategy) |
| **A-04** | Historical activity exhibits sufficient temporal autocorrelation and geographic persistence over 7-day horizons that supervised ML models can be meaningfully evaluated against simple historical baselines. | Phase 4–5 (Modeling & Evaluation) |
| **A-05** | End users (Investigators and Intelligence Analysts) will treat model forecasts as decision-support leads requiring human verification and corroboration with banking/forensic channels. | Phase 7–8 (Dashboard & Governance) |
