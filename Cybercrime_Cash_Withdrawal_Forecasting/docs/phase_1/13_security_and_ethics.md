# 13. Security, Privacy & Ethical Considerations — SIH 2026 (SIH26184)

**Project Name:** Cybercrime Cash-Withdrawal Location Forecasting  
**Problem ID:** SIH26184  
**Phase:** Phase 1 — Problem Understanding & Research  
**Document Version:** 1.0  

---

## 1. Foundational Ethical Mandate

Predictive analytics in law enforcement and financial crime carries severe social, legal, and operational responsibilities. Two non-negotiable ethical principles govern every phase of SIH26184:

1. **No Individual Criminal Labeling:** The system **must NEVER** score, flag, or identify any individual person, account holder, merchant, or citizen as a criminal or suspect based on statistical predictions. All modeling operates strictly on **aggregated geographic units** (e.g., districts or cities).
2. **Analytical Lead, Never Legal Evidence:** A predicted high-activity geographic area **must ALWAYS be treated as an unverified analytical lead requiring independent human verification and lawful investigative corroboration**—never as standalone evidence of criminal activity, probable cause, or justification for coercive enforcement action.

These safeguards align with India's **Digital Personal Data Protection Act, 2023 (DPDP Act)** principles (purpose limitation, data minimization, storage limitation, security safeguards) and the **NIST AI Risk Management Framework (AI RMF 1.0)** pillars (Valid & Reliable, Safe, Secure & Resilient, Accountable & Transparent, Explainable & Interpretable, Privacy-Enhanced, Fair with Harmful Bias Managed).

---

## 2. Privacy & Data Protection Controls

### 2.1 Data Minimization
- Ingest **only** the minimal aggregated metadata fields required for spatiotemporal modeling: timestamps, standardized bank identifier/category, transaction amount, event/channel category, and coarse geographic unit.
- Never ingest free-text complaint narratives, victim demographics, contact details, or bank account credentials.

### 2.2 Personally Identifiable Information (PII) Protection
- **Pre-Ingestion Rejection Gate:** An automated validator inspects column names and sample cell values using pattern detectors (10-digit mobile numbers, email regex, 12-digit Aadhaar patterns, 10-character PAN patterns, 11–18 digit bank account/card numbers). Any file containing unredacted PII is **rejected prior to persistence**.
- **De-Identification:** If an institutional partner provides complaint IDs solely for deduplication, IDs are hashed with a keyed cryptographic salt during preprocessing and dropped prior to ML feature matrices.

### 2.3 Geographic Aggregation & Small-Cell Suppression
- Forecasts and maps operate at administrative district/city level (or coarse spatial grid cells only if verified withdrawal coordinates exist).
- Never plot victim home addresses or exact ATM terminals in shared/general dashboards.
- For fine-grained spatial exports, apply a minimum historical count threshold (e.g., suppress counts $< 3$ or roll up to parent district) to prevent indirect re-identification of individual victims or single incidents.

---

## 3. Application & Infrastructure Security Controls

### 3.1 Secure Dataset Upload
- Restrict uploads strictly to Investigator-excluded roles (Analyst and Administrator only).
- Enforce strict file-extension allowlists (`.csv`, `.parquet`), maximum file size limits, UTF-8/schema validation, CSV formula-injection sanitization (neutralizing leading `=`, `+`, `-`, `@` in string cells), and isolated staging storage prior to validation approval.

### 3.2 Role-Based Access Control (RBAC)
- Enforce authenticated access for all dashboard pages; zero unauthenticated public access.
- Passwords stored strictly as strong salted cryptographic hashes (`bcrypt`/`argon2`/`PBKDF2`)—never plaintext.
- Enforced server-side role checks (`Investigator`, `Intelligence Analyst`, `Administrator`) governing dataset uploads, model retraining, report exports, and user management.
- Automatic session inactivity timeouts and login rate-limiting/lockout controls for prototype hardening.

### 3.3 Immutable Audit Logging
- Record all security-relevant events in a dedicated append-only SQLite audit table (`audit_logs`):
  - Login attempts (success/failure), logouts, role changes.
  - Dataset uploads, PII rejection events, dataset deletions/purges.
  - Model training runs, threshold updates, forecast executions.
  - Intelligence report exports (who exported what region/window and when).
- Audit logs are viewable by Administrators and cannot be edited or truncated through the application UI.

### 3.4 Secure Storage & Data Retention Policies
- Raw datasets, SQLite databases, and serialized Joblib artifacts reside outside public static web directories with restrictive filesystem permissions (`0600`/`0700`) and are excluded from version control (`.gitignore`).
- For production deployment beyond the local SIH prototype, full-disk/volume encryption at rest and TLS 1.3 encryption in transit are required.
- **Retention Policy:** Implement configurable dataset TTL (e.g., 90 days for prototype uploads or institutional retention schedule), supporting scheduled purging of expired uploaded files while preserving anonymized audit summaries.

---

## 4. Algorithmic Fairness, Bias & Operational Risk Mitigation

### 4.1 Reporting Bias & Structural Skew
- Cybercrime complaint metadata reflects **reported** incidents, NOT true underlying crime prevalence.
- Urban, high-digital-literacy districts with accessible cyber police stations often exhibit higher reporting rates than rural districts—even if victimization occurs in both.
- **Feedback Loop Risk (Runaway Policing Bias):** If analysts concentrate attention solely on historically high-reporting districts, they may uncover even more reports there, reinforcing historical bias in future training cycles.
- **Mitigation:**
  - Clearly label all outputs as *"Forecasted Reported Activity"* rather than *"True Crime Volume."*
  - Monitor regional error and alert distribution across urban vs. non-urban tiers during Phase 5 evaluation.
  - Include momentum/change-over-baseline indicators so emerging lower-volume districts are not permanently overshadowed by large metros.

### 4.2 False-Positive & False-Negative Risk Analysis
- **False Positives (Flagging a quiet district as High Activity):** Causes wasted analyst review hours, alert fatigue, and—if misused—unjustified scrutiny of local businesses/branches.
  - *Control:* Tune operating thresholds for acceptable Precision@K; require corroboration with banking switch/lien telemetry before operational escalation.
- **False Negatives (Missing an emerging cash-out surge):** Delays inter-agency coordination while mule networks withdraw funds.
  - *Control:* Track Recall and Recall@K; supplement binary alerts with continuous regression counts and baseline-deviation indicators.

### 4.3 Model Uncertainty & Transparency
- Every forecast output must surface:
  1. Validation error context (MAE/RMSE band for comparable geographic units).
  2. Data-sparsity warnings when an area has fewer than a minimum number of historical active weeks.
  3. Local feature explanations (top SHAP/linear drivers) so human analysts can verify whether the prediction rests on sensible patterns or noisy artifacts.
  4. Explicit **Real Data vs. Synthetic Prototype** disclosure banners whenever synthetic test data is active.

### 4.4 Mandatory Human-in-the-Loop Governance
- Automated alerts never trigger automated bank account freezes, law-enforcement raids, or suspect lists.
- Every exported Actionable-Intelligence Report embeds a mandatory non-removable governance notice:
  > *"DISCLAIMER: Forecasts in this report are probabilistic statistical estimates derived from historical reported metadata. They do not represent verified cash-withdrawal locations or evidence of criminal conduct. All analytical leads require independent human review and lawful verification through authorized banking and investigative channels."*
