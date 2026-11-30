export type ChartCategory =
  | 'Univariate'
  | 'Bivariate'
  | 'Temporal'
  | 'Geographic'
  | 'Features & Targets';

export interface ChartItem {
  id: string;
  filename: string;
  title: string;
  category: ChartCategory;
  summary: string;
  verifiedFinding: string;
}

export const PHASE3_CHARTS: ChartItem[] = [
  {
    id: '01',
    filename: '01_univariate_amount_raw_vs_log.png',
    title: 'Reported Withdrawal Transaction Amount (Raw vs log1p)',
    category: 'Univariate',
    summary: 'Histograms and boxplots comparing heavy right-tailed INR amounts against log1p-transformed values.',
    verifiedFinding: 'log1p reduces skewness from 6.46 to 0.44 while retaining 100% of genuine high-value transactions up to ₹19.90L.',
  },
  {
    id: '02',
    filename: '02_missing_values_before_after.png',
    title: 'Missingness Profile Before vs After Event-Level Handling',
    category: 'Univariate',
    summary: 'Comparison of per-column missing rates across 44,868 deduplicated records before and after deterministic handling.',
    verifiedFinding: 'Essential keys have 0% missingness; transaction amounts (2.03%) and reported timestamps (2.53%) remain NaN/NaT for train-only imputation.',
  },
  {
    id: '03',
    filename: '03_categorical_distributions.png',
    title: 'Categorical Distributions (Event Category, Channel & Bank Sector)',
    category: 'Univariate',
    summary: 'Cleaned frequency breakdowns separating withdrawal-related incidents (80.01%) from non-withdrawal complaints.',
    verifiedFinding: 'ATM (15,121) and AePS/BC (9,111) lead channels; Public Sector (16,769) and Private Sector (13,257) dominate bank exposure.',
  },
  {
    id: '04',
    filename: '04_bivariate_amount_by_channel_and_bank_cat.png',
    title: 'Reported Amount by Withdrawal Channel and Bank Category',
    category: 'Bivariate',
    summary: 'Distribution of log1p reported amounts stratified across cash-out modalities and banking sectors.',
    verifiedFinding: 'Branch Counter (₹60,102 median) and Mule Cash-Out (₹56,099) are 6.6x–7.1x higher than AePS/BC (₹8,510).',
  },
  {
    id: '05',
    filename: '05_bivariate_bank_and_top_districts.png',
    title: 'Withdrawal Activity by Canonical Bank and Top 15 Districts',
    category: 'Bivariate',
    summary: 'Post-normalization frequencies across 11 canonical Indian banks and the highest-volume districts.',
    verifiedFinding: 'State Bank of India (8,323) and Bengaluru Urban (2,070) lead overall 2024–2025 reported withdrawal volume.',
  },
  {
    id: '06',
    filename: '06_bivariate_dow_and_hour_patterns.png',
    title: 'Day-of-Week and 24-Hour Diurnal Activity Patterns',
    category: 'Bivariate',
    summary: 'Weekly and hourly withdrawal rhythms engineered into cyclical and diurnal share features.',
    verifiedFinding: 'Weekends average 13.5% higher volume than weekdays; activity peaks at 11:00 (2,605) and troughs at 02:00 (338).',
  },
  {
    id: '07',
    filename: '07_temporal_weekly_trend_with_splits.png',
    title: 'Weekly Withdrawal Trend with Chronological Splits & Embargo Gaps',
    category: 'Temporal',
    summary: 'Total 40-district weekly volume overlaid with Train, 7-day Embargo 1, Validation, 7-day Embargo 2, and Locked Test regions.',
    verifiedFinding: 'Exact 7-day embargo gaps (2025-05-04 and 2025-09-07 dropped) prevent all boundary feature-to-target overlap.',
  },
  {
    id: '08',
    filename: '08_temporal_monthly_volume_and_median_amount.png',
    title: 'Monthly Withdrawal Volume & Median Reported Transaction Amount',
    category: 'Temporal',
    summary: '24-month dual-axis series contrasting incident count seasonality with stable monthly median ticket size.',
    verifiedFinding: 'Volume peaks in October 2025 (1,908) vs April 2024 low (1,241), while monthly median stays within ₹17.5k–₹19.8k.',
  },
  {
    id: '09',
    filename: '09_geographic_state_and_pareto_concentration.png',
    title: 'State-Level Volume & District Pareto Concentration Curve',
    category: 'Geographic',
    summary: 'State totals across 10 states paired with cumulative district concentration across all 40 districts.',
    verifiedFinding: 'Top 10 districts capture 41.60% of all withdrawals; top 20 capture 69.10%.',
  },
  {
    id: '10',
    filename: '10_geographic_district_centroid_activity_map.png',
    title: 'District Administrative Centroid Activity Footprint',
    category: 'Geographic',
    summary: 'Spatial footprint plotted strictly at verified district administrative centroids within India bounds.',
    verifiedFinding: 'All 40 districts lie cleanly within [6°–38°N, 68°–98°E]; zero fabricated street or ATM coordinates.',
  },
  {
    id: '11',
    filename: '11_correlation_matrix_train_features.png',
    title: 'Pearson Correlation Matrix of Key Engineered Features (Train Only)',
    category: 'Features & Targets',
    summary: 'Training-partition correlation heatmap across top temporal, geographic, banking, and target columns.',
    verifiedFinding: 'expanding_area_mean_7d (r = 0.653) and count_prev_30d (r = 0.621) lead linear correlation with next-7-day counts.',
  },
  {
    id: '12',
    filename: '12_feature_selection_mi_and_fscores_train.png',
    title: 'Train-Only Mutual Information Feature Rankings',
    category: 'Features & Targets',
    summary: 'Top 15 predictors ranked separately for Classification (high_activity) and Regression (future_7d_withdrawal_count).',
    verifiedFinding: 'Non-linear spatial centroids and causal historical intensity features dominate Mutual Information on Train (2,600 rows).',
  },
  {
    id: '13',
    filename: '13_target_distributions_across_splits.png',
    title: 'Supervised Target Distributions Across Train, Validation & Test',
    category: 'Features & Targets',
    summary: 'Class balance under frozen train-only threshold τ = 13 and count density with Var/Mean = 4.21 overdispersion.',
    verifiedFinding: 'Positive class prevalence shifts naturally from 21.50% (Train) to 16.62% (Summer Val) and 25.17% (Q4 Test).',
  },
];

export interface PhaseRoadmapItem {
  phase: string;
  title: string;
  status: 'Completed' | 'Next Phase' | 'Planned';
  deliverables: string;
}

export const ROADMAP_ITEMS: PhaseRoadmapItem[] = [
  {
    phase: 'Phase 1',
    title: 'Problem Understanding, Research & System Architecture',
    status: 'Completed',
    deliverables: '15 specification docs, literature review, source catalog, 2 Mermaid architecture diagrams',
  },
  {
    phase: 'Phase 2',
    title: 'Dataset Collection, Inspection & Feasibility Audit',
    status: 'Completed',
    deliverables: '10 audit docs, 6 inspection scripts, real Chicago reference & documented synthetic Indian prototype, 11 charts',
  },
  {
    phase: 'Phase 3',
    title: 'Data Preprocessing, Point-in-Time Feature Engineering & EDA',
    status: 'Completed',
    deliverables: '14 preprocessing scripts, 13 docs, isolated train/val/test CSVs, 3 joblib pipelines, 12/12 validation gate, 13 charts',
  },
  {
    phase: 'Phase 4',
    title: 'Naive Baselines & Supervised Model Development',
    status: 'Next Phase',
    deliverables: 'Chronological baselines, Logistic/Tree/RF/XGBoost classifiers, Linear/Poisson/RF/XGBoost regressors',
  },
  {
    phase: 'Phase 5',
    title: 'Evaluation, Tuning, Probability Calibration & SHAP Explainability',
    status: 'Planned',
    deliverables: 'Expanding-window CV, PR-AUC / Top-K Capture / Poisson Deviance benchmarks, SHAP attributions',
  },
  {
    phase: 'Phase 6',
    title: 'Geographic Forecasting Engine & Inference Pipeline',
    status: 'Planned',
    deliverables: 'Decoupled inference pipeline fusing classification probabilities and regression count forecasts',
  },
  {
    phase: 'Phase 7',
    title: 'Interactive Role-Gated Dashboard & Intelligence Briefings',
    status: 'Planned',
    deliverables: 'Observed vs predicted geospatial dashboard, uncertainty layers, actionable-intelligence report export',
  },
  {
    phase: 'Phase 8',
    title: 'Integration Testing, Security/Ethical Audit & Deployment Readiness',
    status: 'Planned',
    deliverables: 'End-to-end verification, RBAC/DPDP audit checks, final SIH 2026 submission package',
  },
];

export interface DeliverableEntry {
  phase: 'Phase 1' | 'Phase 2' | 'Phase 3';
  category: string;
  path: string;
  description: string;
}

export const DELIVERABLE_CATALOG: DeliverableEntry[] = [
  { phase: 'Phase 1', category: 'Documentation', path: 'docs/phase_1/01_problem_understanding.md – 14_success_criteria.md', description: '14 core specification reports + consolidated Phase 1 completion report.' },
  { phase: 'Phase 1', category: 'Research & Diagrams', path: 'research/phase_1/ & diagrams/phase_1/', description: 'Literature review, verified URLs/DOIs, dataset source research, and Mermaid system/ML workflow diagrams.' },
  { phase: 'Phase 2', category: 'Documentation', path: 'docs/phase_2/01_dataset_source_research.md – 10_phase_2_completion_report.md', description: '10 dataset research, quality, geographic, temporal, target feasibility, and privacy audit reports.' },
  { phase: 'Phase 2', category: 'Raw Data (Read-Only)', path: 'data/raw/synthetic/synthetic_india_cybercrime_withdrawals_2024_2025.csv', description: '45,047 × 17 documented synthetic Indian prototype dataset (SHA-256 verified untouched).' },
  { phase: 'Phase 2', category: 'Raw Reference (Read-Only)', path: 'data/raw/real/chicago_deceptive_practice_2023_2024.csv', description: '34,182 × 22 real Chicago Open Data financial-fraud reference dataset.' },
  { phase: 'Phase 3', category: 'Preprocessing Modules', path: 'src/preprocessing/ (14 Python modules)', description: 'Modular cleaning, missingness, duplicate, outlier, encoding, scaling, temporal, transaction, geographic, target, selection & validation scripts.' },
  { phase: 'Phase 3', category: 'Processed Splits', path: 'data/processed/classification_{train,val,test}.csv & regression_{train,val,test}.csv', description: 'Isolated 2,600 / 680 / 600 chronological splits with 7-day embargo gaps and zero cross-target leakage.' },
  { phase: 'Phase 3', category: 'Serialized Pipelines', path: 'data/processed/preprocessing_pipelines.joblib', description: 'Train-fitted linear_standard, linear_minmax, and tree_unscaled Scikit-learn ColumnTransformers (0 NaNs).' },
  { phase: 'Phase 3', category: 'Metadata Contracts', path: 'data/processed/feature_metadata.json & target_metadata.json', description: 'Authoritative 58-feature registry, 49-feature compact linear set, and frozen τ_train = 13 threshold metadata.' },
  { phase: 'Phase 3', category: 'Notebook & Docs', path: 'notebooks/phase_3/eda_and_preprocessing.ipynb & docs/phase_3/ (13 reports)', description: 'Reproducible Phase 3 Jupyter notebook and 13 technical audit/EDA reports.' },
];
