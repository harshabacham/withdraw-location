export interface CleaningOperation {
  step: string;
  original_issue: string;
  cleaning_method: string;
  affected_records: number;
  reason: string;
  details?: Record<string, unknown>;
}

export interface CleaningAudit {
  rows_input: number;
  columns_input: number;
  rows_output: number;
  columns_output: number;
  operations: CleaningOperation[];
}

export interface DuplicateAudit {
  rows_before: number;
  rows_after: number;
  rows_removed: number;
  exact_duplicate_extra_rows: number;
  exact_duplicate_involved_rows: number;
  record_ref_id_duplicate_rows: number;
  record_ref_id_conflicting_non_exact: number;
  same_day_district_amount_coincidences_retained: number;
  policy_applied: string;
}

export interface MissingColStat {
  missing_count: number;
  missing_pct: number;
}

export interface MissingAudit {
  before: {
    total_rows: number;
    rows_with_any_missing: number;
    rows_complete: number;
    per_column: Record<string, MissingColStat>;
    top_missing_patterns: Record<string, number>;
  };
  after: {
    total_rows: number;
    rows_with_any_missing: number;
    rows_complete: number;
    per_column: Record<string, MissingColStat>;
    top_missing_patterns: Record<string, number>;
  };
  decisions: Array<{
    column: string;
    method: string;
    affected_rows: number;
    reason: string;
  }>;
}

export interface OutlierFeatureStat {
  feature: string;
  count: number;
  min: number;
  q1: number;
  median: number;
  mean: number;
  q3: number;
  p99: number;
  max: number;
  skewness: number;
  iqr_upper_fence: number;
  iqr_above_count: number;
  iqr_above_pct: number;
  zscore_gt3_count: number;
  zscore_gt3_pct: number;
  log1p_diagnostics?: {
    log1p_skewness: number;
    log1p_zscore_gt3_count: number;
    log1p_zscore_gt3_pct: number;
  };
  possible_causes: string;
  recommendation: string;
}

export interface OutlierAudit {
  outlier_policy: string;
  features: OutlierFeatureStat[];
}

export interface EncodingAudit {
  fit_partition: string;
  onehot_columns: string[];
  onehot_output_features: string[];
  onehot_shapes: { train: number[]; val: number[]; test: number[] };
  frequency_columns: string[];
  frequency_output_features: string[];
  frequency_shapes: { train: number[]; val: number[]; test: number[] };
  unseen_category_check: Record<string, { val_unseen: string[]; test_unseen: string[] }>;
}

export interface ScalingPipelineStat {
  output_feature_count: number;
  train_shape: number[];
  val_shape: number[];
  test_shape: number[];
  nan_count_train: number;
  nan_count_val: number;
  nan_count_test: number;
  train_numeric_mean_range: [number, number];
  train_numeric_std_range: [number, number];
  val_numeric_min_max: [number, number];
}

export interface ScalingAudit {
  fit_partition: string;
  numeric_columns_count: number;
  pipelines: Record<string, ScalingPipelineStat>;
}

export interface FeatureScoreRow {
  feature: string;
  variance: number;
  pearson_cls: number;
  pearson_reg: number;
  spearman_reg: number;
  mi_cls: number;
  mi_reg: number;
  f_score_cls: number;
  f_score_reg: number;
  in_selectkbest_cls_top20: boolean;
  in_selectkbest_reg_top20: boolean;
}

export interface MulticollinearityPair {
  feature_1: string;
  feature_2: string;
  abs_pearson_r: number;
}

export interface FeatureSelectionReport {
  fit_partition: string;
  train_rows_used: number;
  total_numeric_evaluated: number;
  categorical_candidates: string[];
  low_variance_dropped: string[];
  exact_redundant_dropped: string[];
  high_multicollinearity_pairs_gt_085: MulticollinearityPair[];
  top_15_classification_by_mi: FeatureScoreRow[];
  top_15_regression_by_mi: FeatureScoreRow[];
  full_feature_scores: FeatureScoreRow[];
  selected_feature_sets: {
    classification: {
      full_tree_numeric: string[];
      compact_linear_numeric: string[];
      categorical: string[];
    };
    regression: {
      full_tree_numeric: string[];
      compact_linear_numeric: string[];
      categorical: string[];
    };
  };
}

export interface SplitSummary {
  rows: number;
  unique_reference_dates: number;
  date_start: string;
  date_end: string;
  target_window_end_max: string;
  high_activity_counts: Record<string, number>;
  high_activity_positive_pct: number;
  regression_target_stats: {
    min: number;
    median: number;
    mean: number;
    variance: number;
    overdispersion_var_over_mean: number;
    max: number;
    zero_count_rows: number;
    zero_count_pct: number;
  };
}

export interface TargetMetadata {
  forecast_horizon_days: number;
  geographic_unit: string;
  event_inclusion_criteria: string;
  classification_target: {
    name: string;
    definition: string;
    threshold_tau_train: number;
    threshold_quantile_used: number;
    threshold_fit_partition: string;
    alternative_q85_train_threshold_ref: number;
  };
  regression_target: {
    name: string;
    definition: string;
    domain: string;
  };
  embargo_policy: {
    embargo_days: number;
    embargo_1_dates: string[];
    embargo_2_dates: string[];
    embargo_rows_excluded: number;
  };
  splits: {
    train: SplitSummary;
    val: SplitSummary;
    test: SplitSummary;
  };
}

export interface EdaSummaryStats {
  dataset_disclosure: string;
  dimensions: {
    raw_rows: number;
    raw_cols: number;
    cleaned_all_events_rows: number;
    cleaned_all_events_cols: number;
    withdrawal_events_rows: number;
    withdrawal_events_pct_of_cleaned: number;
    non_withdrawal_events_rows: number;
    panel_rows_post_embargo: number;
    panel_cols: number;
    unique_districts: number;
    unique_states: number;
    unique_banks_excluding_unknown: number;
    event_date_min: string;
    event_date_max: string;
  };
  withdrawal_channel_distribution: Record<string, number>;
  bank_category_distribution: Record<string, number>;
  top_10_districts_withdrawal: Record<string, number>;
  district_pareto_concentration_pct: {
    top_5_districts_share_pct: number;
    top_10_districts_share_pct: number;
    top_15_districts_share_pct: number;
    top_20_districts_share_pct: number;
  };
  temporal_patterns: {
    peak_month: string;
    peak_month_count: number;
    lowest_month: string;
    lowest_month_count: number;
    peak_hour: number;
    peak_hour_count: number;
    lowest_hour: number;
    lowest_hour_count: number;
    median_reporting_lag_hours: number;
    p90_reporting_lag_hours: number;
  };
  amount_by_withdrawal_channel: Record<string, { count: number; median: number; mean: number }>;
  panel_count_summary: {
    mean: number;
    median: number;
    std: number;
    variance: number;
    overdispersion_var_over_mean: number;
    min: number;
    max: number;
    zero_rows: number;
    zero_pct: number;
  };
}

export interface ValidationCheck {
  check: string;
  passed: boolean;
  detail: string;
}

export interface ValidationReport {
  overall_passed: boolean;
  passed_count: number;
  total_checks: number;
  checks: ValidationCheck[];
}

export interface Phase3Bundle {
  cleaning: CleaningAudit;
  duplicates: DuplicateAudit;
  missing: MissingAudit;
  outliers: OutlierAudit;
  encoding: EncodingAudit;
  scaling: ScalingAudit;
  featureSelection: FeatureSelectionReport;
  eda: EdaSummaryStats;
  targets: TargetMetadata;
  validation: ValidationReport;
}
