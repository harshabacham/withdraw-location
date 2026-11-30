export interface DistrictForecastArea {
  geographic_id: string;
  geographic_name: string;
  geographic_level: string;
  country: string;
  state: string;
  city: string;
  latitude: number;
  longitude: number;
  coordinate_precision_level: string;
  boundary_geometry_available: boolean;
  observed_historical_rank: number;
  observed_total_withdrawal_events: number;
  observed_weekly_avg_events: number;
  observed_recent_4w_weekly_avg: number;
  observed_last_7d_events: number | null;
  observed_last_7d_display: string;
  observed_last_30d_events: number;
  observed_recent_4w_vs_hist_pct_diff: number;
  observed_recent_trend_category: string;
  observed_high_activity_rate: number;
  observed_median_amount_inr: number;
  observed_mean_amount_inr: number;
  top_bank_name: string;
  observed_top_bank_share: number;
  observed_bank_hhi: number;
  observed_dominant_channel: string;
  small_count_flag_last_7d: boolean;
  forecast_run_id: string;
  forecast_cutoff_date: string;
  forecast_start_date: string;
  forecast_end_date: string;
  predicted_class: number;
  predicted_activity_label: string;
  predicted_probability: number;
  decision_threshold: number;
  high_activity_count_threshold_tau: number;
  classification_model_name: string;
  classification_model_version: string;
  predicted_event_count: number;
  predicted_event_count_rounded_display: number;
  was_clipped_non_negative: boolean;
  regression_model_name: string;
  regression_model_version: string;
  reg_conformal_80_lower: number;
  reg_conformal_80_upper: number;
  reg_conformal_80_halfwidth: number;
  reg_conformal_90_lower: number;
  reg_conformal_90_upper: number;
  reg_conformal_90_halfwidth: number;
  reg_regime_band: string;
  reg_stratified_80_lower: number;
  reg_stratified_80_upper: number;
  reg_relative_80_width: number;
  cls_prob_calibration_band: string;
  cls_band_val_empirical_rate: number;
  cls_band_wilson_95_lower: number;
  cls_band_wilson_95_upper: number;
  cls_near_threshold_flag: boolean;
  cls_uncertainty_note: string;
  classification_rank: number;
  regression_rank: number;
  rank_difference_cls_minus_reg: number;
  abs_rank_difference: number;
  agreement_category: string;
  disagreement_flag: boolean;
  interpretation_note: string;
  forecast_minus_hist_weekly_avg: number;
  forecast_minus_recent_4w_avg: number;
  forecast_pct_vs_hist_weekly_avg: number;
  forecast_pct_vs_recent_4w_avg: number;
}

export interface MonthlySeriesPoint {
  month: string;
  observedEvents: number;
  totalAmountInr: number;
  medianAmountInr: number;
  activeDistricts: number;
}

export interface StateSummaryRow {
  state: string;
  districts_in_state: number;
  observed_total_withdrawal_events: number;
  observed_last_30d_events: number;
  observed_last_7d_events: number;
  observed_weekly_avg_events: number;
  observed_total_amount_inr: number;
  observed_mean_high_activity_rate: number;
  observed_share_of_national_events_pct: number;
  observed_state_rank: number;
}

export interface BacktestRow {
  geographic_id: string;
  geographic_name: string;
  state: string;
  backtest_cutoff_date: string;
  backtest_window_start: string;
  backtest_window_end: string;
  actual_7d_withdrawal_count: number;
  predicted_7d_withdrawal_count: number;
  prediction_error_pred_minus_actual: number;
  abs_error: number;
  actual_high_activity: number;
  predicted_high_activity: number;
  predicted_probability: number;
}

export interface ClassificationModelRow {
  model_name: string;
  model_type: string;
  algorithm: string;
  train_pr_auc: number | null;
  cv_mean_pr_auc: number | null;
  cv_std_pr_auc: number | null;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  brier_score: number | null;
  precision_at_10: number;
  recall_at_10: number;
  opt_threshold: number | null;
  f1_at_opt_th: number | null;
  beats_best_baseline_pr_auc?: boolean;
}

export interface RegressionModelRow {
  model_name: string;
  model_type: string;
  algorithm: string;
  train_mae: number | null;
  cv_mean_mae: number | null;
  cv_std_mae: number | null;
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  poisson_deviance: number | null;
  top_10_capture: number;
  mean_bias: number;
  neg_preds: number;
}

export interface ReliabilityBin {
  bin_index: number;
  bin_lower: number;
  bin_upper: number;
  n_samples: number;
  positive_count: number;
  mean_predicted_probability: number;
  empirical_positive_rate: number;
  wilson_95_ci_lower: number;
  wilson_95_ci_upper: number;
  abs_calibration_gap: number;
}

export interface ValidationCheckItem {
  check_id: string;
  check_name: string;
  status: string;
  passed: boolean;
  details: string;
}

export interface ShapGlobalFeature {
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
  value_shap_corr: number;
  direction_interpretation: string;
}

export interface ShapLocalCase {
  case_label: string;
  district: string;
  state: string;
  forecast_cutoff_date: string;
  actual_target: number;
  model_output: number;
  shap_base_value: number;
  top_8_feature_contributions: Array<{
    feature: string;
    transformed_value: number;
    shap_value: number;
    direction: string;
  }>;
}

export interface ShapModelExplanation {
  model_name: string;
  task: string;
  explainer_type: string;
  n_validation_samples_explained: number;
  shap_base_value: number;
  top_15_global_shap: ShapGlobalFeature[];
  local_case_explanations: ShapLocalCase[];
}

export interface Phase6ChartItem {
  id: string;
  filename: string;
  title: string;
  category: string;
  summary: string;
}

export interface DistrictWeeklySeriesResponse {
  geographic_id: string;
  geographic_name: string;
  state: string;
  weeklyObserved: Array<{ weekStart: string; observedEvents: number }>;
  prospectiveForecast: {
    windowStart: string;
    windowEnd: string;
    predictedCount: number;
    conformal80Lower: number;
    conformal80Upper: number;
    conformal90Lower: number;
    conformal90Upper: number;
    predictedProbability: number;
    predictedClass: number;
  };
}

export interface Phase7DashboardBundle {
  metadata: {
    project: string;
    phase: string;
    forecast_run_id: string;
    generated_timestamp_utc: string;
    dataset_disclosure: string;
    geography_distinction_note: string;
    geographic_level: string;
    supported_geographic_areas: number;
    forecast_cutoff_date: string;
    forecast_start_date: string;
    forecast_end_date: string;
    forecast_horizon_days: number;
    classification_model: {
      model_name: string;
      algorithm: string;
      model_version: string;
      decision_threshold: number;
      high_activity_count_threshold_tau: number;
      artifact_sha256: string;
    };
    regression_model: {
      model_name: string;
      algorithm: string;
      model_version: string;
      target_variable: string;
      artifact_sha256: string;
    };
    privacy_and_governance: {
      pii_present: boolean;
      record_level_outputs_included: boolean;
      small_count_suppression_threshold: number;
      human_verification_required: boolean;
      responsible_use_statement: string;
    };
  };
  states: string[];
  areas: DistrictForecastArea[];
  historicalSummary: {
    coverage: {
      start_date: string;
      end_date: string;
      total_days: number;
      total_weeks: number;
      total_observed_withdrawal_events: number;
      districts_analyzed: number;
      states_analyzed: number;
    };
    concentration_metrics: {
      top_5_districts_share_pct: number;
      top_10_districts_share_pct: number;
      bottom_10_districts_share_pct: number;
      highest_activity_district: string;
      highest_activity_district_events: number;
      lowest_activity_district: string;
      lowest_activity_district_events: number;
      max_to_min_district_ratio: number;
      districts_with_small_last_7d_count_lt_5: number;
    };
    state_summary: StateSummaryRow[];
  };
  monthlySeries: MonthlySeriesPoint[];
  historicalVsPredictedSummary: {
    prospective_window: string;
    national_7d_totals: {
      observed_historical_weekly_avg_sum: number;
      observed_recent_4w_weekly_avg_sum: number;
      observed_last_7d_sum: number;
      predicted_prospective_7d_sum: number;
    };
    shift_bucket_counts: Record<string, number>;
    latest_completed_test_week_backtest: {
      cutoff_date: string;
      window: string;
      n_districts: number;
      actual_national_sum: number;
      predicted_national_sum: number;
      mae: number;
      rmse: number;
      classification_accuracy: number;
      top_10_regression_district_overlap: string;
    };
    interpretation_disclaimer: string;
  };
  backtestComparison: BacktestRow[];
  rankingComparison: {
    methodology_note: string;
    spearman_rank_correlation: number;
    spearman_p_value: number;
    top_5_overlap_count: number;
    top_10_overlap_count: number;
    mean_abs_rank_difference: number;
    max_abs_rank_difference: number;
    disagreement_areas_count: number;
    agreement_category_counts: Record<string, number>;
  };
  uncertainty: {
    calibration_split: string;
    audit_split: string;
    regression_uncertainty: {
      method_primary: string;
      method_secondary: string;
      conformal_80_halfwidth_q: number;
      conformal_90_halfwidth_q: number;
      validation_empirical_coverage_80: number;
      validation_empirical_coverage_90: number;
      locked_test_empirical_coverage_80: number;
      locked_test_empirical_coverage_90: number;
      locked_test_stratified_80_coverage: number;
      interpretation_note: string;
    };
    classification_uncertainty: {
      validation_brier_score: number;
      validation_ece_10bin: number;
      locked_test_brier_score: number;
      locked_test_ece_10bin: number;
      validation_reliability_bins: ReliabilityBin[];
      locked_test_reliability_bins: ReliabilityBin[];
      prospective_borderline_districts_count: number;
      interpretation_note: string;
    };
  };
  validation: {
    overall_status: string;
    checks_passed: number;
    checks_total: number;
    all_passed: boolean;
    checks: ValidationCheckItem[];
  };
  modelMetadata: {
    classification_final: {
      selected_model_name: string;
      selected_threshold: number;
      final_test_metrics_selected_th: {
        accuracy: number;
        precision: number;
        recall: number;
        f1_score: number;
        specificity: number;
        roc_auc: number;
        pr_auc: number;
        brier_score: number;
        precision_at_5: number;
        precision_at_10: number;
        recall_at_10: number;
        confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
      };
    };
    regression_final: {
      selected_model_name: string;
      baseline_honesty_verdict: string;
      final_test_metrics: {
        mae: number;
        rmse: number;
        r2: number;
        mean_poisson_deviance: number;
        top_10_activity_capture_rate: number;
        count_diagnostics: {
          negative_prediction_count: number;
          min_prediction: number;
          max_prediction: number;
          mean_bias_pred_minus_actual: number;
        };
      };
    };
  };
  classificationComparison: {
    strongest_baseline: { model_name: string; pr_auc: number; f1: number; precision_at_10: number };
    table: ClassificationModelRow[];
  };
  regressionComparison: {
    strongest_baseline: { model_name: string; mae: number; rmse: number; r2: number };
    table: RegressionModelRow[];
  };
  featureConsensus: {
    classification: Array<{
      feature: string;
      logistic_regression_tuned: number;
      decision_tree_classifier_tuned: number;
      random_forest_classifier_tuned: number;
      xgboost_classifier_tuned: number;
      mean_perm_importance: number;
      positive_model_count: number;
    }>;
    regression: Array<{
      feature: string;
      poisson_regressor_tuned: number;
      decision_tree_regressor_tuned: number;
      random_forest_regressor_tuned: number;
      xgboost_regressor_tuned: number;
      mean_perm_importance: number;
      positive_model_count: number;
    }>;
  };
  shapReport: {
    ethical_and_statistical_caveats: string[];
    explanations: {
      classification_logistic_regression_tuned: ShapModelExplanation;
      classification_xgboost_classifier_tuned: ShapModelExplanation;
      regression_xgboost_regressor_tuned: ShapModelExplanation;
    };
  };
  testClassificationAudit: {
    confusionMatrix: {
      counts: { tp: number; tn: number; fp: number; fn: number; total: number };
      rates: {
        tpr_recall: number;
        tnr_specificity: number;
        fpr_false_alert_rate: number;
        fnr_miss_rate: number;
        alert_volume_pct: number;
      };
      operational_meaning: Record<string, string>;
      top_fp_districts: Record<string, number>;
      top_fn_districts: Record<string, number>;
    };
    rocCurve: Array<{ x: number; y: number }>;
    prCurve: Array<{ x: number; y: number }>;
  };
  phase6Charts: Phase6ChartItem[];
}

export interface IntelligenceReportPayload {
  reportMetadata: {
    title: string;
    project: string;
    problemId: string;
    forecastRunId: string;
    forecastCutoffDate: string;
    forecastWindow: string;
    scopeLabel: string;
    priorityFilter: string;
    generatedAtUtc: string;
    validationGate: string;
    classificationModel: string;
    regressionModel: string;
  };
  disclosures: {
    syntheticDataset: string;
    granularity: string;
    responsibleUse: string;
    smallCountPolicy: string;
  };
  executiveSummary: {
    scopedDistrictCount: number;
    flaggedHighActivityCount: number;
    borderlineWatchCount: number;
    disagreementCount: number;
    predicted7dEventSum: number;
    historicalWeeklyAvgSum: number;
    recent4wWeeklyAvgSum: number;
    modelRankCorrelationSpearman: number;
    top10ModelOverlap: string;
    conformal80Halfwidth: number;
    conformal90Halfwidth: number;
    lockedTest80CoveragePct: number;
    lockedTestBrier: number;
    latestBacktestSummary: {
      window: string;
      mae: number;
      rmse: number;
      classification_accuracy: number;
      top_10_regression_district_overlap: string;
    };
  };
  highActivityAreas: DistrictForecastArea[];
  borderlineAreas: DistrictForecastArea[];
  topByRegression: DistrictForecastArea[];
  disagreements: DistrictForecastArea[];
  recommendations: Array<{
    priority: string;
    action: string;
    districts: string[];
    caveat: string;
  }>;
  scopedAreas: DistrictForecastArea[];
}
