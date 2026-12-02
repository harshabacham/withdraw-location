#!/usr/bin/env python3
"""
Real-Time Supervised ML CSV Trainer (Python 3).

Accepts any uploaded tabular CSV (e.g., official Indian NCRB / NCRP state CSVs),
strips summary/total rows automatically, fits z-score scaling strictly on the
75% training split to prevent data leakage, and trains & benchmarks:
  - Regression: L2 Ridge Regression (normal equations), Gradient Boosted Stumps,
    and Train-Mean Baseline (MAE, RMSE, R^2).
  - Binary Classification: L2 Logistic Regression (gradient descent),
    Gradient Boosted Classifier, and Majority/Prior Baseline (Accuracy,
    Precision, Recall, F1, ROC-AUC, and 2x2 Confusion Matrix).

Zero external runtime dependencies (Python standard library only).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from typing import Any, Dict, List, Optional, Tuple


def parse_numeric_cell(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    cleaned = raw.strip()
    for ch in ("₹", "%", "$", ",", " "):
        cleaned = cleaned.replace(ch, "")
    if not cleaned or cleaned in ("-", "na", "NA", "null", "NULL", "nan", "NaN"):
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def is_summary_row(row: Dict[str, str], headers: List[str]) -> bool:
    for h in headers[:3]:
        val = (row.get(h) or "").strip().lower()
        if (
            val.startswith("total")
            or val == "all india"
            or val == "grand total"
            or "total (states)" in val
            or "total (uts)" in val
            or "total (all india)" in val
        ):
            return True
    return False


def parse_csv_text(csv_text: str, file_name: str = "uploaded.csv") -> Dict[str, Any]:
    cleaned_text = csv_text.lstrip("\ufeff").strip()
    if not cleaned_text:
        raise ValueError("CSV content is empty.")

    reader = csv.reader(io.StringIO(cleaned_text))
    rows_raw = [r for r in reader if any(cell.strip() for cell in r)]
    if len(rows_raw) < 3:
        raise ValueError("CSV must include a header row and at least 2 data rows.")

    headers = [h.strip() if h.strip() else f"column_{i + 1}" for i, h in enumerate(rows_raw[0])]
    records: List[Dict[str, str]] = []
    stripped_summary = 0

    for values in rows_raw[1:]:
        rec = {headers[i]: (values[i].strip() if i < len(values) else "") for i in range(len(headers))}
        if is_summary_row(rec, headers):
            stripped_summary += 1
            continue
        records.append(rec)

    if len(records) < 8:
        raise ValueError("Need at least 8 non-summary data rows to run a train/test split.")

    columns_meta: List[Dict[str, Any]] = []
    for col in headers:
        nums: List[float] = []
        missing = 0
        samples: List[str] = []
        for rec in records:
            raw_val = rec.get(col, "").strip()
            if not raw_val:
                missing += 1
                continue
            if len(samples) < 3:
                samples.append(raw_val)
            parsed = parse_numeric_cell(raw_val)
            if parsed is not None:
                nums.append(parsed)
        non_missing = max(len(records) - missing, 1)
        numeric_ratio = len(nums) / non_missing
        is_numeric = numeric_ratio >= 0.85 and len(nums) >= 8
        columns_meta.append(
            {
                "name": col,
                "isNumeric": is_numeric,
                "numericRatio": round(numeric_ratio, 4),
                "missingCount": missing,
                "mean": round(sum(nums) / len(nums), 3) if is_numeric else None,
                "min": round(min(nums), 3) if is_numeric else None,
                "max": round(max(nums), 3) if is_numeric else None,
                "sampleValues": samples,
            }
        )

    return {
        "fileName": file_name,
        "rowCount": len(records),
        "strippedSummaryRows": stripped_summary,
        "columns": columns_meta,
        "rows": records,
    }


def deterministic_shuffle(items: List[Any], seed: int = 42) -> List[Any]:
    out = list(items)
    state = seed
    for i in range(len(out) - 1, 0, -1):
        state = (state * 1664525 + 1013904223) % 4294967296
        j = int((state / 4294967296.0) * (i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def solve_linear_system(matrix_a: List[List[float]], vec_b: List[float]) -> List[float]:
    n = len(matrix_a)
    aug = [list(matrix_a[i]) + [vec_b[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        if abs(pivot) < 1e-10:
            pivot = 1e-10
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n]
        for j in range(i + 1, n):
            s -= aug[i][j] * x[j]
        diag = aug[i][i] if abs(aug[i][i]) >= 1e-10 else 1e-10
        x[i] = s / diag
    return x


def fit_ridge_regression(
    x_rows: List[List[float]], y: List[float], l2_lambda: Optional[float] = None
) -> List[float]:
    n = len(x_rows)
    d = len(x_rows[0])
    dim = d + 1
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim

    for i in range(n):
        row = [1.0] + x_rows[i]
        yi = y[i]
        for a in range(dim):
            xty[a] += row[a] * yi
            for b in range(dim):
                xtx[a][b] += row[a] * row[b]

    penalty = l2_lambda if l2_lambda is not None else max(0.05, min(1.5, 0.015 * n))
    for a in range(1, dim):
        xtx[a][a] += penalty

    return solve_linear_system(xtx, xty)


def predict_linear(weights: List[float], x_rows: List[List[float]]) -> List[float]:
    preds: List[float] = []
    for row in x_rows:
        total = weights[0]
        for j, v in enumerate(row):
            total += weights[j + 1] * v
        preds.append(total)
    return preds


def fit_boosted_stumps(
    x_rows: List[List[float]], y: List[float], rounds: int = 24, learning_rate: float = 0.22
) -> Dict[str, Any]:
    n = len(y)
    d = len(x_rows[0])
    base_pred = sum(y) / n
    preds = [base_pred] * n
    stumps: List[Tuple[int, float, float, float]] = []

    for _ in range(rounds):
        residuals = [y[i] - preds[i] for i in range(n)]
        best_stump = (0, 0.0, 0.0, 0.0)
        best_sse = float("inf")

        for f in range(d):
            vals = sorted({row[f] for row in x_rows})
            step = max(1, len(vals) // 12)
            for idx in range(0, len(vals) - 1, step):
                th = 0.5 * (vals[idx] + vals[idx + 1])
                l_sum = 0.0
                l_cnt = 0
                r_sum = 0.0
                r_cnt = 0
                for i in range(n):
                    if x_rows[i][f] <= th:
                        l_sum += residuals[i]
                        l_cnt += 1
                    else:
                        r_sum += residuals[i]
                        r_cnt += 1
                if l_cnt == 0 or r_cnt == 0:
                    continue
                l_val = l_sum / l_cnt
                r_val = r_sum / r_cnt
                sse = 0.0
                for i in range(n):
                    err = residuals[i] - (l_val if x_rows[i][f] <= th else r_val)
                    sse += err * err
                if sse < best_sse:
                    best_sse = sse
                    best_stump = (f, th, l_val, r_val)

        stumps.append(best_stump)
        f_idx, th, l_val, r_val = best_stump
        for i in range(n):
            preds[i] += learning_rate * (l_val if x_rows[i][f_idx] <= th else r_val)

    return {"base_pred": base_pred, "stumps": stumps, "lr": learning_rate}


def predict_boosted_stumps(model: Dict[str, Any], x_rows: List[List[float]]) -> List[float]:
    base_pred = float(model["base_pred"])
    stumps = model["stumps"]
    lr = float(model["lr"])
    out: List[float] = []
    for row in x_rows:
        val = base_pred
        for f_idx, th, l_val, r_val in stumps:
            val += lr * (l_val if row[f_idx] <= th else r_val)
        out.append(val)
    return out


def sigmoid(z: float) -> float:
    if z > 30.0:
        return 1.0 - 1e-12
    if z < -30.0:
        return 1e-12
    return 1.0 / (1.0 + math.exp(-z))


def fit_logistic_regression(
    x_rows: List[List[float]],
    y: List[int],
    epochs: int = 450,
    lr: float = 0.18,
    l2: float = 0.08,
) -> List[float]:
    n = len(x_rows)
    d = len(x_rows[0])
    w = [0.0] * (d + 1)

    for _ in range(epochs):
        grad = [0.0] * (d + 1)
        for i in range(n):
            z = w[0]
            for j in range(d):
                z += w[j + 1] * x_rows[i][j]
            diff = sigmoid(z) - y[i]
            grad[0] += diff
            for j in range(d):
                grad[j + 1] += diff * x_rows[i][j]
        w[0] -= (lr * grad[0]) / n
        for j in range(1, d + 1):
            w[j] -= lr * (grad[j] / n + l2 * w[j])

    return w


def predict_logistic(w: List[float], x_rows: List[List[float]]) -> List[float]:
    probs: List[float] = []
    for row in x_rows:
        z = w[0]
        for j, v in enumerate(row):
            z += w[j + 1] * v
        probs.append(sigmoid(z))
    return probs


def compute_roc_auc(y_true: List[int], y_prob: List[float]) -> float:
    pos = [p for t, p in zip(y_true, y_prob) if t == 1]
    neg = [p for t, p in zip(y_true, y_prob) if t == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_regression(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    n = len(y_true)
    mean_y = sum(y_true) / n
    abs_err = sum(abs(a - b) for a, b in zip(y_true, y_pred))
    sq_err = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    mae = abs_err / n
    rmse = math.sqrt(sq_err / n)
    r2 = 1.0 - (sq_err / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def evaluate_classification(
    y_true: List[int], y_prob: List[float], threshold: float = 0.5
) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_prob):
        pred = 1 if p >= threshold else 0
        if t == 1 and pred == 1:
            tp += 1
        elif t == 0 and pred == 1:
            fp += 1
        elif t == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    auc = compute_roc_auc(y_true, y_prob)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "rocAuc": round(auc, 4),
        "confusionMatrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def train_supervised_csv(payload: Dict[str, Any]) -> Dict[str, Any]:
    csv_text = str(payload.get("csvText") or "")
    file_name = str(payload.get("fileName") or "uploaded.csv")
    parsed = parse_csv_text(csv_text, file_name)

    target_column = str(payload.get("targetColumn") or "")
    raw_features = payload.get("featureColumns") or []
    features = [str(f) for f in raw_features if isinstance(f, str) and f != target_column]
    if not target_column or not features:
        raise ValueError("Provide a valid targetColumn and at least one distinct numeric feature column.")

    task_type = str(payload.get("taskType") or "regression")
    if task_type not in ("regression", "classification"):
        task_type = "regression"

    split_strategy = str(payload.get("splitStrategy") or "shuffled")
    if split_strategy not in ("sequential", "shuffled"):
        split_strategy = "shuffled"

    train_ratio = float(payload.get("trainRatio", 0.75))
    train_ratio = min(0.85, max(0.55, train_ratio))

    label_col = next((c["name"] for c in parsed["columns"] if not c["isNumeric"]), parsed["columns"][0]["name"])

    samples: List[Dict[str, Any]] = []
    for idx, row in enumerate(parsed["rows"]):
        y_val = parse_numeric_cell(row.get(target_column))
        if y_val is None:
            continue
        x_vals: List[float] = []
        valid = True
        for f in features:
            v = parse_numeric_cell(row.get(f))
            if v is None:
                valid = False
                break
            x_vals.append(v)
        if not valid:
            continue
        samples.append(
            {
                "label": row.get(label_col) or f"Row #{idx + 1}",
                "x": x_vals,
                "y": y_val,
            }
        )

    if len(samples) < 8:
        raise ValueError("Fewer than 8 complete numeric rows remain after filtering missing values.")

    ordered = deterministic_shuffle(samples, 42) if split_strategy == "shuffled" else samples
    split_idx = max(4, min(len(ordered) - 2, int(len(ordered) * train_ratio)))
    train_set = ordered[:split_idx]
    test_set = ordered[split_idx:]

    # Fit z-score scaling strictly on TRAIN partition (zero data leakage)
    d = len(features)
    means = [0.0] * d
    stds = [1.0] * d
    for j in range(d):
        m = sum(r["x"][j] for r in train_set) / len(train_set)
        var = sum((r["x"][j] - m) ** 2 for r in train_set) / len(train_set)
        means[j] = m
        stds[j] = math.sqrt(var) if math.sqrt(var) > 1e-9 else 1.0

    def scale(vec: List[float]) -> List[float]:
        return [(vec[j] - means[j]) / stds[j] for j in range(d)]

    x_train = [scale(r["x"]) for r in train_set]
    x_test = [scale(r["x"]) for r in test_set]
    y_train_raw = [float(r["y"]) for r in train_set]
    y_test_raw = [float(r["y"]) for r in test_set]

    engine_tag = f"Python {sys.version_info.major}.{sys.version_info.minor} (realtime_csv_trainer.py)"

    if task_type == "regression":
        train_mean = sum(y_train_raw) / len(y_train_raw)
        base_tr = evaluate_regression(y_train_raw, [train_mean] * len(y_train_raw))
        base_te = evaluate_regression(y_test_raw, [train_mean] * len(y_test_raw))

        ridge_w = fit_ridge_regression(x_train, y_train_raw)
        ridge_tr_pred = predict_linear(ridge_w, x_train)
        ridge_te_pred = predict_linear(ridge_w, x_test)
        ridge_tr = evaluate_regression(y_train_raw, ridge_tr_pred)
        ridge_te = evaluate_regression(y_test_raw, ridge_te_pred)

        gbm = fit_boosted_stumps(x_train, y_train_raw, rounds=24, learning_rate=0.22)
        gbm_tr_pred = predict_boosted_stumps(gbm, x_train)
        gbm_te_pred = predict_boosted_stumps(gbm, x_test)
        gbm_tr = evaluate_regression(y_train_raw, gbm_tr_pred)
        gbm_te = evaluate_regression(y_test_raw, gbm_te_pred)

        reg_models = sorted(
            [
                {
                    "modelName": "Ridge Regression (L2)",
                    "modelType": "Linear ML",
                    "trainMae": ridge_tr["mae"],
                    "testMae": ridge_te["mae"],
                    "testRmse": ridge_te["rmse"],
                    "testR2": ridge_te["r2"],
                },
                {
                    "modelName": "Gradient Boosted Stumps",
                    "modelType": "Tree Ensemble",
                    "trainMae": gbm_tr["mae"],
                    "testMae": gbm_te["mae"],
                    "testRmse": gbm_te["rmse"],
                    "testR2": gbm_te["r2"],
                },
                {
                    "modelName": "Train Mean Baseline",
                    "modelType": "Baseline",
                    "trainMae": base_tr["mae"],
                    "testMae": base_te["mae"],
                    "testRmse": base_te["rmse"],
                    "testR2": base_te["r2"],
                },
            ],
            key=lambda m: m["testMae"],
        )

        best_preds = gbm_te_pred if reg_models[0]["modelName"] == "Gradient Boosted Stumps" else ridge_te_pred
        feature_weights = sorted(
            [
                {
                    "feature": features[i],
                    "standardizedWeight": round(ridge_w[i + 1], 4),
                    "direction": "Increases Target" if ridge_w[i + 1] >= 0 else "Decreases Target",
                }
                for i in range(d)
            ],
            key=lambda item: abs(item["standardizedWeight"]),
            reverse=True,
        )
        sample_preds = [
            {
                "rowLabel": test_set[i]["label"],
                "actual": round(y_test_raw[i], 2),
                "predicted": round(best_preds[i], 2),
            }
            for i in range(min(8, len(test_set)))
        ]

        return {
            "engine": engine_tag,
            "taskType": "regression",
            "targetColumn": target_column,
            "featureColumns": features,
            "splitStrategy": split_strategy,
            "totalValidRows": len(samples),
            "trainRows": len(train_set),
            "testRows": len(test_set),
            "positiveThreshold": None,
            "regressionModels": reg_models,
            "featureWeights": feature_weights,
            "sampleTestPredictions": sample_preds,
            "bestModelSummary": (
                f"{reg_models[0]['modelName']} achieved lowest held-out Test MAE "
                f"({reg_models[0]['testMae']:,.4f}) with R² = {reg_models[0]['testR2']:.3f} "
                f"vs Baseline MAE ({base_te['mae']:,.4f})."
            ),
        }

    # Binary Classification (Top 30% threshold computed strictly on TRAIN partition)
    unique_y = set(y_train_raw)
    if unique_y.issubset({0.0, 1.0}):
        pos_threshold = 0.5
    else:
        sorted_tr = sorted(y_train_raw)
        q_idx = min(len(sorted_tr) - 1, int(len(sorted_tr) * 0.70))
        pos_threshold = sorted_tr[q_idx]

    y_train_bin = [1 if v >= pos_threshold else 0 for v in y_train_raw]
    y_test_bin = [1 if v >= pos_threshold else 0 for v in y_test_raw]

    pos_rate = sum(y_train_bin) / len(y_train_bin)
    base_eval = evaluate_classification(y_test_bin, [pos_rate] * len(y_test_bin), 0.5)

    log_w = fit_logistic_regression(x_train, y_train_bin, epochs=450, lr=0.18, l2=0.08)
    log_te_prob = predict_logistic(log_w, x_test)
    log_eval = evaluate_classification(y_test_bin, log_te_prob, 0.5)

    gbm_cls = fit_boosted_stumps(x_train, [float(v) for v in y_train_bin], rounds=22, learning_rate=0.18)
    gbm_te_prob = [min(0.99, max(0.01, p)) for p in predict_boosted_stumps(gbm_cls, x_test)]
    gbm_eval = evaluate_classification(y_test_bin, gbm_te_prob, 0.5)

    cls_models = sorted(
        [
            {"modelName": "Logistic Regression (L2)", "modelType": "Linear ML", **log_eval},
            {"modelName": "Gradient Boosted Classifier", "modelType": "Tree Ensemble", **gbm_eval},
            {"modelName": "Majority / Prior Baseline", "modelType": "Baseline", **base_eval},
        ],
        key=lambda m: (m["rocAuc"], m["f1"]),
        reverse=True,
    )

    best_probs = gbm_te_prob if cls_models[0]["modelName"] == "Gradient Boosted Classifier" else log_te_prob
    feature_weights = sorted(
        [
            {
                "feature": features[i],
                "standardizedWeight": round(log_w[i + 1], 4),
                "direction": "Increases Target" if log_w[i + 1] >= 0 else "Decreases Target",
            }
            for i in range(d)
        ],
        key=lambda item: abs(item["standardizedWeight"]),
        reverse=True,
    )
    sample_preds = [
        {
            "rowLabel": test_set[i]["label"],
            "actual": round(y_test_raw[i], 2),
            "predicted": 1 if best_probs[i] >= 0.5 else 0,
            "actualClass": y_test_bin[i],
            "predictedProb": round(best_probs[i], 4),
        }
        for i in range(min(8, len(test_set)))
    ]

    return {
        "engine": engine_tag,
        "taskType": "classification",
        "targetColumn": target_column,
        "featureColumns": features,
        "splitStrategy": split_strategy,
        "totalValidRows": len(samples),
        "trainRows": len(train_set),
        "testRows": len(test_set),
        "positiveThreshold": round(pos_threshold, 3),
        "classificationModels": cls_models,
        "featureWeights": feature_weights,
        "sampleTestPredictions": sample_preds,
        "bestModelSummary": (
            f"{cls_models[0]['modelName']} reached {cls_models[0]['accuracy'] * 100:.1f}% Test Accuracy, "
            f"F1 = {cls_models[0]['f1']:.3f}, ROC-AUC = {cls_models[0]['rocAuc']:.3f} on held-out rows."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Python Supervised ML CSV Trainer")
    parser.add_argument("--csv", help="Optional path to local CSV file for CLI execution")
    parser.add_argument("--target", help="Target column name when using --csv")
    parser.add_argument("--task", choices=["regression", "classification"], default="regression")
    args = parser.parse_args()

    if args.csv:
        with open(args.csv, "r", encoding="utf-8") as fh:
            text = fh.read()
        parsed = parse_csv_text(text, args.csv)
        num_cols = [c["name"] for c in parsed["columns"] if c["isNumeric"]]
        target = args.target or num_cols[-1]
        feats = [c for c in num_cols if c != target]
        report = train_supervised_csv(
            {
                "csvText": text,
                "fileName": args.csv,
                "targetColumn": target,
                "featureColumns": feats,
                "taskType": args.task,
                "splitStrategy": "shuffled",
            }
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    report = train_supervised_csv(payload)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
