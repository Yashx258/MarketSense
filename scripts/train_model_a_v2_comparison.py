"""Train E0 and E1 on matched pre-test rows and report validation metrics only."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marketsense.features.market_context import CONTEXT_FEATURES, PROXY_RETURN_CLIP
from marketsense.features.model_a_v2 import FEATURES, TARGET_COL, split_dataset

VALIDATION_START = pd.Timestamp("2024-10-08")
TEST_START = pd.Timestamp("2025-10-01")
SEED = 42
BOOTSTRAP_REPS = 300
BOOTSTRAP_BLOCK = 10
LR_PARAMS = dict(C=0.1, max_iter=2000, class_weight="balanced", random_state=SEED)
XGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.02, max_depth=3, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=10, reg_alpha=0,
    objective="binary:logistic", eval_metric="auc", tree_method="hist",
    early_stopping_rounds=100, random_state=SEED, n_jobs=4,
)


def threshold_for(y, probability):
    """Reuse the baseline notebook's validation balanced-accuracy grid."""
    grid = np.round(np.arange(0.35, 0.651, 0.005), 3)
    return float(max(grid, key=lambda t: (
        round(balanced_accuracy_score(y, probability >= t), 6), -abs(t - 0.5)
    )))


def validation_metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {
        "roc_auc": roc_auc_score(y, probability),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def bootstrap_validation(validation, scores, results):
    """Resample contiguous blocks of validation dates using the baseline method."""
    groups = list(validation.groupby("trading_date", sort=True).indices.values())
    width = min(BOOTSTRAP_BLOCK, len(groups))
    rng = np.random.default_rng(SEED)
    blocks = int(np.ceil(len(groups) / width))
    y = validation[TARGET_COL].to_numpy()
    auc = {key: [] for key in scores}
    balanced = {key: [] for key in scores}
    for _ in range(BOOTSTRAP_REPS):
        starts = rng.integers(0, len(groups) - width + 1, blocks)
        days = (starts[:, None] + np.arange(width)).ravel()[:len(groups)]
        rows = np.concatenate([groups[day] for day in days])
        labels = y[rows]
        if np.unique(labels).size < 2:
            continue
        for key, probability in scores.items():
            auc[key].append(roc_auc_score(labels, probability[rows]))
            balanced[key].append(balanced_accuracy_score(labels, probability[rows] >= results[key]["threshold"]))
    return auc, balanced


def ci95(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/model_a_v2"))
    parser.add_argument("--enhanced", type=Path, default=Path("data/model_a_v2_market_context_clipped"))
    parser.add_argument("--out", type=Path, default=Path("data/model_a_v2_e0_e1_validation"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new experiment output directory.")
    baseline_meta = json.loads((args.baseline / "model_a_v2_meta.json").read_text())
    enhanced_meta = json.loads((args.enhanced / "model_a_v2_meta.json").read_text())
    if baseline_meta["source"] != enhanced_meta["source"]:
        raise ValueError("E0 and E1 must come from the same input snapshot.")
    if enhanced_meta["counts"]["proxy_clipping"]["absolute_threshold"] != PROXY_RETURN_CLIP:
        raise ValueError("E1 requires the predefined clipped proxy.")

    pretest = [("trading_date", "<", TEST_START)]
    baseline = pd.read_parquet(args.baseline / "model_a_v2_dataset.parquet", filters=pretest)
    enhanced = pd.read_parquet(args.enhanced / "model_a_v2_dataset.parquet", filters=pretest)
    pd.testing.assert_frame_equal(baseline, enhanced[baseline.columns])
    if enhanced.trading_date.ge(TEST_START).any():
        raise ValueError("Historical test observations must remain reserved.")
    splits = split_dataset(enhanced, VALIDATION_START, TEST_START)
    train, validation = splits["train"], splits["validation"]
    y_train, y_val = train[TARGET_COL], validation[TARGET_COL]
    if min(y_train.nunique(), y_val.nunique()) != 2 or not splits["test"].empty:
        raise ValueError("Expected both label classes in train and validation, and an unopened test cohort.")
    class_weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    args.out.mkdir(parents=True)
    results, scores = {}, {}
    for name, features in {"E0": FEATURES, "E1": FEATURES + CONTEXT_FEATURES}.items():
        x_train, x_val = train[features], validation[features]
        # Fit the notebook's percentile bounds on train, leaving NaNs for the median imputer.
        bounds = x_train.quantile([0.005, 0.995])
        lower, upper = bounds.iloc[0], bounds.iloc[1]
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(**LR_PARAMS))
        lr.fit(x_train.clip(lower, upper, axis=1), y_train)
        lr_key = f"{name}_logistic"
        scores[lr_key] = lr.predict_proba(x_val.clip(lower, upper, axis=1))[:, 1]
        joblib.dump(lr, args.out / f"{lr_key}.joblib")
        results[lr_key] = validation_metrics(y_val, scores[lr_key], threshold_for(y_val, scores[lr_key]))
        results[lr_key].update(features=features, train_clip_lower=lower.to_dict(), train_clip_upper=upper.to_dict())

        boosted = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=class_weight)
        boosted.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        xgb_key = f"{name}_xgboost"
        scores[xgb_key] = boosted.predict_proba(x_val)[:, 1]
        boosted.save_model(args.out / f"{xgb_key}.json")
        results[xgb_key] = validation_metrics(y_val, scores[xgb_key], threshold_for(y_val, scores[xgb_key]))
        results[xgb_key].update(features=features, best_iteration=boosted.best_iteration)
        print(f"{name}: logistic AUC={results[lr_key]['roc_auc']:.6f}, XGBoost AUC={results[xgb_key]['roc_auc']:.6f}",
              flush=True)

    auc, balanced = bootstrap_validation(validation, scores, results)
    for key in scores:
        results[key].update(roc_auc_ci95=ci95(auc[key]), balanced_accuracy_ci95=ci95(balanced[key]))
    paired = {}
    for estimator in ("logistic", "xgboost"):
        e0, e1 = f"E0_{estimator}", f"E1_{estimator}"
        paired[estimator] = {
            "e1_minus_e0_roc_auc": results[e1]["roc_auc"] - results[e0]["roc_auc"],
            "ci95": ci95(np.asarray(auc[e1]) - np.asarray(auc[e0])),
            "replicates": len(auc[e0]),
        }
    preferred = "E1" if paired["xgboost"]["ci95"][0] > 0 else "E0"
    report = dict(
        source=enhanced_meta["source"], market_proxy=enhanced_meta["counts"]["proxy_clipping"],
        target=TARGET_COL, validation_start=str(VALIDATION_START.date()), reserved_test_start=str(TEST_START.date()),
        train_rows=len(train), validation_rows=len(validation), boundary_rows_purged=len(enhanced)-len(train)-len(validation),
        corporate_action_filter=False, preferred_configuration=preferred,
        selection_rule="Prefer E1 only if the paired validation XGBoost AUC interval is above zero; otherwise E0.",
        bootstrap=dict(reps=BOOTSTRAP_REPS, block_dates=BOOTSTRAP_BLOCK, seed=SEED),
        versions=dict(sklearn=sklearn.__version__, xgboost=xgb.__version__, pandas=pd.__version__, numpy=np.__version__),
        logistic_parameters=LR_PARAMS, xgboost_parameters=dict(XGB_PARAMS, scale_pos_weight=class_weight),
        validation=results, paired_validation=paired,
    )
    (args.out / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    validation[["stock_id", "symbol", "trading_date", "label_end_date", TARGET_COL]].assign(
        **scores
    ).to_parquet(args.out / "validation_predictions.parquet", index=False)
    print(f"Preferred configuration: {preferred}. Validation results: {args.out / 'validation.json'}")


if __name__ == "__main__":
    main()
