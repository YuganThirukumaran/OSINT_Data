"""
Lead Scoring ML Model Training (Complete)
Paper: "Lead Scoring and Ranking for OSINT-Based Missing-Person Investigations"

Models:
- Random Forest
- XGBoost (Gradient Boosting)

Evaluation:
- Stratified K-Fold CV (default 10 folds)
- Macro F1
- ROC-AUC (macro OvR)
- NDCG@10 (using P(High) as relevance)
- Confusion matrix
- Per-class Average Precision (AP)

Class imbalance:
- SMOTE applied within each training fold (train split only)

Outputs:
- evaluation_results.json  (metrics + confusion matrices + SHAP importances)
- oof_predictions.npz      (out-of-fold probabilities for ROC/PR plotting scripts)
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    ndcg_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

import xgboost as xgb

warnings.filterwarnings("ignore")


FEATURES = ["SC", "TR", "GP", "CC", "SR"]


def safe_smote(X_tr, y_tr, random_state=42):
    """
    SMOTE requires at least k_neighbors+1 samples in minority class.
    Compute a safe k, fallback to no-SMOTE if still infeasible.
    """
    # minority class is "High" = 2 (based on our LabelEncoder mapping below)
    n_high = int(np.sum(y_tr == 2))
    if n_high <= 1:
        return X_tr, y_tr

    k = min(2, n_high - 1)  # keep small for tiny datasets
    try:
        smote = SMOTE(random_state=random_state, k_neighbors=k)
        return smote.fit_resample(X_tr, y_tr)
    except Exception:
        return X_tr, y_tr


def compute_ndcg_at_k(y_true, probs_high, k=10):
    """
    NDCG@k expects arrays of shape (n_queries, n_items).
    Here treat the full dataset as one query list.
    True relevance: High=2, Medium=1, Low=0  (already encoded labels)
    Scores: probability of High class.
    """
    return float(ndcg_score(y_true.reshape(1, -1), probs_high.reshape(1, -1), k=k))


def train_and_eval_model(model, model_key, X, y, le, cv_splits=10, seed=42):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    oof_preds = np.zeros(len(y), dtype=int)
    oof_probs = np.zeros((len(y), len(le.classes_)), dtype=float)

    fold_f1s, fold_aucs, high_recalls = [], [], []

    for fold_i, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        X_res, y_res = safe_smote(X_tr, y_tr, random_state=seed)
        model.fit(X_res, y_res)

        preds = model.predict(X_val)
        probs = model.predict_proba(X_val)

        oof_preds[val_idx] = preds
        oof_probs[val_idx] = probs

        fold_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        fold_auc = roc_auc_score(y_val, probs, multi_class="ovr", average="macro")

        # recall for High class (label=2)
        high_mask = (y_val == 2)
        high_recall = float((preds[high_mask] == 2).mean()) if np.any(high_mask) else 0.0

        fold_f1s.append(fold_f1)
        fold_aucs.append(fold_auc)
        high_recalls.append(high_recall)

        print(f"Fold {fold_i:2d} | F1={fold_f1:.4f} | AUC={fold_auc:.4f} | High-Recall={high_recall:.4f}")

    # Aggregate
    macro_f1 = float(f1_score(y, oof_preds, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y, oof_probs, multi_class="ovr", average="macro"))

    report_txt = classification_report(
        y, oof_preds, target_names=le.classes_, zero_division=0
    )
    cm = confusion_matrix(y, oof_preds).tolist()

    # NDCG@10 using probability of High class as ranking score
    ndcg10 = compute_ndcg_at_k(y, oof_probs[:, 2], k=10)

    # Per-class AP (one-vs-rest)
    ap_scores = {}
    for cls_idx, cls_name in enumerate(le.classes_):
        y_bin = (y == cls_idx).astype(int)
        ap_scores[cls_name] = float(average_precision_score(y_bin, oof_probs[:, cls_idx]))

    result = {
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4),
        "ndcg_at_10": round(ndcg10, 4),
        "avg_precision": {k: round(v, 4) for k, v in ap_scores.items()},
        "fold_f1_mean": round(float(np.mean(fold_f1s)), 4),
        "fold_f1_std": round(float(np.std(fold_f1s)), 4),
        "fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
        "fold_auc_std": round(float(np.std(fold_aucs)), 4),
        "high_recall_mean": round(float(np.mean(high_recalls)), 4),
        "classification_report": report_txt,
        "confusion_matrix": cm,
    }

    # Also return OOF predictions for plotting
    oof_bundle = {
        f"{model_key}_preds": oof_preds,
        f"{model_key}_probs": oof_probs,
    }

    return result, oof_bundle


def compute_shap_importance_xgb(xgb_model, X, y, feature_names, seed=42):
    """
    Fit XGBoost on SMOTE-resampled full data and compute mean(|SHAP|) per feature.
    Returns dict: feature -> mean_abs_shap.
    """
    try:
        import shap  # optional dependency

        X_res, y_res = safe_smote(X, y, random_state=seed)
        xgb_model.fit(X_res, y_res)

        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X)

        sv = np.array(shap_values)
        # Multi-class: shape often (n_samples, n_features, n_classes)
        if sv.ndim == 3:
            mean_shap = np.abs(sv).mean(axis=(0, 2))
        else:
            mean_shap = np.abs(sv).mean(axis=0)

        return {feature_names[i]: float(mean_shap[i]) for i in range(len(feature_names))}
    except Exception as e:
        print(f"SHAP computation skipped/failed: {e}")
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="synthetic_osint_dataset.csv", help="Path to dataset CSV")
    parser.add_argument("--out_json", type=str, default="evaluation_results.json", help="Output JSON path")
    parser.add_argument("--out_npz", type=str, default="oof_predictions.npz", help="Output NPZ path")
    parser.add_argument("--cv", type=int, default=10, help="Number of stratified CV folds")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    missing_cols = [c for c in (FEATURES + ["label"]) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df[FEATURES].values
    y_raw = df["label"].astype(str).values

    # Encode labels: Low=0, Medium=1, High=2 (fixed order)
    le = LabelEncoder()
    le.fit(["Low", "Medium", "High"])
    y = le.transform(y_raw)

    print(f"Dataset shape: {df.shape}")
    print("Label distribution:")
    print(pd.Series(y_raw).value_counts())
    print(f"Class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}\n")

    # Models
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        verbosity=0,
    )

    results = {}
    oof_cache = {"y_true": y, "class_names": le.classes_}

    # Random Forest
    print("=" * 60)
    print("Model: Random Forest")
    print("=" * 60)
    rf_res, rf_oof = train_and_eval_model(
        rf_model, "rf", X, y, le, cv_splits=args.cv, seed=42
    )
    print("\n-- Overall Results (Random Forest) --")
    print(f"Macro F1 : {rf_res['macro_f1']}")
    print(f"ROC-AUC  : {rf_res['roc_auc']}")
    print(f"NDCG@10  : {rf_res['ndcg_at_10']}")
    print(rf_res["classification_report"])
    results["Random Forest"] = rf_res
    oof_cache.update(rf_oof)

    # XGBoost
    print("=" * 60)
    print("Model: XGBoost (Gradient Boosting)")
    print("=" * 60)
    xgb_res, xgb_oof = train_and_eval_model(
        xgb_model, "xgb", X, y, le, cv_splits=args.cv, seed=42
    )
    print("\n-- Overall Results (XGBoost) --")
    print(f"Macro F1 : {xgb_res['macro_f1']}")
    print(f"ROC-AUC  : {xgb_res['roc_auc']}")
    print(f"NDCG@10  : {xgb_res['ndcg_at_10']}")
    print(xgb_res["classification_report"])
    results["XGBoost (Gradient Boosting)"] = xgb_res
    oof_cache.update(xgb_oof)

    # SHAP importance for XGBoost
    print("=" * 60)
    print("SHAP Feature Importance (XGBoost)")
    print("=" * 60)
    shap_imp = compute_shap_importance_xgb(
        xgb_model, X, y, FEATURES, seed=42
    )
    results["shap_importance"] = {k: round(v, 6) for k, v in shap_imp.items()}
    if shap_imp:
        shap_sorted = sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)
        for k, v in shap_sorted:
            print(f"{k:>3} : {v:.6f}")

    # Save JSON
    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n✅ Saved results to: {out_json.resolve()}")

    # Save OOF probabilities (for ROC/PR plotting)
    out_npz = Path(args.out_npz)
    np.savez(
        out_npz,
        y_true=oof_cache["y_true"],
        class_names=oof_cache["class_names"],
        rf_probs=oof_cache["rf_probs"],
        xgb_probs=oof_cache["xgb_probs"],
        rf_preds=oof_cache["rf_preds"],
        xgb_preds=oof_cache["xgb_preds"],
    )
    print(f"✅ Saved out-of-fold predictions to: {out_npz.resolve()}")


if __name__ == "__main__":
    main()