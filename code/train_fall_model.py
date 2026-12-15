"""
Step 1 of the fall-risk program: train the FINAL model and save it to fall_risk_model.joblib.

Run once (or whenever you add data):  python train_fall_model.py [--data nhanes] [--recall-target 0.8]
Then use predict_fall_risk.py for new patients.

Choices (and why):
  * Logistic regression WITHOUT class weights -> its probabilities are calibrated, so
    "18% risk" really means ~18 in 100 similar people reported falling problems.
    (Class weights would inflate every probability ~12x in odds.)
  * Features = age, sex, number of drugs, drug classes, CNS burden. No pair terms:
    they overfit at this sample size (see nhanes_pipeline results).
  * "High risk" cut-off chosen on out-of-fold predictions to reach the recall target.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhanes_pipeline import FRID_CLASSES, build, load

# No summed counts (n_frid_classes, n_cns_classes, cns_ge3): they are sums of the class flags,
# so they add no accuracy (CV AUC 0.747 vs 0.746) but make coefficients cancel each other out,
# which turns the per-patient explanations into nonsense.
FEATURES = ["age", "male", "n_rx", *FRID_CLASSES]


def main():
    default_data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--model-out", type=Path, default=HERE / "fall_risk_model.joblib")
    ap.add_argument("--recall-target", type=float, default=0.80)
    args = ap.parse_args()

    demo, baq, rx, cycles = load(args.data)
    df, log = build(demo, baq, rx, cycles)
    X, y = df[FEATURES].to_numpy(float), df.fall.to_numpy()

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))

    # --- honest performance estimate + threshold from out-of-fold predictions (repeated CV)
    oofs = []
    for seed in range(5):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        oofs.append(cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1])
    oof = np.mean(oofs, axis=0)
    aucs = [roc_auc_score(y, o) for o in oofs]
    fpr, tpr, thr = roc_curve(y, oof)
    threshold = float(thr[np.where(tpr >= args.recall_target)[0][0]])
    flagged = (oof >= threshold)
    recall, precision = (flagged & (y == 1)).sum() / y.sum(), (flagged & (y == 1)).sum() / flagged.sum()

    # calibration check: predicted vs observed by risk decile
    cal = (pd.DataFrame({"pred": oof, "obs": y}).assign(decile=pd.qcut(oof, 10, labels=False, duplicates="drop"))
             .groupby("decile").agg(mean_predicted=("pred", "mean"), observed_rate=("obs", "mean"), n=("obs", "size")))

    print(f"[train] cycles: {', '.join(cycles)} | n={len(y)} | falls={y.sum()} ({y.mean():.1%})")
    print(f"[cv]    ROC-AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | PR-AUC {average_precision_score(y, oof):.3f} "
          f"| Brier {brier_score_loss(y, oof):.4f} (no-skill {y.mean()*(1-y.mean()):.4f})")
    print(f"[cut]   high-risk threshold = {threshold:.3f} -> recall {recall:.0%}, precision {precision:.0%}, "
          f"flags {flagged.mean():.0%} of people")
    print("[calibration] predicted vs observed fall rate by decile (should be close):")
    print(cal.round(3).to_string())

    # --- final model on ALL data
    model.fit(X, y)
    bundle = {
        "model": model, "features": FEATURES, "threshold": threshold,
        "base_rate": float(y.mean()),
        "age_rates": df.assign(g=(df.age // 10 * 10).clip(upper=80)).groupby("g").fall.mean().to_dict(),
        "feature_means": dict(zip(FEATURES, X.mean(axis=0))),
        # how many training people had at least k CNS-active / fall-risk classes (extrapolation check)
        "n_with_at_least": {col: {k: int((df[col] >= k).sum()) for k in range(0, 16)}
                            for col in ("n_cns_classes", "n_frid_classes")},
        "meta": {"trained_on": f"NHANES {', '.join(cycles)}", "n": int(len(y)), "falls": int(y.sum()),
                 "cv_roc_auc": round(float(np.mean(aucs)), 3), "recall_at_threshold": round(float(recall), 3),
                 "precision_at_threshold": round(float(precision), 3), "age_range": [40, 85],
                 "outcome": "self-reported falling problems in past 12 months (BAQ020C)",
                 "trained_date": str(date.today())},
    }
    joblib.dump(bundle, args.model_out)
    print(f"\n[saved] {args.model_out}")


if __name__ == "__main__":
    main()
