"""
Threshold optimisation for the NHANES fall model.

Rule that matters most: the threshold is a model parameter -> pick it on VALIDATION data,
then report performance on a TEST set that took no part in choosing it.

    1. split: 75% train / 25% test (stratified, fixed seed)
    2. on train: 5-fold out-of-fold (OOF) probabilities -> choose threshold with each strategy
    3. refit on all of train, apply each chosen threshold to the untouched test set

Put next to nhanes_pipeline.py and run (VS Code Run button works), or:
    python threshold_tuning.py --data nhanes --recall-target 0.8 --cost-fn 5
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhanes_pipeline import CNS_CLASSES, FRID_CLASSES, build, load


# ---------------------------------------------------------------- strategies
def youden(y, p):
    """max J = sensitivity + specificity - 1  (balances both errors equally)"""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def max_fbeta(y, p, beta=1.0):
    """max F_beta; beta>1 weights recall more (beta=2: recall counts 4x as much as precision)"""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                       # last point has no threshold
    f = (1 + beta**2) * prec * rec / np.clip(beta**2 * prec + rec, 1e-12, None)
    return float(thr[np.argmax(f)])


def recall_target(y, p, target=0.8):
    """highest threshold that still catches >= target of fallers (fewest false alarms)"""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= target)[0]
    return float(thr[ok[0]])


def min_cost(y, p, c_fn=5.0, c_fp=1.0):
    """minimise c_fn*FN + c_fp*FP over all candidate thresholds"""
    grid = np.unique(p)
    costs = [c_fn * ((p < t) & (y == 1)).sum() + c_fp * ((p >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def report(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
    return {"threshold": t, "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "flagged_%": 100 * (tp + fp) / len(y), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main():
    default_data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--out", type=Path, default=HERE / "output_nhanes")
    ap.add_argument("--recall-target", type=float, default=0.80)
    ap.add_argument("--cost-fn", type=float, default=5.0, help="cost of missing a faller vs 1 false alarm")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    demo, baq, rx, cycles = load(args.data)
    df, _ = build(demo, baq, rx, cycles)
    feats = ["age", "male", "n_rx", *FRID_CLASSES, "n_frid_classes", "n_cns_classes", "cns_ge3"]
    X, y = df[feats].to_numpy(float), df.fall.to_numpy()

    # 1. hold out a test set
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=args.seed)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))

    # 2. out-of-fold probabilities on train -> choose thresholds
    cv = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    p_val = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    chosen = {
        "default 0.5": 0.5,
        "Youden J": youden(y_tr, p_val),
        "max F1": max_fbeta(y_tr, p_val, 1),
        "max F2 (recall-heavy)": max_fbeta(y_tr, p_val, 2),
        f"recall >= {args.recall_target:.0%}": recall_target(y_tr, p_val, args.recall_target),
        f"min cost (FN = {args.cost_fn:g} x FP)": min_cost(y_tr, p_val, args.cost_fn),
    }

    # 3. refit on full train, evaluate each threshold on the untouched test set
    model.fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    res = pd.DataFrame({k: report(y_te, p_te, t) for k, t in chosen.items()}).T
    print(f"train n={len(y_tr)} ({y_tr.sum()} falls) | test n={len(y_te)} ({y_te.sum()} falls) | "
          f"test ROC-AUC={roc_auc_score(y_te, p_te):.3f}  (AUC does not depend on the threshold)\n")
    pd.set_option("display.width", 140)
    print(res.astype({"TP": int, "FP": int, "FN": int, "TN": int})
             .round({"threshold": 3, "recall": 3, "specificity": 3, "precision": 3, "flagged_%": 1})
             .to_string())
    res.to_csv(args.out / "threshold_results.csv")
    print(f"\n[out] {args.out / 'threshold_results.csv'}")
    print("Note: probabilities come from a class-weighted model, so they are inflated; "
          "thresholds here are on that inflated scale (that is why 0.5 is not 'neutral').")


if __name__ == "__main__":
    main()
