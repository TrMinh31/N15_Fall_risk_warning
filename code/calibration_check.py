"""
Calibration check: calibration curve + Brier score (+ decomposition, slope, intercept).

Compares the final model (no class weights) with a class-weighted model, using out-of-fold
predictions (each person predicted by a model that never saw them).

Put next to nhanes_pipeline.py and train_fall_model.py, then run (VS Code Run button works).
Outputs: calibration_curve.png and calibration_metrics.csv in output_nhanes/
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhanes_pipeline import build, load
from train_fall_model import FEATURES

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Final model (no class weights)": "#257de0", "Class-weighted model": "#6a4ce2"}


def oof_predictions(X, y, class_weight, repeats=5):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=0.3, class_weight=class_weight, max_iter=3000))
    preds = [cross_val_predict(model, X, y, method="predict_proba",
                               cv=StratifiedKFold(5, shuffle=True, random_state=s))[:, 1]
             for s in range(repeats)]
    return np.mean(preds, axis=0)


def calibration_table(y, p, n_bins=10):
    """Quantile bins (equal number of people per bin) -> stable with a rare outcome."""
    t = pd.DataFrame({"y": y, "p": p})
    t["bin"] = pd.qcut(t.p, n_bins, labels=False, duplicates="drop")
    g = t.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size"),
                             events=("y", "sum")).reset_index()
    z = 1.96                                                     # Wilson 95% CI for observed rate
    den = 1 + z**2 / g.n
    mid = (g.observed + z**2 / (2 * g.n)) / den
    half = z * np.sqrt(g.observed * (1 - g.observed) / g.n + z**2 / (4 * g.n**2)) / den
    g["lo"], g["hi"] = mid - half, mid + half
    return g


def metrics(y, p, table):
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))     # logit of predictions
    ybar = y.mean()
    bs = brier_score_loss(y, p)
    bs_ref = ybar * (1 - ybar)                                   # predict the base rate for everyone
    # Murphy decomposition (binned): BS ~ reliability - resolution + uncertainty
    w = table.n / len(y)
    rel = float((w * (table.mean_pred - table.observed) ** 2).sum())
    res = float((w * (table.observed - ybar) ** 2).sum())
    # calibration slope: logit(P(y=1)) = a + b * logit(p)      (ideal b = 1)
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    # calibration-in-the-large: intercept with logit(p) as fixed offset (ideal 0)
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return {"ROC_AUC": roc_auc_score(y, p), "Brier": bs, "Brier_reference": bs_ref,
            "Brier_skill_score": 1 - bs / bs_ref, "reliability": rel, "resolution": res,
            "uncertainty": bs_ref, "mean_predicted": p.mean(), "observed_rate": ybar,
            "calibration_in_the_large": citl, "calibration_slope": slope}


def main():
    data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    out = HERE / "output_nhanes"
    out.mkdir(exist_ok=True)
    demo, baq, rx, cycles = load(data)
    df, _ = build(demo, baq, rx, cycles)
    X, y = df[FEATURES].to_numpy(float), df.fall.to_numpy()

    preds = {"Final model (no class weights)": oof_predictions(X, y, None),
             "Class-weighted model": oof_predictions(X, y, "balanced")}

    rows, tables = {}, {}
    for name, p in preds.items():
        tables[name] = calibration_table(y, p)
        rows[name] = metrics(y, p, tables[name])
    res = pd.DataFrame(rows).T
    res.to_csv(out / "calibration_metrics.csv")
    pd.set_option("display.width", 160)
    print(res.round(4).T.to_string())
    for name, t in tables.items():
        print(f"\n{name} — calibration table (10 equal-size risk groups):")
        print(t[["mean_pred", "observed", "lo", "hi", "n", "events"]].round(3).to_string(index=False))

    # ---- calibration curve: one panel per model, each zoomed to its own range
    #      (the diagonal is the reference in both, so the panels stay comparable)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (name, t) in zip(axes, tables.items()):
        lim = max(t.mean_pred.max(), t.hi.max()) * 1.1
        col = COLORS[name]
        ax.plot([0, lim], [0, lim], ls="--", color=INK2, lw=1)
        ax.text(lim * .97, lim * .91, "perfect calibration", rotation=0, ha="right", color=INK2, fontsize=8)
        ax.vlines(t.mean_pred, t.lo, t.hi, color=col, lw=1.5, alpha=.6)
        ax.plot(t.mean_pred, t.observed, "-o", color=col, lw=2, ms=8, mec="white", mew=1.5)
        m = rows[name]
        ax.text(.03, .97, f"Brier {m['Brier']:.4f}  (skill {m['Brier_skill_score']:+.3f})\n"
                          f"slope {m['calibration_slope']:.2f}   CITL {m['calibration_in_the_large']:+.2f}",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("Mean predicted fall risk (per risk group)")
        ax.set_ylabel("Observed fall rate (95% CI)")
        ax.set_title(name, loc="left", fontsize=10)
        ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Calibration curves — 10 equal-size risk groups, out-of-fold predictions",
                 x=.06, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "calibration_curve.png", dpi=130, bbox_inches="tight")
    print(f"\nSaved {out / 'calibration_curve.png'} and calibration_metrics.csv")


if __name__ == "__main__":
    main()
