"""
Step 2 of the fall-risk program: predict fall risk for a new patient.

Interactive (VS Code Run button):   python predict_fall_risk.py
One-line:   python predict_fall_risk.py --age 78 --sex F --drugs "lorazepam, furosemide, lisinopril"
Batch CSV:  python predict_fall_risk.py --csv patients.csv     (columns: id, age, sex, drugs)
            -> writes patients_predictions.csv

RESEARCH PROTOTYPE — trained on cross-sectional, self-reported survey data. Shows associations,
not causes. Not validated for clinical decisions.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib
import numpy as np
import pandas as pd

from nhanes_pipeline import CNS_CLASSES, FRID_CLASSES, VESTIBULAR, ingredient_classes

PRETTY = {"male": "male sex", "age": "age", "n_rx": "number of drugs", "n_frid_classes": "number of fall-risk classes",
          "n_cns_classes": "number of CNS-active classes", "cns_ge3": "3+ CNS-active classes"}


def factor_label(k, f):
    if k == "male":
        return "male sex" if f["male"] else "female sex"
    return PRETTY.get(k, k.replace("_", " "))


def patient_features(age: float, sex: str, drugs: list[str]):
    drugs = [d.strip() for d in drugs if d.strip()]
    sex = sex.strip().upper()[:1]
    if sex not in ("M", "F"):
        raise ValueError("sex must be M or F")
    per_drug = {d: ingredient_classes(d) - {"vestibular_suppressant"} for d in drugs}
    classes = set().union(*per_drug.values()) if per_drug else set()
    f = {"age": float(age), "male": int(sex == "M"), "n_rx": len({d.lower() for d in drugs})}
    f.update({c: int(c in classes) for c in FRID_CLASSES})
    f["n_frid_classes"] = sum(f[c] for c in FRID_CLASSES)
    f["n_cns_classes"] = sum(f[c] for c in CNS_CLASSES)
    f["cns_ge3"] = int(f["n_cns_classes"] >= 3)
    vestib = [d for d in drugs if any(k in d.lower() for k in VESTIBULAR)]
    return f, per_drug, vestib


def predict(bundle, age, sex, drugs):
    f, per_drug, vestib = patient_features(age, sex, drugs)
    warnings = []
    lo, hi = bundle["meta"]["age_range"]
    if not lo <= f["age"] <= hi:
        warnings.append(f"age {f['age']:.0f} is outside the training range {lo}-{hi}; clipped to {min(max(f['age'], lo), hi)}")
        f["age"] = min(max(f["age"], lo), hi)
    if vestib:
        warnings.append(f"{', '.join(vestib)}: usually prescribed FOR dizziness — not used by the model, "
                        "but the underlying dizziness is itself a fall risk")

    for col, what in (("n_cns_classes", "CNS-active"), ("n_frid_classes", "fall-risk")):
        n_seen = bundle.get("n_with_at_least", {}).get(col, {}).get(min(f[col], 15), None)
        if n_seen is not None and f[col] > 0 and n_seen < 30:
            warnings.append(f"only {n_seen} people in the training data had {f[col]}+ {what} drug classes -> "
                            "this estimate is an extrapolation; treat the exact % as unreliable")

    x = np.array([[f[k] for k in bundle["features"]]], float)
    model = bundle["model"]
    risk = float(model.predict_proba(x)[0, 1])

    # contribution of each feature in log-odds, relative to the average training patient
    scaler, lr = model[0], model[-1]
    z = (x[0] - scaler.mean_) / scaler.scale_
    contrib = pd.Series(lr.coef_[0] * z, index=bundle["features"])
    contrib = contrib[[k for k in contrib.index if f[k] != 0 or k in ("age", "male")]]  # only what this patient has

    age_group = min(int(f["age"] // 10 * 10), 80)
    return {"risk": risk, "high_risk": risk >= bundle["threshold"], "threshold": bundle["threshold"],
            "same_age_rate": bundle["age_rates"].get(age_group, bundle["base_rate"]), "age_group": age_group,
            "features": f, "per_drug": per_drug, "contrib": contrib.sort_values(ascending=False),
            "warnings": warnings}


def print_report(r, bundle):
    f = r["features"]
    print("\n" + "=" * 62)
    print(f" Estimated probability of falling problems (12 months): {r['risk']:.1%}")
    ag = f"{r['age_group']}-{r['age_group'] + 9}" if r["age_group"] < 80 else "80+"
    print(f" Average for age {ag} in training data:                 {r['same_age_rate']:.1%}")
    flag = "HIGH RISK — consider medication review" if r["high_risk"] else "below high-risk cut-off"
    print(f" Classification (cut-off {r['threshold']:.1%}):               {flag}")
    print("=" * 62)

    print("\nDrugs entered:")
    if not r["per_drug"]:
        print("  (none)")
    for d, cls in r["per_drug"].items():
        print(f"  - {d:28s} {', '.join(sorted(cls)) if cls else 'not a fall-risk class (counts toward total)'}")
    print(f"  total drugs: {f['n_rx']} | fall-risk classes: {f['n_frid_classes']} | CNS-active classes: {f['n_cns_classes']}")

    print("\nWhat pushes the estimate up (+) or down (-) vs an average patient:")
    for k, v in r["contrib"].items():
        if abs(v) < 0.02:
            continue
        print(f"  {'+' if v > 0 else '-'} {factor_label(k, f):30s} {v:+.2f}")
    print("  (log-odds units: +0.7 roughly doubles the odds, -0.7 roughly halves them)")

    for w in r["warnings"]:
        print(f"\n[!] {w}")
    m = bundle["meta"]
    print(f"\nModel: {m['trained_on']}, n={m['n']}, CV ROC-AUC {m['cv_roc_auc']}. At this cut-off it catches "
          f"~{m['recall_at_threshold']:.0%} of fallers; ~{m['precision_at_threshold']:.0%} of flagged people fall.")
    print("Research prototype: associations from survey data, not a clinical tool.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=HERE / "fall_risk_model.joblib")
    ap.add_argument("--age", type=float)
    ap.add_argument("--sex")
    ap.add_argument("--drugs", default="", help='comma-separated, e.g. "lorazepam, furosemide"')
    ap.add_argument("--csv", type=Path, help="batch file with columns id, age, sex, drugs")
    args = ap.parse_args()

    if not args.model.exists():
        sys.exit(f"Model file not found: {args.model}\nRun train_fall_model.py first.")
    bundle = joblib.load(args.model)

    if args.csv:
        pts = pd.read_csv(args.csv)
        rows = []
        for _, p in pts.iterrows():
            drugs = str(p.get("drugs", "") if pd.notna(p.get("drugs")) else "").split(",")
            r = predict(bundle, p["age"], p["sex"], drugs)
            rows.append({"id": p.get("id", _), "risk": round(r["risk"], 4), "high_risk": r["high_risk"],
                         "n_drugs": r["features"]["n_rx"], "cns_classes": r["features"]["n_cns_classes"],
                         "top_factor": factor_label(r["contrib"].index[0], r["features"]) if len(r["contrib"]) else "",
                         "warnings": " | ".join(r["warnings"])})
        out = args.csv.with_name(args.csv.stem + "_predictions.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"Wrote {len(rows)} predictions -> {out}")
        return

    if args.age is None:                     # interactive mode
        print("Fall-risk estimator (Ctrl+C to quit)")
        while True:
            try:
                age = float(input("\nAge (40-85): "))
                sex = input("Sex (M/F): ")
                drugs = input("Prescription drugs, comma-separated (blank if none): ").split(",")
                print_report(predict(bundle, age, sex, drugs), bundle)
            except ValueError as e:
                print(f"Input error: {e}")
            except (KeyboardInterrupt, EOFError):
                print("\nbye")
                break
    else:
        if not args.sex:
            sys.exit("--sex is required with --age")
        print_report(predict(bundle, args.age, args.sex, args.drugs.split(",")), bundle)


if __name__ == "__main__":
    main()
