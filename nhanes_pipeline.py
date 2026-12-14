"""
Falls vs. medication use (incl. drug-class combinations) — NHANES 1999–2004 (BAQ + RXQ_RX + DEMO).

Works with any of the cycles you have:  suffix ""  = 1999–2000, "_B" = 2001–2002, "_C" = 2003–2004.
Put the .xpt files in one folder and run:
    python3 nhanes_pipeline.py --data nhanes/ [--out output_nhanes/] [--keep-vestibular]

Outcome      : BAQ020C "falling problems in past year" (asked of age 40+ only when BAQ010 = yes)
Exposure     : prescription drugs used in the past 30 days (RXQ_RX)
Design caveat: cross-sectional — drug use and falls are measured at the same interview, so results
               are associations, not "drug A -> fall". Use MIMIC for the time-ordered model.

Requires: pandas, numpy, scikit-learn, statsmodels
"""
import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CYCLES = {"": "1999-2000", "_B": "2001-2002", "_C": "2003-2004"}

# Column names changed between cycles -> map everything to one name.
RX_RENAME = {
    "RXD240B": "drug_name", "RXDDRUG": "drug_name",     # 1999–2002 vs 2003+
    "RXD030": "rx_use", "RXDUSE": "rx_use",
    "RXD260": "rx_days", "RXDDAYS": "rx_days",
    "RXD295": "rx_count", "RXDCOUNT": "rx_count",
}
MISSING_CODES = {7, 9, 77, 99, 777, 999, 7777, 9999, 77777, 99999}

# ---------------------------------------------------------------------------
# Drug classes (fall-risk-increasing drugs). Outpatient drugs added vs the MIMIC version
# (propoxyphene, barbiturates, carisoprodol, doxepin ...).
# ---------------------------------------------------------------------------
FRID_CLASSES = {
    "opioid": ["morphine", "hydromorphone", "oxycodone", "fentanyl", "tramadol", "methadone",
               "codeine", "hydrocodone", "meperidine", "propoxyphene", "pentazocine", "buprenorphine"],
    "benzodiazepine": ["lorazepam", "diazepam", "alprazolam", "clonazepam", "temazepam",
                       "chlordiazepoxide", "oxazepam", "triazolam", "clorazepate", "flurazepam"],
    "z_drug_barbiturate": ["zolpidem", "zaleplon", "eszopiclone", "butalbital", "phenobarbital"],
    "antipsychotic": ["haloperidol", "quetiapine", "olanzapine", "risperidone", "aripiprazole",
                      "ziprasidone", "chlorpromazine", "clozapine", "thioridazine", "perphenazine"],
    "antidepressant": ["sertraline", "citalopram", "escitalopram", "fluoxetine", "paroxetine",
                       "trazodone", "mirtazapine", "venlafaxine", "duloxetine", "bupropion",
                       "amitriptyline", "nortriptyline", "doxepin", "imipramine", "nefazodone"],
    "antiepileptic": ["levetiracetam", "phenytoin", "gabapentin", "pregabalin", "valpro",
                      "carbamazepine", "lamotrigine", "topiramate", "oxcarbazepine", "primidone"],
    "beta_blocker": ["metoprolol", "carvedilol", "atenolol", "labetalol", "propranolol",
                     "bisoprolol", "nadolol"],
    "ace_arb": ["lisinopril", "enalapril", "captopril", "benazepril", "quinapril", "ramipril",
                "fosinopril", "losartan", "valsartan", "irbesartan", "candesartan", "telmisartan"],
    "ccb": ["amlodipine", "diltiazem", "nifedipine", "verapamil", "felodipine"],
    "vasodilator_alpha": ["hydralazine", "clonidine", "isosorbide", "nitroglycerin", "prazosin",
                          "terazosin", "doxazosin", "tamsulosin"],
    "diuretic": ["furosemide", "torsemide", "bumetanide", "hydrochlorothiazide", "chlorthalidone",
                 "spironolactone", "metolazone", "triamterene", "indapamide"],
    "hypoglycemic": ["insulin", "glipizide", "glyburide", "glimepiride"],
    "anticholinergic": ["diphenhydramine", "hydroxyzine", "oxybutynin", "tolterodine",
                        "promethazine", "benztropine", "cyproheptadine"],
    "muscle_relaxant": ["cyclobenzaprine", "baclofen", "tizanidine", "methocarbamol", "carisoprodol"],
    "dopaminergic": ["carbidopa", "levodopa", "ropinirole", "pramipexole"],
}
CNS_CLASSES = ["opioid", "benzodiazepine", "z_drug_barbiturate", "antipsychotic",
               "antidepressant", "antiepileptic"]
# Drugs prescribed TO TREAT dizziness/vertigo -> reverse causation with this outcome.
VESTIBULAR = ["meclizine", "dimenhydrinate", "scopolamine"]


def ingredient_classes(name: str) -> set[str]:
    out = set()
    for ing in str(name).lower().split(";"):          # combo products: "ACETAMINOPHEN; OXYCODONE"
        ing = ing.strip()
        for c, kws in FRID_CLASSES.items():
            if any(k in ing for k in kws):
                out.add(c)
        if any(k in ing for k in VESTIBULAR):
            out.add("vestibular_suppressant")
    return out


# ---------------------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------------------
def read_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="latin-1")
    df["SEQN"] = df["SEQN"].round().astype(int)          # floats -> int for clean merges
    return df


def find_file(data: Path, stem: str):
    """Case-insensitive match, so BAQ_C.XPT / baq_c.xpt also work on Mac/Linux."""
    for p in data.iterdir():
        if p.name.lower() == f"{stem}.xpt".lower():
            return p
    return None


def load(data: Path):
    demo, baq, rx, found = [], [], [], []
    for sfx, label in CYCLES.items():
        f = {k: find_file(data, f"{k}{sfx}") for k in ("DEMO", "BAQ", "RXQ_RX")}
        missing = [k + sfx for k, p in f.items() if p is None]
        if missing and len(missing) < 3:
            print(f"[warn] cycle {label} skipped — missing: {', '.join(m + '.xpt' for m in missing)}")
        if missing:
            continue
        found.append(label)
        demo.append(read_xpt(f["DEMO"]).assign(cycle=label))
        baq.append(read_xpt(f["BAQ"]))
        rx.append(read_xpt(f["RXQ_RX"]).rename(columns=RX_RENAME))
    if not found:
        raise SystemExit(f"No complete DEMO/BAQ/RXQ_RX set found in {data}")
    return pd.concat(demo), pd.concat(baq), pd.concat(rx), found


def build(demo, baq, rx, cycles):
    n_cycles = len(cycles)
    log = {}
    # --- demographics. SAS xport stores 0 as ~5e-79 -> round.
    demo = demo.copy()
    demo["age"] = demo.RIDAGEYR.round()
    demo["male"] = (demo.RIAGENDR == 1).astype(int)
    # Interview weights (NHANES rule): the 4-yr weight is only valid when BOTH 1999–2000 and
    # 2001–2002 are included. 1999–2004 -> 2/3*WTINT4YR (99–02) and 1/3*WTINT2YR (03–04).
    both_early = {"1999-2000", "2001-2002"} <= set(cycles)
    if both_early and "WTINT4YR" in demo:
        early = demo.cycle.isin(["1999-2000", "2001-2002"])
        demo["weight"] = np.where(early, demo.WTINT4YR * 2 / n_cycles, demo.WTINT2YR / n_cycles)
    else:
        demo["weight"] = demo.WTINT2YR / n_cycles
    assert demo.weight.notna().all(), "missing survey weight — check DEMO files"

    # --- outcome with skip pattern: BAQ020C only asked if BAQ010 == 1
    b = baq.copy()
    b["fall"] = np.select(
        [b.BAQ010 == 2, (b.BAQ010 == 1) & (b.BAQ020C == 1), (b.BAQ010 == 1) & (b.BAQ020C == 2)],
        [0, 1, 0], default=np.nan)              # 7/9/missing -> NaN
    log["BAQ_respondents"] = len(b)
    log["outcome_missing (refused/don't know)"] = int(b.fall.isna().sum())

    # --- medications
    rx = rx.copy()
    rx["drug_name"] = rx.drug_name.fillna("").str.strip()
    person_use = rx.groupby("SEQN").rx_use.first()
    named = rx[(rx.drug_name != "") & (rx.drug_name != "99999")]          # 99999 = unknown drug
    log["rx_rows_unknown_drug(99999)"] = int((rx.drug_name == "99999").sum())
    named = named.assign(classes=named.drug_name.map(ingredient_classes))
    n_rx = named.groupby("SEQN").drug_name.nunique().rename("n_rx")
    cls = (named.explode("classes").dropna(subset=["classes"]).assign(v=1)
                .pivot_table(index="SEQN", columns="classes", values="v", aggfunc="max", fill_value=0))
    all_cls = [*FRID_CLASSES, "vestibular_suppressant"]
    cls = cls.reindex(columns=all_cls, fill_value=0)

    # --- merge (one row per person)
    df = (b[["SEQN", "fall", "BAQ060C"]]
            .merge(demo[["SEQN", "cycle", "age", "male", "weight"]], on="SEQN", how="left")
            .merge(person_use.rename("rx_use"), left_on="SEQN", right_index=True, how="left")
            .merge(n_rx, left_on="SEQN", right_index=True, how="left")
            .merge(cls, left_on="SEQN", right_index=True, how="left"))
    df[["n_rx", *all_cls]] = df[["n_rx", *all_cls]].fillna(0)

    # Exclude: outcome unknown, age < 40 (not asked), medication status refused/don't know
    before = len(df)
    df = df[df.fall.notna() & (df.age >= 40) & df.rx_use.isin([1, 2])].copy()
    log["excluded"] = before - len(df)
    df["fall"] = df.fall.astype(int)

    df["n_frid_classes"] = df[list(FRID_CLASSES)].sum(axis=1)
    df["n_cns_classes"] = df[CNS_CLASSES].sum(axis=1)
    df["cns_ge3"] = (df.n_cns_classes >= 3).astype(int)
    log["analysed_n"] = len(df)
    log["falls"] = int(df.fall.sum())
    log["fall_prevalence_unweighted"] = round(df.fall.mean(), 3)
    log["fall_prevalence_weighted"] = round(np.average(df.fall, weights=df.weight), 3)
    return df, log


def add_pairs(df, min_count=10):
    cols = []
    for a, b in itertools.combinations(FRID_CLASSES, 2):
        v = (df[a] * df[b]).astype(int)
        if v.sum() >= min_count:
            df[f"{a}__x__{b}"] = v
            cols.append(f"{a}__x__{b}")
    return cols


# ---------------------------------------------------------------------------
# 2. Checks
# ---------------------------------------------------------------------------
def checks(df, baq):
    assert df.age.between(40, 85).all(), "age out of range — rounding/filter bug"
    assert df.SEQN.is_unique, "duplicate persons after merge"
    asked = baq.BAQ020C.notna()
    assert (baq.loc[asked, "BAQ010"] == 1).all(), "BAQ020C answered by someone with BAQ010 != 1"
    v = df.groupby("vestibular_suppressant").fall.agg(["mean", "size"])
    print("\n[check] fall prevalence by dizziness-treatment drugs (meclizine etc.) — reverse causation:")
    print(v.round(3).to_string())
    print("[check] self-reported 'off balance due to drugs' (BAQ060C) among fallers:",
          f"{(df.loc[df.fall == 1, 'BAQ060C'] == 3).mean():.1%}")


# ---------------------------------------------------------------------------
# 3. Interaction tests: does pair A×B add risk beyond A and B separately?
#    logit(p) = b0 + b1*age + b2*male + b3*A + b4*B + b5*(A×B)      -> report exp(b5)
# ---------------------------------------------------------------------------
def interaction_table(df, pair_cols):
    rows = []
    for pc in pair_cols:
        a, b = pc.split("__x__")
        X = sm.add_constant(df[["age", "male", a, b, pc]].astype(float))
        try:
            fit = sm.Logit(df.fall, X).fit(disp=0)
        except Exception:
            continue
        lo, hi = np.exp(fit.conf_int().loc[pc])
        rows.append({"pair": f"{a} + {b}", "n_both": int(df[pc].sum()),
                     "OR_interaction": np.exp(fit.params[pc]), "CI_low": lo, "CI_high": hi,
                     "p": fit.pvalues[pc]})
    t = pd.DataFrame(rows).sort_values("p")
    t["p_bonferroni"] = (t.p * len(t)).clip(upper=1)
    return t


def main_effects_table(df):
    rows = []
    for c in [*FRID_CLASSES, "cns_ge3"]:
        if df[c].sum() < 10:
            continue
        X = sm.add_constant(df[["age", "male", "n_rx", c]].astype(float))
        fit = sm.Logit(df.fall, X).fit(disp=0)
        lo, hi = np.exp(fit.conf_int().loc[c])
        rows.append({"class": c, "n_users": int(df[c].sum()), "OR_adj": np.exp(fit.params[c]),
                     "CI_low": lo, "CI_high": hi, "p": fit.pvalues[c]})
    return pd.DataFrame(rows).sort_values("p")


# ---------------------------------------------------------------------------
# 4. Prediction model (one row per person -> plain stratified CV is fine)
# ---------------------------------------------------------------------------
def evaluate(df, feature_sets, seed=0):
    """Compare feature sets. Pair features are many and sparse -> they can overfit;
    always check that adding them actually beats main effects only."""
    y = df.fall.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    models = {
        "logreg_L2": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000)),
        "random_forest": lambda: RandomForestClassifier(
            400, min_samples_leaf=10, class_weight="balanced_subsample", random_state=seed),
    }
    print(f"[model] 5-fold CV, PR-AUC baseline (prevalence) = {y.mean():.3f}")
    for fs_name, feats in feature_sets.items():
        X = df[feats].to_numpy(float)
        for name, make in models.items():
            if fs_name == "age+sex" and name != "logreg_L2":
                continue
            oof = np.zeros(len(y))
            for tr, te in cv.split(X, y):
                m = make().fit(X[tr], y[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            print(f"[model] {fs_name:22s} {name:14s} ROC-AUC={roc_auc_score(y, oof):.3f}  "
                  f"PR-AUC={average_precision_score(y, oof):.3f}")


def main():
    here = Path(__file__).resolve().parent
    default_data = here / "nhanes" if (here / "nhanes").is_dir() else here
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data,
                    help="folder with the .xpt files (default: 'nhanes' next to this script, "
                         "else the script's own folder)")
    ap.add_argument("--out", type=Path, default=here / "output_nhanes")
    ap.add_argument("--keep-vestibular", action="store_true",
                    help="include meclizine-type drugs as a feature (leaks the outcome)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    demo, baq, rx, cycles = load(args.data)
    df, log = build(demo, baq, rx, cycles)
    print(f"[data] cycles: {', '.join(cycles)}")
    print("[data] " + "\n[data] ".join(f"{k}: {v}" for k, v in log.items()))
    checks(df, baq)

    pair_cols = add_pairs(df)
    med = ["n_rx", *FRID_CLASSES, "n_frid_classes", "n_cns_classes", "cns_ge3"]
    if args.keep_vestibular:
        med.append("vestibular_suppressant")
    feature_sets = {"age+sex": ["age", "male"],
                    "+ drug classes": ["age", "male", *med],
                    "+ classes + pairs": ["age", "male", *med, *pair_cols]}
    print(f"[data] drug-pair features (>=10 people): {len(pair_cols)}")

    me = main_effects_table(df)
    print("\n[assoc] drug class -> falls, adjusted for age, sex, number of drugs:")
    print(me.round(3).to_string(index=False))
    it = interaction_table(df, pair_cols)
    print("\n[interaction] pair terms beyond each drug alone (top 10 by p):")
    print(it.head(10).round(3).to_string(index=False))

    print()
    evaluate(df, feature_sets)

    df.to_csv(args.out / "nhanes_model_dataset.csv", index=False)
    me.to_csv(args.out / "class_associations.csv", index=False)
    it.to_csv(args.out / "pair_interactions.csv", index=False)
    print(f"\n[out] wrote 3 CSVs to {args.out}/")


if __name__ == "__main__":
    main()
