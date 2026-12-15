"""
Exploratory data analysis for the NHANES falls x medication dataset.

Put this file next to nhanes_pipeline.py (it reuses that file's loading/cleaning code, so the EDA
looks at exactly the data the model sees). Then just run it (VS Code Run button works), or:
    python nhanes_eda.py --data nhanes --out eda_output

Outputs (in --out):
  tables : 01_cohort_flow.csv, 02_missingness.csv, 03_table1_fallers_vs_not.csv,
           04_top_drugs.csv, 05_class_crude_vs_adjusted.csv, 06_pair_counts.csv
  figures: fig1_fall_rate_by_age_sex.png, fig2_age_distribution.png, fig3_polypharmacy.png,
           fig4_fall_rate_by_class.png, fig5_pair_counts_heatmap.png, fig6_drugs_by_age.png
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")                       # save files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nhanes_pipeline import FRID_CLASSES, build, load, main_effects_table

# ---- style: two series max per chart, fixed colours, recessive axes ----------------------
NOFALL, FALL = "#257de0", "#f47230"        # blue = no fall, orange = fall (same in every figure)
WOMEN, MEN = "#00a888", "#6a4ce2"          # sex gets its own hues so orange always means "fall"
DRUGS = "#6a4ce2"                          # drug-count measure
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def wilson(k, n, z=1.96):
    """95% CI for a proportion k/n (Wilson score) — behaves well for small n / rare events."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, mid - half, mid + half


def rate_table(df, by):
    g = df.groupby(by, observed=True).fall.agg(falls="sum", n="size").reset_index()
    g["rate"], g["lo"], g["hi"] = wilson(g.falls, g.n)
    return g


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    print(f"  saved {name}")


# ======================================================================================
def main():
    default_data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--out", type=Path, default=HERE / "eda_output")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    demo, baq, rx, cycles = load(args.data)
    df, log = build(demo, baq, rx, cycles)
    overall = df.fall.mean()
    classes = list(FRID_CLASSES)
    print(f"Cycles: {', '.join(cycles)} | analysed n = {len(df)} | falls = {df.fall.sum()} "
          f"({overall:.1%} unweighted, {log['fall_prevalence_weighted']:.1%} weighted)\n")

    # ---------------------------------------------------------------- 1. cohort flow
    d = demo.assign(age=demo.RIDAGEYR.round())
    flow = pd.DataFrame({"step": [
        "All NHANES participants", "Age 40+", "Answered balance questionnaire",
        "Fall outcome known", "Medication status known (final cohort)"],
        "n": [len(d), int((d.age >= 40).sum()), len(baq),
              int(len(baq) - log["outcome_missing (refused/don't know)"]), len(df)]})
    flow.to_csv(out / "01_cohort_flow.csv", index=False)
    print("[1] Cohort flow\n" + flow.to_string(index=False) + "\n")

    # ---------------------------------------------------------------- 2. missingness
    raw = baq.merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR"]], on="SEQN", how="left")
    miss = (raw[["BAQ010", "BAQ020C", "BAQ060C", "RIDAGEYR", "RIAGENDR"]].isna().mean()
               .rename("fraction_missing").round(3).to_frame())
    miss["note"] = ["", "missing BY DESIGN: only asked if BAQ010 = 1",
                    "missing BY DESIGN: only asked if balance problem", "", ""]
    miss.to_csv(out / "02_missingness.csv")
    print("[2] Missingness (raw BAQ + DEMO)\n" + miss.to_string() + "\n")

    # ---------------------------------------------------------------- 3. Table 1
    def describe(g):
        row = {"n": len(g), "age_mean": g.age.mean(), "age_sd": g.age.std(),
               "male_%": 100 * g.male.mean(), "n_rx_median": g.n_rx.median(),
               "n_rx_IQR": f"{g.n_rx.quantile(.25):.0f}-{g.n_rx.quantile(.75):.0f}",
               "no_rx_%": 100 * (g.n_rx == 0).mean(), "cns_ge3_%": 100 * g.cns_ge3.mean()}
        row.update({f"{c}_%": 100 * g[c].mean() for c in classes})
        return pd.Series(row)
    t1 = pd.DataFrame({"no_fall": describe(df[df.fall == 0]),
                       "fall": describe(df[df.fall == 1])})
    t1.to_csv(out / "03_table1_fallers_vs_not.csv")
    print("[3] Table 1 — fallers vs non-fallers\n" + t1.to_string(float_format=lambda x: f"{x:.1f}") + "\n")

    # ---------------------------------------------------------------- 4. top drugs
    named = rx[rx.SEQN.isin(df.SEQN)].copy()
    named["drug_name"] = named.drug_name.fillna("").str.strip()
    named = named[(named.drug_name != "") & (named.drug_name != "99999")]
    users = named.drop_duplicates(["SEQN", "drug_name"]).merge(df[["SEQN", "fall"]], on="SEQN")
    top = users.groupby("drug_name").fall.agg(users="size", falls="sum")
    top = top[top.users >= 30].sort_values("users", ascending=False).head(25)
    top["fall_rate"] = (top.falls / top.users).round(3)
    top.to_csv(out / "04_top_drugs.csv")
    print("[4] Most-used drugs (>=30 users)\n" + top.to_string() + "\n")

    # ---------------------------------------------------------------- 5. crude vs adjusted
    crude = []
    for c in classes:
        a = df[(df[c] == 1)].fall
        b = df[(df[c] == 0)].fall
        if a.sum() == 0 or len(a) < 10:
            continue
        or_ = (a.sum() / (len(a) - a.sum())) / (b.sum() / (len(b) - b.sum()))
        crude.append({"class": c, "OR_crude": or_})
    cmp_ = pd.DataFrame(crude).merge(main_effects_table(df)[["class", "n_users", "OR_adj", "p"]],
                                     on="class")
    cmp_["shrinks_after_adjustment"] = (cmp_.OR_adj - 1).abs() < (cmp_.OR_crude - 1).abs()
    cmp_ = cmp_.sort_values("OR_crude", ascending=False)
    cmp_.to_csv(out / "05_class_crude_vs_adjusted.csv", index=False)
    print("[5] Crude vs adjusted odds ratios (adjusted = age, sex, number of drugs)\n"
          + cmp_.round(3).to_string(index=False) + "\n")

    # ---------------------------------------------------------------- 6. pair counts
    M = df[classes].T.dot(df[classes]).astype(int)
    M.to_csv(out / "06_pair_counts.csv")
    iu = np.triu_indices(len(classes), k=1)                  # each unordered pair once
    pairs = pd.Series(M.to_numpy()[iu])
    print(f"[6] Drug-class pairs: {len(pairs)} possible, {(pairs >= 10).sum()} with >=10 people, "
          f"{(pairs >= 50).sum()} with >=50 people\n")

    # ================================================================ FIGURES
    print("Figures:")
    # fig1 — fall rate by age group and sex
    df["age_group"] = pd.cut(df.age, [39, 49, 59, 69, 79, 85],
                             labels=["40-49", "50-59", "60-69", "70-79", "80-85"])
    r = rate_table(df, ["age_group", "male"])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(r.age_group.nunique())
    for i, (sex, col, lab) in enumerate([(0, WOMEN, "Women"), (1, MEN, "Men")]):
        s = r[r.male == sex]
        ax.bar(x + (i - .5) * .38, s.rate * 100, .36, color=col, label=lab)
        ax.errorbar(x + (i - .5) * .38, s.rate * 100, yerr=[(s.rate - s.lo) * 100, (s.hi - s.rate) * 100],
                    fmt="none", ecolor=INK2, capsize=3, lw=1)
    ax.axhline(overall * 100, color=INK2, ls="--", lw=1)
    ax.text(-.55, overall * 100 + .3, f"overall {overall:.1%}", va="bottom", ha="left", color=INK2, fontsize=8)
    ax.set_xticks(x, r.age_group.cat.categories)
    ax.set_xlabel("Age group (years)"); ax.set_ylabel("Reported falling problems (%)")
    ax.set_title("Fall prevalence by age and sex (95% CI)", loc="left")
    ax.legend()
    save(fig, out, "fig1_fall_rate_by_age_sex.png")

    # fig2 — age distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(40, 87, 3)
    ax.hist(df.loc[df.fall == 0, "age"], bins, density=True, color=NOFALL, alpha=.55, label="No fall",
            edgecolor="white", lw=1)
    h, _, _ = ax.hist(df.loc[df.fall == 1, "age"], bins, density=True, histtype="step", color=FALL, lw=2,
                      label="Fall")
    ax.annotate("last bar includes everyone 85+\n(NHANES top-codes age at 85)", xy=(83, h[-1]),
                xytext=(64, h[-1] * .85), arrowprops=dict(arrowstyle="->", color=INK2), color=INK2, fontsize=8)
    ax.set_xlabel("Age (years)"); ax.set_ylabel("Density")
    ax.set_title("Age distribution: fallers vs non-fallers", loc="left")
    ax.legend()
    save(fig, out, "fig2_age_distribution.png")

    # fig3 — polypharmacy dose-response
    df["rx_bin"] = pd.cut(df.n_rx, [-1, 0, 1, 2, 3, 4, 6, 100], labels=["0", "1", "2", "3", "4", "5-6", "7+"])
    r = rate_table(df, "rx_bin")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(r.rx_bin.astype(str), r.rate * 100, .6, color=FALL)
    ax.errorbar(r.rx_bin.astype(str), r.rate * 100, yerr=[(r.rate - r.lo) * 100, (r.hi - r.rate) * 100],
                fmt="none", ecolor=INK2, capsize=3, lw=1)
    for xi, (rate, n) in enumerate(zip(r.rate, r.n)):
        ax.text(xi, 1, f"n={n}", ha="center", color="white", fontsize=8)
    ax.set_xlabel("Number of different prescription drugs (past 30 days)")
    ax.set_ylabel("Reported falling problems (%)")
    ax.set_title("More drugs, more falls? (95% CI)", loc="left")
    save(fig, out, "fig3_polypharmacy.png")

    # fig4 — fall rate among users of each class
    rows = []
    for c in classes:
        u = df[df[c] == 1]
        if len(u) >= 10:
            p, lo, hi = wilson(u.fall.sum(), len(u))
            rows.append((c, len(u), float(p), float(lo), float(hi)))
    r = pd.DataFrame(rows, columns=["cls", "n", "rate", "lo", "hi"]).sort_values("rate")
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(r))
    ax.hlines(y, r.lo * 100, r.hi * 100, color=INK2, lw=1.5)
    ax.plot(r.rate * 100, y, "o", color=FALL, ms=8, mec="white", mew=1.5)
    ax.axvline(overall * 100, color=INK2, ls="--", lw=1)
    ax.text(overall * 100, -.9, f" overall {overall:.1%}", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(y, [f"{c}  (n={n})" for c, n in zip(r.cls, r.n)])
    ax.set_xlabel("Reported falling problems among users (%)")
    ax.set_title("Fall rate by drug class — crude, not age-adjusted", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig4_fall_rate_by_class.png")

    # fig5 — pair counts heatmap (sequential: one hue light -> dark)
    names = [c.replace("_", " ") for c in classes]
    Mp = M.to_numpy(dtype=float, copy=True)                 # writable copy
    np.fill_diagonal(Mp, np.nan)                            # diagonal = single-class users, not pairs
    Mp[Mp < 10] = np.nan                                    # too few to test -> grey cell
    cmap = matplotlib.colormaps["Blues"].copy()
    cmap.set_bad("#f2f2f2")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(np.log10(Mp), cmap=cmap, vmin=np.log10(10) - .3)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i == j:
                continue
            v = int(M.iat[i, j])
            ax.text(j, i, v, ha="center", va="center", fontsize=6.5,
                    color="white" if v >= 100 else (INK if v >= 10 else "#9c9c9c"))
    ax.set_xticks(range(len(classes)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), names, fontsize=8)
    ax.grid(False)
    ax.set_title("People taking BOTH drug classes (grey cells = under 10 people: too few to test)",
                 loc="left", fontsize=9)
    cb = fig.colorbar(im, ax=ax, shrink=.7)
    ticks = [10, 30, 100, 300]
    cb.set_ticks(np.log10(ticks), labels=[str(t) for t in ticks])
    cb.set_label("People on both (log scale)")
    save(fig, out, "fig5_pair_counts_heatmap.png")

    # fig6 — confounding: older people take more drugs
    g = df.groupby("age_group", observed=True).n_rx.agg(["mean", "sem"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g.age_group.astype(str), g["mean"], .6, color=DRUGS)
    ax.errorbar(g.age_group.astype(str), g["mean"], yerr=1.96 * g["sem"], fmt="none", ecolor=INK2, capsize=3, lw=1)
    ax.set_xlabel("Age group (years)"); ax.set_ylabel("Mean number of prescription drugs")
    ax.set_title("Older people take more drugs -> age confounds drug-fall links", loc="left")
    save(fig, out, "fig6_drugs_by_age.png")

    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    main()
