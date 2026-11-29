"""Is the site effect on uniqueness a treatment-resistance (clozapine) or illness-stage effect?

Run from the repository root after 09_revision_statistics.py:
    python paper/scripts/09b_site_treatment_checks.py
Writes paper/outputs/revision/R14_site_treatment_checks.txt (reported in the Table S1 and S2 legends).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

OUT = Path("paper/outputs/revision")
d = pd.read_csv(OUT / "revision_analysis_dataset.csv", low_memory=False)

# pandas >= 3 reads text columns as StringDtype, which patsy formulas (C(...)) cannot handle; use object dtype
d = d.astype({c: object for c in d.columns if pd.api.types.is_string_dtype(d[c]) and not pd.api.types.is_object_dtype(d[c])})
P = d[d.group == "patient"].copy()
P["uniq"] = P.test_uniqueness_mean
P["log_uniq"] = np.log(P.uniq)
P["speed"] = P.control_mean_speed_px_per_s
for c in ["clozapine", "polypharmacy", "AD_any"]:
    P[c] = P[c].astype(float)
P["site"] = pd.Categorical(P.site, categories=["China", "Spain", "UK"])
P["early_psychosis"] = (P.illness_duration <= 5).astype(float).where(P.illness_duration.notna())
lines = []
def say(*a): lines.append(" ".join(str(x) for x in a))

say("Early psychosis (<= 5 years since first episode) by site:")
for s, g in P.groupby("site", observed=True):
    say(f"  {s}: {g.early_psychosis.mean():.1%} (n = {g.early_psychosis.notna().sum()})")
ct = pd.crosstab(P.site, P.early_psychosis)
say("  chi2 p =", f"{stats.chi2_contingency(ct)[1]:.2g}")

treat = "speed + age_all + male + AP_BNFmax + clozapine + polypharmacy + AD_any"
D = P.dropna(subset=["uniq", "speed", "age_all", "male", "AP_BNFmax", "clozapine", "polypharmacy", "AD_any"])
for y in ["uniq", "log_uniq"]:
    full = smf.ols(f"{y} ~ {treat} + site", D).fit()
    no_site = smf.ols(f"{y} ~ {treat}", D).fit()
    site_only = smf.ols(f"{y} ~ speed + age_all + male + site", D).fit()
    cloz_only = smf.ols(f"{y} ~ clozapine", D).fit()
    say(f"\nOutcome {y} (n = {int(full.nobs)})")
    say(f"  with site:    clozapine B = {full.params.clozapine:.2f}, p = {full.pvalues.clozapine:.3f}")
    say(f"  without site: clozapine B = {no_site.params.clozapine:.2f}, p = {no_site.pvalues.clozapine:.3f}")
    say(f"  clozapine alone: R2 = {cloz_only.rsquared:.3f}, p = {cloz_only.pvalues.clozapine:.3f}")
    say(f"  site beyond treatment: dR2 = {full.rsquared - no_site.rsquared:.3f}, p = {full.compare_f_test(no_site)[1]:.2g}")
    say(f"  treatment beyond site: dR2 = {full.rsquared - site_only.rsquared:.3f}, p = {full.compare_f_test(site_only)[1]:.3f}")

X = pd.get_dummies(D[["speed", "age_all", "male", "AP_BNFmax", "clozapine", "polypharmacy", "AD_any", "site"]],
                   columns=["site"], drop_first=True, dtype=float)
X.insert(0, "const", 1.0)
say("\nVariance inflation factors:", {c: round(variance_inflation_factor(X.values, i), 2) for i, c in enumerate(X.columns) if c != "const"})
R = X.drop(columns="const").corr().values
names = list(X.columns[1:]); idx = [names.index("site_Spain"), names.index("site_UK")]; oth = [i for i in range(len(names)) if i not in idx]
gvif = np.linalg.det(R[np.ix_(idx, idx)]) * np.linalg.det(R[np.ix_(oth, oth)]) / np.linalg.det(R)
say(f"Generalised VIF for site = {gvif:.2f}")
ct = pd.crosstab(D.site, D.clozapine)
say(f"Cramer's V (site x clozapine) = {np.sqrt(stats.chi2_contingency(ct)[0] / ct.values.sum()):.2f}")

U = P[P.site == "UK"].dropna(subset=["uniq", "speed", "age_all", "male", "clozapine"])
a, b = U[U.clozapine == 1].uniq, U[U.clozapine == 0].uniq
say(f"\nUK only: clozapine n = {len(a)}, median {a.median():.0f}; no clozapine n = {len(b)}, median {b.median():.0f}; "
    f"Mann-Whitney p = {stats.mannwhitneyu(a, b).pvalue:.3f}")
for y in ["uniq", "log_uniq"]:
    for f in [f"{y} ~ clozapine + speed + age_all + male",
              f"{y} ~ clozapine + speed + age_all + male + C(source_platform)",
              f"{y} ~ clozapine + speed + age_all + male + AP_BNFmax + illness_duration"]:
        m = smf.ols(f, U.dropna(subset=["AP_BNFmax", "illness_duration"]) if "illness" in f else U).fit()
        say(f"  {f}: clozapine B = {m.params.clozapine:.2f}, p = {m.pvalues.clozapine:.3f}")

say("\nIllness duration vs uniqueness within site (Spearman):")
for s, g in P.groupby("site", observed=True):
    r = stats.spearmanr(g.illness_duration, g.uniq, nan_policy="omit")
    say(f"  {s}: rho = {r.statistic:.2f}, p = {r.pvalue:.3f}")

(OUT / "R14_site_treatment_checks.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
