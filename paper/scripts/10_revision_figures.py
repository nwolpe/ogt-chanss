#!/usr/bin/env python3
"""Revision figures (Figures 3 and 5, Supplementary Figure S1).

Run from the OGT repository root after 07 (CCA) and 09 (revision statistics):
  python3 paper/scripts/10_revision_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(".")
REV = ROOT / "paper/outputs/revision"
CCA = ROOT / "paper/outputs/cca"
FIG = ROOT / "paper/outputs/revision/figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID = "#222222", "#6b6b66", "#e6e5e0"
SITE_COL = {"Controls": "#8a8a85", "UK": "#2a78d6", "Spain": "#eb6834", "China": "#1baf7a"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left"})

d = pd.read_csv(REV / "revision_analysis_dataset.csv", low_memory=False)
P = d[d.group == "patient"].copy()
Ct = d[d.group == "control"].copy()
rng = np.random.default_rng(7)


def label(ax, s):
    ax.text(-0.13, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold", color=INK, va="bottom")


def strip(ax, groups, values, colors, ylabel, log=False):
    for i, (g, v, c) in enumerate(zip(groups, values, colors)):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        x = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(x, v, s=10, color=c, alpha=0.55, linewidths=0)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=2, solid_capstyle="round")
        ax.plot([i, i], [q1, q3], color=INK, lw=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ================================================================ Figure 2 (saved as figure3_revised): A reference comparison, B site, C trade-off, D clinical correlates
r4 = pd.read_csv(REV / "R4_clinical_correlations.csv")
r2 = pd.read_csv(REV / "R2_uniqueness_robustness.csv")
fig = plt.figure(figsize=(10.2, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.45, wspace=0.62)

# B: uniqueness by patient site, healthy reference group shown for context
ax = fig.add_subplot(gs[0, 1])
groups = ["Healthy\nreference"] + [f"{s}\n(n = {(P.site == s).sum()})" for s in ["UK", "Spain", "China"]]
vals = [Ct.test_uniqueness_mean, P[P.site == "UK"].test_uniqueness_mean, P[P.site == "Spain"].test_uniqueness_mean,
        P[P.site == "China"].test_uniqueness_mean]
strip(ax, groups, vals, [SITE_COL[k] for k in ["Controls", "UK", "Spain", "China"]], "Mean route uniqueness (log scale)", log=True)
ax.axvline(0.5, color=GRID, lw=1)
ax.set_title("Uniqueness by recruitment site")
label(ax, "B")

# C: fluency-uniqueness trade-off
ax = fig.add_subplot(gs[1, 0])
ax.scatter(Ct.test_route_count, Ct.test_uniqueness_mean, s=12, color=SITE_COL["Controls"], alpha=0.5, linewidths=0, label="Healthy reference")
for s in ["UK", "Spain", "China"]:
    sub = P[P.site == s]
    ax.scatter(sub.test_route_count, sub.test_uniqueness_mean, s=14, color=SITE_COL[s], alpha=0.8, linewidths=0.4,
               edgecolors="white", label=f"Patients, {s}")
ax.set_xscale("log"); ax.set_yscale("log")
rho = stats.spearmanr(P.test_route_count, P.test_uniqueness_mean, nan_policy="omit")[0]
ax.text(0.98, 0.96, f"Patients: ρ = {rho:.2f}", transform=ax.transAxes, ha="right", va="top", color=INK)
ax.set_xlabel("Number of routes (fluency, log scale)")
ax.set_ylabel("Mean route uniqueness (log scale)")
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Fluency–uniqueness trade-off")
label(ax, "C")

# D: clinical correlates of uniqueness within patients, unadjusted vs site-adjusted
ax = fig.add_subplot(gs[1, 1])
sub = r4[r4.predictor == "Motor-residualised uniqueness"]
order = ["BACS verbal fluency", "BACS verbal memory", "BACS digit sequencing", "BACS token motor", "BACS symbol coding",
         "BACS Tower of London", "BNSS motivation and pleasure", "BNSS expressive deficit", "AMI behavioural", "AMI social",
         "AMI emotional", "AES (self-report)", "CDS total", "PANSS positive", "PSP"]
y = np.arange(len(order))[::-1]
for analysis, off, col, mk in [("Unadjusted", 0.17, "#9a9993", "o"), ("Site-adjusted", -0.17, INK, "D")]:
    s = sub[sub.analysis == analysis].set_index("measure").loc[order]
    if analysis == "Unadjusted":
        ax.hlines(y + off, s.ci_low, s.ci_high, color=col, lw=1)
    sig = s.q_fdr < .05
    ax.scatter(s.rho, y + off, s=22, marker=mk, facecolors=np.where(sig, col, "white"), edgecolors=col, linewidths=1,
               label=f"{analysis} (filled: FDR q < .05)", zorder=3)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(y); ax.set_yticklabels(order)
ax.set_xlabel("Spearman ρ with motor-residualised uniqueness")
ax.set_xlim(-0.4, 0.65)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=2)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Clinical correlates within patients")
label(ax, "D")

# A: comparison with healthy reference group - robustness
ax = fig.add_subplot(gs[0, 0])
rows = [("All patients", "All patients"), ("All patients (motor-residualised)", "Motor-residualised"),
        ("Site: UK", "UK patients only"), ("Site: Spain", "Spain patients only"), ("Site: China", "China patients only"),
        ("Same coordinate frame as controls", "Same coordinate frame"), (r2.comparison[r2.comparison.str.startswith("Age-overlap")].iloc[0], "Age-overlap (18–39 y)"),
        ("Female participants only", "Women only"), ("Male participants only", "Men only"),
        ("Reference: other participants only", "Ref.: other participants"), ("Reference: control routes only", "Ref.: control routes"),
        ("Reference: balanced 100 v 100 pool", "Ref.: balanced pool"), ("Within-person mean pairwise distance", "Within-person spread")]
s = r2.set_index("comparison")
yy = np.arange(len(rows))[::-1]
g = [s.loc[k, "hedges_g"] for k, _ in rows]
lo = [s.loc[k, "g_ci_low"] for k, _ in rows]
hi = [s.loc[k, "g_ci_high"] for k, _ in rows]
ax.hlines(yy, lo, hi, color=SITE_COL["UK"], lw=1.2)
ax.scatter(g, yy, s=24, color=SITE_COL["UK"], zorder=3)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([lab for _, lab in rows])
ax.set_xlabel("Hedges g (healthy reference − patients), 95% CI")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Patients vs. reference group")
label(ax, "A")
fig.savefig(FIG / "figure3_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "figure3_revised.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ================================================================ Figure 4: exploration, clinical measures and replication across sites
# (the canonical correlation analysis is supplementary: Table S6 and Figure S3)
from scipy import stats as _st
MS = ROOT / "paper/outputs/multisite"
S1 = pd.read_csv(MS / "S1_site_replication_meta.csv"); S2 = pd.read_csv(MS / "S6_loso_prediction_fixed_reference.csv")  # fixed healthy reference bank, motor adjustment fitted on training sites
fig = plt.figure(figsize=(11.2, 9.8))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], hspace=0.8, wspace=0.85)
# A: component-specific partial correlations (site- and uniqueness-adjusted)
r13 = pd.read_csv(REV / "R13_component_clinical_partial.csv")
r13 = r13[r13.analysis == "Site- and uniqueness-adjusted"]
comps = ["Roaming entropy", "Option elaboration", "Perseveration ratio", "Novelty maintenance"]
meas = ["PSP", "BACS verbal fluency", "BNSS motivation and pleasure", "BNSS anhedonia", "BNSS asociality", "BNSS avolition",
        "BNSS expressive deficit", "BNSS blunted affect", "BNSS alogia"]
M = r13.pivot(index="component", columns="measure", values="rho").loc[comps, meas]
Q = r13.pivot(index="component", columns="measure", values="q_fdr").loc[comps, meas]
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
for i in range(len(comps)):
    for j in range(len(meas)):
        v, q = M.iloc[i, j], Q.iloc[i, j]
        ax.text(j, i, f"{v:.2f}".replace("0.", ".") + ("*" if q < .05 else ""), ha="center", va="center", fontsize=6.5,
                color="white" if abs(v) > 0.22 else INK, fontweight="bold" if q < .05 else "normal")
ax.set_xticks(range(len(meas))); ax.set_xticklabels(meas, rotation=50, ha="right")
ax.set_yticks(range(len(comps))); ax.set_yticklabels(comps)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Partial Spearman ρ")
ax.set_title("Component-specific correlates"); label(ax, "A")
# B: replication across sites
outs = [("Functioning (PSP)", "Functioning (PSP)"), ("BNSS asociality", "Asociality"),
        ("BNSS motivation and pleasure", "Motivation and pleasure"), ("BNSS anhedonia", "Anhedonia")]
ax = fig.add_subplot(gs[0, 1])
yt, ytl = [], []
for k, (o, nm) in enumerate(outs):
    base = (len(outs) - 1 - k) * 5.0
    for m, site in enumerate(["UK", "Spain", "China"]):
        row = S1[(S1.outcome == o) & (S1.site == site)].iloc[0]
        z, se = np.arctanh(row.rho), 1 / np.sqrt(row.n - 4); yv = base + 3 - m
        ax.hlines(yv, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), color=SITE_COL[site], lw=1.1)
        ax.scatter(row.rho, yv, s=24, color=SITE_COL[site], zorder=3, label=site if k == 0 else None)
    pooled = S1[(S1.outcome == o) & (S1.site == "Random-effects pooled")].iloc[0]; yv = base
    ax.fill([pooled.ci_low, pooled.rho, pooled.ci_high, pooled.rho], [yv, yv + 0.38, yv, yv - 0.38], color=INK, zorder=3,
            label="Pooled" if k == 0 else None)
    ax.text(1.05, base + 1.5, f"I² = {pooled.I2:.0%}", ha="right", va="center", fontsize=7, color=INK)
    yt.append(base + 1.5); ytl.append(nm)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(yt); ax.set_yticklabels(ytl); ax.set_xlim(-0.85, 1.08); ax.set_xticks([-0.5, 0, 0.5])
ax.set_xlabel("Roaming entropy, partial Spearman ρ (95% CI)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=4, fontsize=7, frameon=False, handletextpad=0.3, columnspacing=0.9)
ax.set_title("Replication across sites"); label(ax, "B")
# C: leave-one-site-out prediction
ax = fig.add_subplot(gs[1, 0])
louts = [("Functioning (PSP)", "Functioning"), ("BNSS asociality", "Asociality"), ("BNSS motivation and pleasure", "Motivation\nand pleasure"),
         ("BNSS anhedonia", "Anhedonia"), ("BNSS expressive deficit", "Expressive\ndeficit"), ("BACS verbal fluency", "Verbal\nfluency")]
models = [("Uniqueness only", "Uniqueness only", "#c9c8c2"), ("Uniqueness + roaming", "Uniqueness + roaming", "#9cc2ee"),
          ("Uniqueness + 4 components", "Uniqueness + all four components", SITE_COL["UK"])]
xs = np.arange(len(louts)); wdt = 0.26
for k, (mkey, mlab, col) in enumerate(models):
    vals, ps_ = [], []
    for o, _ in louts:
        row = S2[(S2.outcome == o) & (S2.model == mkey)].iloc[0]; vals.append(row.pooled_r); ps_.append(row.p_perm)
    xx = xs + (k - 1) * wdt
    ax.bar(xx, vals, width=wdt * 0.92, color=col, label=mlab)
    for x_, v, p_ in zip(xx, vals, ps_):
        if p_ < .05: ax.text(x_, v + 0.012, "*", ha="center", va="bottom", fontsize=9, color=INK)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([l.replace("\n", " ") for _, l in louts], fontsize=7.5, rotation=30, ha="right")
ax.set_ylabel("Out-of-sample r in held-out sites\n(pooled across the three sites)"); ax.set_ylim(-0.1, 0.45)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=7, frameon=False)
ax.set_title("Leave-one-site-out prediction"); label(ax, "C")
# D: illness stage
P_ = d[d.group == "patient"].copy()
P_["stage"] = np.where(P_.illness_duration <= 5, "Early psychosis", np.where(P_.illness_duration.notna(), "Longer illness", None))
Uc = "test_uniqueness_patient_motor_residualised"
def _pr(df, x, y):
    s_ = df[[x, y, Uc, "site"]].dropna(); R_ = s_[[x, y, Uc]].rank()
    Z = np.column_stack([np.ones(len(s_)), R_[Uc]] + ([pd.get_dummies(s_.site, drop_first=True, dtype=float).to_numpy()] if s_.site.nunique() > 1 else []))
    a_ = R_[x] - Z @ np.linalg.lstsq(Z, R_[x], rcond=None)[0]; b_ = R_[y] - Z @ np.linalg.lstsq(Z, R_[y], rcond=None)[0]
    return np.corrcoef(a_, b_)[0, 1], len(s_), Z.shape[1] - 1
ax = fig.add_subplot(gs[1, 1])
yt, ytl = [], []
for k, (y, nm) in enumerate([("PSP", "Functioning (PSP)"), ("BNSS_asociality", "Asociality")]):
    base = (1 - k) * 3.2
    for m, (st, col) in enumerate([("Early psychosis", SITE_COL["Spain"]), ("Longer illness", SITE_COL["UK"])]):
        r_, n_, kc = _pr(P_[P_.stage == st], "roaming_entropy_normalised", y)
        z, se = np.arctanh(r_), 1 / np.sqrt(n_ - 3 - kc); yv = base + 0.9 - m * 0.9
        ax.hlines(yv, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), color=col, lw=1.2)
        ax.scatter(r_, yv, s=30, color=col, zorder=3, label=f"{st} (n = {n_})" if k == 0 else None)
    yt.append(base + 0.45); ytl.append(nm)
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_yticks(yt); ax.set_yticklabels(ytl); ax.set_ylim(-0.8, 5.0); ax.set_xlim(-0.95, 0.95); ax.set_xticks([-0.5, 0, 0.5])
ax.set_xlabel("Roaming entropy, partial Spearman ρ (95% CI)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=7, frameon=False)
ax.set_title("Early psychosis vs. longer illness"); label(ax, "D")
fig.savefig(FIG / "figure5_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "figure5_revised.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ================================================================ Supplementary Figure S1 (apathy distributions, corrected AMI)
fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2))
for ax, (v, t, rngx) in zip(axes.ravel(), [("AMI_beh", "AMI behavioural", (0, 4)), ("AMI_soc", "AMI social", (0, 4)),
                                           ("AMI_emo", "AMI emotional", (0, 4)), ("AES_S", "AES (self-report)", (18, 72)),
                                           ("MAP", "BNSS motivation and pleasure", (0, 42)), ("EXP", "BNSS expressive deficit", (0, 30))]):
    x = pd.to_numeric(P[v], errors="coerce").dropna()
    ax.hist(x, bins=16, range=rngx, color=SITE_COL["UK"], alpha=0.85, edgecolor="white", linewidth=1)
    ax.axvline(x.median(), color=INK, lw=1.4)
    ax.set_title(t); ax.set_xlim(*rngx)
    ax.text(0.98, 0.95, f"n = {len(x)}\nmedian = {x.median():.2f}\nmean = {x.mean():.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    ax.set_xlabel("Score (higher = more apathy / symptoms)")
axes[0, 0].set_ylabel("Patients"); axes[1, 0].set_ylabel("Patients")
fig.tight_layout()
fig.savefig(FIG / "figureS1_apathy_distributions_revised.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Wrote figures to", FIG)

# ================================================================ Figure 3 (task-derived components), redrawn with patient-only Shapley values
S3DIR = ROOT / "paper/outputs/section3"
COMPS = [("roaming_entropy_normalised", "Roaming entropy"), ("submovements_mean_per_path", "Option elaboration"),
         ("perseveration_ratio", "Perseveration ratio"), ("temporal_prefix_uniqueness_spearman_rho", "Novelty maintenance")]
fig = plt.figure(figsize=(10.8, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.6, wspace=0.85)
# A: inter-correlations (Spearman, combined sample)
cm = pd.read_csv(S3DIR / "section3_mechanism_correlation_matrix.csv").replace({"Perseveration": "Perseveration ratio"})
labs3 = [l for _, l in COMPS]
Mx = cm.pivot(index="mechanism_1", columns="mechanism_2", values="spearman_rho").rename(index={"Perseveration": "Perseveration ratio"}, columns={"Perseveration": "Perseveration ratio"}).loc[labs3, labs3]
ax = fig.add_subplot(gs[0, 0])
Mplot = Mx.to_numpy().astype(float).copy(); np.fill_diagonal(Mplot, np.nan)
im = ax.imshow(np.ma.masked_invalid(Mplot), cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(4):
    for j in range(4):
        if i != j: ax.text(j, i, f"{Mx.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labs3, rotation=35, ha="right"); ax.set_yticks(range(4)); ax.set_yticklabels(labs3)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.set_label("Spearman ρ")
ax.set_title("Component inter-correlations"); label(ax, "A")
# B: patient-only Shapley R² (Table S5), with and without removing site differences
r7 = pd.read_csv(REV / "R7_shapley_by_group.csv").replace({"Perseveration": "Perseveration ratio"})
ax = fig.add_subplot(gs[0, 1])
yy = np.arange(4)[::-1]
for k, (samp, nm, col) in enumerate([("Patients only", "Patients", SITE_COL["UK"]),
                                      ("Patients only, site-residualised", "Patients, site differences removed", "#9cc2ee")]):
    sub = r7[r7["sample"] == samp].set_index("component").loc[labs3]
    ax.barh(yy + (0.19 if k == 0 else -0.19), sub.shapley_r2, height=0.36, color=col,
            label=f"{nm} (total R² = {sub.total_r2.iloc[0]:.2f})")
    for yv, v in zip(yy + (0.19 if k == 0 else -0.19), sub.shapley_r2):
        ax.text(v + 0.004, yv, f"{v:.3f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(labs3); ax.set_xlim(0, 0.32); ax.set_xlabel("Shapley R² (motor-residualised uniqueness)")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1, fontsize=7.5, frameon=False)
ax.set_title("Contribution to uniqueness within patients (n = 148)"); label(ax, "B")
# C: group differences (pooled z-scores)
ax = fig.add_subplot(gs[1, 0])
allg = d[["group"] + [c for c, _ in COMPS]].dropna()
for i, (c, nm) in enumerate(COMPS):
    z = (allg[c] - allg[c].mean()) / allg[c].std()
    for k, (g, col) in enumerate([("control", SITE_COL["Controls"]), ("patient", SITE_COL["UK"])]):
        v = z[allg.group == g].to_numpy(); pos = i + (-0.18 if k == 0 else 0.18)
        parts = ax.violinplot(v, positions=[pos], widths=0.34, showextrema=False)
        for b in parts["bodies"]: b.set_facecolor(col); b.set_alpha(0.25); b.set_edgecolor("none")
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(pos, q1, q3, color=col, lw=4); ax.scatter(pos, med, s=14, color="white", zorder=3, edgecolors=col)
ax.set_xticks(range(4)); ax.set_xticklabels(labs3, rotation=20, ha="right"); ax.set_ylabel("Component score (z)")
ax.axhline(0, color=GRID, lw=0.8)
ax.scatter([], [], color=SITE_COL["Controls"], label="Healthy reference"); ax.scatter([], [], color=SITE_COL["UK"], label="Patients")
ax.legend(loc="upper right", fontsize=7.5, frameon=False)
ax.set_title("Group differences"); label(ax, "C")
# D: attenuation of the group difference in uniqueness
att = pd.read_csv(S3DIR / "section3_group_effect_attenuation.csv")
ax = fig.add_subplot(gs[1, 1])
xs = np.arange(len(att))
ax.errorbar(xs, att.group_beta, yerr=[att.group_beta - att.group_ci_lower, att.group_ci_upper - att.group_beta], fmt="o",
            color=SITE_COL["UK"], ecolor=SITE_COL["UK"], capsize=4, ms=7)
for x, b, a in zip(xs, att.group_beta, att.attenuation_pct):
    ax.text(x + 0.08, b, f"{a:.0f}%" if x else "", va="center", fontsize=8, color=INK)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels(["Group only", "+ motor speed", "+ motor speed\n+ components"])
ax.set_ylabel("Patient − reference difference\nin uniqueness (B, 95% CI)"); ax.set_xlim(-0.5, 2.6)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Attenuation of the group difference"); label(ax, "D")
fig.savefig(FIG / "figure3_components.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "figure3_components.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Wrote Figure 3 (components) to", FIG)
