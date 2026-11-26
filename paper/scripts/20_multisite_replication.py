#!/usr/bin/env python3
"""Use the three recruitment sites as independent replication and generalisation tests (patients only).

Run from the repository root after 09_revision_statistics.py:
    python paper/scripts/20_multisite_replication.py

A  Per-site replication and random-effects meta-analysis (DerSimonian-Laird, I²) of partial Spearman correlations
   between roaming entropy and clinical measures, adjusting for motor-residualised uniqueness within each site.
B  Leave-one-site-out (LOSO) prediction: models fitted on two sites, evaluated on the third.
C  LOSO canonical correlation: CCA weights fitted on two sites, applied unchanged to the held-out site.
D  Independent CCA in each site; similarity of the resulting loading patterns across sites (Tucker congruence).

All variables are rank-transformed and standardised within site, so models are tested on whether within-site
associations generalise, not on site differences in level. BNSS item 4 (lack of normal distress) is not used.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("paper/outputs/revision")
RNG = np.random.default_rng(20261115)
N_PERM = 5000
SITES = ["UK", "Spain", "China"]
U = "test_uniqueness_patient_motor_residualised"
COMP = ["roaming_entropy_normalised", "submovements_mean_per_path", "perseveration_ratio", "temporal_prefix_uniqueness_spearman_rho"]
COMP_LAB = dict(zip(COMP, ["Roaming", "Elaboration", "Perseveration ratio", "Novelty"]))
CLIN = ["BNSS_anhedonia", "BNSS_asociality", "BNSS_avolition", "BNSS_blunted", "BNSS_alogia",
        "AMI_beh", "AMI_soc", "AMI_emo", "CDS", "VF", "BACS_comp", "PSP"]
OUTCOMES = {"PSP": "Functioning (PSP)", "BNSS_asociality": "BNSS asociality", "MAP": "BNSS motivation and pleasure",
            "BNSS_anhedonia": "BNSS anhedonia", "EXP": "BNSS expressive deficit", "VF": "BACS verbal fluency"}

d = pd.read_csv(OUT / "revision_analysis_dataset.csv", low_memory=False)
P = d[d.group == "patient"].copy().reset_index(drop=True)
lines: list[str] = []
def say(s=""): lines.append(s); print(s)

def zrank(x):
    r = stats.rankdata(x); return (r - r.mean()) / r.std(ddof=1)
def resid(y, Z):
    Z = np.column_stack([np.ones(len(y)), Z]); return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
def prep_site(df, cols, partial_uniq=True):
    """Within-site ranks, uniqueness partialled out, standardised."""
    out = np.zeros((len(df), len(cols)))
    u = zrank(df[U].to_numpy()) if partial_uniq else None
    for j, c in enumerate(cols):
        v = zrank(df[c].to_numpy())
        if partial_uniq: v = resid(v, u[:, None])
        out[:, j] = (v - v.mean()) / v.std(ddof=1)
    return out

# ---------------------------------------------------------------- A: per-site replication + meta-analysis
def partial_rho(df, x, y):
    s = df[[x, y, U]].dropna()
    a, b = resid(zrank(s[x].to_numpy()), zrank(s[U].to_numpy())[:, None]), resid(zrank(s[y].to_numpy()), zrank(s[U].to_numpy())[:, None])
    r = np.corrcoef(a, b)[0, 1]; n = len(s); t = r * np.sqrt((n - 3) / (1 - r * r))
    return r, n, 2 * stats.t.sf(abs(t), n - 3)
def meta(rs, ns):
    z = np.arctanh(rs); v = 1 / (np.array(ns) - 4); w = 1 / v
    zf = np.sum(w * z) / w.sum(); Q = np.sum(w * (z - zf) ** 2); df = len(z) - 1
    tau2 = max(0, (Q - df) / (w.sum() - np.sum(w ** 2) / w.sum())); ws = 1 / (v + tau2)
    zr = np.sum(ws * z) / ws.sum(); se = 1 / np.sqrt(ws.sum()); p = 2 * stats.norm.sf(abs(zr / se))
    I2 = max(0, (Q - df) / Q) if Q > 0 else 0
    return np.tanh(zr), np.tanh(zr - 1.96 * se), np.tanh(zr + 1.96 * se), p, I2, stats.chi2.sf(Q, df)

say("A. Roaming entropy vs clinical measures, uniqueness-adjusted, in each site separately")
rowsA = []
for y, lab in OUTCOMES.items():
    est = [partial_rho(P[P.site == s], "roaming_entropy_normalised", y) for s in SITES]
    r, lo, hi, p, I2, pQ = meta(np.array([e[0] for e in est]), [e[1] for e in est])
    cells = "  ".join(f"{s} {e[0]:+.2f} (n={e[1]}, p={e[2]:.3f})" for s, e in zip(SITES, est))
    say(f"  {lab:30s} {cells}  | pooled {r:+.2f} [{lo:+.2f}, {hi:+.2f}], p={p:.4f}, I²={I2:.0%}")
    for s, e in zip(SITES, est): rowsA.append(dict(outcome=lab, site=s, rho=e[0], n=e[1], p=e[2]))
    rowsA.append(dict(outcome=lab, site="Random-effects pooled", rho=r, ci_low=lo, ci_high=hi, p=p, I2=I2, p_heterogeneity=pQ))
say("  Uniqueness vs the same measures (site-specific, unadjusted Spearman):")
for y, lab in OUTCOMES.items():
    est = [stats.spearmanr(*P.loc[P.site == s, [U, y]].dropna().to_numpy().T) for s in SITES]
    say(f"    {lab:28s} " + "  ".join(f"{s} {e.statistic:+.2f} (p={e.pvalue:.2f})" for s, e in zip(SITES, est)))
say("  Uniqueness vs number of routes (fluency trade-off), per site:")
say("    " + "  ".join(f"{s} ρ = {stats.spearmanr(*P.loc[P.site == s, ['test_route_count', 'test_uniqueness_mean']].to_numpy().T).statistic:+.2f}" for s in SITES))
pd.DataFrame(rowsA).to_csv(OUT / "S1_site_replication_meta.csv", index=False)

# ---------------------------------------------------------------- B: LOSO prediction
def loso_predict(df, y, preds, shuffle=False):
    """Fit OLS on two sites (within-site ranked/standardised), predict held-out site; return per-site and pooled r."""
    blocks = {}
    for s in SITES:
        g = df[df.site == s][[y] + preds].dropna()
        X = np.column_stack([zrank(g[c].to_numpy()) for c in preds]); Y = zrank(g[y].to_numpy())
        if shuffle: Y = RNG.permutation(Y)
        blocks[s] = (X, Y)
    obs, pred, per = [], [], {}
    for s in SITES:
        Xtr = np.vstack([blocks[t][0] for t in SITES if t != s]); Ytr = np.concatenate([blocks[t][1] for t in SITES if t != s])
        b = np.linalg.lstsq(np.column_stack([np.ones(len(Ytr)), Xtr]), Ytr, rcond=None)[0]
        Xte, Yte = blocks[s]; yhat = np.column_stack([np.ones(len(Yte)), Xte]) @ b
        per[s] = np.corrcoef(yhat, Yte)[0, 1]; obs.append(Yte); pred.append(yhat)
    obs, pred = np.concatenate(obs), np.concatenate(pred)
    return per, np.corrcoef(obs, pred)[0, 1], 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)

say("\nB. Leave-one-site-out prediction (train on two sites, test on the third)")
rowsB = []
models = {"Uniqueness only": [U], "Uniqueness + roaming": [U, "roaming_entropy_normalised"], "Uniqueness + 4 components": [U] + COMP}
for y, lab in OUTCOMES.items():
    for mname, preds in models.items():
        per, r, r2 = loso_predict(P, y, preds)
        null = np.array([loso_predict(P, y, preds, shuffle=True)[1] for _ in range(1000)])
        p = (1 + np.sum(null >= r)) / (1 + len(null))
        say(f"  {lab:30s} {mname:26s} pooled r = {r:+.2f} (perm p = {p:.3f}), R² = {r2:+.3f}; " + ", ".join(f"{s} {per[s]:+.2f}" for s in SITES))
        rowsB.append(dict(outcome=lab, model=mname, pooled_r=r, pooled_R2=r2, p_perm=p, **{f"r_{s}": per[s] for s in SITES}))
pd.DataFrame(rowsB).to_csv(OUT / "S2_loso_prediction.csv", index=False)

# ---------------------------------------------------------------- C: LOSO CCA
def cca(X, Y):
    """Canonical weights for the first dimension (X, Y already standardised)."""
    def inv_sqrt(C):
        w, V = np.linalg.eigh(C); return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-10))) @ V.T
    n = len(X); Sxx, Syy, Sxy = X.T @ X / (n - 1), Y.T @ Y / (n - 1), X.T @ Y / (n - 1)
    K = inv_sqrt(Sxx) @ Sxy @ inv_sqrt(Syy); Uk, s, Vt = np.linalg.svd(K)
    a = inv_sqrt(Sxx) @ Uk[:, 0]; b = inv_sqrt(Syy) @ Vt[0]
    if np.corrcoef(X[:, 0], X @ a)[0, 1] < 0: a, b = -a, -b   # orient: roaming loads positively
    return a, b, s[0]
site_data = {}
for s in SITES:
    g = P[P.site == s][COMP + CLIN + [U]].dropna()
    site_data[s] = (prep_site(g, COMP), prep_site(g, CLIN))
Xall = np.vstack([site_data[s][0] for s in SITES]); Yall = np.vstack([site_data[s][1] for s in SITES])
a0, b0, r0 = cca(Xall, Yall)
say(f"\nC. Canonical correlation, beyond uniqueness (within-site preparation): pooled in-sample r = {r0:.2f}, n = {len(Xall)}")
rowsC = []; zs = []
for s in SITES:
    Xtr = np.vstack([site_data[t][0] for t in SITES if t != s]); Ytr = np.vstack([site_data[t][1] for t in SITES if t != s])
    a, b, rtr = cca(Xtr, Ytr); Xte, Yte = site_data[s]
    r = np.corrcoef(Xte @ a, Yte @ b)[0, 1]
    null = np.array([np.corrcoef(Xte @ a, Yte[RNG.permutation(len(Yte))] @ b)[0, 1] for _ in range(N_PERM)])
    p = (1 + np.sum(null >= r)) / (1 + N_PERM)
    lx = [np.corrcoef(Xte[:, j], Xte @ a)[0, 1] for j in range(len(COMP))]; ly = [np.corrcoef(Yte[:, j], Yte @ b)[0, 1] for j in range(len(CLIN))]
    say(f"  train {'+'.join(t for t in SITES if t != s):12s} (in-sample r = {rtr:.2f}) -> test {s:5s} n = {len(Xte)}: held-out r = {r:+.2f}, p = {p:.4f}")
    say(f"      held-out loadings: " + ", ".join(f"{COMP_LAB[c]} {v:+.2f}" for c, v in zip(COMP, lx)) + " | " + ", ".join(f"{c} {v:+.2f}" for c, v in zip(CLIN, ly)))
    rowsC.append(dict(test_site=s, n_test=len(Xte), r_train=rtr, r_heldout=r, p_perm=p)); zs.append(stats.norm.isf(p))
pc = stats.norm.sf(np.sum(zs) / np.sqrt(len(zs)))
say(f"  Combined across held-out sites (Stouffer): p = {pc:.2g}")
pd.DataFrame(rowsC).to_csv(OUT / "S3_loso_cca.csv", index=False)

# ---------------------------------------------------------------- D: independent CCA per site
say("\nD. Independent CCA in each site (within-site permutation p) and similarity of loading patterns")
L = {}
for s in SITES:
    X, Y = site_data[s]; a, b, r = cca(X, Y)
    null = np.array([cca(X, Y[RNG.permutation(len(Y))])[2] for _ in range(2000)])
    p = (1 + np.sum(null >= r)) / (1 + len(null))
    lx = np.array([np.corrcoef(X[:, j], X @ a)[0, 1] for j in range(X.shape[1])]); ly = np.array([np.corrcoef(Y[:, j], Y @ b)[0, 1] for j in range(Y.shape[1])])
    L[s] = (lx, ly)
    say(f"  {s:5s} n = {len(X)}: r = {r:.2f}, p = {p:.3f}; task loadings " + ", ".join(f"{COMP_LAB[c]} {v:+.2f}" for c, v in zip(COMP, lx)))
    say(f"        clinical loadings " + ", ".join(f"{c} {v:+.2f}" for c, v in zip(CLIN, ly)))
def tucker(u, v): return float(u @ v / np.sqrt((u @ u) * (v @ v)))
rowsD = []
for i, s in enumerate(SITES):
    for t in SITES[i + 1:]:
        cy, cx = tucker(L[s][1], L[t][1]), tucker(L[s][0], L[t][0])
        # null: congruence between site s loadings and loadings from site t after permuting its rows
        X, Y = site_data[t]
        null = []
        for _ in range(1000):
            a, b, _r = cca(X, Y[RNG.permutation(len(Y))]); ly = np.array([np.corrcoef(Y[:, j], Y[:, :] @ b)[0, 1] for j in range(Y.shape[1])])
            null.append(abs(tucker(L[s][1], ly)))
        p = (1 + np.sum(np.array(null) >= abs(cy))) / 1001
        say(f"  {s} vs {t}: clinical-loading congruence = {cy:+.2f} (perm p = {p:.3f}); task-loading congruence = {cx:+.2f}")
        rowsD.append(dict(site_a=s, site_b=t, congruence_clinical=cy, p_perm=p, congruence_task=cx))
pd.DataFrame(rowsD).to_csv(OUT / "S4_site_cca_congruence.csv", index=False)
(OUT / "S_multisite_summary.txt").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- E: LOSO CCA with fewer clinical measures / regularisation
# Exploratory follow-up to C: the 4 x 12 CCA does not transfer to held-out sites, so we test whether a smaller clinical
# set (the summary measures used in the univariate analyses) or shrinkage of the within-set covariances does.
def fit_cca(X, Y, lam=0.0, pls=False):
    def inv_sqrt(C):
        w, V = np.linalg.eigh(C); return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-10))) @ V.T
    n = len(X); Sxx, Syy, Sxy = X.T @ X / (n - 1), Y.T @ Y / (n - 1), X.T @ Y / (n - 1)
    if pls:
        Uk, s, Vt = np.linalg.svd(Sxy); a, b = Uk[:, 0], Vt[0]
    else:
        Sxx = (1 - lam) * Sxx + lam * np.eye(len(Sxx)); Syy = (1 - lam) * Syy + lam * np.eye(len(Syy))
        Uk, s, Vt = np.linalg.svd(inv_sqrt(Sxx) @ Sxy @ inv_sqrt(Syy)); a, b = inv_sqrt(Sxx) @ Uk[:, 0], inv_sqrt(Syy) @ Vt[0]
    if np.corrcoef(X[:, 0], X @ a)[0, 1] < 0: a, b = -a, -b
    return a, b
say("\nE. LOSO CCA variants (exploratory): held-out r per site, permutation p; Stouffer-combined p")
rowsE = []
sets = {"12 clinical measures": CLIN, "6 summary measures (MAP, EXP, PSP, VF, CDS, AMI behavioural)": ["MAP", "EXP", "PSP", "VF", "CDS", "AMI_beh"],
        "BNSS domains + PSP": ["BNSS_anhedonia", "BNSS_asociality", "BNSS_avolition", "BNSS_blunted", "BNSS_alogia", "PSP"]}
for sname, Ycols in sets.items():
    sd = {}
    for s in SITES:
        g = P[P.site == s][COMP + Ycols + [U]].dropna(); sd[s] = (prep_site(g, COMP), prep_site(g, Ycols))
    for mname, kw in [("CCA", {}), ("Regularised CCA (shrinkage 0.6)", {"lam": 0.6}), ("PLS", {"pls": True})]:
        per, zs = {}, []
        for s in SITES:
            Xtr = np.vstack([sd[t][0] for t in SITES if t != s]); Ytr = np.vstack([sd[t][1] for t in SITES if t != s])
            a, b = fit_cca(Xtr, Ytr, **kw); Xte, Yte = sd[s]; r = np.corrcoef(Xte @ a, Yte @ b)[0, 1]
            null = np.array([np.corrcoef(Xte @ a, Yte[RNG.permutation(len(Yte))] @ b)[0, 1] for _ in range(2000)])
            p = (1 + np.sum(null >= r)) / 2001; per[s] = (r, p); zs.append(stats.norm.isf(p))
        pc = stats.norm.sf(np.sum(zs) / np.sqrt(3))
        say(f"  {sname:62s} {mname:32s} " + "  ".join(f"{s} {per[s][0]:+.2f} (p={per[s][1]:.3f})" for s in SITES) + f" | combined p = {pc:.2g}")
        rowsE.append(dict(clinical_set=sname, method=mname, combined_p=pc, **{f"r_{s}": per[s][0] for s in SITES}, **{f"p_{s}": per[s][1] for s in SITES}))
pd.DataFrame(rowsE).to_csv(OUT / "S5_loso_cca_variants.csv", index=False)
(OUT / "S_multisite_summary.txt").write_text("\n".join(lines) + "\n")
