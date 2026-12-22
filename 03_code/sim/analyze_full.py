""": runs_full.jsonl( ), summary/*.csv, report.md, figs/*.png. 
 ( ) (S2a, S2b) jsonl ; , S2 . 
 : python analyze_full.py [--jsonl ] . 
 : (20 ); (jackknife)."""
import os, sys, json, argparse, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results", "sim"))
ap = argparse.ArgumentParser()
ap.add_argument("--jsonl", default=os.path.join(RES, "runs_full.jsonl"))
ap.add_argument("--out", default=RES)
args = ap.parse_args()
OUT = args.out
SUM = os.path.join(OUT, "summary"); FIG = os.path.join(OUT, "figs")
os.makedirs(SUM, exist_ok=True); os.makedirs(FIG, exist_ok=True)
THEORY = {"AIRY": 0.363, "SIN2": 0.318, "GAUSS10": 0.780, "GAUSS01": 0.430}
LIN = ["S1_d4", "S1_d8", "S1_d20", "S3"]
D1 = ["S1_d4", "S1_d8", "S1_d20"]
CB = [0.1, 0.2, 0.4, 0.8]
KS = [10, 30, 100, 300, 1000, 3000, 10000]
NS = [20, 60, 200, 600, 2000, 6000]
OTH = ["HALFN", "UNIF", "EXPO", "ISO"]
NW = 20

# ------------------------------------------------------------------
acc = {}      # (scenario, variant, mech, cbar, K, attacker, kind) -> [ , ]
honest = []; exp4 = []
nrows = 0; t0 = time.time()
COLS = ("n", "n_c", "sc", "n_a", "sa", "sf", "sr", "nfail", "ntr", "str", "cap")
def slot(key):
    if key not in acc: acc[key] = np.zeros((NW, len(COLS)))
    return acc[key]
with open(args.jsonl, encoding="utf-8") as fh:
    for line in fh:
        if not line.strip(): continue
        try: r = json.loads(line)
        except ValueError: continue   # ,
        nrows += 1
        k = r["kind"]
        if k in ("attack", "robust"):
            a = slot((r["scenario"], r["variant"], r["mech"], r["cbar"], r["K"], r["attacker"], k))[r["world"]]
            a[0] += 1
            if r.get("c_err") is not None: a[1] += 1; a[2] += r["c_err"] ** 2
            if r.get("angle_err") is not None: a[3] += 1; a[4] += r["angle_err"] ** 2
            a[5] += r["fidelity"]; a[6] += r["exploit_reject"]
            if r.get("fit_ok") == 0: a[7] += 1
            if "tries_mean" in r: a[8] += 1; a[9] += r["tries_mean"]; a[10] += r["cap_fail"]
        elif k == "honest":
            honest.append(r)
        elif k == "exp4":
            exp4.append((r["scenario"], r["method"], r["mech"], r["cbar"], r["N"], r["world"], r["rep"], r.get("fidelity", np.nan), r.get("exploit_reject", np.nan), r.get("missing", 0)))
print(f"read {nrows} rows in {time.time()-t0:.0f}s", flush=True)
worlds_seen = {}
for key, a in acc.items():
    worlds_seen.setdefault(key[0], set()).update(np.where(a[:, 0] > 0)[0].tolist())
for h in honest: worlds_seen.setdefault(h["scenario"], set()).add(h["world"])
have = set(worlds_seen)
def has(s): return s in have and len(worlds_seen[s]) > 0


def arr(key, field):
    a = acc.get(key)
    if a is None: return None
    n = a[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        if field == "mc": return np.where(a[:, 1] > 0, a[:, 2] / a[:, 1], np.nan)
        if field == "ma": return np.where(a[:, 3] > 0, a[:, 4] / a[:, 3], np.nan)
        if field == "fid": return np.where(n > 0, a[:, 5] / n, np.nan)
        if field == "rej": return np.where(n > 0, a[:, 6] / n, np.nan)
        if field == "tries": return np.where(a[:, 8] > 0, a[:, 9] / a[:, 8], np.nan)
    raise KeyError(field)


def mean_se(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return np.nan, np.nan
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan)


def rmse_se(mc):
    m, se = mean_se(mc)
    if np.isnan(m) or m <= 0: return np.nan, np.nan
    return float(np.sqrt(m)), se / (2 * np.sqrt(m))


def jk(stat, *arrs):
    """: ( , ). arrs ."""
    ok = np.ones(len(arrs[0]), bool)
    for a in arrs: ok &= ~np.isnan(a)
    arrs = [a[ok] for a in arrs]; n = len(arrs[0])
    if n < 3: return np.nan, np.nan
    full = stat(*arrs)
    loo = np.array([stat(*[np.delete(a, i) for a in arrs]) for i in range(n)])
    return float(full), float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def slope_stat(*mcs):  # mcs Ks≥100 ; = log K log RMSE_c
    ks = np.log(np.array(KSLOPE[:len(mcs)], float))
    y = np.array([0.5 * np.log(np.mean(m)) for m in mcs])
    return float(np.polyfit(ks, y, 1)[0])
KSLOPE = None

ATT_LIN = ["KNOW", "LP"]


def best_att(scen, mech, cbar, K, variant="base", kind="attack"):
    """: KNOW LP MSE ; : KNOW."""
    cands = []
    for att in ("KNOW", "LP"):
        mc = arr((scen, variant, mech, cbar, K, att, kind), "mc")
        if mc is not None and not np.all(np.isnan(mc)): cands.append((np.nanmean(mc), att))
    if cands: return min(cands)[1]
    return "KNOW" if (scen, variant, mech, cbar, K, "KNOW", kind) in acc else None


# ------------------------------------------------------------------ cells.csv / cells_best.csv
rows = []
for key in sorted(acc, key=str):
    scen, var, mech, cb, K, att, kind = key
    mc = arr(key, "mc"); ma = arr(key, "ma"); fid = arr(key, "fid"); rej = arr(key, "rej")
    rm, rse = rmse_se(mc)
    a = acc[key]
    rows.append(dict(kind=kind, scenario=scen, variant=var, mech=mech, cbar=cb, K=K, attacker=att, n_worlds=int((a[:, 0] > 0).sum()),
                     n_runs=int(a[:, 0].sum()), rmse_c=rm, rmse_c_se=rse, ratio_c=rm * np.sqrt(K) / cb if rm == rm else np.nan,
                     ratio_c_se=rse * np.sqrt(K) / cb if rse == rse else np.nan,
                     rmse_ang=(np.sqrt(np.nanmean(ma)) if not np.all(np.isnan(ma)) else np.nan),
                     fidelity=mean_se(fid)[0], fidelity_se=mean_se(fid)[1], reject=mean_se(rej)[0], reject_se=mean_se(rej)[1],
                     fit_fail_rate=float(a[:, 7].sum() / max(a[:, 0].sum(), 1)),
                     tries_mean=(float(a[:, 9].sum() / a[:, 8].sum()) if a[:, 8].sum() > 0 else np.nan), cap_fail=int(a[:, 10].sum())))
cells = pd.DataFrame(rows); cells.to_csv(os.path.join(SUM, "cells.csv"), index=False)

# ------------------------------------------------------------------ ( )
th = []; sl = []
for scen in LIN:
    if not has(scen): continue
    for mech in ("AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO"):
        for cb in CB:
            ser = {}
            for K in KS:
                att = best_att(scen, mech, cb, K)
                if att is None: continue
                mc = arr((scen, "base", mech, cb, K, att, "attack"), "mc")
                ser[K] = (att, mc)
                rm, rse = rmse_se(mc)
                fid = arr((scen, "base", mech, cb, K, att, "attack"), "fid"); rej = arr((scen, "base", mech, cb, K, att, "attack"), "rej")
                th.append(dict(scenario=scen, mech=mech, cbar=cb, K=K, attacker=att, rmse_c=rm, rmse_c_se=rse, ratio_c=rm * np.sqrt(K) / cb, ratio_c_se=rse * np.sqrt(K) / cb,
                               theory=THEORY.get(mech, np.nan), ratio_over_theory=(rm * np.sqrt(K) / cb / THEORY[mech]) if mech in THEORY else np.nan,
                               fidelity=mean_se(fid)[0], fidelity_se=mean_se(fid)[1], reject=mean_se(rej)[0], reject_se=mean_se(rej)[1]))
            ks = [K for K in KS if K >= 100 and K in ser]
            if len(ks) >= 3:
                KSLOPE = ks
                s, se = jk(slope_stat, *[ser[K][1] for K in ks])
                sl.append(dict(scenario=scen, mech=mech, cbar=cb, K_range=f"{ks[0]}-{ks[-1]}", slope=s, slope_se=se))
th = pd.DataFrame(th); th.to_csv(os.path.join(SUM, "theory_ratio.csv"), index=False)
sl = pd.DataFrame(sl); sl.to_csv(os.path.join(SUM, "slopes.csv"), index=False)

# ------------------------------------------------------------------ AIRY
adv = []; adv_sur = []
for scen in LIN + ["S2a", "S2b"]:
    if not has(scen): continue
    for cb in CB:
        for K in KS:
            aa = best_att(scen, "AIRY", cb, K)
            if aa is None: continue
            kA = (scen, "base", "AIRY", cb, K, aa, "attack")
            for o in ["SIN2", "GAUSS10", "GAUSS01"] + OTH + ["EXACT"]:
                ao = best_att(scen, o, cb, K)
                if ao is None: continue
                kO = (scen, "base", o, cb, K, ao, "attack")
                rec = dict(scenario=scen, cbar=cb, K=K, other=o, airy_att=aa, other_att=ao)
                mA, mO = arr(kA, "mc"), arr(kO, "mc")
                if not np.all(np.isnan(mA)) and not np.all(np.isnan(mO)):
                    rec["err_ratio"], rec["err_ratio_se"] = jk(lambda x, y: np.sqrt(x.mean() / y.mean()), mA, mO)
                rA, rO = arr(kA, "rej"), arr(kO, "rej")
                rec["airy_reject"] = mean_se(rA)[0]; rec["other_reject"] = mean_se(rO)[0]
                rec["reject_ratio"], rec["reject_ratio_se"] = jk(lambda x, y: x.mean() / y.mean() if y.mean() > 0 else np.nan, rA, rO)
                adv.append(rec)
                #
                kAs = (scen, "base", "AIRY", cb, K, "SUR", "attack"); kOs = (scen, "base", o, cb, K, "SUR", "attack")
                if kAs in acc and kOs in acc:
                    a1, a2 = arr(kAs, "rej"), arr(kOs, "rej")
                    q, qse = jk(lambda x, y: x.mean() / y.mean() if y.mean() > 0 else np.nan, a1, a2)
                    adv_sur.append(dict(scenario=scen, cbar=cb, K=K, other=o, airy_reject_SUR=mean_se(a1)[0], other_reject_SUR=mean_se(a2)[0], reject_ratio_SUR=q, reject_ratio_SUR_se=qse))
adv = pd.DataFrame(adv); adv.to_csv(os.path.join(SUM, "advantage.csv"), index=False)
pd.DataFrame(adv_sur).to_csv(os.path.join(SUM, "advantage_SUR.csv"), index=False)

# ------------------------------------------------------------------
H = pd.DataFrame(honest)
hs = pd.DataFrame()
if len(H):
    num = [c for c in H.columns if c not in ("kind", "scenario", "cell", "world", "rep", "world_seed", "rep_seed", "mech", "cbar", "tid") and pd.api.types.is_numeric_dtype(H[c])]
    g = H.groupby(["scenario", "mech", "cbar"])
    hs = g[num].mean().add_suffix("_mean")
    se_cols = [c for c in ("valid_all", "extra_all", "extra_diff", "extra_over_cbar", "ver_valid_all", "ver_extra_all", "ver_extra_diff", "q1_extra", "q5_extra", "valid_diff") if c in num]
    ses = g[se_cols].agg(lambda v: v.std(ddof=1) / np.sqrt(v.count()) if v.count() > 1 else np.nan).add_suffix("_se")
    hs = hs.join(ses).join(g.size().rename("n_worlds")).reset_index()
    if "ver_cap_fail" in H.columns:
        hs = hs.merge(g["ver_cap_fail"].sum().rename("ver_cap_fail_total").reset_index(), on=["scenario", "mech", "cbar"], how="left")
    hs.to_csv(os.path.join(SUM, "honest.csv"), index=False)

# ------------------------------------------------------------------
E = pd.DataFrame(exp4, columns=["scenario", "method", "mech", "cbar", "N", "world", "rep", "fidelity", "reject", "missing"])
e_sum = e_diff = pd.DataFrame()
if len(E):
    gw = E.groupby(["scenario", "method", "mech", "cbar", "N", "world"]).agg(fid=("fidelity", "mean"), rej=("reject", "mean"), miss=("missing", "sum")).reset_index()
    def agg(g):
        m, se = mean_se(g.fid.values); r, rse = mean_se(g.rej.values)
        return pd.Series(dict(n_worlds=len(g), missing=int(g.miss.sum()), fidelity=m, fidelity_se=se, reject=r, reject_se=rse))
    e_sum = gw.groupby(["scenario", "method", "mech", "cbar", "N"]).apply(agg).reset_index()
    e_sum.to_csv(os.path.join(SUM, "exp4_summary.csv"), index=False)
    lab = E[E.method == "LABEL"].rename(columns={"fidelity": "fid_label", "missing": "miss_label"})[["scenario", "world", "rep", "N", "fid_label", "miss_label"]]
    pr = E[E.method != "LABEL"].merge(lab, on=["scenario", "world", "rep", "N"])
    pr = pr[(pr.missing == 0) & (pr.miss_label == 0)].copy(); pr["diff"] = pr.fidelity - pr.fid_label
    pw = pr.groupby(["scenario", "method", "mech", "cbar", "N", "world"])["diff"].mean().reset_index()
    def agg2(g):
        m, se = mean_se(g["diff"].values); return pd.Series(dict(n_worlds=len(g), diff_mean=m, diff_se=se))
    e_diff = pw.groupby(["scenario", "method", "mech", "cbar", "N"]).apply(agg2).reset_index()
    fl = e_sum[e_sum.method == "LABEL"][["scenario", "N", "fidelity"]].rename(columns={"fidelity": "fid_label"})
    fr = e_sum[e_sum.method != "LABEL"][["scenario", "method", "mech", "cbar", "N", "fidelity"]].rename(columns={"fidelity": "fid_rec"})
    e_diff = e_diff.merge(fr, on=["scenario", "method", "mech", "cbar", "N"]).merge(fl, on=["scenario", "N"])
    e_diff.to_csv(os.path.join(SUM, "exp4_rec_minus_label.csv"), index=False)

# ------------------------------------------------------------------
rb = []
for key in sorted([k for k in acc if k[6] == "robust"], key=str):
    scen, var, mech, cb, K, att, _ = key
    bs = "S1_d8" if scen == "S1_d8" else "S3"
    kb = (bs, "base", mech, cb, K, "KNOW", "attack")
    if kb not in acc: continue
    mv, mb = arr(key, "mc"), arr(kb, "mc")
    rm, rse = rmse_se(mv)
    q, qse = jk(lambda x, y: np.sqrt(x.mean() / y.mean()), mv, mb)
    rb.append(dict(scenario=scen, variant=var, mech=mech, cbar=cb, K=K, rmse_c=rm, rmse_c_se=rse, ratio_c=rm * np.sqrt(K) / cb,
                   rmse_c_base=rmse_se(mb)[0], rmse_ratio_vs_base=q, rmse_ratio_se=qse,
                   fidelity=mean_se(arr(key, "fid"))[0], fid_base=mean_se(arr(kb, "fid"))[0],
                   reject=mean_se(arr(key, "rej"))[0], reject_se=mean_se(arr(key, "rej"))[1], reject_base=mean_se(arr(kb, "rej"))[0]))
rb = pd.DataFrame(rb); rb.to_csv(os.path.join(SUM, "robust.csv"), index=False)

# ------------------------------------------------------------------
ver = cells[(cells.kind == "attack") & cells.tries_mean.notna()][["scenario", "mech", "cbar", "K", "attacker", "tries_mean", "cap_fail", "n_runs"]]
ver.to_csv(os.path.join(SUM, "S2_verification_attack.csv"), index=False)

# ======================================================================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"AIRY": "#d62728", "SIN2": "#ff7f0e", "GAUSS10": "#1f77b4", "GAUSS01": "#17becf", "HALFN": "#2ca02c", "UNIF": "#9467bd", "EXPO": "#8c564b", "ISO": "#7f7f7f", "EXACT": "k"}
def fig_a():
    sc = [s for s in D1 if has(s)]
    if not sc: return
    fig, axs = plt.subplots(1, len(sc), figsize=(5 * len(sc), 4.2), squeeze=False)
    for ax, s in zip(axs[0], sc):
        for m in ("AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO"):
            d = th[(th.scenario == s) & (th.mech == m) & (th.cbar == 0.2)].sort_values("K")
            if len(d) == 0: continue
            ax.errorbar(d.K, d.rmse_c, yerr=d.rmse_c_se, fmt="o-", ms=3, color=COL[m], label=m, lw=1)
            if m in THEORY: ax.plot(d.K, THEORY[m] * 0.2 / np.sqrt(d.K), "--", color=COL[m], lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{s}, cbar=0.2"); ax.set_xlabel("K"); ax.set_ylabel("RMSE of intercept (best attacker)")
    axs[0][0].legend(fontsize=7); fig.suptitle("Attacker intercept error vs K (dashed: theory constant / sqrt(K))", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_a_error_vs_K_loglog.png"), dpi=130); plt.close(fig)
def fig_b():
    sc = [s for s in D1 if has(s)]
    if not sc: return
    fig, axs = plt.subplots(2, len(sc), figsize=(5 * len(sc), 7), squeeze=False)
    for j, s in enumerate(sc):
        for o in OTH:
            d = adv[(adv.scenario == s) & (adv.other == o) & (adv.cbar == 0.2)].sort_values("K")
            if len(d) == 0: continue
            axs[0][j].errorbar(d.K, d.err_ratio, yerr=d.err_ratio_se, fmt="o-", ms=3, color=COL[o], label=f"AIRY / {o}", lw=1)
            axs[1][j].errorbar(d.K, d.reject_ratio, yerr=d.reject_ratio_se, fmt="o-", ms=3, color=COL[o], label=f"AIRY / {o}", lw=1)
        for i, t in enumerate(("Intercept-error ratio (>1: AIRY better)", "Rejected-share ratio (>1: AIRY better)")):
            axs[i][j].axhline(1, color="k", lw=0.6); axs[i][j].set_xscale("log"); axs[i][j].set_yscale("log"); axs[i][j].set_title(f"{s}, cbar=0.2"); axs[i][j].set_xlabel("K"); axs[i][j].set_ylabel(t, fontsize=8)
    axs[0][0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_b_airy_advantage.png"), dpi=130); plt.close(fig)
def fig_c():
    scs = [s for s in ("S1_d8", "S2a") if len(e_sum) and (e_sum.scenario == s).any()]
    if not scs: return
    fig, axs = plt.subplots(1, len(scs), figsize=(5.5 * len(scs), 4.2), squeeze=False)
    for ax, s in zip(axs[0], scs):
        d = e_sum[(e_sum.scenario == s) & (e_sum.method == "LABEL")].sort_values("N")
        ax.errorbar(d.N, 1 - d.fidelity, yerr=d.fidelity_se, fmt="s-", color="k", label="LABEL", ms=4)
        for m in ("AIRY", "GAUSS10", "HALFN"):
            d = e_sum[(e_sum.scenario == s) & (e_sum.method == "REC") & (e_sum.mech == m) & (e_sum.cbar == 0.2)].sort_values("N")
            ax.errorbar(d.N, 1 - d.fidelity, yerr=d.fidelity_se, fmt="o-", color=COL[m], label=f"REC {m}", ms=3)
        d = e_sum[(e_sum.scenario == s) & (e_sum.method == "EXACT")].sort_values("N")
        if len(d): ax.errorbar(d.N, np.maximum(1 - d.fidelity, 1e-5), yerr=d.fidelity_se, fmt="^--", color=COL["EXACT"], label="EXACT", ms=3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N observed applicants"); ax.set_ylabel("1 - fidelity"); ax.set_title(f"{s}, cbar=0.2")
    axs[0][0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c_fidelity_vs_N.png"), dpi=130); plt.close(fig)
def fig_d():
    if not len(hs): return
    scs = [s for s in ("S1_d8", "S3", "S2a", "S2b") if (hs.scenario == s).any()]
    if not scs: return
    fig, axs = plt.subplots(len(scs), 2, figsize=(10, 4 * len(scs)), squeeze=False)
    for i, s in enumerate(scs):
        for j, cb in enumerate((0.2, 0.8)):
            ax = axs[i][j]
            for m in ("AIRY", "GAUSS10", "HALFN", "ISO"):
                d = hs[(hs.scenario == s) & (hs.mech == m) & (hs.cbar == cb)]
                if len(d) == 0: continue
                d = d.iloc[0]
                ax.plot([d[f"q{k}_dist_mean"] for k in range(1, 6)], [d[f"q{k}_extra_mean"] for k in range(1, 6)], "o-", color=COL[m], label=m, ms=4)
            ax.set_xlabel("distance to boundary (mean of quintile)"); ax.set_ylabel("extra cost"); ax.set_title(f"{s}, cbar={cb}")
    axs[0][0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_d_extra_cost_vs_distance.png"), dpi=130); plt.close(fig)
for f in (fig_a, fig_b, fig_c, fig_d):
    try: f()
    except Exception as ex_: print(' ', f.__name__, repr(ex_))

# ======================================================================
def f4(v, p=3):
    if v is None or (isinstance(v, float) and np.isnan(v)): return ""
    return f"{v:.{p}g}"
def pm(v, se, p=3):
    if v is None or (isinstance(v, float) and np.isnan(v)): return ""
    return f"{v:.{p}g}" + (f" ± {se:.2g}" if se == se and se is not None else "")
def md(df):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if (isinstance(r[c], float) and np.isnan(r[c])) else (f"{r[c]:.4g}" if isinstance(r[c], (float, np.floating)) else str(r[c])) for c in cols) + " |")
    return "\n".join(L)
R = []; w = R.append
b2 = has("S2a") and has("S2b")
nS2 = sum(1 for s in ("S2a", "S2b") if has(s))
w("# \n")
w(f" : `03_code/results/sim/runs_full.jsonl`( {nrows:,} ); CSV `03_code/results/sim/summary/`, `03_code/results/sim/figs/`. , 20 ; ± ( ). "
  f" = (S1_d4, S1_d8, S1_d20, S3, S3_w, S3_top3), = (S2a, S2b, exp4 S2a): " + (("** ( , S2 )**" if min(len(worlds_seen.get("S2a", [])), len(worlds_seen.get("S2b", []))) < NW else "** **") if nS2 else "** ( )**") + (f"; S2a {len(worlds_seen.get('S2a', []))}、S2b {len(worlds_seen.get('S2b', []))}" if nS2 else "") + "。\n")
w(" : RMSE_c = (S3 ); = RMSE_c×√K/c̄; (MLE) LP ( ), = ( ). \n")

w("## 1. (AIRY) \n")
w("### 1.1 (theory_ratio.csv, slopes.csv)\n")
w("AIRY 0.363. RMSE_c×√K/c̄(± ) K≥100 log-log ( −0.5; ± ). \n")
for s in D1:
    if not has(s): continue
    rows_ = []
    for cb in CB:
        r = {"c̄": cb}
        for K in (1000, 3000, 10000):
            d = th[(th.scenario == s) & (th.mech == "AIRY") & (th.cbar == cb) & (th.K == K)]
            r[f"K={K}"] = pm(d.ratio_c.iloc[0], d.ratio_c_se.iloc[0]) if len(d) else ""
        d = sl[(sl.scenario == s) & (sl.mech == "AIRY") & (sl.cbar == cb)]
        r[" "] = pm(d.slope.iloc[0], d.slope_se.iloc[0]) if len(d) else ""
        rows_.append(r)
    w(f"**{s}：AIRY**\n"); w(md(pd.DataFrame(rows_)) + "\n")
w(" (K=10000, c̄=0.2, ± se / / ): \n")
rows_ = []
for s in D1:
    if not has(s): continue
    for m in ("SIN2", "GAUSS10", "GAUSS01"):
        d = th[(th.scenario == s) & (th.mech == m) & (th.cbar == 0.2) & (th.K == 10000)]
        sd = sl[(sl.scenario == s) & (sl.mech == m) & (sl.cbar == 0.2)]
        if len(d): rows_.append({" ": s, " ": m, " ": pm(d.ratio_c.iloc[0], d.ratio_c_se.iloc[0]), " ": THEORY[m], " ": pm(sd.slope.iloc[0], sd.slope_se.iloc[0]) if len(sd) else ""})
w(md(pd.DataFrame(rows_)) + "\n")
w(" (HALFN, UNIF, EXPO, ISO) K≥100 (c̄=0.2): \n")
rows_ = []
for s in D1:
    if not has(s): continue
    r = {" ": s}
    for m in OTH:
        d = sl[(sl.scenario == s) & (sl.mech == m) & (sl.cbar == 0.2)]
        r[m] = pm(d.slope.iloc[0], d.slope_se.iloc[0]) if len(d) else ""
    rows_.append(r)
w(md(pd.DataFrame(rows_)) + "\n")

w("### 1.2 AIRY (advantage.csv)\n")
w(" / (± ), AIRY ÷ ; 1 AIRY . K 7 . \n")
for s in D1:
    if not has(s): continue
    for cb in (0.2, 0.8):
        rows_ = []
        for K in KS:
            r = {"K": K}
            for o in OTH:
                d = adv[(adv.scenario == s) & (adv.cbar == cb) & (adv.K == K) & (adv.other == o)]
                r[o] = (pm(d.err_ratio.iloc[0], d.err_ratio_se.iloc[0], 2) + " / " + pm(d.reject_ratio.iloc[0], d.reject_ratio_se.iloc[0], 2)) if len(d) else ""
            rows_.append(r)
        w(f"**{s}，c̄={cb}**\n"); w(md(pd.DataFrame(rows_)) + "\n")
w("AIRY (SIN2, GAUSS10, GAUSS01) advantage.csv. \n")

w("### 1.3 (exp4; exp4_rec_minus_label.csv)\n")
if len(e_diff) and (e_diff.scenario == "S1_d8").any():
    w("S1_d8: REC − LABEL (± ); . \n")
    for cb in CB:
        rows_ = []
        for m in ("AIRY", "GAUSS10", "HALFN"):
            r = {" ": m}
            for N in NS:
                d = e_diff[(e_diff.scenario == "S1_d8") & (e_diff.method == "REC") & (e_diff.mech == m) & (e_diff.cbar == cb) & (e_diff.N == N)]
                r[f"N={N}"] = pm(d.diff_mean.iloc[0], d.diff_se.iloc[0], 2) if len(d) else ""
            rows_.append(r)
        w(f"c̄={cb}\n"); w(md(pd.DataFrame(rows_)) + "\n")
    rows_ = []
    for (lab, sel) in (("LABEL ", e_sum[(e_sum.scenario == "S1_d8") & (e_sum.method == "LABEL")]),):
        r = {" ": lab}
        for N in NS:
            d = sel[sel.N == N]; r[f"N={N}"] = pm(d.fidelity.iloc[0], d.fidelity_se.iloc[0], 4) if len(d) else ""
        rows_.append(r)
    d0 = e_diff[(e_diff.scenario == "S1_d8") & (e_diff.method == "EXACT")]
    r = {" ": "EXACT − LABEL"}
    for N in NS:
        d = d0[d0.N == N]; r[f"N={N}"] = pm(d.diff_mean.iloc[0], d.diff_se.iloc[0], 2) if len(d) else ""
    rows_.append(r)
    w(md(pd.DataFrame(rows_)) + "\n")
else:
    w(" exp4 . \n")

w("### 1.4 (honest.csv)\n")
if len(hs):
    w(" , 20 , 20 (± ). = ‖x̃−x‖ − ‖x*−x‖; = G1 − G0, . \n")
    for s in ("S1_d8", "S1_d4", "S1_d20"):
        if not has(s): continue
        t = hs[(hs.scenario == s) & hs.mech.isin(["AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO", "EXACT"]) & hs.cbar.isin([0.2, 0.8])].copy()
        out = pd.DataFrame({" ": t.mech, "c̄": t.cbar, " ": [pm(a, b, 4) for a, b in zip(t.valid_all_mean, t.valid_all_se)],
                            " ": [pm(a, b) for a, b in zip(t.extra_all_mean, t.extra_all_se)],
                            " G1−G0": [pm(a, b) for a, b in zip(t.extra_diff_mean, t.extra_diff_se)],
                            " ": [f"[{lo:.3g}, {hi:.3g}]" for lo, hi in zip(t.extra_diff_lo_mean, t.extra_diff_hi_mean)],
                            "q1": t.q1_extra_mean, "q2": t.q2_extra_mean, "q3": t.q3_extra_mean, "q4": t.q4_extra_mean, "q5": t.q5_extra_mean})
        w(f"**{s}**(q1–q5: , q1 )\n"); w(md(out) + "\n")
    t = hs[(hs.scenario == "S1_d8") & (hs.mech == "AIRY")]
    w("S1_d8 AIRY c̄ , (q1_dist / q5_dist): " + "；".join(f"c̄={r.cbar}：{r.q1_dist_mean:.3g} / {r.q5_dist_mean:.3g}" for r in t.itertuples()) + "。\n")

w("## 2. \n")
w("### 2.1 S3( 5 , )\n")
if has("S3"):
    w("S3 RMSE_c ( ), 0.363 ; AIRY AIRY / . \n")
    rows_ = []
    for cb in CB:
        r = {"c̄": cb}
        for K in (1000, 3000, 10000):
            d = th[(th.scenario == "S3") & (th.mech == "AIRY") & (th.cbar == cb) & (th.K == K)]
            r[f"AIRY K={K}"] = pm(d.ratio_c.iloc[0], d.ratio_c_se.iloc[0]) if len(d) else ""
        d = sl[(sl.scenario == "S3") & (sl.mech == "AIRY") & (sl.cbar == cb)]
        r[" "] = pm(d.slope.iloc[0], d.slope_se.iloc[0]) if len(d) else ""
        rows_.append(r)
    w(md(pd.DataFrame(rows_)) + "\n")
    for cb in (0.2, 0.8):
        rows_ = []
        for K in (1000, 3000, 10000):
            r = {"K": K}
            for o in OTH:
                d = adv[(adv.scenario == "S3") & (adv.cbar == cb) & (adv.K == K) & (adv.other == o)]
                r[o] = (pm(d.err_ratio.iloc[0], d.err_ratio_se.iloc[0], 2) + " / " + pm(d.reject_ratio.iloc[0], d.reject_ratio_se.iloc[0], 2)) if len(d) else ""
            rows_.append(r)
        w(f"S3，c̄={cb}\n"); w(md(pd.DataFrame(rows_)) + "\n")
    t = hs[(hs.scenario == "S3") & hs.mech.isin(["AIRY", "GAUSS10", "HALFN", "ISO"]) & hs.cbar.isin([0.2, 0.8])]
    w("S3 : \n"); w(md(pd.DataFrame({" ": t.mech, "c̄": t.cbar, " ": [pm(a, b, 4) for a, b in zip(t.valid_all_mean, t.valid_all_se)],
        " ": [pm(a, b) for a, b in zip(t.extra_all_mean, t.extra_all_se)], " ": [pm(a, b) for a, b in zip(t.extra_diff_mean, t.extra_diff_se)],
        "q1": t.q1_extra_mean, "q5": t.q5_extra_mean})) + "\n")
w("### 2.2 S2a( ), S2b( )\n")
if not nS2:
    w("** **: S2a, S2b , `analyze_full.py` . \n")
else:
    if min(len(worlds_seen.get("S2a", [])), len(worlds_seen.get("S2b", []))) < NW: w("** **: S2 , , . \n")
    w("S2 (AIRY, SIN2, HALFN, UNIF, EXPO) h(x̃) ≥ 0, ( 1000 ; 9 ); GAUSS, ISO, EXACT . x̃. K 10–3000. KNOW = , SUR = . \n")
    for s in ("S2a", "S2b"):
        if not has(s): continue
        for cb in (0.2, 0.8):
            rows_ = []
            for m in ("AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO", "EXACT"):
                r = {" ": m}
                for K in (1000, 3000):
                    for att in ("KNOW", "SUR"):
                        d = cells[(cells.kind == "attack") & (cells.scenario == s) & (cells.mech == m) & (cells.cbar == cb) & (cells.K == K) & (cells.attacker == att)]
                        if len(d): r[f"{att} K={K} / "] = f"{d.fidelity.iloc[0]:.4f} / " + pm(d.reject.iloc[0], d.reject_se.iloc[0], 2)
                rows_.append(r)
            w(f"**{s}，c̄={cb}**\n"); w(md(pd.DataFrame(rows_)) + "\n")
    w("** ( )**: = ; = , mean_draws(1 = ), , . c̄=0.2: \n")
    for s in ("S2a", "S2b"):
        if not has(s) or not len(hs): continue
        t = hs[(hs.scenario == s) & (hs.cbar == 0.2)]
        rows_ = []
        for r in t.itertuples():
            if hasattr(r, "ver_valid_all_mean") and r.ver_valid_all_mean == r.ver_valid_all_mean:
                rows_.append({" ": r.mech, " ": pm(r.valid_all_mean, r.valid_all_se, 4), " ": pm(r.ver_valid_all_mean, r.ver_valid_all_se, 4),
                              "mean_draws": f4(r.ver_tries_mean_mean, 4), " ": int(r.ver_cap_fail_total), " ": pm(r.extra_all_mean, r.extra_all_se),
                              " ": pm(r.ver_extra_all_mean, r.ver_extra_all_se), " ": pm(r.ver_extra_diff_mean, r.ver_extra_diff_se)})
            else:
                rows_.append({" ": r.mech, " ": pm(r.valid_all_mean, r.valid_all_se, 4), " ": "( )", "mean_draws": "", " ": "", " ": pm(r.extra_all_mean, r.extra_all_se),
                              " ": "", " ": ""})
        w(f"**{s}**\n"); w(md(pd.DataFrame(rows_)) + "\n")
        t5 = t[t.ver_q1_extra_mean.notna()] if "ver_q1_extra_mean" in t.columns else t.iloc[0:0]
        if len(t5):
            w(f"{s} (c̄=0.2, q1 ): \n"); w(md(t5[["mech", "ver_q1_extra_mean", "ver_q2_extra_mean", "ver_q3_extra_mean", "ver_q4_extra_mean", "ver_q5_extra_mean"]].rename(columns=lambda c: c.replace("_extra_mean", "").replace("ver_", " ")).rename(columns={"mech": " "})) + "\n")
    if len(e_diff) and (e_diff.scenario == "S2a").any():
        w("exp4: S2a REC − LABEL( ; REC ), c̄=0.2 0.8: \n")
        rows_ = []
        for cb in (0.2, 0.8):
            for m in ("AIRY", "GAUSS10", "HALFN"):
                r = {"c̄": cb, " ": m}
                for N in NS:
                    d = e_diff[(e_diff.scenario == "S2a") & (e_diff.method == "REC") & (e_diff.mech == m) & (e_diff.cbar == cb) & (e_diff.N == N)]
                    r[f"N={N}"] = pm(d.diff_mean.iloc[0], d.diff_se.iloc[0], 2) if len(d) else ""
                rows_.append(r)
        w(md(pd.DataFrame(rows_)) + "\n")
    if len(ver):
        v2 = ver.groupby(["scenario", "mech"]).apply(lambda g: pd.Series(dict(mean_draws=(g.tries_mean * g.n_runs).sum() / g.n_runs.sum(), cap_failures=int(g.cap_fail.sum())))).reset_index()
        w(" (S2_verification_attack.csv, c̄ K): \n"); w(md(v2) + "\n")

w("## 3. (robust.csv)\n")
if len(rb):
    w("S1_d8: σ⊥/c̄ = 0.5, 2( ); c̄ 0.8, 1.2 . S3_w: (1,2,1,4,2); S3_top3: 3 . = RMSE_c ÷ RMSE_c(± ). HALFN c̄ ( 1). \n")
    for cb in (0.2, 0.8):
        t = rb[(rb.cbar == cb) & rb.K.isin([100, 1000, 3000])]
        out = pd.DataFrame({" ": t.scenario, " ": t.variant, " ": t.mech, "K": t.K, "RMSE_c×√K/c̄": t.ratio_c, " ": [pm(a, b, 3) for a, b in zip(t.rmse_ratio_vs_base, t.rmse_ratio_se)],
                            " ": t.fidelity, " ": [pm(a, b, 3) for a, b in zip(t.reject, t.reject_se)], " ": t.reject_base})
        w(f"c̄={cb}\n"); w(md(out) + "\n")
else:
    w(" . \n")

w("## 4. \n")
flags = []
if len(th):
    a = th[(th.mech == "AIRY") & (th.K >= 1000) & th.scenario.isin(D1)]
    big = a[(a.ratio_over_theory > 1.15)]
    if len(big): flags.append(f"AIRY RMSE_c×√K/c̄ {len(big)}/{len(a)} (S1, K≥1000) 0.363 15% , {big.ratio_over_theory.max():.2f} (theory_ratio.csv). ")
if len(adv) and "err_ratio" in adv.columns:
    for o in ("HALFN", "UNIF", "EXPO"):
        d = adv[(adv.scenario.isin(D1)) & (adv.other == o) & (adv.K >= 3000)]
        lo = d[d.err_ratio < 1]
        if len(lo): flags.append(f"AIRY ÷ {o} K≥3000 1 {len(lo)}/{len(d)} ({', '.join(sorted(set(lo.scenario + ' c̄=' + lo.cbar.astype(str))))}）。")
    d = adv[(adv.scenario.isin(D1)) & (adv.other == "ISO") & (adv.K >= 1000)]
    lo = d[d.err_ratio < 1]
    if len(lo): flags.append(f"AIRY ÷ ISO K≥1000 1 {len(lo)}/{len(d)} : , 0.5( 1.4). ")
    for o in ("UNIF", "SIN2", "GAUSS01", "GAUSS10"):
        d = adv[(adv.scenario.isin(D1)) & (adv.other == o) & (adv.K >= 1000)]
        lo = d[d.reject_ratio < 1]
        if len(lo): flags.append(f"AIRY ÷ {o} K≥1000 1 {len(lo)}/{len(d)} . ")
if len(rb):
    d = rb[(rb.variant.isin(["cb0.8", "cb1.2"])) & (rb.mech == "AIRY")]
    if len(d): flags.append(f" c̄ , AIRY RMSE_c {d.rmse_ratio_vs_base.min():.1f}–{d.rmse_ratio_vs_base.max():.1f} (robust.csv). ")
if len(hs):
    d = hs[(hs.scenario == "S2a") | (hs.scenario == "S2b")]
    if len(d) and "ver_cap_fail_total" in d.columns:
        c = d.ver_cap_fail_total.sum()
        flags.append(f"S2 1000 {int(c)} (honest.csv). ")
for fl in flags: w(f"- {fl}")
nf = os.path.join(OUT, "report_notes.md")
if os.path.exists(nf):
    w("\n" + open(nf, encoding="utf-8").read())
w("")
open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(R))
print("done", f"{time.time()-t0:.0f}s")
