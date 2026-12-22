"""A1 : exp4 , fid_new. 
 : emp/summarize_supp.py 92–117 ( ; , 20 t ). 
 S1(8 ): sim/analyze_full.py 204–223 ( , 20 , ). 
 : fidelity, exp4_allN.csv, exp4_summary.csv, exp4_rec_minus_label.csv . 
 : results/fix_2026-12-22/summary/exp4_allN.csv( , fidelity paired_d_fid_* ), exp4_allN_diag.csv( , ), 
 sim_exp4_summary.csv, sim_exp4_rec_minus_label.csv( S1_d8, ), sim_exp4_diag.csv. 
 : python -B summarize_exp4.py [real,sim]"""
import os, sys, json, glob
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results"); FIX = os.path.join(RES, "fix_2026-12-22"); S = os.path.join(FIX, "summary")
os.makedirs(S, exist_ok=True); what = sys.argv[1].split(",") if len(sys.argv) > 1 else ["real", "sim"]
KEEP = ["scenario", "world", "rep", "N", "method", "mech", "cbar", "tid", "n_rej_obs", "missing", "fidelity", "fid_new", "fid_seen", "fid_unseen", "exploit_reject", "sd_rms"]


def rows(sub):
    out = {}
    for f in sorted(glob.glob(os.path.join(FIX, sub, "part_*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); out[r["tid"]] = {k: r.get(k, np.nan) for k in KEEP}
    return pd.DataFrame(list(out.values()))


def tci(x):
    x = x.dropna().to_numpy(float)
    if len(x) < 2: return pd.Series(dict(mean=x.mean() if len(x) else np.nan, lo=np.nan, hi=np.nan, n=len(x)))
    se = x.std(ddof=1) / np.sqrt(len(x)); tc = stats.t.ppf(0.975, len(x) - 1)
    return pd.Series(dict(mean=x.mean(), lo=x.mean() - tc * se, hi=x.mean() + tc * se, n=len(x)))


def real_table(E, col):
    """summarize_supp.py 97–116 , fidelity col ."""
    E = E.copy(); E["fidelity"] = E[col]; E["miss"] = E.missing.astype(float); ek = ["N", "method", "mech", "cbar"]
    es = E.groupby(ek).agg(n_runs=("tid", "size"), missing_rate=("miss", "mean"), n_rej_obs_mean=("n_rej_obs", "mean"), fidelity=("fidelity", "mean"),
                           exploit_reject=("exploit_reject", "mean"), sd_rms=("sd_rms", lambda x: float(np.sqrt(np.nanmean(np.square(x)))))).reset_index()
    lab = E[E.method == "LABEL"][["world", "rep", "N", "fidelity", "exploit_reject"]].rename(columns={"fidelity": "fid_L", "exploit_reject": "rej_L"})
    rec = E[E.method != "LABEL"].merge(lab, on=["world", "rep", "N"], how="left")
    rec["d_fid"] = rec.fidelity - rec.fid_L; rec["d_rej"] = rec.exploit_reject - rec.rej_L
    pw = rec.groupby(ek + ["world"]).agg(d_fid=("d_fid", "mean"), d_rej=("d_rej", "mean")).reset_index()
    pf = pw.groupby(ek).d_fid.apply(tci).unstack().add_prefix("paired_d_fid_").reset_index()
    pr = pw.groupby(ek).d_rej.apply(tci).unstack().add_prefix("paired_d_reject_").reset_index()
    ES = es.merge(pf, on=ek, how="left").merge(pr, on=ek, how="left"); ES.insert(0, "feature_set", "A"); ES.insert(1, "model", "lin"); return ES


def mean_se(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return (np.nan, np.nan) if len(x) == 0 else (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan)


def sim_table(E, col):
    """analyze_full.py 207–222 , fidelity col ."""
    E = E.copy(); E["fidelity"] = E[col]; E["reject"] = E.exploit_reject; gk = ["scenario", "method", "mech", "cbar", "N"]
    gw = E.groupby(gk + ["world"]).agg(fid=("fidelity", "mean"), rej=("reject", "mean"), miss=("missing", "sum")).reset_index(); o = []
    for k, g in gw.groupby(gk):
        m, se = mean_se(g.fid.values); r, rse = mean_se(g.rej.values)
        o.append(dict(zip(gk, k), n_worlds=len(g), missing=int(g.miss.sum()), fidelity=m, fidelity_se=se, reject=r, reject_se=rse))
    e_sum = pd.DataFrame(o)
    lab = E[E.method == "LABEL"].rename(columns={"fidelity": "fid_label", "missing": "miss_label"})[["scenario", "world", "rep", "N", "fid_label", "miss_label"]]
    pr = E[E.method != "LABEL"].merge(lab, on=["scenario", "world", "rep", "N"]); pr = pr[(pr.missing == 0) & (pr.miss_label == 0)].copy(); pr["diff"] = pr.fidelity - pr.fid_label
    pw = pr.groupby(gk + ["world"])["diff"].mean().reset_index(); o = []
    for k, g in pw.groupby(gk):
        m, se = mean_se(g["diff"].values); o.append(dict(zip(gk, k), n_worlds=len(g), diff_mean=m, diff_se=se))
    e = pd.DataFrame(o); fl = e_sum[e_sum.method == "LABEL"][["scenario", "N", "fidelity"]].rename(columns={"fidelity": "fid_label"})
    fr = e_sum[e_sum.method != "LABEL"][gk + ["fidelity"]].rename(columns={"fidelity": "fid_rec"}); return e_sum, e.merge(fr, on=gk).merge(fl, on=["scenario", "N"])


def same(a, b, keys):
    """(NaN )."""
    a = a.sort_values(keys).reset_index(drop=True); b = b.sort_values(keys).reset_index(drop=True); assert len(a) == len(b) and set(a.columns) == set(b.columns), (len(a), len(b), set(a.columns) ^ set(b.columns)); w = 0.0
    for c in b.columns:
        if not (pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])): assert (a[c].astype(str) == b[c].astype(str)).all(), c; continue
        x, y = a[c].to_numpy(float), b[c].to_numpy(float); assert np.array_equal(np.isnan(x), np.isnan(y)), c; w = max(w, float(np.nanmax(np.abs(x - y))) if (~np.isnan(x)).any() else 0.0)
    return w


pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
if "real" in what:
    E = rows("exp4_real"); assert len(E) == 20 * 10 * 8 * 14, len(E); k = ["N", "method", "mech", "cbar"]
    print(" : exp4_allN.csv ", same(real_table(E, "fidelity"), pd.read_csv(os.path.join(RES, "emp_supp", "summary", "exp4_allN.csv")), k))
    T = real_table(E, "fid_new"); T.to_csv(os.path.join(S, "exp4_allN.csv"), index=False)
    D = T[k + ["n_runs", "missing_rate"]].copy()
    for c in ("fidelity", "fid_new", "fid_seen", "fid_unseen"):
        gw = E.groupby(k + ["world"])[c].mean().reset_index(); D = D.merge(E.groupby(k)[c].mean().rename(c).reset_index(), on=k).merge(gw.groupby(k)[c].apply(lambda x: mean_se(x)[1]).rename(c + "_se").reset_index(), on=k)
    o = real_table(E, "fidelity"); D = D.merge(o[k + ["paired_d_fid_mean", "paired_d_fid_lo", "paired_d_fid_hi"]].add_suffix("_old").rename(columns={c + "_old": c for c in k}), on=k)
    D = D.merge(T[k + ["paired_d_fid_mean", "paired_d_fid_lo", "paired_d_fid_hi"]].add_suffix("_new").rename(columns={c + "_new": c for c in k}), on=k); D.to_csv(os.path.join(S, "exp4_allN_diag.csv"), index=False)
    print(D[(D.N >= 200) & (D.cbar.isin([0, .2, .4]))][k + ["fidelity", "fid_new", "fid_new_se", "fid_seen", "fid_unseen", "paired_d_fid_mean_old", "paired_d_fid_mean_new", "paired_d_fid_lo_new", "paired_d_fid_hi_new"]].round(6).to_string())
if "sim" in what:
    E = rows("exp4_sim"); nw = E.world.nunique(); full = len(E) == 20 * 50 * 6 * 14; k = ["scenario", "method", "mech", "cbar", "N"]; print("\n : ", len(E), " ", nw, " " if full else " ")
    if full:
        o1, o2 = sim_table(E, "fidelity"); a = pd.read_csv(os.path.join(RES, "sim", "summary", "exp4_summary.csv")); b = pd.read_csv(os.path.join(RES, "sim", "summary", "exp4_rec_minus_label.csv"))
        print(" ", same(o1, a[a.scenario == "S1_d8"], k), same(o2, b[b.scenario == "S1_d8"], k))
        t1, t2 = sim_table(E, "fid_new"); t1.to_csv(os.path.join(S, "sim_exp4_summary.csv"), index=False); t2.to_csv(os.path.join(S, "sim_exp4_rec_minus_label.csv"), index=False)
    D = None
    for c in ("fidelity", "fid_new", "fid_seen", "fid_unseen"):
        t, d = sim_table(E, c); t = t[k + ["missing", "fidelity", "fidelity_se"]].rename(columns={"fidelity": c, "fidelity_se": c + "_se"}).merge(d[k + ["diff_mean", "diff_se"]].rename(columns={"diff_mean": "d_" + c, "diff_se": "d_" + c + "_se"}), on=k, how="left")
        D = t if D is None else D.merge(t.drop(columns="missing"), on=k)
    if full: D.to_csv(os.path.join(S, "sim_exp4_diag.csv"), index=False)
    print(D[D.cbar.isin([0, .2, .8])][k[1:] + ["missing", "fidelity", "fid_new", "fid_new_se", "fid_unseen", "d_fidelity", "d_fid_new", "d_fid_new_se", "d_fid_unseen", "d_fid_unseen_se"]].round(6).to_string())
