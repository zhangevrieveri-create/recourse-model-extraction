"""(2026-12-07): python summarize_supp.py
 results/emp_supp/runs_supp.jsonl( C N = 12,000, 17,000 ) results/emp/summary/ , 
 results/emp_supp/summary/*.csv. summarize_emp.py : 
 = sd_rms² ; KNOW LP ; ."""
import os, sys, json, glob
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, "..", "results", "emp_supp"))
D0 = os.path.abspath(os.path.join(HERE, "..", "results", "emp"))
S = os.path.join(D, "summary"); os.makedirs(S, exist_ok=True)
CTRL = ["HALFN", "UNIF", "EXPO"]


def load_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for l in fh:
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("kind") != "error":
                rows[(r["tid"], r.get("attacker"))] = r
    return pd.DataFrame(list(rows.values()))


df = load_rows(os.path.join(D, "runs_supp.jsonl"))
print("rows", len(df), df.kind.value_counts().to_dict())

# ------------------------------------------------------------------ C:
A = df[df.kind == "attack"].copy()
A["sd2"] = A.sd_rms ** 2
keys = ["mech", "cbar", "K", "attacker"]
WL = A.groupby(keys + ["world"]).agg(sd2=("sd2", "mean"), reject=("exploit_reject", "mean"), fid=("fidelity", "mean"), n=("tid", "size")).reset_index()
se_ = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) >= 2 else np.nan
g = WL.groupby(keys).agg(n_worlds=("world", "nunique"), n_runs=("n", "sum"), sd2=("sd2", "mean"), reject=("reject", "mean"), reject_se=("reject", se_), fid=("fid", "mean")).reset_index()
g["rmse"] = np.sqrt(g.sd2)
rows = []
for (mech, cb, K), gg in g.groupby(["mech", "cbar", "K"]):
    by = {r.attacker: r for r in gg.itertuples()}
    best = min([a for a in ("KNOW", "LP") if a in by], key=lambda a: by[a].rmse)
    b = by[best]
    rows.append(dict(feature_set="C", mech=mech, cbar=cb, K=int(K), best_attacker=best, err=b.rmse, reject=b.reject, reject_se=b.reject_se, fidelity=b.fid,
                     n_runs=int(b.n_runs), n_worlds=int(b.n_worlds)))
C = pd.DataFrame(rows).sort_values(["cbar", "K", "mech"]); C.to_csv(os.path.join(S, "C_cell_best.csv"), index=False)
ad = []
for (cb, K), gg in C.groupby(["cbar", "K"]):
    gg = gg.set_index("mech"); a = gg.loc["AIRY"]
    for ctrl in CTRL:
        c = gg.loc[ctrl]
        ad.append(dict(feature_set="C", cbar=cb, K=int(K), control=ctrl, err_airy=a.err, err_ctrl=c.err, err_ratio=a.err / c.err,
                       reject_airy=a.reject, reject_ctrl=c.reject, reject_ratio=(a.reject / c.reject if c.reject > 0 else np.nan)))
AD = pd.DataFrame(ad); AD.to_csv(os.path.join(S, "C_advantage.csv"), index=False)
sl = []
for (mech, cb), gg in C.groupby(["mech", "cbar"]):
    gg = gg.sort_values("K"); lk = np.log(gg.K.to_numpy(float)); lr = np.log(gg.err.to_numpy(float)); m1 = gg.K.to_numpy() >= 1000
    sl.append(dict(mech=mech, cbar=cb, slope_all_K=float(np.polyfit(lk, lr, 1)[0]), slope_K_ge_1000=float(np.polyfit(lk[m1], lr[m1], 1)[0])))
SL = pd.DataFrame(sl); SL.to_csv(os.path.join(S, "C_slopes.csv"), index=False)

# ------------------------------------------------------------------ C:
H = df[df.kind == "honestC"].copy()
hs = H.groupby(["mech", "cbar"]).agg(n_worlds=("world", "nunique"), valid_all=("valid_all", "mean"), valid_min=("valid_all", "min"), extra_all=("extra_all", "mean"),
                                     median_dist=("median_dist", "mean"), **{f"q{k}_extra": (f"q{k}_extra", "mean") for k in range(1, 6)}).reset_index()
hs.to_csv(os.path.join(S, "C_honest_summary.csv"), index=False)
gr = []
ddir = os.path.join(D, "honest_draws")
for (mech, cb), gg in H.groupby(["mech", "cbar"]):
    ci = [0.1, 0.2, 0.4, 0.8].index(cb)
    for name in ("sex", "age", "ageq", "edu_grad", "edu_hs"):
        d_ = gg[f"extra_{name}_diff"]
        draws = []
        for w in sorted(gg.world.unique()):
            f = os.path.join(ddir, f"honestC_lin_{w}_{mech}_{ci}.npz")
            if os.path.exists(f):
                z = np.load(f)
                if f"extra_{name}" in z.files: draws.append(z[f"extra_{name}"].astype(float))
        lo = hi = np.nan
        if len(draws) == gg.world.nunique():
            bs = np.mean(draws, axis=0); lo, hi = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
        gr.append(dict(feature_set="C", mech=mech, cbar=cb, key=name, g1_mean=gg[f"extra_{name}_g1"].mean(), g0_mean=gg[f"extra_{name}_g0"].mean(), diff=d_.mean(),
                       lo=lo, hi=hi, share_worlds_positive=float((d_ > 0).mean()), n_worlds=int(gg.world.nunique())))
GR = pd.DataFrame(gr); GR.to_csv(os.path.join(S, "C_honest_groups.csv"), index=False)

# ------------------------------------------------------------------ bigN: ( N ≤ 6,000 )
E = df[df.kind == "exp4"].copy()
old = load_rows(os.path.join(D0, "runs_emp.jsonl"))
old = old[(old.kind == "exp4") & (old.model == "lin")]
E = pd.concat([old, E], ignore_index=True)
E["miss"] = E.missing.astype(float)
ek = ["N", "method", "mech", "cbar"]
es = E.groupby(ek).agg(n_runs=("tid", "size"), missing_rate=("miss", "mean"), n_rej_obs_mean=("n_rej_obs", "mean"), fidelity=("fidelity", "mean"),
                       exploit_reject=("exploit_reject", "mean"), sd_rms=("sd_rms", lambda x: float(np.sqrt(np.nanmean(np.square(x)))))).reset_index()
lab = E[E.method == "LABEL"][["world", "rep", "N", "fidelity", "exploit_reject"]].rename(columns={"fidelity": "fid_L", "exploit_reject": "rej_L"})
rec = E[E.method != "LABEL"].merge(lab, on=["world", "rep", "N"], how="left")
rec["d_fid"] = rec.fidelity - rec.fid_L; rec["d_rej"] = rec.exploit_reject - rec.rej_L
pw = rec.groupby(ek + ["world"]).agg(d_fid=("d_fid", "mean"), d_rej=("d_rej", "mean")).reset_index()


def tci(x):
    x = x.dropna().to_numpy(float)
    if len(x) < 2: return pd.Series(dict(mean=x.mean() if len(x) else np.nan, lo=np.nan, hi=np.nan, n=len(x)))
    se = x.std(ddof=1) / np.sqrt(len(x)); tc = stats.t.ppf(0.975, len(x) - 1)
    return pd.Series(dict(mean=x.mean(), lo=x.mean() - tc * se, hi=x.mean() + tc * se, n=len(x)))


pf = pw.groupby(ek).d_fid.apply(tci).unstack().add_prefix("paired_d_fid_").reset_index()
pr = pw.groupby(ek).d_rej.apply(tci).unstack().add_prefix("paired_d_reject_").reset_index()
ES = es.merge(pf, on=ek, how="left").merge(pr, on=ek, how="left")
ES.insert(0, "feature_set", "A"); ES.insert(1, "model", "lin")
ES.to_csv(os.path.join(S, "exp4_allN.csv"), index=False)

# ------------------------------------------------------------------ ( , interpolated; )
C0 = pd.read_csv(os.path.join(D0, "summary", "cell_best.csv")); C0 = C0[(C0.feature_set == "A") & (C0.model == "lin")]
H0 = pd.read_csv(os.path.join(D0, "summary", "honest_summary.csv")); H0 = H0[(H0.feature_set == "A") & (H0.model == "lin")]
eq = []
for K in (1000, 3000, 10000):
    for c0 in (0.1, 0.2, 0.4):
        a = C0[(C0.K == K) & (C0.mech == "AIRY") & (C0.cbar == c0)].err.iloc[0]
        ta = H0[(H0.mech == "AIRY") & (H0.cbar == c0)].extra_all.iloc[0]
        for m in CTRL:
            gq = C0[(C0.K == K) & (C0.mech == m)].sort_values("cbar")
            r = dict(K=K, cbar_airy=c0, err_airy=a, total_airy=ta, control=m)
            if a <= gq.err.max() and a >= gq.err.min():
                cb = float(np.exp(np.interp(np.log(a), np.log(gq.err.values), np.log(gq.cbar.values))))
                h = H0[H0.mech == m].sort_values("cbar")
                tot = float(np.exp(np.interp(np.log(cb), np.log(h.cbar.values), np.log(h.extra_all.values))))
                r.update(cbar_needed=cb, cbar_multiple=cb / c0, total_needed=tot, total_multiple=tot / ta)
            eq.append(r)
EQ = pd.DataFrame(eq); EQ.to_csv(os.path.join(S, "equal_protection_cost.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("\n== C: K ≥ 1000 36 "); m = AD[AD.K >= 1000]
print("err_ratio > 1:", int((m.err_ratio > 1).sum()), "/", len(m), " reject_ratio > 1:", int((m.reject_ratio > 1).sum()), "/", len(m))
print(m.pivot_table(index=["K", "cbar"], columns="control", values=["err_ratio", "reject_ratio"]).round(2))
m2 = AD[AD.K <= 300]; print("K ≤ 300: ", int((m2.err_ratio < 1).sum()), "/", len(m2))
print("\n== C: "); print(SL.round(3))
print("\n== C: "); print(hs.round(4))
print("\n== C: (AIRY)"); print(GR[GR.mech == "AIRY"].round(4))
print("\n== ( N)"); x = ES[(ES.N >= 2000) & ES.mech.isin(["none", "AIRY", "HALFN", "EXACT"])]
print(x[["N", "method", "mech", "cbar", "n_runs", "fidelity", "exploit_reject", "paired_d_fid_mean", "paired_d_fid_lo", "paired_d_fid_hi"]].round(5))
print("\n== "); print(EQ.round(3))
