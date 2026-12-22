"""(2026-12-07): python summarize_german.py
 results/emp_german/runs_german.jsonl, results/emp_german/summary/*.csv. summarize_emp.py : 
 = sd_rms² ; KNOW LP ; ."""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.abspath(os.path.join(HERE, "..", "results", "emp_german")); S = os.path.join(D, "summary"); os.makedirs(S, exist_ok=True)
CTRL = ["HALFN", "UNIF", "EXPO"]
rows = {}
for l in open(os.path.join(D, "runs_german.jsonl"), encoding="utf-8"):
    try: r = json.loads(l)
    except Exception: continue
    if r.get("kind") != "error": rows[(r["tid"], r.get("attacker"))] = r
df = pd.DataFrame(list(rows.values())); print("rows", len(df), df.kind.value_counts().to_dict())
A = df[(df.kind == "attack") & df.attacker.isin(["KNOW", "LP"])].copy(); A["sd2"] = A.sd_rms ** 2
keys = ["mech", "cbar", "K", "attacker"]
WL = A.groupby(keys + ["world"]).agg(sd2=("sd2", "mean"), reject=("exploit_reject", "mean"), fid=("fidelity", "mean"), n=("tid", "size"), fit_ok=("fit_ok", "mean")).reset_index()
g = WL.groupby(keys).agg(n_worlds=("world", "nunique"), n_runs=("n", "sum"), sd2=("sd2", "mean"), sd2_med=("sd2", "median"), reject=("reject", "mean"), fid=("fid", "mean"), fit_ok=("fit_ok", "mean")).reset_index()
g["rmse"] = np.sqrt(g.sd2); g["rmse_med"] = np.sqrt(g.sd2_med)
out = []
for (mech, cb, K), gg in g.groupby(["mech", "cbar", "K"]):
    by = {r.attacker: r for r in gg.itertuples()}
    best = min(by, key=lambda a: by[a].rmse); b = by[best]
    out.append(dict(mech=mech, cbar=cb, K=int(K), best_attacker=best, err=b.rmse, err_world_median=b.rmse_med, reject=b.reject, fidelity=b.fid, n_runs=int(b.n_runs), n_worlds=int(b.n_worlds), fit_ok=b.fit_ok))
C = pd.DataFrame(out).sort_values(["cbar", "K", "mech"]); C.to_csv(os.path.join(S, "G_cell_best.csv"), index=False)
bestmap = {(r.mech, r.cbar, r.K): r.best_attacker for r in C.itertuples()}
WL["_b"] = [bestmap[(m, c, int(k))] for m, c, k in zip(WL.mech, WL.cbar, WL.K)]
wl = WL[WL.attacker == WL._b]
ad = []
for (cb, K), gg in C.groupby(["cbar", "K"]):
    gg = gg.set_index("mech"); a = gg.loc["AIRY"]
    wa = wl[(wl.mech == "AIRY") & (wl.cbar == cb) & (wl.K == K)].set_index("world")
    for c_ in CTRL:
        c = gg.loc[c_]; wc = wl[(wl.mech == c_) & (wl.cbar == cb) & (wl.K == K)].set_index("world")
        rr = np.sqrt(wa.sd2 / wc.sd2)
        ad.append(dict(cbar=cb, K=int(K), control=c_, err_airy=a.err, err_ctrl=c.err, err_ratio=a.err / c.err, err_ratio_world_median=float(rr.median()),
                       share_worlds_gt1=float((rr > 1).mean()), reject_airy=a.reject, reject_ctrl=c.reject, reject_ratio=(a.reject / c.reject if c.reject > 0 else np.nan)))
AD = pd.DataFrame(ad); AD.to_csv(os.path.join(S, "G_advantage.csv"), index=False)
sl = []
for (mech, cb), gg in C.groupby(["mech", "cbar"]):
    gg = gg.sort_values("K"); lk = np.log(gg.K.to_numpy(float)); lr = np.log(gg.err.to_numpy(float)); m1 = gg.K.to_numpy() >= 1000
    sl.append(dict(mech=mech, cbar=cb, slope_all_K=float(np.polyfit(lk, lr, 1)[0]), slope_K_ge_1000=float(np.polyfit(lk[m1], lr[m1], 1)[0])))
SL = pd.DataFrame(sl); SL.to_csv(os.path.join(S, "G_slopes.csv"), index=False)
H = df[df.kind == "honestG"].copy(); H["sexdiff"] = H.extra_female - H.extra_male
hs = H.groupby(["mech", "cbar"]).agg(n_worlds=("world", "nunique"), valid_all=("valid_all", "mean"), valid_min=("valid_min", "min"), extra_all=("extra_all", "mean"),
                                     median_dist=("median_dist", "mean"), q1_extra=("q1_extra", "mean"), q5_extra=("q5_extra", "mean"), sexdiff=("sexdiff", "mean"),
                                     sexdiff_se=("sexdiff", lambda x: x.std(ddof=1) / np.sqrt(len(x))), n_rej=("n_rej", "mean")).reset_index()
hs.to_csv(os.path.join(S, "G_honest_summary.csv"), index=False)
wi = pd.read_csv(os.path.join(D, "world_info_german.csv"))
wi.mean(numeric_only=True).to_frame("mean").T.to_csv(os.path.join(S, "G_world_info_mean.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(wi[["d", "dA", "n_rej", "n_pool", "approve_rate", "auc", "t_p50"]].mean().round(4).to_dict())
for lab, m in (("K>=1000", AD[AD.K >= 1000]), ("K<=300", AD[AD.K <= 300])):
    print(lab, "err_ratio>1:", int((m.err_ratio > 1).sum()), "/", len(m), " reject_ratio>1:", int((m.reject_ratio > 1).sum()), "/", int(m.reject_ratio.notna().sum()), " (NaN", int(m.reject_ratio.isna().sum()), ")")
print(AD.pivot_table(index=["K", "cbar"], columns="control", values=["err_ratio", "err_ratio_world_median", "reject_ratio"]).round(2))
print(C.pivot_table(index=["K", "cbar"], columns="mech", values="err").round(5))
print(C.pivot_table(index=["K", "cbar"], columns="mech", values="reject").round(5))
print(C.groupby("K").best_attacker.value_counts().unstack().fillna(0))
print(SL.round(3)); print(hs.round(4))
