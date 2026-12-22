""": python summarize_emp.py [RESULT_DIR] ( 03_code/results/emp)
 runs_emp.jsonl( tid , ), world_info_emp_*.csv, honest_draws/*.npz, 
 RESULT_DIR/summary/*.csv RESULT_DIR/figs/*.png. ( ) ."""
import sys, os, json, glob
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "..", "results", "emp"))
S = os.path.join(D, "summary"); FG = os.path.join(D, "figs")
os.makedirs(S, exist_ok=True); os.makedirs(FG, exist_ok=True)
MECHS = ["AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO", "EXACT"]
CTRL_EDGE = ["HALFN", "UNIF", "EXPO"]
CBARS = [0.1, 0.2, 0.4, 0.8]
COL = dict(AIRY="#d62728", SIN2="#ff7f0e", GAUSS10="#8c564b", GAUSS01="#bcbd22", HALFN="#1f77b4", UNIF="#2ca02c", EXPO="#9467bd", ISO="#7f7f7f", EXACT="#000000")
sq = lambda s: float(np.sqrt(np.mean(np.square(s))))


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
                continue            #
            if r.get("kind") != "error":
                rows[(r["tid"], r.get("attacker"))] = r
    return pd.DataFrame(list(rows.values()))


df = load_rows(os.path.join(D, "runs_emp.jsonl"))
print("rows", len(df), df.kind.value_counts().to_dict())
out = {}


def save(name, d):
    d.to_csv(os.path.join(S, name), index=False); out[name] = len(d)


# ------------------------------------------------------------------
wi = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(D, "world_info_emp_*.csv")))]
if wi:
    WI = pd.concat(wi).drop_duplicates(["model", "feature_set", "variant", "world"], keep="last")
    save("world_info.csv", WI)
    num = [c for c in WI.columns if c not in ("model", "feature_set", "variant", "world")]
    save("world_info_mean.csv", WI.groupby(["model", "feature_set", "variant"])[num].mean().reset_index().merge(
        WI.groupby(["model", "feature_set", "variant"]).world.count().rename("n_worlds").reset_index()))
else:
    WI = None

# ------------------------------------------------------------------ ( : variant = base)
A = df[(df.kind == "attack")].copy() if len(df) else pd.DataFrame()
if len(A):
    A["sd2"] = A.sd_rms ** 2; A["ang2"] = A.angle_err ** 2
    NWm = lambda x: x.nunique()
    se_ = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) >= 2 else np.nan
    # ( , ), (20 )
    keys = ["feature_set", "model", "mech", "cbar", "K", "attacker"]
    WL = A.groupby(keys + ["world"]).agg(sd2=("sd2", "mean"), ang2=("ang2", "mean"), fid=("fidelity", "mean"), reject=("exploit_reject", "mean"),
                                         surr_fail=("surr_fail", "mean"), with_replacement=("with_replacement", "max"), n_pool=("n_pool", "min"),
                                         n_runs=("tid", "size")).reset_index()
    g = WL.groupby(keys).agg(n_worlds=("world", "nunique"), n_runs=("n_runs", "sum"), sd2=("sd2", "mean"), sd2_se=("sd2", se_), ang2=("ang2", "mean"),
                             fid=("fid", "mean"), fid_se=("fid", se_), reject=("reject", "mean"), reject_se=("reject", se_), surr_fail=("surr_fail", "mean"),
                             with_replacement=("with_replacement", "max"), n_pool=("n_pool", "min")).reset_index()
    g["rmse"] = np.sqrt(g.sd2); g["rmse_se"] = g.sd2_se / (2 * g.rmse); g["angle"] = np.sqrt(g.ang2); g["infid"] = 1 - g.fid; g["infid_se"] = g.fid_se
    if "tries_mean" in A:
        t = A.groupby(keys).agg(tries_mean=("tries_mean", "mean"), cap_fail=("cap_fail", "sum")).reset_index(); g = g.merge(t, on=keys, how="left")
    out_rows = []
    for (fs, model, mech, cb, K), gg in g.groupby(["feature_set", "model", "mech", "cbar", "K"]):
        by = {r.attacker: r for r in gg.itertuples()}
        lin = model == "lin"
        errk = "rmse" if lin else "infid"
        cands = [a for a in ("KNOW", "LP") if a in by] if lin else ["KNOW"]
        if not cands:
            continue
        best = min(cands, key=lambda a: getattr(by[a], errk))
        b = by[best]
        r = dict(feature_set=fs, model=model, mech=mech, cbar=cb, K=int(K), best_attacker=best, err_kind=errk, err=getattr(b, errk), err_se=getattr(b, errk + "_se"),
                 rmse=b.rmse, rmse_se=b.rmse_se, infid=b.infid, infid_se=b.infid_se, reject=b.reject, reject_se=b.reject_se, fidelity=b.fid, fidelity_se=b.fid_se,
                 angle=b.angle, n_runs=int(b.n_runs), n_worlds=int(b.n_worlds), n_pool=int(b.n_pool), with_replacement=bool(b.with_replacement))
        for att, x in by.items():
            r[f"rmse_{att}"] = x.rmse; r[f"infid_{att}"] = x.infid; r[f"reject_{att}"] = x.reject; r[f"fid_{att}"] = x.fid
        if "SUR" in by:
            r["err_SUR"] = getattr(by["SUR"], errk); r["err_SUR_se"] = getattr(by["SUR"], errk + "_se")
        if hasattr(b, "tries_mean"):
            r["tries_mean"] = b.tries_mean; r["cap_fail"] = b.cap_fail
        out_rows.append(r)
    C = pd.DataFrame(out_rows).sort_values(["feature_set", "model", "cbar", "K", "mech"]); save("cell_best.csv", C)
    # ( )
    bestmap = {(r.feature_set, r.model, r.mech, r.cbar, r.K): r.best_attacker for r in C.itertuples()}
    WL["_best"] = [bestmap.get((fs, m, me, c, int(k)), None) for fs, m, me, c, k in zip(WL.feature_set, WL.model, WL.mech, WL.cbar, WL.K)]
    wl = WL[WL.attacker == WL._best].copy()
    wl["err"] = np.where(wl.model == "lin", np.sqrt(wl.sd2), 1 - wl.fid)
    wl_idx = {k: v.set_index("world") for k, v in wl.groupby(["feature_set", "model", "cbar", "K", "mech"])}

    def pooled_err(model, sd2, fid):
        return np.sqrt(np.mean(sd2)) if model == "lin" else 1 - np.mean(fid)

    def jk(model, a, c, what):
        """; what = 'err' 'reject'; ( , ). a, c world ( sd2, fid, reject)."""
        w_ = a.index.intersection(c.index); n_ = len(w_)
        if n_ < 3: return np.nan, np.nan
        def th(ws):
            if what == "err":
                ea, ec = pooled_err(model, a.loc[ws, "sd2"], a.loc[ws, "fid"]), pooled_err(model, c.loc[ws, "sd2"], c.loc[ws, "fid"])
            else:
                ea, ec = a.loc[ws, "reject"].mean(), c.loc[ws, "reject"].mean()
            return ea / ec if ec > 0 else np.nan
        full = th(w_); loo = np.array([th(w_.drop(w)) for w in w_])
        return full, float(np.sqrt((n_ - 1) / n_ * np.nansum((loo - np.nanmean(loo)) ** 2)))
    #
    ad = []
    for (fs, model, cb, K), gg in C.groupby(["feature_set", "model", "cbar", "K"]):
        gg = gg.set_index("mech")
        if "AIRY" not in gg.index:
            continue
        a = gg.loc["AIRY"]
        for ctrl in [m for m in MECHS if m != "AIRY" and m in gg.index]:
            c = gg.loc[ctrl]
            r = dict(feature_set=fs, model=model, cbar=cb, K=int(K), control=ctrl, err_airy=a.err, err_ctrl=c.err, err_ratio=a.err / c.err if c.err > 0 else np.nan,
                     reject_airy=a.reject, reject_ctrl=c.reject, reject_ratio=(a.reject / c.reject if c.reject > 0 else np.nan), reject_diff=a.reject - c.reject,
                     fid_airy=a.fidelity, fid_ctrl=c.fidelity, best_att_airy=a.best_attacker, best_att_ctrl=c.best_attacker, with_replacement=a.with_replacement)
            if "err_SUR" in gg.columns and not pd.isna(a.get("err_SUR", np.nan)) and not pd.isna(c.get("err_SUR", np.nan)):
                r.update(err_SUR_ratio=a.err_SUR / c.err_SUR if c.err_SUR > 0 else np.nan, reject_SUR_airy=a.reject_SUR, reject_SUR_ctrl=c.reject_SUR,
                         reject_SUR_ratio=(a.reject_SUR / c.reject_SUR if c.reject_SUR > 0 else np.nan))
            ka, kc = (fs, model, cb, K, "AIRY"), (fs, model, cb, K, ctrl)
            if ka in wl_idx and kc in wl_idx:
                wa, wc = wl_idx[ka], wl_idx[kc]
                _, r["err_ratio_se"] = jk(model, wa, wc, "err"); _, r["reject_ratio_se"] = jk(model, wa, wc, "reject")
                rr = (wa.err / wc.err).dropna()
                if len(rr) >= 2:
                    r["err_ratio_world_median"] = float(rr.median()); r["err_ratio_world_lo"] = float(np.percentile(rr, 2.5)); r["err_ratio_world_hi"] = float(np.percentile(rr, 97.5))
                    r["n_worlds"] = int(len(rr)); r["share_worlds_ratio_gt1"] = float((rr > 1).mean())
            ad.append(r)
    AD = pd.DataFrame(ad); save("advantage.csv", AD)
    # K log-log ( )
    sl = []
    Cl = C[(C.model == "lin") & (C.feature_set == "A")]
    for (mech, cb), gg in Cl.groupby(["mech", "cbar"]):
        gg = gg.sort_values("K")
        if len(gg) < 3:
            continue
        lk, lr = np.log(gg.K.to_numpy()), np.log(gg.rmse.to_numpy()); K_ = gg.K.to_numpy()
        m3 = K_ <= 3000; m1 = K_ >= 1000
        sl.append(dict(mech=mech, cbar=cb, slope_all_K=float(np.polyfit(lk, lr, 1)[0]), slope_K_le_3000=float(np.polyfit(lk[m3], lr[m3], 1)[0]) if m3.sum() >= 3 else np.nan,
                       slope_K_ge_1000=float(np.polyfit(lk[m1], lr[m1], 1)[0]) if m1.sum() >= 3 else np.nan,
                       slope_K_1000_3000=float(np.polyfit(lk[(K_ >= 1000) & m3], lr[(K_ >= 1000) & m3], 1)[0]) if ((K_ >= 1000) & m3).sum() >= 2 else np.nan))
    save("slopes.csv", pd.DataFrame(sl))
else:
    C = AD = None

# ------------------------------------------------------------------
H = df[df.kind == "honest"].copy() if len(df) else pd.DataFrame()
if len(H):
    cols = ["valid_all", "extra_all", "extra_over_cbar", "extra_over_median_t", "mean_dist", "median_dist"] + \
           [f"q{k}_extra" for k in range(1, 6)] + [f"q{k}_dist" for k in range(1, 6)] + [f"q{k}_valid" for k in range(1, 6)] + \
           [f"extra_ageq{k}" for k in range(4)] + [f"valid_ageq{k}" for k in range(4)]
    vc = [c for c in H.columns if c.startswith("ver_") and H[c].dtype != object and not c.endswith("_lo") and not c.endswith("_hi") and "_diff" not in c
          and "_g0" not in c and "_g1" not in c and "_n0" not in c and "_n1" not in c]
    cols = [c for c in cols + vc if c in H.columns]
    hs = H.groupby(["model", "mech", "cbar"]).agg(n_worlds=("world", "nunique"), n_rej_total=("n_rej", "sum"), **{c: (c, "mean") for c in cols}).reset_index()
    hs["valid_min_world"] = H.groupby(["model", "mech", "cbar"]).valid_all.min().values
    hs["valid_all_se"] = H.groupby(["model", "mech", "cbar"]).valid_all.apply(lambda x: x.std(ddof=1) / np.sqrt(len(x))).values
    hs["extra_all_se"] = H.groupby(["model", "mech", "cbar"]).extra_all.apply(lambda x: x.std(ddof=1) / np.sqrt(len(x))).values
    for k in range(1, 6):
        hs[f"q{k}_extra_se"] = H.groupby(["model", "mech", "cbar"])[f"q{k}_extra"].apply(lambda x: x.std(ddof=1) / np.sqrt(len(x))).values
    hs.insert(0, "feature_set", "A")
    hs["extra_sd_world"] = H.groupby(["model", "mech", "cbar"]).extra_all.std().values
    if "ver_cap_fail" in H:
        cf = H.groupby(["model", "mech", "cbar"]).ver_cap_fail.sum().rename("ver_cap_fail_total").reset_index(); hs = hs.merge(cf, on=["model", "mech", "cbar"], how="left")
        hs["ver_cap_fail_rate"] = hs.ver_cap_fail_total / (hs.n_rej_total * 20)
        hs["ver_valid_min_world"] = H.groupby(["model", "mech", "cbar"]).ver_valid_all.min().values
    save("honest_summary.csv", hs)
    # :
    comps = {"sex": "female_minus_male", "age": "older_ge_med_minus_younger", "ageq": "age_q4_minus_q1", "edu_grad": "graduate_minus_university", "edu_hs": "highschool_other_minus_university"}
    gr = []
    ddir = os.path.join(D, "honest_draws")
    for (model, mech, cb), gg in H.groupby(["model", "mech", "cbar"]):
        ci = CBARS.index(cb)
        prefs = [""] + (["ver_"] if "ver_valid_all" in gg.columns and gg.ver_valid_all.notna().any() else [])
        for comp, lab in comps.items():
            for pref in prefs:
                for metric in ("extra", "valid"):
                    name = f"{pref}{metric}_{comp}"
                    dif = gg[f"{name}_diff"].to_numpy(float)
                    if np.isnan(dif).all():
                        continue
                    draws = []
                    for w in gg.world:
                        fp = os.path.join(ddir, f"honest_{model}_{w}_{mech}_{ci}.npz")
                        if os.path.exists(fp):
                            z = np.load(fp)
                            if name in z.files: draws.append(z[name].astype(float))
                    nw = len(dif)
                    if len(draws) == nw and nw > 0:
                        bs = np.mean(draws, axis=0); lo, hi = [float(v) for v in np.percentile(bs, [2.5, 97.5])]
                    else:
                        lo = hi = np.nan
                    tcrit = stats.t.ppf(0.975, nw - 1) if nw >= 2 else np.nan
                    se = dif.std(ddof=1) / np.sqrt(nw) if nw >= 2 else np.nan
                    gr.append(dict(feature_set="A", model=model, mech=mech, cbar=cb, comparison=lab, key=comp, metric=metric, verified=int(pref == "ver_"),
                                   g1_mean=float(gg[f"{name}_g1"].mean()), g0_mean=float(gg[f"{name}_g0"].mean()), diff=float(dif.mean()), lo=lo, hi=hi,
                                   excludes_zero=int(lo > 0 or hi < 0) if not np.isnan(lo) else np.nan,
                                   diff_world_lo=float(dif.mean() - tcrit * se) if nw >= 2 else np.nan, diff_world_hi=float(dif.mean() + tcrit * se) if nw >= 2 else np.nan,
                                   n_worlds=nw, share_worlds_positive=float((dif > 0).mean()), n1=int(gg[f"{name}_n1"].mean()), n0=int(gg[f"{name}_n0"].mean())))
    GR = pd.DataFrame(gr); save("honest_groups.csv", GR)
else:
    hs = GR = None

# ------------------------------------------------------------------
E = df[df.kind == "exp4"].copy() if len(df) else pd.DataFrame()
if len(E):
    E["miss"] = E.missing.astype(float)
    ek = ["model", "N", "method", "mech", "cbar"]
    es = E.groupby(ek).agg(n_runs=("tid", "size"), missing_rate=("miss", "mean"), n_rej_obs_mean=("n_rej_obs", "mean"), fidelity=("fidelity", "mean"),
                           exploit_reject=("exploit_reject", "mean")).reset_index()
    _w = E.groupby(ek + ["world"]).agg(fidelity=("fidelity", "mean"), exploit_reject=("exploit_reject", "mean")).reset_index()
    _se = lambda x: x.std(ddof=1) / np.sqrt(x.notna().sum()) if x.notna().sum() >= 2 else np.nan
    _s = _w.groupby(ek).agg(fidelity_se=("fidelity", _se), exploit_reject_se=("exploit_reject", _se), n_worlds=("world", "nunique")).reset_index()
    es = es.merge(_s, on=ek, how="left"); es.insert(0, "feature_set", "A")
    lab = E[E.method == "LABEL"][["model", "world", "rep", "N", "fidelity", "exploit_reject", "miss"]].rename(columns={"fidelity": "fid_L", "exploit_reject": "rej_L", "miss": "miss_L"})
    rec = E[E.method != "LABEL"].merge(lab, on=["model", "world", "rep", "N"], how="left")
    rec["d_fid"] = rec.fidelity - rec.fid_L; rec["d_rej"] = rec.exploit_reject - rec.rej_L
    pk = ["model", "N", "method", "mech", "cbar"]
    pw = rec.groupby(pk + ["world"]).agg(d_fid=("d_fid", "mean"), d_rej=("d_rej", "mean")).reset_index()
    def tci(x):
        x = x.dropna().to_numpy(float)
        if len(x) < 2: return pd.Series(dict(mean=x.mean() if len(x) else np.nan, lo=np.nan, hi=np.nan, n=len(x)))
        se = x.std(ddof=1) / np.sqrt(len(x)); tc = stats.t.ppf(0.975, len(x) - 1)
        return pd.Series(dict(mean=x.mean(), lo=x.mean() - tc * se, hi=x.mean() + tc * se, n=len(x)))
    pf = pw.groupby(pk).d_fid.apply(tci).unstack().add_prefix("paired_d_fid_").reset_index()
    pr = pw.groupby(pk).d_rej.apply(tci).unstack().add_prefix("paired_d_reject_").reset_index()
    ES = es.merge(pf, on=pk, how="left").merge(pr, on=pk, how="left")
    save("exp4_summary.csv", ES)

# ------------------------------------------------------------------ ( , KNOW)
R = df[df.kind == "robust"].copy() if len(df) else pd.DataFrame()
if len(R):
    base = A[(A.model == "lin") & (A.attacker == "KNOW") & A.mech.isin(["AIRY", "HALFN", "GAUSS10"]) & A.cbar.isin([0.2, 0.8]) & A.K.isin([100, 1000, 3000])].copy()
    base["variant"] = "base"
    RR = pd.concat([base, R])
    RR["sd2"] = RR.sd_rms ** 2
    rwl = RR.groupby(["variant", "mech", "cbar", "K", "world"]).agg(sd2=("sd2", "mean"), reject=("exploit_reject", "mean"), fid=("fidelity", "mean")).reset_index()
    rs = RR.groupby(["variant", "mech", "cbar", "K"]).agg(n_runs=("tid", "size"), sd2=("sd2", "mean"), reject=("exploit_reject", "mean"), fid=("fidelity", "mean")).reset_index()
    rs["rmse"] = np.sqrt(rs.sd2)
    _sw = rwl.groupby(["variant", "mech", "cbar", "K"]).agg(sd2_se=("sd2", lambda x: x.std(ddof=1) / np.sqrt(len(x))), reject_se=("reject", lambda x: x.std(ddof=1) / np.sqrt(len(x)))).reset_index()
    rs = rs.merge(_sw, on=["variant", "mech", "cbar", "K"]); rs["rmse_se"] = rs.sd2_se / (2 * rs.rmse); rs.insert(0, "feature_set", np.where(rs.variant == "featB", "B", "A"))
    save("robust_summary.csv", rs.drop(columns=["sd2", "sd2_se"]))
    rwi = {k: v.set_index("world") for k, v in rwl.groupby(["variant", "mech", "cbar", "K"])}
    def _jk(a, c, what):
        w_ = a.index.intersection(c.index); n_ = len(w_)
        def th(ws):
            if what == "err": return np.sqrt(a.loc[ws, "sd2"].mean()) / np.sqrt(c.loc[ws, "sd2"].mean())
            return a.loc[ws, "reject"].mean() / c.loc[ws, "reject"].mean() if c.loc[ws, "reject"].mean() > 0 else np.nan
        loo = np.array([th(w_.drop(w)) for w in w_])
        return float(np.sqrt((n_ - 1) / n_ * np.nansum((loo - np.nanmean(loo)) ** 2))) if n_ >= 3 else np.nan
    ra = []
    for (v, cb, K), gg in rs.groupby(["variant", "cbar", "K"]):
        gg = gg.set_index("mech")
        if "AIRY" not in gg.index: continue
        for ctrl in ("HALFN", "GAUSS10"):
            if ctrl in gg.index:
                a, c = gg.loc["AIRY"], gg.loc[ctrl]
                ra.append(dict(feature_set=("B" if v == "featB" else "A"), variant=v, cbar=cb, K=int(K), control=ctrl, err_ratio=a.rmse / c.rmse,
                               err_ratio_se=_jk(rwi[(v, "AIRY", cb, K)], rwi[(v, ctrl, cb, K)], "err"), reject_airy=a.reject, reject_ctrl=c.reject,
                               reject_ratio=(a.reject / c.reject if c.reject > 0 else np.nan),
                               reject_ratio_se=_jk(rwi[(v, "AIRY", cb, K)], rwi[(v, ctrl, cb, K)], "reject"), n_runs=int(a.n_runs)))
    save("robust_advantage.csv", pd.DataFrame(ra))

# ------------------------------------------------------------------ (interpolated)
if hs is not None and WI is not None:
    h = hs[(hs.model == "lin") & (hs.mech == "AIRY")].sort_values("cbar")
    w_ = WI[(WI.model == "lin") & (WI.feature_set == "A") & (WI.variant == "base")]
    if len(h) >= 2 and len(w_):
        med_t = float(w_.t_p50.mean()); mean_t = float(w_.t_mean.mean())
        cb_ = h.cbar.to_numpy(); ex_ = h.extra_all.to_numpy(); va_ = h.valid_all.to_numpy()
        def interp(c):
            lc, lx = np.log(cb_), np.log(ex_)
            if cb_[0] <= c <= cb_[-1]:
                return float(np.exp(np.interp(np.log(c), lc, lx))), "interpolated"
            if c > cb_[-1]:
                s = (lx[-1] - lx[-2]) / (lc[-1] - lc[-2]); return float(np.exp(lx[-1] + s * (np.log(c) - lc[-1]))), "extrapolated"
            s = (lx[1] - lx[0]) / (lc[1] - lc[0]); return float(np.exp(lx[0] + s * (np.log(c) - lc[0]))), "extrapolated"
        rows = []
        for K in (100, 1000, 3000, 10000):
            for dl in (0.002, 0.005, 0.01, 0.02):
                c = dl * np.sqrt(7.574 * K); e, how = interp(c)
                rows.append(dict(K=K, delta=dl, cbar=c, extra_cost=e, how=how, median_t=med_t, extra_over_median_t=e / med_t, extra_over_mean_t=e / mean_t, extra_over_cbar=e / c))
        save("conversion.csv", pd.DataFrame(rows))
        save("conversion_measured_points.csv", h[["cbar", "extra_all", "valid_all", "extra_over_cbar", "extra_over_median_t"]])

# ------------------------------------------------------------------
def figs():
    if C is None: return
    Cl = C[C.model == "lin"]
    if len(Cl):
        fig, axs = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
        for ax, cb in zip(axs.ravel(), CBARS):
            for m in MECHS:
                g_ = Cl[(Cl.cbar == cb) & (Cl.mech == m)].sort_values("K")
                if len(g_): ax.plot(g_.K, g_.rmse, "o-", color=COL[m], label=m, lw=2.4 if m == "AIRY" else 1.1, ms=3)
            g_ = Cl[(Cl.cbar == cb) & (Cl.mech == "AIRY")].sort_values("K")
            if len(g_):
                Kk = np.array([g_.K.min(), g_.K.max()], float); r0 = g_.rmse.iloc[0]
                ax.plot(Kk, r0 * (Kk / Kk[0]) ** -0.5, "k--", lw=0.8, label="1/√K"); ax.plot(Kk, r0 * (Kk / Kk[0]) ** -1.0, "k:", lw=0.8, label="1/K")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"c̄ = {cb}", fontsize=9); ax.set_xlabel("K"); ax.set_ylabel("RMSE of signed normal distance"); ax.grid(alpha=.3)
        axs[0, 0].legend(fontsize=6, ncol=2); fig.suptitle("Fig 1. Attacker error vs K (logistic lending model; K=10000 samples with replacement)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FG, "fig1_error_vs_K_loglog.png"), dpi=130); plt.close(fig)
    if AD is not None and len(AD):
        models = [m for m in ("lin", "net", "tree") if (AD.model == m).any()]
        fig, axs = plt.subplots(2, len(models), figsize=(4.6 * len(models), 7), squeeze=False)
        for j, model in enumerate(models):
            for i, (col, ttl) in enumerate((("err_ratio", "error ratio AIRY/control"), ("reject_ratio", "rejected-fraction ratio AIRY/control"))):
                ax = axs[i, j]
                for ctrl in CTRL_EDGE:
                    for cb, ls in ((0.2, "-"), (0.8, "--")):
                        g_ = AD[(AD.model == model) & (AD.control == ctrl) & (AD.cbar == cb)].sort_values("K")
                        if len(g_): ax.plot(g_.K, g_[col], ls, marker="o", ms=3, color=COL[ctrl], label=f"{ctrl} c̄={cb}")
                ax.axhline(1, color="k", lw=0.6); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{model}: {ttl}", fontsize=9); ax.set_xlabel("K"); ax.grid(alpha=.3)
        axs[0, 0].legend(fontsize=6); fig.suptitle("Fig 2. AIRY advantage vs K (>1 favours AIRY)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FG, "fig2_airy_advantage_vs_K.png"), dpi=130); plt.close(fig)
    if "exp4_summary.csv" in out:
        models = [m for m in ("lin", "net") if (ES.model == m).any()]
        fig, axs = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.3), squeeze=False)
        for j, model in enumerate(models):
            ax = axs[0, j]
            for (method, mech, cb), st in (((("LABEL", "none", 0.0), dict(color="k", ls="-", marker="s"))), (("EXACT", "EXACT", 0.0), dict(color="#000000", ls="--", marker="^")),
                                           (("REC", "AIRY", 0.2), dict(color=COL["AIRY"], ls="-", marker="o")), (("REC", "AIRY", 0.8), dict(color=COL["AIRY"], ls=":", marker="o")),
                                           (("REC", "HALFN", 0.2), dict(color=COL["HALFN"], ls="-", marker="o")), (("REC", "GAUSS10", 0.2), dict(color=COL["GAUSS10"], ls="-", marker="o"))):
                g_ = ES[(ES.model == model) & (ES.method == method) & (ES.mech == mech) & (ES.cbar == cb)].sort_values("N")
                if len(g_): ax.plot(g_.N, 1 - g_.fidelity, label=f"{method} {mech} c̄={cb}" if method == "REC" else method, **st, ms=3)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N applicants observed"); ax.set_ylabel("1 − fidelity"); ax.set_title(model, fontsize=9); ax.grid(alpha=.3)
        axs[0, 0].legend(fontsize=6); fig.suptitle("Fig 3. Fidelity of surrogate vs N: label-only vs recourse", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FG, "fig3_recourse_vs_label_vs_N.png"), dpi=130); plt.close(fig)
    if hs is not None and len(hs):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
        for model, ls in (("lin", "-"), ("net", "--"), ("tree", ":")):
            for cb, c_ in ((0.2, "#1f77b4"), (0.8, "#d62728")):
                h = hs[(hs.model == model) & (hs.mech == "AIRY") & (hs.cbar == cb)]
                if len(h):
                    r = h.iloc[0]; axs[0].plot(range(1, 6), [r[f"q{k}_extra"] for k in range(1, 6)], ls, color=c_, marker="o", ms=3, label=f"{model} c̄={cb}")
        axs[0].set_xlabel("distance quintile (1 = nearest to boundary)"); axs[0].set_ylabel("extra cost"); axs[0].set_title("AIRY: extra cost by distance quintile", fontsize=9); axs[0].legend(fontsize=6); axs[0].grid(alpha=.3)
        for m in ("AIRY", "HALFN", "GAUSS10", "ISO"):
            h = hs[(hs.model == "lin") & (hs.mech == m)].sort_values("cbar")
            if len(h): axs[1].plot(h.cbar, h.extra_all, "o-", color=COL[m], label=m, ms=3)
        axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("c̄"); axs[1].set_ylabel("mean extra cost (logistic)"); axs[1].set_title("Extra cost vs c̄", fontsize=9); axs[1].legend(fontsize=6); axs[1].grid(alpha=.3)
        fig.suptitle("Fig 4. Honest applicants' extra cost", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(FG, "fig4_honest_extra_cost.png"), dpi=130); plt.close(fig)


if os.environ.get('EMP_FIGS') == '1':
    figs()
print(out)
