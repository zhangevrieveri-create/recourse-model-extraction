"""A2 : 95% , . 
 (emp/summarize_emp.py 204 ; emp/summarize_supp.py 86 ): 
 bs = np.mean(draws, axis=0); lo, hi = np.percentile(bs, [2.5, 97.5]) # draws 20 , 
 : (30,000 30,000 ), 20 , , 20 . 
 : (20 ), , 20 , B = 1,000, 2.5% 97.5% . 
 : (1) honest_draws , honest_groups.csv ; (2) B = 20,000 1,000 ; 
(3) 20 ( ), , . 
(4) se_analytic( 20 ), cover_fast.py . 
 : python -B boot_groups.py [ , lin,net,tree,linC] [quick]
 : results/fix_2026-12-22/summary/honest_groups_boot.csv( ), honest_groups.csv( , 15 , ), C_honest_groups.csv(5 , )"""
import os, sys, glob
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from scipy import sparse, stats
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results"); FIX = os.path.join(RES, "fix_2026-12-22"); S = os.path.join(FIX, "summary")
SEED, NCL, NW = 20261202, 30000, 20
COMPS = [("sex", 1, 0, "sex"), ("age", 1, 0, "old"), ("ageq", 3, 0, "ageq"), ("edu_grad", 0, 1, "edu"), ("edu_hs", 2, 1, "edu")]      # emp_full_lib.COMPS


def design(worlds):
    """worlds: 20 (client, extra, sex, old, ageq, edu). : = , = × × ( 1 , 1 , 0 , 0 )."""
    r, c, v = [], [], []
    for w, z in enumerate(worlds):
        e = z["extra"]; ok = ~np.isnan(e)
        for k, (_, g1, g0, lab) in enumerate(COMPS):
            for h, g in ((0, g1), (2, g0)):
                i = np.where((z[lab] == g) & ok)[0]; j = (w * len(COMPS) + k) * 4 + h
                r += [z["client"][i], z["client"][i]]; c += [np.full(len(i), j), np.full(len(i), j + 1)]; v += [e[i], np.ones(len(i))]
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(NCL, len(worlds) * len(COMPS) * 4))


def diffs(T):
    """Replication helper script."""
    T = T.reshape(T.shape[:-1] + (-1, len(COMPS), 4)); return T[..., 0] / T[..., 1] - T[..., 2] / T[..., 3]


def weights(rng, m):
    """m : 30,000 30,000 , ."""
    wt = np.empty((NCL, m))
    for b in range(m): wt[:, b] = np.bincount(rng.integers(0, NCL, NCL), minlength=NCL)
    return wt


def boot_one(DT, wt, pick=None):
    """20 , -> (m, ). pick ."""
    d = diffs((DT @ wt).T); return np.take_along_axis(d, pick[:, :, None], 1).mean(1) if pick is not None else d.mean(1)


def boot(DTs, B, seed, two_way=False):
    """Replication helper script."""
    rng = np.random.default_rng(seed); rw = np.random.default_rng(list(seed) + [1]); out = {t: np.empty((B, len(COMPS))) for t in DTs}; blk = 250
    for s in range(0, B, blk):
        m = min(blk, B - s); wt = weights(rng, m); pick = rw.integers(0, NW, (m, NW)) if two_way else None
        for t in DTs: out[t][s:s + m] = boot_one(DTs[t], wt, pick)
    return out


def se_analytic(worlds):
    """: i 20 = Σ_w ±(e_iw − )/ /20, ."""
    P = np.zeros((NCL, len(COMPS)))
    for z in worlds:
        e = z["extra"]
        for k, (_, g1, g0, lab) in enumerate(COMPS):
            for g, s in ((g1, 1), (g0, -1)): i = (z[lab] == g) & ~np.isnan(e); P[z["client"][i], k] += s * (e[i] - e[i].mean()) / i.sum() / len(worlds)
    return np.sqrt((P ** 2).sum(0))


q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
if __name__ == "__main__":
    os.makedirs(S, exist_ok=True); tags = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lin", "net", "tree", "linC"]
    ws = {t: [dict(np.load(os.path.join(FIX, "honest_person", f"{t}_w{w:02d}.npz"))) for w in range(NW)] for t in tags}; D = {t: design(ws[t]) for t in tags}; sa = {t: se_analytic(ws[t]) for t in tags}; DT = {t: D[t].T.tocsr() for t in tags}
    quick = len(sys.argv) > 2 and sys.argv[2] == "quick"; b1 = boot(DT, 1000, [SEED, 8])                                    # quick: (B = 1,000), 20,000 ,
    b20 = {t: np.full((2, len(COMPS)), np.nan) for t in tags} if quick else boot(DT, 20000, [SEED, 88]); b2w = b20 if quick else boot(DT, 20000, [SEED, 89], True)
    H = pd.read_csv(os.path.join(RES, "emp", "summary", "honest_groups.csv")); HC = pd.read_csv(os.path.join(RES, "emp_supp", "summary", "C_honest_groups.csv"))
    rows = []; new, newC = [], []; worst = 0.0
    for t in tags:
        d0 = diffs(np.asarray(D[t].sum(0)).ravel()); mdl = "lin" if t == "linC" else t; pref = "" if mdl == "lin" else "ver_"
        for k, (name, *_ ) in enumerate(COMPS):
            if t == "linC":
                o = HC[(HC.mech == "AIRY") & np.isclose(HC.cbar, 0.2) & (HC.key == name)].iloc[0]; pat = os.path.join(RES, "emp_supp", "honest_draws", "honestC_lin_{}_AIRY_1.npz")
            else:
                o = H[(H.model == mdl) & (H.mech == "AIRY") & np.isclose(H.cbar, 0.2) & (H.key == name) & (H.metric == "extra") & (H.verified == int(pref == "ver_"))].iloc[0]
                pat = os.path.join(RES, "emp", "honest_draws", f"honest_{mdl}_{{}}_AIRY_1.npz")
            dr = np.array([np.load(pat.format(w))[f"{pref}extra_{name}"].astype(float) for w in range(NW)])        #
            lo0, hi0 = q(dr.mean(0)); diff = float(d0[:, k].mean()); lo, hi = q(b1[t][:, k]); l20, h20 = q(b20[t][:, k]); l2, h2 = q(b2w[t][:, k])
            worst = max(worst, abs(diff - o["diff"]), abs(lo0 - o.lo), abs(hi0 - o.hi)); sw = d0[:, k].std(ddof=1); hwt = stats.t.ppf(.975, NW - 1) * sw / np.sqrt(NW)
            rows.append(dict(set=t, model=mdl, feature_set="C" if t == "linC" else "A", key=name, diff=diff, lo_old=float(o.lo), hi_old=float(o.hi), lo=lo, hi=hi, lo_B20000=l20, hi_B20000=h20, lo_two_way=l2, hi_two_way=h2,
                             se_boot=float((b1 if quick else b20)[t][:, k].std(ddof=1)), se_analytic=float(sa[t][k]), se_old=float(dr.mean(0).std(ddof=1)), sd_between_worlds=float(sw), lo_world_t=diff - hwt, hi_world_t=diff + hwt,
                             halfwidth_ratio=(hi - lo) / (float(o.hi) - float(o.lo)), zero_in_old=int(o.lo <= 0 <= o.hi), zero_in_new=int(lo <= 0 <= hi)))
            r = o.to_dict(); r.update(diff=diff, lo=lo, hi=hi)
            if "excludes_zero" in r: r["excludes_zero"] = int(lo > 0 or hi < 0)
            (newC if t == "linC" else new).append(r)
    R_ = pd.DataFrame(rows); R_.to_csv(os.path.join(S, "honest_groups_boot.csv"), index=False)
    if new: pd.DataFrame(new)[list(H.columns)].to_csv(os.path.join(S, "honest_groups.csv"), index=False)
    if newC: pd.DataFrame(newC)[list(HC.columns)].to_csv(os.path.join(S, "C_honest_groups.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print(" : , ", worst); print(" : %.3f %.3f" % ((R_.se_boot / R_.se_analytic).min(), (R_.se_boot / R_.se_analytic).max()))
    print(R_[["set", "key", "diff", "lo_old", "hi_old", "lo", "hi", "lo_B20000", "hi_B20000", "lo_two_way", "hi_two_way", "lo_world_t", "hi_world_t", "halfwidth_ratio", "zero_in_old", "zero_in_new"]].round(4).to_string())
