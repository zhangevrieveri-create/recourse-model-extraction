"""A2 : , ( : lin linC). 
 8b boot_groups.py ( 20 , ); , . 
 : ; 20 , , , 70% , , Γ̄(t)( c̄ = 0.2, 6 ), 20 . , , . 
 : python -B boot_refit.py real [B=1000] summary/honest_groups_refit.csv; , 50 boot_refit/*.npy
 python -B boot_refit.py calib [ =10] [B=60] ( cover_fast )"""
import os, sys, time, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, HERE); FIX = os.path.join(CODE, "results", "fix_2026-12-22"); OUT = os.path.join(FIX, "boot_refit"); os.makedirs(OUT, exist_ok=True)
import numpy as np, pandas as pd
from cover_fast import gamma_grid, newton, K, NM, DA
SEED = 20261202


def wq(x, w, q):
    """Replication helper script."""
    c = np.cumsum(w); return x[np.minimum(np.searchsorted(c, np.asarray(q) * c[-1] - 1e-9), len(x) - 1)]


class Design:
    def __init__(s, X, y, sex, age, edu, perms, grid):
        s.X, s.y, s.sex, s.age, s.edu, s.grid = X, y, sex, age, edu, grid; s.sp = []
        for p in perms:
            tr, po = p[:12000], p[12000:]; mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-12] = 1.0; Z = np.column_stack([(X - mu) / sd, np.ones(len(X))]); s.sp.append((tr, po, Z[tr], Z[po], sd, newton(Z[tr], y[tr])))

    def est(s, v=None):
        """v = None ; 30,000 . (20 )."""
        d = np.zeros(5); one = v is None
        for tr, po, A, B, sd, b0 in s.sp:
            if one: be, r = b0, np.ones(DA); vp = np.ones(len(po))
            else:
                vt = v[tr]; vp = v[po]; be = newton(A, s.y[tr], vt, b0, 3); x = s.X[tr, :DA]; m = (vt @ x) / vt.sum(); r = np.sqrt((vt @ (x - m) ** 2) / vt.sum()) / sd[:DA]
            sc = B @ be; o = np.argsort(sc); th = np.quantile(sc, .3, method="lower") if one else wq(sc[o], vp[o], .3); k = sc < th; t = (th - sc[k]) / np.linalg.norm(be[:DA] * r); e = np.interp(t, s.grid[0], s.grid[1]); c = po[k]; w = vp[k]
            ag = s.age[po]; oa = np.argsort(ag, kind="stable"); q = np.quantile(ag, [.25, .5, .75]) if one else wq(ag[oa], vp[oa], [.25, .5, .75]); a = s.age[c]; g = dict(sex=s.sex[c], old=(a >= q[1]).astype(int), ageq=np.digitize(a, q), edu=s.edu[c]); we = w * e
            for j, (lab, g1, g0) in enumerate(K): i1, i0 = g[lab] == g1, g[lab] == g0; d[j] += we[i1].sum() / w[i1].sum() - we[i0].sum() / w[i0].sum()
        return d / len(s.sp)

    def boot(s, B, seed, f=None):
        out = []
        for b0 in range(0, B, 50):
            g = f and f + f"_{b0:05d}.npy"
            if g and os.path.exists(g): out.append(np.load(g)); continue
            rng = np.random.default_rng([SEED, 97, seed, b0]); x = np.array([s.est(np.bincount(rng.integers(0, len(s.X), len(s.X)), minlength=len(s.X)).astype(float)) for _ in range(min(50, B - b0))]); out.append(x)
            if g: np.save(g, x)
        return np.concatenate(out)


if __name__ == "__main__":
    grid = gamma_grid(200000, 11); t0 = time.time()
    if sys.argv[1] == "real":
        import honest_person as HP; from emp_lib import edu_group
        B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; df = HP.L.load_csv(HP.DATA); G = pd.read_csv(os.path.join(FIX, "summary", "honest_groups_boot.csv")); rows = []
        for tag, fs, sd in (("lin", "A", 1), ("linC", "C", 2)):
            D = Design(HP.L.features(df, fs)[0], (df.Y.to_numpy() == 0).astype(float), (df.SEX.to_numpy() == 2).astype(int), df.AGE.to_numpy(), edu_group(df.EDUCATION.to_numpy()), [np.random.default_rng(SEED + w).permutation(30000) for w in range(20)], grid); d0 = D.est(); x = D.boot(B, sd, os.path.join(OUT, tag))
            for j, n in enumerate(NM):
                o = G[(G["set"] == tag) & (G.key == n)].iloc[0]; lo, hi = np.percentile(x[:, j], [2.5, 97.5]); rows.append(dict(set=tag, key=n, diff=o["diff"], diff_refit_code=d0[j], boot_mean=x[:, j].mean(), se_refit=x[:, j].std(ddof=1), lo_refit=lo, hi_refit=hi, lo=o.lo, hi=o.hi, B=len(x), zero_in_refit=int(lo <= 0 <= hi)))
            print(tag, round(time.time() - t0), " ", flush=True)
        T = pd.DataFrame(rows); T.to_csv(os.path.join(FIX, "summary", "honest_groups_refit.csv"), index=False); pd.set_option("display.width", 220); print(T.round(5).to_string())
    else:
        import synth_card; from emp_lib import features, edu_group
        M, B = int(sys.argv[2]) if len(sys.argv) > 2 else 10, int(sys.argv[3]) if len(sys.argv) > 3 else 60; se = []
        for m in range(M):
            df = synth_card.make(30000, seed=900000 + m); D = Design(features(df, "A")[0], (df.Y.to_numpy() == 0).astype(float), (df.SEX.to_numpy() == 2).astype(int), df.AGE.to_numpy(), edu_group(df.EDUCATION.to_numpy()), [np.random.default_rng([m, w, 5]).permutation(30000) for w in range(20)], grid)
            se.append(D.boot(B, 1000 + m, os.path.join(OUT, f"calib{m}")).std(0, ddof=1)); print(m, round(time.time() - t0), " ", flush=True)
        C = pd.read_csv(os.path.join(FIX, "summary", "cover_boot.csv")); r = np.mean(se, 0) / C.sd_total.to_numpy(); print(" ", np.round(np.mean(se, 0), 5), " ", C.sd_total.round(5).tolist(), " ", np.round(r, 3), " ", round(float(r.mean()), 3)); json.dump(dict(se_refit=np.mean(se, 0).tolist(), sd_total=C.sd_total.tolist(), ratio=r.tolist(), M=M, B=B, n_rep_cover=int(C.n_rep.iloc[0])), open(os.path.join(FIX, "summary", "refit_calib.json"), "w"))
