"""A2 ( , ): . 
 : (synth_card.make, ) 30,000 , 20 (12,000 , 18,000 ), , , , 20 . 
 : ; Γ̄(t) 20 ; ( 20 , , boot_groups.py ; real ). 
 ( 20 ): , 20 ; √2 , | | ≤ 1.96·√2· . 
 ( ): , | − | ≤ 1.96· . 
 : python -B cover_fast.py < > < >( , 50 ); python -B cover_fast.py sum , summary/cover_boot.csv"""
import os, sys, json, glob, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path[:0] = [HERE, os.path.join(CODE, "sim"), os.path.join(CODE, "emp")]
import numpy as np
FIX = os.path.join(CODE, "results", "fix_2026-12-22"); OUT = os.path.join(FIX, "cover_fast"); os.makedirs(OUT, exist_ok=True)
K = [("sex", 1, 0), ("old", 1, 0), ("ageq", 3, 0), ("edu", 0, 1), ("edu", 2, 1)]; NM = ["sex", "age", "ageq", "edu_grad", "edu_hs"]; CB, DA = .2, 6


def gamma_grid(n=60000, seed=4):
    """Γ̄(t) : t u ."""
    import lib
    r0 = np.random.default_rng(seed); tg = np.concatenate([np.linspace(1e-3, 1, 50), np.linspace(1.05, 9, 60), np.linspace(10, 40, 16)]); u = lib.sample_u("AIRY", CB, n, r0); Q = CB ** 2 * r0.chisquare(DA - 1, n)
    c = np.array([[v.mean() - t, v.std()] for t in tg for v in [np.sqrt((t + u) ** 2 + Q)]]); return tg, c[:, 0], c[:, 1]


def newton(A, y, wt=None, b=None, it=7):
    """, 1e-4( C = 1e4), ."""
    b = np.zeros(A.shape[1]) if b is None else b.copy(); rd = np.r_[np.full(A.shape[1] - 1, 1e-4), 0]
    for _ in range(it):
        q = 1 / (1 + np.exp(-A @ b)); h = q * (1 - q); g = y - q
        if wt is not None: h = h * wt; g = g * wt
        b += np.linalg.solve(A.T @ (A * h[:, None]) + np.diag(rd), A.T @ g - rd * b)
    return b


if __name__ == "__main__" and sys.argv[1] != "sum":
    import synth_card; from emp_lib import features, edu_group
    a, b = int(sys.argv[1]), int(sys.argv[2]); tg, G, SDG = gamma_grid(); t0 = time.time()
    raw = lambda df: (features(df, "A")[0], (df.SEX.to_numpy() == 2).astype(int), df.AGE.to_numpy(), edu_group(df.EDUCATION.to_numpy()))
    for c0 in range(a, b, 50):
        f = os.path.join(OUT, f"p_{c0:05d}.jsonl"); done = {json.loads(l)["m"] for l in open(f)} if os.path.exists(f) else set()
        with open(f, "a") as fh:
            for m in range(c0, min(b, c0 + 50)):
                if m in done: continue
                df = synth_card.make(30000, seed=900000 + m); y = (df.Y.to_numpy() == 0).astype(float); S1 = raw(df); S2 = raw(synth_card.make(30000, seed=5900000 + m)); Phi = np.zeros((30000, 5)); d = np.zeros(5); d2 = np.zeros(5); vo = np.zeros(5)
                mg, sg = S1[0].mean(0), S1[0].std(0); Zs = [np.column_stack([(x[0] - mg) / sg, np.ones(30000)]) for x in (S1, S2)]; be = None      # : ,
                for w in range(20):
                    rng = np.random.default_rng([m, w, 5]); p = rng.permutation(30000); tr, po = p[:12000], p[12000:]; A = Zs[0][tr]
                    be = newton(A, y[tr], None, be, 8 if w == 0 else 5); s = Zs[0][po] @ be; th = np.quantile(s, .3, method="lower"); nb = np.linalg.norm(be[:DA] * A[:, :DA].std(0)); ag = S1[2][po]; cut = (np.median(ag), np.quantile(ag, [.25, .5, .75]))
                    for h, (XX, sex, age, edu) in enumerate((S1, S2)):
                        sc = s if h == 0 else Zs[1][po] @ be; r = sc < th; cl = po[r]; t = (th - sc[r]) / nb; e = np.interp(t, tg, G) + np.interp(t, tg, SDG) / np.sqrt(20) * rng.standard_normal(len(t)); g = dict(sex=sex[cl], old=(age[cl] >= cut[0]).astype(int), ageq=np.digitize(age[cl], cut[1]), edu=edu[cl])
                        for k, (lab, g1, g0) in enumerate(K):
                            i, j = g[lab] == g1, g[lab] == g0; m1, m0 = e[i].mean(), e[j].mean()
                            if h: d2[k] += (m1 - m0) / 20; continue
                            d[k] += (m1 - m0) / 20; Phi[cl[i], k] += (e[i] - m1) / i.sum() / 20; Phi[cl[j], k] -= (e[j] - m0) / j.sum() / 20; vo[k] += e[i].var() / i.sum() + e[j].var() / j.sum()
                fh.write(json.dumps(dict(m=m, est=d.tolist(), est2=d2.tolist(), se=np.sqrt((Phi ** 2).sum(0)).tolist(), se_old=(np.sqrt(vo) / 20).tolist())) + "\n"); fh.flush()
        print(" ", min(b, c0 + 50), " , ", round(time.time() - t0), " ", flush=True)
elif __name__ == "__main__":
    import csv
    R = {}
    for f in glob.glob(os.path.join(OUT, "p_*.jsonl")):
        for l in open(f): r = json.loads(l); R[r["m"]] = r
    E, E2, S, O = [np.array([R[m][k] for m in sorted(R)]) for k in ("est", "est2", "se", "se_old")]; tr = E.mean(0); M = len(E); rows = []; z = 1.959964
    for k, n in enumerate(NM):
        dd = E[:, k] - E2[:, k]; cc = lambda s, q: float((np.abs(dd) <= z * np.sqrt(2) * s[:, k]).mean()) if q == 1 else float((np.abs(E[:, k] - tr[k]) <= z * s[:, k]).mean())
        rows.append(dict(key=n, n_rep=M, mean_est=tr[k], sd_given_models=dd.std(ddof=1) / np.sqrt(2), sd_total=E[:, k].std(ddof=1), se_new=S[:, k].mean(), se_old=O[:, k].mean(), cover_new_given_models=cc(S, 1), cover_old_given_models=cc(O, 1), cover_new_refit=cc(S, 2), cover_old_refit=cc(O, 2)))
        print({a: (round(float(b), 5) if not isinstance(b, (str, int)) else b) for a, b in rows[-1].items()})
    w = csv.DictWriter(open(os.path.join(FIX, "summary", "cover_boot.csv"), "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); g = lambda c: np.mean([r[c] for r in rows]); print(" : %.3f %.3f; %.3f %.3f; ÷ %.3f, ÷ %.3f" % (g("cover_new_given_models"), g("cover_old_given_models"), g("cover_new_refit"), g("cover_old_refit"), np.mean([r["se_new"] / r["sd_given_models"] for r in rows]), np.mean([r["se_new"] / r["sd_total"] for r in rows])))
