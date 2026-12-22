""", : ( ), , . 
 (exp4_real, exp4_sim) , ( ) , 20 95% t , summarize_exp4.py ; summary/exp4_allN.csv . 
 : , , , . summary/exp4_three_measures.csv. : python -B three_measures.py"""
import os, json, glob, csv, collections
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); FIX = os.path.join(os.path.dirname(HERE), "results", "fix_2026-12-22"); S = os.path.join(FIX, "summary"); out = []; worst = 0.0
T = [r for r in csv.DictReader(open(os.path.join(S, "exp4_allN.csv"), encoding="utf-8"))]
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))


def ci(d):
    x = np.array([np.mean(v) for v in d.values()]); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


for data, sub in (("card", "exp4_real"), ("sim_S1_d8", "exp4_sim")):
    R = {}
    for f in sorted(glob.glob(os.path.join(FIX, sub, "part_*.jsonl"))):
        for l in open(f, encoding="utf-8"): r = json.loads(l); R[r["tid"]] = r
    assert len(R) == (22400 if data == "card" else 84000), len(R); G = collections.defaultdict(list); lab = {}
    for r in R.values():
        if r["missing"]: continue
        if r["method"] == "LABEL": lab[(r["world"], r["rep"], r["N"])] = r
        else: G[(r["mech"], r["cbar"], r["N"])].append(r)
    for (m, cb, N), g in sorted(G.items()):
        if m not in ("AIRY", "HALFN") or N < 200: continue
        L = [lab[(r["world"], r["rep"], N)] for r in g]; dw = {k: collections.defaultdict(list) for k in ("fid_new", "exploit_reject", "sd_rms")}
        for a, b in zip(g, L):
            for k in dw: dw[k][a["world"]].append(a[k] - b[k])
        f, q = ci(dw["fid_new"]), ci(dw["exploit_reject"]); mean = lambda k, z: float(np.mean([r[k] for r in z]))
        o = dict(data=data, mech=m, cbar=cb, N=N, n_runs=len(g), agree_rec=mean("fid_new", g), agree_dec=mean("fid_new", L), d_agree=f[0], d_agree_lo=f[1], d_agree_hi=f[2],
                 reject_rec=mean("exploit_reject", g), reject_dec=mean("exploit_reject", L), d_reject=q[0], d_reject_lo=q[1], d_reject_hi=q[2], err_rec=rms([r["sd_rms"] for r in g]), err_dec=rms([r["sd_rms"] for r in L]))
        out.append(o)
        if data == "card":
            t = [x for x in T if x["mech"] == m and abs(float(x["cbar"]) - cb) < 1e-9 and float(x["N"]) == N]; assert len(t) == 1; t = t[0]
            for a, b in (("agree_rec", "fidelity"), ("reject_rec", "exploit_reject"), ("err_rec", "sd_rms"), ("d_agree", "paired_d_fid_mean"), ("d_agree_lo", "paired_d_fid_lo"), ("d_agree_hi", "paired_d_fid_hi"), ("d_reject", "paired_d_reject_mean"), ("d_reject_lo", "paired_d_reject_lo"), ("d_reject_hi", "paired_d_reject_hi")):
                worst = max(worst, abs(o[a] - float(t[b])))
            d = [x for x in T if x["mech"] == "none" and float(x["N"]) == N][0]; worst = max(worst, abs(o["agree_dec"] - float(d["fidelity"])), abs(o["reject_dec"] - float(d["exploit_reject"])), abs(o["err_dec"] - float(d["sd_rms"])))
w = csv.DictWriter(open(os.path.join(S, "exp4_three_measures.csv"), "w", encoding="utf-8", newline=""), list(out[0])); w.writeheader(); w.writerows(out); print(" ", len(out), "; exp4_allN.csv %.1e" % worst); assert worst < 1e-12
