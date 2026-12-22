""". 
python check_boundary.py DATA_CSV OUT_DIR [--world 0] [--n 200]
 w 200 , : 
 (1) x* x ( dA ) , n 0; 
 (2) : |h(x*)| < 1e-6; : n 1e-6 , 1e-6 ( , ); 
 (3) n 1e-3 . 
 : ( 200), ( lib , )."""
import os, sys, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emp_full_lib import *
import emp_full_lib as E

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--world", type=int, default=0); ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = load_csv(a.data)
rows = []; summ = []
for model in ("net", "tree"):
    W = build_world_full(df, model, "A", a.world, "base")
    f = W["f"]; dA = W["dA"]; Zp = W["Xte"]
    rej = np.where(~W["ap"])[0]
    rng = np.random.default_rng(12345)
    pick = rng.choice(rej, a.n, replace=False)
    X = Zp[pick]
    via = np.zeros(len(X), bool)
    if model == "net":
        xs, n, ok = find_boundary_R(f, X, dA)
        xu, _, oku = find_boundary(f, X)
    else:
        from lib import tree_boundary
        dist = W["dist_net"]
        xs, n, ok, via = tree_boundary_R(f, dist, X, dA, np.random.default_rng([SEED + a.world, 12]))
        xu, _, oku = tree_boundary(f, dist, X)
    for i in range(a.n):
        r = dict(model=model, world=a.world, i=i, found=int(ok[i]), via_fallback=int(via[i]) if model == 'tree' else 0)
        if ok[i]:
            diff = xs[i] - X[i]
            r["only_actionable"] = int(np.abs(diff[dA:]).max() == 0.0 and np.linalg.norm(diff[:dA]) > 0 and np.abs(n[i][dA:]).max() == 0.0)
            r["n_unit"] = int(abs(np.linalg.norm(n[i]) - 1) < 1e-9)
            h0 = float(f.logit(xs[i][None])[0])
            fw = float(f.logit((xs[i] + 1e-3 * n[i])[None])[0]); fw6 = float(f.logit((xs[i] + 1e-6 * n[i])[None])[0]); bw6 = float(f.logit((xs[i] - 1e-6 * n[i])[None])[0])
            r["h_at_xstar"] = h0
            if model == "net":
                r["at_boundary"] = int(abs(h0) < 1e-6)
            else:
                r["at_boundary"] = int(fw6 >= 0 and bw6 < 0)
            r["approved_after_1e3"] = int(fw >= 0)
            r["dist_restricted"] = float(np.linalg.norm(diff))
            if oku[i]:
                r["dist_unrestricted"] = float(np.linalg.norm(xu[i] - X[i]))
        rows.append(r)
    R = pd.DataFrame([r for r in rows if r["model"] == model])
    f_ok = R[R.found == 1]
    s = dict(model=model, world=a.world, n_checked=a.n, found=int(R.found.sum()), found_rate=float(R.found.mean()), via_fallback=int(R.via_fallback.sum()))
    for c in ("only_actionable", "at_boundary", "approved_after_1e3"):
        s[f"pass_{c}_among_found"] = float(f_ok[c].mean()); s[f"pass_{c}_of_{a.n}"] = float(f_ok[c].sum() / a.n)
    s["pass_all_three_of_n"] = float(((f_ok.only_actionable == 1) & (f_ok.at_boundary == 1) & (f_ok["approved_after_1e3"] == 1)).sum() / a.n)
    both = f_ok.dropna(subset=["dist_unrestricted"])
    s["median_dist_restricted"] = float(f_ok.dist_restricted.median())
    s["median_dist_unrestricted_lib"] = float(both.dist_unrestricted.median()) if len(both) else np.nan
    s["frac_restricted_ge_unrestricted"] = float((both.dist_restricted >= both.dist_unrestricted - 1e-9).mean()) if len(both) else np.nan
    s["max_abs_h_net"] = float(f_ok.h_at_xstar.abs().max()) if model == "net" else np.nan
    summ.append(s)
    print(s, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "boundary_check.csv"), index=False)
pd.DataFrame(summ).to_csv(os.path.join(a.out, "boundary_check_summary.csv"), index=False)
