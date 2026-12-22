"""A1( , ): , . 
 : emp/emp_full_lib.py exp4_unit( 444–492 ) eval_surrogate_R 265 : 
 out = {"fidelity": np.mean(approve(sur, W["Xte"]) == W["ap"])} # 18,000 , N 
 : eval_surrogate_R , fid_new, 12,000 
 (build_world_full Z[itr]: N ; , ; , N ). 
 N = 17,000 1,000 , . 
 f , , f . 
 ( , , , , , ) , ; , . 
 : fid_seen, fid_unseen( / ). 
 : python -B exp4_real.py < > < ( )> [ =10] [N , ] , ."""
import os, sys, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "emp"))
import emp_full_lib as L
from emp_full_lib import np

DATA = os.path.join(CODE, "data", "uci350", "derived", "default_of_credit_card_clients.csv")
OUT = os.path.join(CODE, "results", "fix_2026-12-22", "exp4_real"); os.makedirs(OUT, exist_ok=True)
NS = [(0, 20), (1, 60), (2, 200), (3, 600), (4, 2000), (5, 6000), (6, 12000), (7, 17000)]      # run_emp.NS run_supp.BIGN

_orig = L.eval_surrogate_R


def eval_new(sur, W, Xe):
    out = _orig(sur, W, Xe)                                                      # ,
    out["fid_new"] = float(np.mean(L.approve(sur, W["Xnew"]) == W["ap_new"]))     # : 12,000
    ok = L.approve(sur, W["Xte"]) == W["ap"]; s = W["seen"]
    out["fid_seen"] = float(ok[s].mean()); out["fid_unseen"] = float(ok[~s].mean())
    return out


L.eval_surrogate_R = eval_new


def add_fresh(W, df, w):
    """build_world_full 187–193 , ."""
    perm = np.random.default_rng(L.SEED + w).permutation(len(df)); itr = perm[:L.N_TRAIN]; ipop = perm[L.N_TRAIN:L.N_TRAIN + L.N_POP]
    X, _, _ = L.features(df, "A"); mu, sd = X[itr].mean(0), X[itr].std(0); sd[sd < 1e-12] = 1.0; Z = (X - mu) / sd
    assert np.array_equal(Z[ipop], W["Xte"])                                     #
    W["Xnew"] = Z[itr]; W["ap_new"] = L.approve(W["f"], W["Xnew"])
    return W


def set_seen(W, w, rep, Ni, N):
    """exp4_unit idx( ), ."""
    rng = np.random.default_rng([L.rep_seed(w, rep), L.MODELID["lin"], 5, Ni]); cand = np.where(~W["is_new_pop"])[0]
    s = np.zeros(len(W["Xte"]), bool); s[rng.choice(cand, N, replace=False)] = True; W["seen"] = s


def jd(o):
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.integer): return int(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    w0, w1 = int(sys.argv[1]), int(sys.argv[2]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    pick = [int(a) for a in sys.argv[4].split(",")] if len(sys.argv) > 4 else [n for _, n in NS]
    f = os.path.join(OUT, f"part_{w0:02d}_{w1:02d}.jsonl"); cnt = {}
    if os.path.exists(f):
        for l in open(f, encoding="utf-8"):
            try: r = json.loads(l)
            except Exception: continue
            k = (r["world"], r["rep"], r["N"]); cnt[k] = cnt.get(k, 0) + 1
    df = L.load_csv(DATA); t0 = time.time(); n = 0
    with open(f, "a", encoding="utf-8") as fh:
        for w in range(w0, w1):
            WORLDS = {("lin", "A", "base", w): add_fresh(L.build_world_full(df, "lin", "A", w, "base"), df, w)}
            W = WORLDS[("lin", "A", "base", w)]
            for rep in range(R):
                for Ni, N in NS:
                    if N not in pick or cnt.get((w, rep, N), 0) >= 14: continue
                    set_seen(W, w, rep, Ni, N)
                    rows, _ = L.exp4_unit(WORLDS, "lin", w, rep, Ni, N); assert len(rows) == 14
                    fh.write("".join(json.dumps(r, default=jd, ensure_ascii=False) + "\n" for r in rows)); fh.flush(); n += 1
            print(f" {w} , {n}，{time.time()-t0:.0f} ", flush=True)
