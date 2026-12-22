"""A1( S1, 8 ): , . 
 : sim/run_sim.py exp4_unit( 161–208 ) sim/lib.py eval_surrogate 637 : 
 out = {"fidelity": np.mean(approve(sur, W["Xte"]) == W["ap"])} # 20,000 , N 
 : fid_new, , 5,000 (build_world Xrs). 
 ( , , , , , ) ; , . 
 : fid_seen, fid_unseen(20,000 / ; , ). 
 : python -B exp4_sim.py < > < ( )> [ =50] , ."""
import os, sys, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "sim"))
import run_sim as S
from run_sim import np

SCEN = "S1_d8"; NS = [20, 60, 200, 600, 2000, 6000]                    # run_sim.make_config("full")
OUT = os.path.join(CODE, "results", "fix_2026-12-22", "exp4_sim"); os.makedirs(OUT, exist_ok=True)
_orig = S.eval_surrogate


def eval_new(sur, W, Xe, f=None):
    out = _orig(sur, W, Xe, f)                                                   # ,
    out["fid_new"] = float(np.mean(S.approve(sur, W["Xnew"]) == W["ap_new"]))     # : 5,000
    ok = S.approve(sur, W["Xte"]) == W["ap"]; s = W["seen"]
    out["fid_seen"] = float(ok[s].mean()); out["fid_unseen"] = float(ok[~s].mean())
    return out


S.eval_surrogate = eval_new


def add_fresh(W, w):
    """build_world : , , ."""
    sp = S.SCEN[SCEN]; rng = np.random.default_rng(S.SEED + w)
    S.gen(sp["d"], sp["cov"], S.N_TRAIN, rng); Xte, _, _ = S.gen(sp["d"], sp["cov"], S.N_TEST, rng); Xrs, _, _ = S.gen(sp["d"], sp["cov"], S.N_RESERVE, rng)
    assert np.array_equal(Xte, W["Xte"]) and len(Xrs) == 5000                    #
    W["Xnew"] = Xrs; W["ap_new"] = S.approve(W["f"], Xrs)
    return W


if __name__ == "__main__":
    w0, w1 = int(sys.argv[1]), int(sys.argv[2]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    f = os.path.join(OUT, f"part_{w0:02d}_{w1:02d}.jsonl"); cnt = {}
    if os.path.exists(f):
        for l in open(f, encoding="utf-8"):
            try: r = json.loads(l)
            except Exception: continue
            k = (r["world"], r["rep"], r["N"]); cnt[k] = cnt.get(k, 0) + 1
    t0 = time.time(); n = 0
    with open(f, "a", encoding="utf-8") as fh:
        for w in range(w0, w1):
            S.WORLDS.clear(); S.WORLDS[(SCEN, w)] = W = add_fresh(S.build_world(SCEN, w), w)
            for rep in range(R):
                for Ni, N in enumerate(NS):
                    if cnt.get((w, rep, N), 0) >= 14: continue
                    s = np.zeros(S.N_TEST, bool); s[np.random.default_rng([S.rep_seed(w, rep), S.SCID[SCEN], 5, Ni]).choice(S.N_TEST, N, replace=False)] = True
                    W["seen"] = s                                                # exp4_unit ,
                    rows = S.exp4_unit(SCEN, w, rep, Ni, N); assert len(rows) == 14
                    fh.write("".join(json.dumps(r, default=S.jd, ensure_ascii=False) + "\n" for r in rows)); fh.flush(); n += 1
            print(f" {w} , {n}，{time.time()-t0:.0f} ", flush=True)
