"""A2 : ( , c̄ = 0.2), . 
 : emp/emp_full_lib.py honest_unit( 378–440 ) 1,000 , ; 
 emp/summarize_emp.py 204 , emp/summarize_supp.py 86 20 , 20 . 
 : , , 20 , honest_unit 380–388 ( ) 395–406 ( ) , 
 honest ( , ). 
 : lin( , 14 ), net, tree( ver_extra), linC( , , , ). 
 : results/fix_2026-12-22/honest_person/< >_w< >.npz: client( 30,000 ), extra, sex, old, ageq, edu. . 
 : python -B honest_person.py < > < > < ( )> ."""
import os, sys, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); RES = os.path.join(CODE, "results")
sys.path.insert(0, os.path.join(CODE, "emp"))
import run_supp as RS                      # C ( emp_full_lib C),
import emp_full_lib as L
from emp_full_lib import np

DATA = os.path.join(CODE, "data", "uci350", "derived", "default_of_credit_card_clients.csv")
OUT = os.path.join(RES, "fix_2026-12-22", "honest_person"); os.makedirs(OUT, exist_ok=True)
MECH, CI, CBAR, R = "AIRY", 1, L.CBARS[1], 20
assert CBAR == 0.2


def stored(tag):
    """honest : -> ."""
    f, kind, model = (os.path.join(RES, "emp_supp", "runs_supp.jsonl"), "honestC", "lin") if tag == "linC" else (os.path.join(RES, "emp", "runs_emp.jsonl"), "honest", tag)
    out = {}
    for l in open(f, encoding="utf-8"):
        if f'"kind": "{kind}"' in l[:60]:
            r = json.loads(l)
            if r["model"] == model and r["mech"] == MECH and r["cbar"] == CBAR: out[r["world"]] = r
    return out


def person_cost(W, model, w):
    A = W["allrej"]; dA = W["dA"]; f = W["f"]; x, xs, n = A["x"], A["xs"], A["n"]; N = len(x); dist = np.linalg.norm(xs - x, axis=1)
    if model == "lin":                                                              # honest_unit 381–388
        rng = np.random.default_rng([L.SEED + w, 7, L.MODELID[model], L.MID[MECH], CI]); cost = np.zeros(N)
        for _ in range(R):
            xt, u = L.release(MECH, CBAR, xs, n, dA, rng); cost += np.linalg.norm(xt - x, axis=1)
        cost /= R; return "", cost - dist
    rng2 = np.random.default_rng([L.SEED + w, 9, L.MODELID[model], L.MID[MECH], CI]); vc = np.zeros(N); vn = np.zeros(N)      # 395–406
    for _ in range(R):
        r = L.release_verified_R(f, MECH, CBAR, xs, n, dA, rng2); keep = ~r["bf"]
        vc += np.where(keep, np.linalg.norm(r["xt"] - x, axis=1), 0.0); vn += keep
    with np.errstate(invalid="ignore", divide="ignore"):
        return "ver_", vc / vn - dist


if __name__ == "__main__":
    tag, w0, w1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); model = "lin" if tag == "linC" else tag; fs = "C" if tag == "linC" else "A"
    df = L.load_csv(DATA); old = stored(tag); assert len(old) == 20; t0 = time.time()
    for w in range(w0, w1):
        f = os.path.join(OUT, f"{tag}_w{w:02d}.npz")
        if os.path.exists(f): continue
        W = L.build_world_full(df, model, fs, w, "base"); A = W["allrej"]; pref, e = person_cost(W, model, w); o = old[w]
        ipop = np.random.default_rng(L.SEED + w).permutation(len(df))[L.N_TRAIN:L.N_TRAIN + L.N_POP]; client = ipop[np.where(W["pos_rej"] >= 0)[0]]
        assert len(client) == len(e) == o["n_rej"] and np.array_equal(A["sex"], (df["SEX"].to_numpy()[client] == 2).astype(int))
        chk = [(float(L._mean(pref, e)), o[f"{pref}extra_all"])]                      #
        for name, _, g1, g0, key in L.COMPS:
            i1, i0 = np.where(A[key] == g1)[0], np.where(A[key] == g0)[0]; m1, m0 = L._mean(pref, e[i1]), L._mean(pref, e[i0])
            chk += [(float(m1), o[f"{pref}extra_{name}_g1"]), (float(m0), o[f"{pref}extra_{name}_g0"]), (float(m1 - m0), o[f"{pref}extra_{name}_diff"]), (len(i1), o[f"{pref}extra_{name}_n1"]), (len(i0), o[f"{pref}extra_{name}_n0"])]
        dmax = max(abs(a - b) for a, b in chk); same = all(a == b for a, b in chk)
        np.savez_compressed(f + ".tmp.npz", client=client.astype(np.int32), extra=e, sex=A["sex"].astype(np.int8), old=A["old"].astype(np.int8), ageq=A["ageq"].astype(np.int8), edu=A["edu"].astype(np.int8))
        os.replace(f + ".tmp.npz", f)
        print(f"{tag} {w}: {len(e)}，NaN {int(np.isnan(e).sum())}, {len(chk)} {same}, {dmax:.2e}，{time.time()-t0:.0f} ", flush=True)
