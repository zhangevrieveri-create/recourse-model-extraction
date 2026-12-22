"""(2026-12-07): UCI 144 Statlog German Credit(1,000 , CC BY 4.0). emp_full_lib.py, results/emp/. 
 : 400 , 600 ( , 12,000 / 18,000 ), 
 70%; 60 , 120 . K , 
( K = 10,000 ; K ≥ 300 ). 
 3 ( ): , ( ), ; 11 . 
 : 
 python run_german.py DATA_CSV --procs 3
 python run_german.py DATA_CSV --smoke
 : results/emp_german/runs_german.jsonl, world_info_german.csv, german_run.log. ."""
import os, sys, json, time, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emp_full_lib as L
from emp_full_lib import *
import multiprocessing as mp

L.N_TRAIN, L.N_POP, L.N_NEW = 400, 600, 60
ACT = ["log_amount", "duration", "install_rate"]
FIX = ["chk_neg", "hist_critical", "sav_low", "emp_years", "age", "female", "own_home", "real_estate", "other_plans",
       "n_credits", "telephone"]
# 2026-12-07 (hist_bad, sav_unknown, foreign, new_car, used_car, guarantor): 120 ,
# , , K ( 0.25).
# ( results/emp_german_v1_…) : (A11, A12, A14, A13) , 20 4
# ( , A14, A13), 4 (0.2 1.7).
# (A11, A12, A13 A14 ) 1 ( ). : (A11).
# 20 (AUC 0.733; 0.760). , .


def load_german(path):
    d = pd.read_csv(path)
    assert d.shape == (1000, 21)
    d["Y"] = (d["CLASS"] == 2).astype(int)                    # 1 = bad; build_world_full Y == 0
    d["SEX"] = np.where(d["A9"] == "A92", 2, 1)               # A92: ( A95)
    d["AGE"] = d["A13"]; d["EDUCATION"] = 1                   # ; ,
    return d


def features_G(df, fs):
    assert fs == "G"
    eq = lambda c, *v: df[c].isin(v).to_numpy(float)
    act = [np.log(df["A5"].to_numpy(float)), df["A2"].to_numpy(float), df["A8"].to_numpy(float)]
    emp = df["A7"].map({"A71": 0, "A72": 1, "A73": 2, "A74": 3, "A75": 4}).to_numpy(float)
    non = [eq("A1", "A11"), eq("A3", "A34"), eq("A6", "A61"), emp, df["A13"].to_numpy(float), eq("A9", "A92"),
           eq("A15", "A152"), eq("A12", "A121"), eq("A14", "A141", "A142"), df["A16"].to_numpy(float), eq("A19", "A192")]
    assert len(non) == len(FIX)
    return np.column_stack(act + non), ACT + FIX, len(act)


L.features = features_G
L.FSID["G"] = 3
L.VARS.append("german"); L.VARID["german"] = len(L.VARS) - 1
L.VAR_WORLD["german"] = ("G", "base")

RESROOT = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RESROOT, "emp_german")
NW = 20
KS = [30, 100, 300, 1000, 3000, 10000]
MECHS_G = ["AIRY", "HALFN", "UNIF", "EXPO"]
WORLDS = {}
LOGF = None


def log(msg):
    s = time.strftime("%H:%M:%S ") + msg
    print(s, flush=True)
    if LOGF:
        with open(LOGF, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def jd(o):
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(type(o))


def reps_for(K):
    return 5 if K == 10000 else 10


def honest_G(w, mech, ci, R=200):
    """: , R ( , R ); , , , female_minus_male."""
    W = WORLDS[("lin", "G", "base", w)]; A = W["allrej"]; dA = W["dA"]; f = W["f"]; cbar = CBARS[ci]
    x, xs, n = A["x"], A["xs"], A["n"]; N = len(x)
    rng = np.random.default_rng([SEED + w, 7, 3, MID[mech], ci])
    dist = np.linalg.norm(xs - x, axis=1)
    val = np.zeros(N); cost = np.zeros(N)
    for _ in range(R):
        xt, u = release(mech, cbar, xs, n, dA, rng)
        val += approve(f, xt); cost += np.linalg.norm(xt - x, axis=1)
    val /= R; cost /= R; extra = cost - dist
    row = dict(kind="honestG", model="lin", feature_set="G", world=w, mech=mech, cbar=cbar, n_rej=N, mean_dist=float(dist.mean()),
               median_dist=float(np.median(dist)), extra_all=float(extra.mean()), valid_all=float(val.mean()), valid_min=float(val.min()),
               tid=f"honestG|lin|{w}|{mech}|{ci}")
    q = np.quantile(dist, [0.2, 0.4, 0.6, 0.8]); b = np.searchsorted(q, dist, side="right")
    for k in range(5):
        row[f"q{k+1}_extra"] = float(extra[b == k].mean()); row[f"q{k+1}_dist"] = float(dist[b == k].mean())
    fem = A["sex"] == 1
    row.update(n_female=int(fem.sum()), n_male=int((~fem).sum()), extra_female=float(extra[fem].mean()), extra_male=float(extra[~fem].mean()))
    return [row], None


def make_tasks(nw, smoke):
    T = []
    if smoke:
        for w in range(2):
            for mech in MECHS_G:
                for K in (100, 1000, 3000):
                    for rep in range(3):
                        T.append(("attack", "lin", "german", w, rep, mech, 1, K, "attack"))
                T.append(("honestG", w, mech, 1))
        return T
    for w in range(nw):
        for mech in MECHS_G:
            for ci in range(4):
                for K in KS:
                    for rep in range(reps_for(K)):
                        T.append(("attack", "lin", "german", w, rep, mech, ci, K, "attack"))
                T.append(("honestG", w, mech, ci))
    return T


def tid_of(t):
    if t[0] == "attack":
        _, model, var, w, rep, mech, ci, K, kind = t
        return f"{kind}|{model}|{var}|{w}|{rep}|{mech}|{ci}|{K}"
    return f"honestG|lin|{t[1]}|{t[2]}|{t[3]}"


def run_task(t):
    try:
        if t[0] == "attack":
            return attack_unit(WORLDS, *t[1:])
        return honest_G(*t[1:])
    except Exception as e:
        import traceback
        return [dict(kind="error", tid="ERR|" + "|".join(map(str, t)), error=repr(e), tb=traceback.format_exc()[-800:])], None


def main():
    global LOGF
    ap = argparse.ArgumentParser(); ap.add_argument("data")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nw", type=int, default=NW)
    a = ap.parse_args()
    out = os.path.join(OUT, "smoke") if a.smoke else OUT
    os.makedirs(out, exist_ok=True)
    LOGF = os.path.join(out, "german_run.log")
    jl = os.path.join(out, "runs_german.jsonl")
    tasks = make_tasks(a.nw, a.smoke)
    log(f"=== run_german start, procs={a.procs}, smoke={a.smoke}, out={out}")
    df = load_german(a.data)
    done = set()
    if os.path.exists(jl):
        with open(jl, encoding="utf-8") as fh:
            for l in fh:
                if l.strip():
                    try: r = json.loads(l)
                    except Exception: continue
                    if r.get("kind") != "error": done.add(r["tid"])
    todo = [t for t in tasks if tid_of(t) not in done]
    todo.sort(key=lambda t: -(t[7] if t[0] == "attack" else 3000))
    log(f"tasks total {len(tasks)}, todo {len(todo)}")
    if not todo:
        return
    t0 = time.time()
    for w in sorted(set(t[3] if t[0] == "attack" else t[1] for t in todo)):
        WORLDS[("lin", "G", "base", w)] = build_world_full(df, "lin", "G", w, "base")
    for key, W in sorted(WORLDS.items()):              # ,
        Xp = W["allrej"]["x"][W["pool_idx"]]; M = np.column_stack([Xp[:, W["dA"]:], np.ones(len(Xp))])
        rk = int(np.linalg.matrix_rank(M))
        assert rk == M.shape[1], f"world {key}: pool rank {rk} < {M.shape[1]}"
    wi = pd.DataFrame([world_info_row(W) for _, W in sorted(WORLDS.items())])
    wi.to_csv(os.path.join(out, "world_info_german.csv"), index=False)
    log(f"worlds built: {len(WORLDS)} in {time.time()-t0:.0f}s; mean auc {wi.auc.mean():.4f}, n_rej {wi.n_rej.mean():.1f}, n_pool {wi.n_pool.mean():.1f}, "
        f"boundary fail {int(wi.n_boundary_fail.sum())}, median dist {wi.t_p50.mean():.3f}")
    nrow = 0; nerr = 0; last = time.time(); N = len(todo)

    def handle(i, res, fh):
        nonlocal nrow, nerr, last
        rows, _ = res
        for r in rows:
            if r.get("kind") == "error":
                nerr += 1; log("ERROR " + r["tid"] + " " + r["error"])
                with open(os.path.join(out, "runs_german_errors.jsonl"), "a", encoding="utf-8") as eh: eh.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            fh.write(json.dumps(r, default=jd, ensure_ascii=False) + "\n"); nrow += 1
        fh.flush()
        if i == 1 or i % 1000 == 0 or i == N or time.time() - last > 120:
            log(f"tasks {i}/{N}  rows+{nrow}  err {nerr}  {time.time()-t0:.0f}s"); last = time.time()

    with open(jl, "a", encoding="utf-8") as fh:
        if a.procs <= 1:
            for i, t in enumerate(todo, 1):
                handle(i, run_task(t), fh)
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(a.procs) as p:
                for i, res in enumerate(p.imap_unordered(run_task, todo, chunksize=1), 1):
                    handle(i, res, fh)
    log(f"=== done: rows written {nrow}, errors {nerr}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
