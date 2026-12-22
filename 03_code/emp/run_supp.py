"""(2026-12-07). emp_full_lib.py, run_emp.py, results/emp/. 
 : 
 C : , , ( age, female, mar_married, mar_single , C), 
 ; 4 × 4 × 6 K, 4 × 4 . 
 bigN: , , N = 12,000 17,000( 6,000). 
 : 
 python run_supp.py DATA_CSV --part C,bigN --procs 6
 python run_supp.py DATA_CSV --smoke
 : results/emp_supp/runs_supp.jsonl, honest_draws/, world_info_supp.csv, supp_run.log. ."""
import os, sys, json, time, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emp_full_lib as L
from emp_full_lib import *
import multiprocessing as mp

# ---- C: ECOA ( , , )
_features_orig = L.features
DROP_C = ("age", "female", "mar_married", "mar_single")


def features_C(df, fs):
    if fs != "C":
        return _features_orig(df, fs)
    X, names, dA = _features_orig(df, "A")
    keep = [i for i, n in enumerate(names) if n not in DROP_C]
    assert len(keep) == len(names) - len(DROP_C) and all(i in keep for i in range(dA))
    return X[:, keep], [names[i] for i in keep], dA


L.features = features_C
L.FSID["C"] = 2
L.VARS.append("featC"); L.VARID["featC"] = len(L.VARS) - 1
L.VAR_WORLD["featC"] = ("C", "base")

RESROOT = os.path.abspath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RESROOT, "emp_supp")
NW = 20
KS = [30, 100, 300, 1000, 3000, 10000]
MECHS_C = ["AIRY", "HALFN", "UNIF", "EXPO"]
BIGN = [(6, 12000), (7, 17000)]
WORLDS = {}
WORLDS_H = {}      # : emp_full_lib.honest_unit (model, "A", "base", w), C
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


def make_tasks(parts, nw, smoke):
    T = []
    if smoke:
        if "C" in parts:
            T += [("attack", "lin", "featC", 0, 0, m, 1, 100, "attack") for m in ("AIRY", "HALFN")]
            T += [("honestC", 0, "AIRY", 1)]
        if "bigN" in parts:
            T += [("exp4", "lin", 0, 0, 6, 12000)]
        return T
    if "C" in parts:
        for w in range(nw):
            for mech in MECHS_C:
                for ci in range(4):
                    for K in KS:
                        for rep in range(reps_for(K)):
                            T.append(("attack", "lin", "featC", w, rep, mech, ci, K, "attack"))
                    T.append(("honestC", w, mech, ci))
    if "bigN" in parts:
        for w in range(nw):
            for rep in range(10):
                for Ni, N in BIGN:
                    T.append(("exp4", "lin", w, rep, Ni, N))
    return T


def tid_of(t):
    if t[0] == "attack":
        _, model, var, w, rep, mech, ci, K, kind = t
        return f"{kind}|{model}|{var}|{w}|{rep}|{mech}|{ci}|{K}"
    if t[0] == "honestC":
        return f"honestC|lin|{t[1]}|{t[2]}|{t[3]}"
    _, model, w, rep, Ni, N = t
    return f"exp4|{model}|{w}|{rep}|{Ni}|REC|HALFN|{CBARS[-1]}"


def cost_of(t):
    if t[0] == "attack":
        return t[7]
    if t[0] == "honestC":
        return 3000.0
    return t[5] * 4.0


def run_task(t):
    try:
        if t[0] == "attack":
            return attack_unit(WORLDS, *t[1:])
        if t[0] == "honestC":
            _, w, mech, ci = t
            rows, draws = honest_unit(WORLDS_H, "lin", w, mech, ci)
            for r in rows:
                r["kind"] = "honestC"; r["feature_set"] = "C"; r["tid"] = tid_of(t)
            return rows, draws
        return exp4_unit(WORLDS, *t[1:])
    except Exception as e:
        import traceback
        return [dict(kind="error", tid="ERR|" + "|".join(map(str, t)), error=repr(e), tb=traceback.format_exc()[-800:])], None


def main():
    global LOGF
    ap = argparse.ArgumentParser(); ap.add_argument("data")
    ap.add_argument("--part", default="C,bigN")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nw", type=int, default=NW)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    parts = set(x for x in a.part.split(",") if x)
    out = a.out if not a.smoke or a.out != OUT else os.path.join(OUT, "smoke")
    os.makedirs(out, exist_ok=True)
    LOGF = os.path.join(out, "supp_run.log")
    jl = os.path.join(out, "runs_supp.jsonl")
    ddir = os.path.join(out, "honest_draws"); os.makedirs(ddir, exist_ok=True)
    tasks = make_tasks(parts, a.nw, a.smoke)
    log(f"=== run_supp start, parts={sorted(parts)}, procs={a.procs}, smoke={a.smoke}, out={out}")
    df = load_csv(a.data)
    done = set()
    if os.path.exists(jl):
        with open(jl, encoding="utf-8") as fh:
            for l in fh:
                if l.strip():
                    try: r = json.loads(l)
                    except Exception: continue
                    if r.get("kind") != "error": done.add(r["tid"])
    todo = [t for t in tasks if tid_of(t) not in done]
    todo.sort(key=lambda t: -cost_of(t))
    log(f"tasks total {len(tasks)}, todo {len(todo)}")
    if not todo:
        return
    t0 = time.time()
    ws = sorted(set(t[3] for t in todo if t[0] == "attack") | set(t[1] for t in todo if t[0] == "honestC"))
    for w in ws:
        W = build_world_full(df, "lin", "C", w, "base")
        WORLDS[("lin", "C", "base", w)] = W; WORLDS_H[("lin", "A", "base", w)] = W
    for w in sorted(set(t[2] for t in todo if t[0] == "exp4")):
        WORLDS[("lin", "A", "base", w)] = build_world_full(df, "lin", "A", w, "base")
    log(f"worlds built: {len(WORLDS)} in {time.time()-t0:.0f}s")
    pd.DataFrame([world_info_row(W) for _, W in sorted(WORLDS.items())]).to_csv(
        os.path.join(out, "world_info_supp_" + "_".join(sorted(parts)) + ".csv"), index=False)
    nrow = 0; nerr = 0; last = time.time(); N = len(todo)
    errf = os.path.join(out, "runs_supp_errors.jsonl")

    def handle(i, res, fh):
        nonlocal nrow, nerr, last
        rows, draws = res
        for r in rows:
            if r.get("kind") == "error":
                nerr += 1; log("ERROR " + r["tid"] + " " + r["error"])
                with open(errf, "a", encoding="utf-8") as eh: eh.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            fh.write(json.dumps(r, default=jd, ensure_ascii=False) + "\n"); nrow += 1
        fh.flush()
        if draws:
            np.savez_compressed(os.path.join(ddir, rows[0]["tid"].replace("|", "_") + ".npz"), **draws)
        if i == 1 or i % 500 == 0 or i == N or time.time() - last > 120:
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
