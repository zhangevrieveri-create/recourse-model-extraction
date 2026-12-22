""". 
 : 
 python run_emp.py DATA_CSV --only lin --procs 1 # ( , , , )
 python run_emp.py DATA_CSV --only net,tree --procs 4 # 
 python run_emp.py DATA_CSV --count # 
 python run_emp.py DATA_CSV --smoke --out DIR # : 1 × 1 , K=100, , DIR
 : results/emp/runs_emp.jsonl, tid."""
import os, sys, json, time, argparse
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emp_full_lib import *
import multiprocessing as mp

RESROOT = os.path.abspath(os.path.join(HERE, "..", "results"))
EMPDIR = os.path.join(RESROOT, "emp")
LOGF = None
WORLDS = {}
NW = 20
KS = [30, 100, 300, 1000, 3000, 10000]
KS_NL = [30, 100, 300, 1000, 3000]
NS = [20, 60, 200, 600, 2000, 6000]
ROBUST_VARS = ["featB", "wts", "r60", "r80", "sig0.5", "sig2"]
ROBUST_MECHS = ["AIRY", "HALFN", "GAUSS10"]
ROBUST_CBARS = [0.2, 0.8]
ROBUST_KS = [100, 1000, 3000]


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


def make_tasks(only, nw=NW, smoke=False):
    T = []
    if smoke:
        return smoke_tasks(only)
    for model in ("lin", "net", "tree"):
        if model not in only:
            continue
        Ks = KS if model == "lin" else KS_NL
        for w in range(nw):
            for mech in MECHS:
                for ci in range(4):
                    for K in Ks:
                        for rep in range(reps_for(K)):
                            T.append(("attack", model, "base", w, rep, mech, ci, K, "attack"))
            for mech in MECHS:
                for ci in range(4):
                    T.append(("honest", model, w, mech, ci))
        if model in ("lin", "net"):
            for w in range(nw):
                for rep in range(10):
                    for Ni, N in enumerate(NS):
                        T.append(("exp4", model, w, rep, Ni, N))
    if "lin" in only:
        for var in ROBUST_VARS:
            for w in range(nw):
                for mech in ROBUST_MECHS:
                    for cbar in ROBUST_CBARS:
                        ci = CBARS.index(cbar)
                        for K in ROBUST_KS:
                            for rep in range(10):
                                T.append(("attack", "lin", var, w, rep, mech, ci, K, "robust"))
    return T


def smoke_tasks(only):
    T = []
    for model in ("lin", "net", "tree"):
        if model not in only:
            continue
        for mech in ("AIRY", "HALFN", "GAUSS10"):
            for K in (100,):
                T.append(("attack", model, "base", 0, 0, mech, 1, K, "attack"))
        T.append(("honest", model, 0, "AIRY", 1)); T.append(("honest", model, 0, "HALFN", 1))
        if model in ("lin", "net"):
            T.append(("exp4", model, 0, 0, 2, 200)); T.append(("exp4", model, 0, 0, 4, 2000))
    if "lin" in only:
        for var in ROBUST_VARS:
            T.append(("attack", "lin", var, 0, 0, "AIRY", 1, 100, "robust"))
    return T


def tid_of(t):
    if t[0] == "attack":
        _, model, var, w, rep, mech, ci, K, kind = t
        return f"{kind}|{model}|{var}|{w}|{rep}|{mech}|{ci}|{K}"
    if t[0] == "honest":
        return f"honest|{t[1]}|{t[2]}|{t[3]}|{t[4]}"
    _, model, w, rep, Ni, N = t       # exp4: , tid
    return f"exp4|{model}|{w}|{rep}|{Ni}|REC|HALFN|{CBARS[-1]}"


def nrows(t):
    if t[0] == "attack":
        _, model, var, w, rep, mech, ci, K, kind = t
        if kind == "robust":
            return 1
        return 2 + (1 if (model == "lin" and mech in EDGE) else 0)
    if t[0] == "honest":
        return 1
    return 14


def worlds_needed(tasks):
    keys = set()
    for t in tasks:
        if t[0] == "attack":
            fs, wv = VAR_WORLD[t[2]]; keys.add((t[1], fs, wv, t[3]))
        else:
            keys.add((t[1], "A", "base", t[2]))
    return sorted(keys)


def cost_of(t):
    big = 3.0 if t[1] != "lin" else 1.0
    if t[0] == "attack":
        return t[7] * big
    if t[0] == "honest":
        return 3000.0 * big
    return 800.0 * big


def _build(a):
    key, df = a
    return key, build_world_full(df, key[0], key[1], key[3], key[2])


def build_all(df, keys, procs):
    t0 = time.time()
    nl = [k for k in keys if k[0] != "lin"]
    if procs > 1 and nl:
        ctx = mp.get_context("fork")
        with ctx.Pool(procs) as p:
            for key, W in p.imap_unordered(_build, [(k, df) for k in keys]):
                WORLDS[key] = W
    else:
        for k in keys:
            WORLDS[k] = build_world_full(df, k[0], k[1], k[3], k[2])
    log(f"worlds built: {len(keys)} in {time.time()-t0:.0f}s")


def run_task(t):
    try:
        if t[0] == "attack":
            return attack_unit(WORLDS, *t[1:])
        if t[0] == "honest":
            return honest_unit(WORLDS, *t[1:])
        return exp4_unit(WORLDS, *t[1:])
    except Exception as e:
        import traceback
        return [dict(kind="error", tid="ERR|" + "|".join(map(str, t)), error=repr(e), tb=traceback.format_exc()[-800:])], None


def main():
    global LOGF
    ap = argparse.ArgumentParser(); ap.add_argument("data")
    ap.add_argument("--only", default="lin", help="lin net,tree lin,net,tree")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=EMPDIR)
    ap.add_argument("--nw", type=int, default=NW, help=" ( 20; )")
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    tasks = make_tasks(only, nw=a.nw, smoke=a.smoke)
    if a.count:
        for m in ("lin", "net", "tree"):
            tt = make_tasks({m})
            print(m, "tasks", len(tt), "rows", sum(nrows(t) for t in tt),
                  {k: sum(1 for t in tt if t[0] == k) for k in ("attack", "honest", "exp4")},
                  "robust", sum(1 for t in tt if t[0] == "attack" and t[-1] == "robust"))
        return
    out = a.out; os.makedirs(out, exist_ok=True); os.makedirs(os.path.join(RESROOT, "logs"), exist_ok=True)
    LOGF = os.path.join(RESROOT, "logs", "emp_full.log") if os.path.abspath(out) == EMPDIR else os.path.join(out, "emp_run.log")
    jl = os.path.join(out, "runs_emp.jsonl"); stamp = os.path.join(out, "runs_emp.started" if "lin" in only else "runs_emp_nl.started")   # , progress.py
    ddir = os.path.join(out, "honest_draws"); os.makedirs(ddir, exist_ok=True)
    if not os.path.exists(stamp):
        with open(stamp, "w") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"=== run_emp start, only={sorted(only)}, procs={a.procs}, smoke={a.smoke}, out={out}")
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
    log(f"tasks total {len(tasks)}, todo {len(todo)}, expected rows {sum(nrows(t) for t in todo)}")
    if not todo:
        return
    build_all(df, worlds_needed(todo), a.procs)
    rows_w = [world_info_row(W) for _, W in sorted(WORLDS.items())]
    pd.DataFrame(rows_w).to_csv(os.path.join(out, "world_info_emp_" + "_".join(sorted(only)) + ".csv"), index=False)
    t0 = time.time(); nrow = 0; nerr = 0; last_log = t0
    N = len(todo)
    errf = os.path.join(out, "runs_emp_errors.jsonl")

    def handle(i, res, fh):
        nonlocal nrow, nerr, last_log
        rows, draws = res
        for r in rows:
            if r.get("kind") == "error":
                nerr += 1; log("ERROR " + r["tid"] + " " + r["error"])
                with open(errf, "a", encoding="utf-8") as eh: eh.write(json.dumps(r, ensure_ascii=False) + "\n")
                continue
            fh.write(json.dumps(r, default=jd, ensure_ascii=False) + "\n"); nrow += 1
        fh.flush()
        if draws:
            tid = rows[0]["tid"]
            np.savez_compressed(os.path.join(ddir, tid.replace("|", "_") + ".npz"), **draws)
        if i == 1 or i % 100 == 0 or i == N or time.time() - last_log > 300:
            log(f"tasks {i}/{N}  rows+{nrow}  err {nerr}  {time.time()-t0:.0f}s"); last_log = time.time()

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
