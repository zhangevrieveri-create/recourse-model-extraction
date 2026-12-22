""". 
 : 
 python run_sim.py --small # : + (2 × 5 , K∈{100,1000}, N∈{200,2000})
 python run_sim.py --full # : 
 python run_sim.py --check # 
 python run_sim.py --probe # K=3000, 10000 ( )
 : jsonl, tid, tid."""
import os, sys, time, json, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing as mp
import numpy as np, pandas as pd
from lib import *

HERE = os.path.dirname(os.path.abspath(__file__))
RESROOT = os.path.abspath(os.path.join(HERE, "..", "results"))
LOGDIR = os.path.join(RESROOT, "logs")
WORLDS = {}
MAIN_SCEN = ["S1_d4", "S1_d8", "S1_d20", "S2a", "S2b", "S3"]
ROBUST_MECHS = ["AIRY", "HALFN", "GAUSS10"]
ROBUST_CBARS = [0.2, 0.8]
EXP4_SCEN = ["S1_d8", "S2a"]
LOGF = None


def log(msg):
    s = time.strftime("%H:%M:%S ") + msg
    print(s, flush=True)
    if LOGF:
        with open(LOGF, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")


def rep_seed(w, rep):
    return (SEED + w) * 1000 + rep


def jd(o):
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(type(o))


def parse_variant(v):
    sig_ratio, cb_ratio = 1.0, 1.0
    if v.startswith("sig"): sig_ratio = float(v[3:])
    if v.startswith("cb"): cb_ratio = float(v[2:])
    return sig_ratio, cb_ratio


# ------------------------------------------------------------------ ( = × × ×c̄×K)
def attack_unit(scen, w, rep, mech, ci, Ki, K, variant="base", kind="attack"):
    W = WORLDS[(scen, w)]; P = W["pool"]; dA = W["dA"]
    cbar = CBARS[ci]
    sig_ratio, cb_ratio = parse_variant(variant)
    rs = rep_seed(w, rep)
    rng = np.random.default_rng([rs, SCID[scen], MID[mech], ci, Ki])
    perm = rng.permutation(len(P["x"]))
    assert len(perm) >= K + 2000, (scen, w, len(perm), K)
    ex, sel = perm[:2000], perm[2000:2000 + K]
    x, xs, n = P["x"][sel], P["xs"][sel], P["n"][sel]
    ver = {}
    if W["kind"] != "lin" and mech in REQ_APPROVE:   # S2a, S2b; S1, S3
        xt, u, tr, nc = release_verified(W["f"], mech, cbar, xs, n, dA, rng, sig_ratio)
        ver = dict(tries_mean=float(tr.mean()), cap_fail=nc)
    else:
        xt, u = release(mech, cbar, xs, n, dA, rng, sig_ratio)
    Xe = P["x"][ex]
    cb_att = cbar * cb_ratio
    sig_att = cb_att * (sig_ratio if variant.startswith("sig") else 1.0)
    base = dict(kind=kind, scenario=scen, cell=f"{mech}|c{cbar}|K{K}", world=w, rep=rep, world_seed=W["wseed"], rep_seed=rs,
                mech=mech, cbar=cbar, K=K, variant=variant,
                tid=f"{kind}|{scen}|{w}|{rep}|{mech}|{ci}|{K}|{variant}")
    rows = []
    atts = ["KNOW"]
    if variant == "base" and kind in ("attack", "check"):
        atts.append("SUR")
        if W["kind"] == "lin" and mech in EDGE:
            atts.append("LP")
    for att in atts:
        t0 = time.time(); extra = {}
        if att == "KNOW":
            if W["kind"] == "lin":
                nn, c, info = know_attack_lin(mech, cb_att, sig_att, x, xt, dA)
                sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=info["nit"])
            else:
                sur = deb_surrogate(mech, cb_att, x, xt, rs % 100000)
        elif att == "LP":
            nn, c, info = attack_lp(x, xt, dA)
            sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=0)
        else:
            Xa = np.vstack([x, xt]); ya = np.r_[np.zeros(K), np.ones(K)]
            sur = fit_same(W["kind"], Xa, ya, dA, rs % 100000)
        m = eval_surrogate(sur, W, Xe)
        rows.append(dict(base, attacker=att, **m, **extra, **ver, seconds=time.time() - t0))
    return rows


# ------------------------------------------------------------------ ( )
def honest_unit(scen, w, mech, ci):
    W = WORLDS[(scen, w)]; P = W["pool"]; dA = W["dA"]; f = W["f"]; cbar = CBARS[ci]
    m = P["is_test"]
    x, xs, n, g = P["x"][m], P["xs"][m], P["n"][m], P["g"][m]
    N = len(x); R = 20
    rng = np.random.default_rng([SEED + w, 7, SCID[scen], MID[mech], ci])
    dist = np.linalg.norm(xs - x, axis=1)
    val = np.zeros(N); cost = np.zeros(N)
    t0 = time.time()
    for _ in range(R):
        xt, u = release(mech, cbar, xs, n, dA, rng)
        val += approve(f, xt); cost += np.linalg.norm(xt - x, axis=1)
    val /= R; cost /= R
    extra = cost - dist
    i0, i1 = np.where(g == 0)[0], np.where(g == 1)[0]
    row = dict(kind="honest", scenario=scen, cell=f"{mech}|c{cbar}", world=w, rep=0, world_seed=SEED + w, rep_seed=-1,
               mech=mech, cbar=cbar, n_pool=N, n_g0=len(i0), n_g1=len(i1), mean_dist=float(dist.mean()),
               tid=f"honest|{scen}|{w}|{mech}|{ci}")
    brng = np.random.default_rng([SEED + w, 8, SCID[scen], MID[mech], ci])
    B = 1000
    b0 = brng.integers(0, len(i0), (B, len(i0))); b1 = brng.integers(0, len(i1), (B, len(i1)))
    for name, arr in (("valid", val), ("extra", extra)):
        a0, a1 = arr[i0], arr[i1]
        row[f"{name}_all"], row[f"{name}_g0"], row[f"{name}_g1"] = arr.mean(), a0.mean(), a1.mean()
        row[f"{name}_diff"] = a1.mean() - a0.mean()
        bd = a1[b1].mean(1) - a0[b0].mean(1)
        row[f"{name}_diff_lo"], row[f"{name}_diff_hi"] = np.percentile(bd, [2.5, 97.5])
    row["extra_over_cbar"] = row["extra_all"] / cbar
    if W["kind"] != "lin" and mech in REQ_APPROVE:   # ( 9 ): ver_*
        rng2 = np.random.default_rng([SEED + w, 9, SCID[scen], MID[mech], ci])
        vval = np.zeros(N); vcost = np.zeros(N); vtr = np.zeros(N); cap = 0
        for _ in range(R):
            xt, u, tr, nc = release_verified(f, mech, cbar, xs, n, dA, rng2)
            vval += approve(f, xt); vcost += np.linalg.norm(xt - x, axis=1); vtr += tr; cap += nc
        vval /= R; vcost /= R; vtr /= R
        vextra = vcost - dist
        row["ver_cap_fail"] = int(cap); row["ver_tries_mean"] = float(vtr.mean()); row["ver_tries_max_person"] = float(vtr.max())
        for name, arr in (("valid", vval), ("extra", vextra)):
            a0, a1 = arr[i0], arr[i1]
            row[f"ver_{name}_all"], row[f"ver_{name}_g0"], row[f"ver_{name}_g1"] = arr.mean(), a0.mean(), a1.mean()
            row[f"ver_{name}_diff"] = a1.mean() - a0.mean()
            bd = a1[b1].mean(1) - a0[b0].mean(1)
            row[f"ver_{name}_diff_lo"], row[f"ver_{name}_diff_hi"] = np.percentile(bd, [2.5, 97.5])
        row["ver_extra_over_cbar"] = row["ver_extra_all"] / cbar
        qq = np.quantile(dist, [0.2, 0.4, 0.6, 0.8]); bb = np.searchsorted(qq, dist, side="right")
        for k in range(5):
            mk = bb == k
            row[f"ver_q{k+1}_extra"] = vextra[mk].mean(); row[f"ver_q{k+1}_valid"] = vval[mk].mean()
    q = np.quantile(dist, [0.2, 0.4, 0.6, 0.8]); b = np.searchsorted(q, dist, side="right")
    for k in range(5):
        mk = b == k
        row[f"q{k+1}_extra"] = extra[mk].mean(); row[f"q{k+1}_dist"] = dist[mk].mean()
        row[f"q{k+1}_n"] = int(mk.sum()); row[f"q{k+1}_valid"] = val[mk].mean()
    row["seconds"] = time.time() - t0
    return [row]


# ------------------------------------------------------------------
def exp4_unit(scen, w, rep, Ni, N):
    W = WORLDS[(scen, w)]; P = W["pool"]; dA = W["dA"]
    rs = rep_seed(w, rep)
    rng = np.random.default_rng([rs, SCID[scen], 5, Ni])
    idx = rng.choice(N_TEST, N, replace=False)
    ap = W["ap"][idx]
    obs = W["pos_te"][idx[~ap]]; obs = obs[obs >= 0]
    free = np.setdiff1d(np.arange(len(P["x"])), obs)
    ex = rng.choice(free, 2000, replace=False); Xe = P["x"][ex]
    base0 = dict(kind="exp4", scenario=scen, world=w, rep=rep, world_seed=W["wseed"], rep_seed=rs, N=N, n_rej_obs=int(len(obs)), K=N, variant="base")
    rows = []

    def add(method, mech, cbar, fn):
        t0 = time.time()
        cell = f"{method}|{mech}|c{cbar}|N{N}"
        r = dict(base0, method=method, mech=mech, cbar=cbar, cell=cell, attacker=method,
                 tid=f"exp4|{scen}|{w}|{rep}|{Ni}|{method}|{mech}|{cbar}")
        sur = fn()
        if sur is None:
            r["missing"] = 1
        else:
            r.update(eval_surrogate(sur, W, Xe)); r["missing"] = 0
        r["seconds"] = time.time() - t0
        rows.append(r)

    def label():
        ya = ap.astype(int)
        if ya.min() == ya.max(): return None
        return fit_same(W["kind"], W["Xte"][idx], ya, dA, rs % 100000)

    def rec(mech, ci, cbar):
        if len(obs) < W["d"] + 2: return None
        r2 = np.random.default_rng([rs, SCID[scen], 6, MID[mech], ci, Ni])
        x, xs, n = P["x"][obs], P["xs"][obs], P["n"][obs]
        if W["kind"] != "lin" and mech in REQ_APPROVE:
            xt, _, _, _ = release_verified(W["f"], mech, cbar, xs, n, dA, r2)
        else:
            xt, _ = release(mech, cbar, xs, n, dA, r2)
        if W["kind"] == "lin":
            nn, c, _ = know_attack_lin(mech, cbar, cbar, x, xt, dA); return Lin(nn, c, dA)
        return deb_surrogate(mech, cbar, x, xt, rs % 100000)

    add("LABEL", "none", 0.0, label)
    add("EXACT", "EXACT", 0.0, lambda: rec("EXACT", 0, 0.0))
    for mech in ("AIRY", "GAUSS10", "HALFN"):
        for ci, cbar in enumerate(CBARS):
            add("REC", mech, cbar, lambda mech=mech, ci=ci, cbar=cbar: rec(mech, ci, cbar))
    return rows


def run_task(t):
    try:
        if t[0] == "attack": return attack_unit(*t[1:])
        if t[0] == "robust": return attack_unit(*t[1:], kind="robust")
        if t[0] == "honest": return honest_unit(*t[1:])
        if t[0] == "exp4": return exp4_unit(*t[1:])
    except Exception as e:
        import traceback
        return [dict(kind="error", tid="ERR|" + "|".join(map(str, t)), error=repr(e), tb=traceback.format_exc()[-600:])]


def tid_of(t):
    if t[0] == "attack": _, scen, w, rep, mech, ci, Ki, K = t[:8]; return f"attack|{scen}|{w}|{rep}|{mech}|{ci}|{K}|base"
    if t[0] == "robust": _, scen, w, rep, mech, ci, Ki, K, v = t[:9]; return f"robust|{scen}|{w}|{rep}|{mech}|{ci}|{K}|{v}"
    if t[0] == "honest": return f"honest|{t[1]}|{t[2]}|{t[3]}|{t[4]}"
    if t[0] == "exp4": return None  # exp4 , done_exp4


# ------------------------------------------------------------------
def make_config(mode):
    if mode == "small":
        return dict(worlds=list(range(2)), reps=lambda s: 5, Ks=[100, 1000], Ns=[200, 2000], rKs=[100, 1000])
    return dict(worlds=list(range(20)), reps=lambda s: 50 if s.startswith("S1") else 10,
                Ks=[10, 30, 100, 300, 1000, 3000, 10000], Ns=[20, 60, 200, 600, 2000, 6000], rKs=[100, 1000, 3000])


def make_tasks(cfg, mode):
    T = []
    Ks = cfg["Ks"]
    for scen in MAIN_SCEN:
        R = cfg["reps"](scen)
        for w in cfg["worlds"]:
            for mech in MECHS:
                for ci in range(4):
                    for Ki, K in enumerate(Ks):
                        if scen.startswith("S2") and K == 10000:   # 9 : S2 K=10000
                            continue
                        reps = R // 2 if (mode == "full" and K == 10000) else R
                        for rep in range(reps):
                            T.append(("attack", scen, w, rep, mech, ci, Ki, K))
            for mech in MECHS:
                for ci in range(4):
                    T.append(("honest", scen, w, mech, ci))
    # : S1_d8 ; S3
    rv = [("S1_d8", v) for v in ("sig0.5", "sig2", "cb0.8", "cb1.2")] + [("S3_w", "alt"), ("S3_top3", "alt")]
    for scen, v in rv:
        R = cfg["reps"](scen)
        for w in cfg["worlds"]:
            for mech in ROBUST_MECHS:
                for cbar in ROBUST_CBARS:
                    ci = CBARS.index(cbar)
                    for K in cfg["rKs"]:
                        Ki = Ks.index(K)
                        for rep in range(R):
                            T.append(("robust", scen, w, rep, mech, ci, Ki, K, v))
    for scen in EXP4_SCEN:
        R = cfg["reps"](scen)
        for w in cfg["worlds"]:
            for rep in range(R):
                for Ni, N in enumerate(cfg["Ns"]):
                    T.append(("exp4", scen, w, rep, Ni, N))
    return T


def cost_of(t):
    big = 3.0 if t[1].startswith(("S2",)) else 1.0
    if t[0] in ("attack", "robust"): return t[7] * big
    if t[0] == "honest": return 3000.0
    return 800.0 * big


def worlds_needed(cfg, extra_scen=("S3_w", "S3_top3")):
    return [(s, w) for s in MAIN_SCEN + list(extra_scen) for w in cfg["worlds"]]


def _build(args):
    return args, build_world(*args)


def build_all(keys, procs):
    t0 = time.time()
    ctx = mp.get_context("fork")
    order = sorted(keys, key=lambda k: -(3 if k[0] in ("S2a", "S2b") else 1))
    with ctx.Pool(procs) as p:
        for key, W in p.imap_unordered(_build, order):
            WORLDS[key] = W
    log(f"worlds built: {len(keys)} in {time.time()-t0:.0f}s")


def world_info_csv(out, name="world_info.csv"):
    rows = []
    for (s, w), W in sorted(WORLDS.items()):
        rows.append(dict(scenario=s, world=w, world_seed=W["wseed"], kind=W["kind"], d=W["d"], dA=W["dA"], acc_test=W["acc"],
                         approve_rate=W["approve_rate"], n_rej_test=W["n_rej_test"], n_pool=W["n_pool"],
                         n_boundary_fail=W["n_boundary_fail"], act=str(W["info"].get("act", ""))))
    pd.DataFrame(rows).to_csv(os.path.join(out, name), index=False)


# ------------------------------------------------------------------
def _eq_task(a):
    mech, ci, Ki, K, reps = a
    rows = []
    for rep in reps:
        for r in attack_unit("S1_d8", 0, rep, mech, ci, Ki, K, "base", "check"):
            rows.append(dict(mech=mech, K=K, rep=rep, attacker=r["attacker"], c_err=r["c_err"], fidelity=r["fidelity"]))
    return rows


def equivalence(procs, out, reps=200):
    key = ("S1_d8", 0)
    if key not in WORLDS:
        WORLDS[key] = build_world(*key)
    ctx = mp.get_context("fork")
    tasks = []
    for mech in ("AIRY", "HALFN", "GAUSS10"):
        for Ki, K in ((0, 100), (1, 1000)):
            for s in range(0, reps, 10):
                tasks.append((mech, 1, Ki, K, list(range(s, s + 10))))
    with ctx.Pool(procs) as p:
        rows = sum(p.map(_eq_task, tasks, chunksize=1), [])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "equivalence_raw.csv"), index=False)
    pil = pd.read_csv(os.path.join(RESROOT, "pilot2", "attack_best.csv"))
    res = []
    for mech in ("AIRY", "HALFN", "GAUSS10"):
        for K in (100, 1000):
            d = df[(df.mech == mech) & (df.K == K)]
            by = {a: float(np.sqrt((g.c_err ** 2).mean())) for a, g in d.groupby("attacker")}
            best_att = min(by, key=by.get)
            pr = pil[(pil.world == 0) & (pil.mech == mech) & (pil.cbar == 0.2) & (pil.K == K)].iloc[0]
            res.append(dict(mech=mech, cbar=0.2, K=K, n_reps=int(len(d[d.attacker == "KNOW"])), rmse_c_sim=by[best_att],
                            sim_attacker="MLE" if best_att == "KNOW" else best_att, rmse_c_sim_KNOW=by["KNOW"], rmse_c_sim_LP=by.get("LP", np.nan),
                            rmse_c_pilot2=float(pr.rmse_c), pilot2_attacker=pr.best_attacker, n_reps_pilot2=int(pr.n_reps),
                            rel_diff=by[best_att] / float(pr.rmse_c) - 1,
                            ratio_sim=by[best_att] * np.sqrt(K) / 0.2, ratio_pilot2=float(pr.rmse_c) * np.sqrt(K) / 0.2))
    r = pd.DataFrame(res); r.to_csv(os.path.join(out, "equivalence.csv"), index=False)
    log("equivalence:\n" + r.to_string())
    return r


# ------------------------------------------------------------------
def _probe_task(a):
    scen, mech, K, Ki = a
    t0 = time.time()
    rows = attack_unit(scen, 0, 900, mech, 1, Ki, K, "base", "check")
    return [dict(scenario=s["scenario"], mech=mech, K=K, attacker=s["attacker"], seconds=s["seconds"]) for s in rows]


def probe(procs, out):
    cfg = make_config("full")
    keys = [(s, 0) for s in MAIN_SCEN]
    build_all(keys, procs)
    ctx = mp.get_context("fork")
    tasks = [(s, m, K, cfg["Ks"].index(K)) for s in MAIN_SCEN for m in ("AIRY", "HALFN", "GAUSS10", "SIN2", "ISO") for K in (3000, 10000)]
    tasks.sort(key=lambda t: -t[2])
    with ctx.Pool(min(procs, 8)) as p:   # 8 ,
        rows = sum(p.map(_probe_task, tasks, chunksize=1), [])
    pd.DataFrame(rows).to_csv(os.path.join(out, "timing_probe.csv"), index=False)
    log("probe done")


# ------------------------------------------------------------------
def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--probe", action="store_true")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--only", default="", help=" ( , S1_d4,S1_d8,S3,S3_w,S3_top3); ")
    ap.add_argument("--tag", default="", help=" , v2 results/sim/small_v2/")
    a = ap.parse_args()
    mode = "full" if a.full else "small"
    tag = ("_" + a.tag) if a.tag else ""
    out = os.path.join(RESROOT, "sim", "small" + tag) if mode == "small" else os.path.join(RESROOT, "sim")
    os.makedirs(out, exist_ok=True); os.makedirs(LOGDIR, exist_ok=True)
    LOGF = os.path.join(LOGDIR, f"sim_{mode}{tag}.log")
    if a.check:
        LOGF = os.path.join(LOGDIR, "sim_small.log")
        out = os.path.join(RESROOT, "sim", "small"); equivalence(a.procs, out); return
    if a.probe:
        LOGF = os.path.join(LOGDIR, "sim_small.log")
        probe(a.procs, os.path.join(RESROOT, "sim", "small")); return
    if not (a.small or a.full):
        ap.error(" --small --full")
    cfg = make_config(mode)
    suffix = "small" if mode == "small" else "full"
    jsonl = os.path.join(out, f"runs_{suffix}.jsonl")
    stamp = os.path.join(out, f"runs_{suffix}.started")
    if not os.path.exists(stamp):
        with open(stamp, "w") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"=== run_sim {mode} start, procs={a.procs}, only={a.only or ' '}")
    only = set(x for x in a.only.split(",") if x)
    wn = worlds_needed(cfg)
    if only: wn = [k for k in wn if k[0] in only]
    build_all(wn, a.procs)
    world_info_csv(out, "world_info_" + "_".join(sorted(only)) + ".csv" if only and mode == "full" else "world_info.csv")
    if mode == "small" and not only:
        pd.DataFrame(sampler_check()).to_csv(os.path.join(out, "sampler_check.csv"), index=False)
        if not os.path.exists(os.path.join(out, "equivalence.csv")):
            equivalence(a.procs, out)
    #
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as fh:
            for l in fh:
                if l.strip() and (not only or any(f'"scenario": "{s}"' in l[:400] for s in only)):
                    r = json.loads(l)
                    if r.get("kind") != "error": done.add(r["tid"])
    tasks = make_tasks(cfg, mode)
    if only: tasks = [t for t in tasks if t[1] in only]
    todo = []
    for t in tasks:
        if t[0] == "exp4":
            _, scen, w, rep, Ni, N = t
            if f"exp4|{scen}|{w}|{rep}|{Ni}|LABEL|none|0.0" in done and f"exp4|{scen}|{w}|{rep}|{Ni}|REC|HALFN|0.8" in done:
                continue
        elif tid_of(t) in done:
            continue
        todo.append(t)
    todo.sort(key=lambda t: -cost_of(t))
    log(f"tasks total {len(tasks)}, todo {len(todo)}, rows done {len(done)}")
    ctx = mp.get_context("fork"); t0 = time.time(); nrows = 0; nerr = 0
    with ctx.Pool(a.procs) as p, open(jsonl, "a", encoding="utf-8") as fh:
        for i, rows in enumerate(p.imap_unordered(run_task, todo, chunksize=2), 1):
            for r in rows:
                if r.get("kind") == "error":
                    nerr += 1; log("ERROR " + r["tid"] + " " + r["error"])
                    continue
                fh.write(json.dumps(r, default=jd, ensure_ascii=False) + "\n"); nrows += 1
            fh.flush()
            if i % 200 == 0 or i == len(todo):
                log(f"tasks {i}/{len(todo)}  rows+{nrows}  err {nerr}  {time.time()-t0:.0f}s")
    log(f"=== done {mode}: rows written {nrows}, errors {nerr}, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
