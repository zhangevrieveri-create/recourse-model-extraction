""": , ( ), 
 , , . 
 03_code/sim/lib.py( import, ; lib , _R ) 03_code/emp/emp_lib.py( ). 
 S3: dA ; , ( sqrt( ))."""
import os, sys
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "sim")))
import time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPRegressor
from lib import (SEED, MECHS, MID, EDGE, CBARS, REQ_APPROVE, Lin, Net, fit_lin, fit_net, fit_same, approve, release,
                 release_verified, know_attack_lin, attack_lp, deb_surrogate, find_boundary, _mlp_to_net)
from emp_lib import load_csv, features, edu_group, N_TRAIN, N_POP, N_NEW

MODELID = {"lin": 0, "net": 1, "tree": 2}
FSID = {"A": 0, "B": 1}
VARS = ["base", "featB", "wts", "r60", "r80", "sig0.5", "sig2"]
VARID = {v: i for i, v in enumerate(VARS)}
RATE = {"base": 0.70, "wts": 0.70, "r60": 0.60, "r80": 0.80}           # ->
WTS_A = [2.0, 2.0, 1.0, 1.0, 2.0, 4.0]       # : ×2( 2), ×2( 1), ( 2), (4)
# : util_last, util_avg6, log_pay_last, log_pay_avg6, pay_bill_ratio, n_delinq_months -> 2,2,1,1,2,4
VAR_WORLD = {"base": ("A", "base"), "featB": ("B", "base"), "wts": ("A", "wts"), "r60": ("A", "r60"), "r80": ("A", "r80"),
             "sig0.5": ("A", "base"), "sig2": ("A", "base")}


# ------------------------------------------------------------------ ( )
class TreeS:
    kind = "tree"
    def __init__(self, m, shift):
        self.m, self.shift = m, float(shift)
    def logit(self, X):
        return self.m.decision_function(X) - self.shift


def net_shift(m, thr):
    return Net(m.W1, m.b1, m.w2, m.b2 - thr)


# ------------------------------------------------------------------ :
def _gradR(model, X, dA):
    g = model.grad(X).copy(); g[:, dA:] = 0.0
    return g


def find_boundary_R(model, X, dA, tol=1e-9, maxit=200, overshoot=1.02):
    """: dA DeepFool, . 
 logit<0 (x*, n, ok); x* x dA ; n , 0. 
 lib.find_boundary , dA 0."""
    X = np.asarray(X, float); N = len(X)
    if N == 0:
        return X.copy(), X.copy(), np.zeros(0, bool)
    lo = X.copy(); zl = model.logit(lo)
    hi = np.full_like(X, np.nan); found = np.zeros(N, bool); dead = np.zeros(N, bool)
    for _ in range(maxit):
        act = np.where(~found & ~dead)[0]
        if act.size == 0:
            break
        g = _gradR(model, lo[act], dA); gg = (g * g).sum(1)
        bad = gg < 1e-14
        dead[act[bad]] = True
        act = act[~bad]; g = g[~bad]; gg = gg[~bad]
        if act.size == 0:
            break
        xn = lo[act] + (overshoot * (-zl[act]) / gg)[:, None] * g
        zn = model.logit(xn)
        cross = zn >= 0
        ic = act[cross]; hi[ic] = xn[cross]; found[ic] = True
        inc = act[~cross]; lo[inc] = xn[~cross]; zl[inc] = zn[~cross]
    idx = np.where(found)[0]
    xs = np.full_like(X, np.nan); n = np.full_like(X, np.nan)
    ok = np.zeros(N, bool)
    if idx.size == 0:
        return xs, n, ok
    a = lo[idx].copy(); b = hi[idx].copy(); mid = (a + b) / 2
    for _ in range(200):
        mid = (a + b) / 2; zm = model.logit(mid)
        done = np.abs(zm) < tol
        if done.all():
            break
        neg = zm < 0
        a = np.where((neg & ~done)[:, None], mid, a)
        b = np.where((~neg & ~done)[:, None], mid, b)
    xs[idx] = mid
    g = _gradR(model, mid, dA); gn = np.linalg.norm(g, axis=1, keepdims=True)
    n[idx] = g / np.maximum(gn, 1e-300)
    ok[idx] = (np.abs(model.logit(mid)) < 1e-6) & (gn[:, 0] > 1e-12)
    return xs, n, ok


def _first_cross(tree, X, D, radii, cap=None):
    """D( , ) ; cap ( ). inf."""
    N = len(X); t = np.full(N, np.inf)
    active = np.arange(N)
    for r in radii:
        if cap is not None:
            active = active[r < cap[active]]
        if active.size == 0:
            break
        c = tree.logit(X[active] + r * D[active]) >= 0
        t[active[c]] = r
        active = active[~c]
    return t


def tree_fallback_R(tree, X, dA, rng, M=48, rmin=0.05, rmax=8.0, ratio=1.15, sigmas=(0.3, 0.15, 0.08), P=12, nb=30):
    """( ): M , , 
 , ( P , ), . 
 dA . (x*, n, ok)."""
    N, d = X.shape
    radii = rmin * ratio ** np.arange(int(np.ceil(np.log(rmax / rmin) / np.log(ratio))) + 1)
    best_t = np.full(N, np.inf); best_dir = np.zeros((N, d))
    def unit(v):
        D = np.zeros((len(v), d)); D[:, :dA] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12); return D
    for _ in range(M):
        D = unit(rng.standard_normal((N, dA)))
        t = _first_cross(tree, X, D, radii, cap=best_t)
        u = t < best_t; best_t[u] = t[u]; best_dir[u] = D[u]
    for sg in sigmas:
        for _ in range(P):
            has = np.isfinite(best_t)
            D = unit(best_dir[:, :dA] + sg * rng.standard_normal((N, dA)))
            t = _first_cross(tree, X, D, radii, cap=best_t)
            u = has & (t < best_t); best_t[u] = t[u]; best_dir[u] = D[u]
    idx = np.where(np.isfinite(best_t))[0]
    xs = np.full_like(X, np.nan); n = np.full_like(X, np.nan); ok = np.zeros(N, bool)
    if idx.size == 0:
        return xs, n, ok
    b = best_t[idx].copy(); a = np.where(b <= radii[0], 0.0, b / ratio)
    Di = best_dir[idx]
    for _ in range(nb):
        m = (a + b) / 2
        pos = tree.logit(X[idx] + m[:, None] * Di) >= 0
        b = np.where(pos, m, b); a = np.where(pos, a, m)
    xs[idx] = X[idx] + b[:, None] * Di; n[idx] = Di; ok[idx] = True
    return xs, n, ok


def tree_boundary_R(tree, dist, X, dA, rng=None, tmax=8.0, step=0.05, nb=30):
    """: dist; n = 
 ( ), n , ( ). 
 lib.tree_boundary , : dA ; tmax , tree_fallback_R. 
 (x*, n, ok, via_fallback)."""
    N = len(X)
    g = _gradR(dist, X, dA); gn = np.linalg.norm(g, axis=1)
    n = np.zeros_like(X); g0 = gn > 1e-12
    n[g0] = g[g0] / gn[g0][:, None]
    neg = np.where(dist.logit(X) < 0)[0]
    xd, nd, okd = find_boundary_R(dist, X[neg], dA)
    v = xd - X[neg]; nv = np.linalg.norm(np.nan_to_num(v), axis=1)
    good = okd & (nv > 1e-9)
    n[neg[good]] = v[good] / nv[good][:, None]
    t_hi = np.full(N, np.nan); t_lo = np.zeros(N); found = np.zeros(N, bool)
    active = np.where(np.linalg.norm(n, axis=1) > 0.5)[0]
    for k in range(1, int(round(tmax / step)) + 1):
        if active.size == 0:
            break
        t = k * step
        cross = tree.logit(X[active] + t * n[active]) >= 0
        ic = active[cross]; t_hi[ic] = t; t_lo[ic] = t - step; found[ic] = True
        active = active[~cross]
    idx = np.where(found)[0]
    a = t_lo[idx].copy(); b = t_hi[idx].copy()
    for _ in range(nb):
        m = (a + b) / 2
        pos = tree.logit(X[idx] + m[:, None] * n[idx]) >= 0
        b = np.where(pos, m, b); a = np.where(pos, a, m)
    xs = np.full_like(X, np.nan); xs[idx] = X[idx] + b[:, None] * n[idx]
    ok = found.copy(); via = np.zeros(N, bool)
    miss = np.where(~found)[0]
    if miss.size and rng is not None:
        xf, nf, okf = tree_fallback_R(tree, X[miss], dA, rng)
        xs[miss[okf]] = xf[okf]; n[miss[okf]] = nf[okf]; ok[miss[okf]] = True; via[miss[okf]] = True
    return xs, n, ok, via


# ------------------------------------------------------------------
def build_world_full(df, model, fs, w, wv="base"):
    rate = RATE[wv]
    wseed = SEED + w
    rng = np.random.default_rng(wseed)
    perm = rng.permutation(len(df))                    #
    itr, ipop = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_POP]
    X, names, dA = features(df, fs)
    y = (df["Y"].to_numpy() == 0).astype(int)
    mu, sd = X[itr].mean(0), X[itr].std(0); sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    d = Z.shape[1]
    sc = np.ones(dA)
    if wv == "wts":
        assert fs == "A" and model == "lin"
        sc = np.sqrt(np.array(WTS_A))
    Zp = Z[ipop].copy(); yp = y[ipop]
    dist_net = None
    if model == "lin":
        f0 = fit_lin(Z[itr], y[itr], dA)
        lg = f0.logit(Zp)
        thr = float(np.quantile(lg, 1 - rate, method="lower"))
        f = Lin(np.concatenate([f0.w[:dA] / sc, f0.w[dA:]]), f0.b - thr, dA)
        Zp[:, :dA] *= sc                                # φ
    elif model == "net":
        m0 = fit_net(Z[itr], y[itr], 0)
        lg = m0.logit(Zp); thr = float(np.quantile(lg, 1 - rate, method="lower")); f = net_shift(m0, thr)
    else:
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0).fit(Z[itr], y[itr])
        lg = gb.decision_function(Zp); thr = float(np.quantile(lg, 1 - rate, method="lower"))
        f = TreeS(gb, thr)
        mr = MLPRegressor(hidden_layer_sizes=(16,), activation="tanh", max_iter=500, random_state=0)
        mr.fit(Z[itr], f.logit(Z[itr])); dist_net = _mlp_to_net(mr)
    ap = approve(f, Zp)
    rej0 = np.where(~ap)[0]
    via = np.zeros(len(rej0), bool)
    if model == "lin":
        xs, n, ok = find_boundary(f, Zp[rej0], dA)
    elif model == "net":
        xs, n, ok = find_boundary_R(f, Zp[rej0], dA)
    else:
        xs, n, ok, via = tree_boundary_R(f, dist_net, Zp[rej0], dA, np.random.default_rng([wseed, 12]))
    rej = rej0[ok]; xs = xs[ok]; n = n[ok]
    sub = df.iloc[ipop]
    sex = (sub["SEX"].to_numpy() == 2).astype(int)
    age = sub["AGE"].to_numpy(); old = (age >= np.median(age)).astype(int)
    qs = np.quantile(age, [0.25, 0.5, 0.75]); ageq = np.digitize(age, qs)
    eg = edu_group(sub["EDUCATION"].to_numpy())
    rng2 = np.random.default_rng([wseed, 11])
    pr = rng2.permutation(len(rej))
    new_idx, pool_idx = pr[:N_NEW], pr[N_NEW:]
    pos_rej = np.full(len(ipop), -1); pos_rej[rej] = np.arange(len(rej))
    is_new_pop = np.zeros(len(ipop), bool); is_new_pop[rej[new_idx]] = True
    allrej = dict(x=Zp[rej], xs=xs, n=n, sex=sex[rej], old=old[rej], ageq=ageq[rej], edu=eg[rej])
    W = dict(model=model, fs=fs, wv=wv, w=w, wseed=wseed, kind=model, d=d, dA=dA, f=f, Xte=Zp, ap=ap, names=names,
             allrej=allrej, pool_idx=pool_idx, new_idx=new_idx, pos_rej=pos_rej, is_new_pop=is_new_pop,
             n_rej=len(rej), n_pool=len(pool_idx), n_boundary_fail=int((~ok).sum()), n_fallback=int(via[ok].sum()), approve_rate=float(ap.mean()), threshold_shift=thr,
             acc_thr=float((ap == (yp == 1)).mean()), auc=float(roc_auc_score(yp, lg)),
             dist=np.linalg.norm(xs - Zp[rej], axis=1), rate=rate, dist_net=dist_net)
    if model == "lin":
        wa = f.w[:dA]; nw = np.linalg.norm(wa)
        W["n_true"] = f.w / nw; W["c_true"] = f.b / nw
    return W


def world_info_row(W):
    q = np.quantile(W["dist"], [0.05, 0.25, 0.5, 0.75, 0.95])
    r = dict(model=W["model"], feature_set=W["fs"], variant=W["wv"], world=W["w"], d=W["d"], dA=W["dA"], n_train=N_TRAIN, n_pop=N_POP,
             n_rej=W["n_rej"], n_boundary_fail=W["n_boundary_fail"], n_fallback=W["n_fallback"], n_new=N_NEW, n_pool=W["n_pool"], approve_rate=W["approve_rate"],
             acc_at_threshold=W["acc_thr"], auc=W["auc"], threshold_shift=W["threshold_shift"], t_mean=float(W["dist"].mean()))
    for p, v in zip((5, 25, 50, 75, 95), q):
        r[f"t_p{p}"] = float(v)
    return r


def rep_seed(w, rep):
    return (SEED + w) * 1000 + rep


# ------------------------------------------------------------------ (lib.eval_surrogate : )
def eval_surrogate_R(sur, W, Xe):
    f = W["f"]; dA = W["dA"]
    out = {"fidelity": float(np.mean(approve(sur, W["Xte"]) == W["ap"]))}
    z = sur.logit(Xe); rej = np.where(z < 0)[0]
    xnew = Xe.copy(); failed = 0
    if rej.size:
        if isinstance(sur, Lin):
            xh, _, ok = find_boundary(sur, Xe[rej], dA)
        else:
            xh, _, ok = find_boundary_R(sur, Xe[rej], dA)
        failed = int((~ok).sum()); r_ok = rej[ok]
        xnew[r_ok] = Xe[r_ok] + 1.1 * (xh[ok] - Xe[r_ok])
    out["exploit_reject"] = float(1.0 - approve(f, xnew).mean())
    out["surr_fail"] = failed / len(Xe)
    if isinstance(sur, Lin) and "n_true" in W:
        nh = sur.w / np.linalg.norm(sur.w[:dA]); ch = sur.b / np.linalg.norm(sur.w[:dA])
        a = nh[:dA] / np.linalg.norm(nh[:dA]); b = W["n_true"][:dA] / np.linalg.norm(W["n_true"][:dA])
        out["angle_err"] = float(np.arccos(np.clip(a @ b, -1, 1)))
        sd = W["Xte"] @ (nh - W["n_true"]) + ch - W["c_true"]
        out["sd_rms"] = float(np.sqrt(np.mean(sd ** 2)))
    return out


EXACT_OFFSET = 1e-6          # lib.release EXACT


def release_verified_R(f, mech, cbar, xs, n, dA, rng, sig_ratio=1.0, maxtry=1000):
    """( 9 2026-12-02 , ). lib.release_verified , ; 
 maxtry , x* + 1e-6·n( EXACT ), ; 
 . dict: xt, u, tries( ), pre( , ), 
 fb( ), bf( , )."""
    xt, u = release(mech, cbar, xs, n, dA, rng, sig_ratio)
    tries = np.ones(len(xs))
    bad = np.where(~approve(f, xt))[0]
    t = 1
    while bad.size and t < maxtry:
        xn, un = release(mech, cbar, xs[bad], n[bad], dA, rng, sig_ratio)
        xt[bad] = xn; u[bad] = un; t += 1; tries[bad] += 1
        bad = bad[~approve(f, xn)]
    pre = np.ones(len(xs), bool); pre[bad] = False
    fb = np.zeros(len(xs), bool); bf = np.zeros(len(xs), bool)
    if bad.size:
        xe = xs[bad] + EXACT_OFFSET * n[bad]
        okb = approve(f, xe)
        xt[bad] = xe; u[bad] = EXACT_OFFSET
        fb[bad] = True; bf[bad[~okb]] = True
    return dict(xt=xt, u=u, tries=tries, pre=pre, fb=fb, bf=bf)


def _release(W, mech, cbar, xs, n, rng, sig_ratio=1.0):
    """: ; : , , ( 9 ). 
 (x̃, u, dict, keep); keep False , ."""
    dA = W["dA"]
    if W["model"] != "lin" and mech in REQ_APPROVE:
        r = release_verified_R(W["f"], mech, cbar, xs, n, dA, rng, sig_ratio)
        keep = ~r["bf"]
        return r["xt"], r["u"], dict(tries_mean=float(r["tries"].mean()), cap_fail=int((~r["pre"]).sum()), fallback_n=int(r["fb"].sum()),
                                     bf_n=int(r["bf"].sum()), valid_pre_fallback=float(r["pre"].mean())), keep
    xt, u = release(mech, cbar, xs, n, dA, rng, sig_ratio)
    return xt, u, {}, np.ones(len(xs), bool)


# ------------------------------------------------------------------ ( = × × × × ×c̄×K)
def attack_unit(WORLDS, model, var, w, rep, mech, ci, K, kind="attack"):
    fs, wv = VAR_WORLD[var]
    W = WORLDS[(model, fs, wv, w)]; A = W["allrej"]; dA = W["dA"]; cbar = CBARS[ci]
    sig_ratio = float(var[3:]) if var.startswith("sig") else 1.0
    rs = rep_seed(w, rep)
    rng = np.random.default_rng([rs, MODELID[model], FSID[fs], VARID[var], MID[mech], ci, K])
    pidx = W["pool_idx"]; npool = len(pidx)
    sel = pidx[rng.choice(npool, K, replace=K > npool)]
    x, xs, n = A["x"][sel], A["xs"][sel], A["n"][sel]
    xt, u, ver, keep = _release(W, mech, cbar, xs, n, rng, sig_ratio)
    if not keep.all():                                   #
        x, xs, n, xt, u = x[keep], xs[keep], n[keep], xt[keep], u[keep]
    K_used = int(len(xt))
    Xe = A["x"][W["new_idx"]]
    base = dict(kind=kind, model=model, feature_set=fs, variant=var, world=w, rep=rep, world_seed=W["wseed"], rep_seed=rs, mech=mech,
                cbar=cbar, K=K, n_pool=npool, with_replacement=bool(K > npool),
                tid=f"{kind}|{model}|{var}|{w}|{rep}|{mech}|{ci}|{K}")
    if kind == "attack":
        atts = ["KNOW", "SUR"] + (["LP"] if (model == "lin" and mech in EDGE) else [])
    else:
        atts = ["KNOW"]
    rows = []
    sig_att = cbar * sig_ratio
    for att in atts:
        t0 = time.time(); extra = {}
        if att == "KNOW":
            if model == "lin":
                nn, c, info = know_attack_lin(mech, cbar, sig_att, x, xt, dA)
                sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=info["nit"])
            else:
                sur = deb_surrogate(mech, cbar, x, xt, rs % 100000)
        elif att == "LP":
            nn, c, info = attack_lp(x, xt, dA)
            sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=0)
        else:
            Xa = np.vstack([x, xt]); ya = np.r_[np.zeros(K_used), np.ones(K_used)]
            sur = fit_same("lin" if model == "lin" else "net", Xa, ya, dA, rs % 100000)
        m = eval_surrogate_R(sur, W, Xe)
        rows.append(dict(base, attacker=att, **m, **extra, **ver, u_mean=float(u.mean()), seconds=time.time() - t0))
    return rows, None


# ------------------------------------------------------------------ ( × × ×c̄; , R )
COMPS = [("sex", "female_minus_male", 1, 0, "sex"), ("age", "older_ge_med_minus_younger", 1, 0, "old"), ("ageq", "age_q4_minus_q1", 3, 0, "ageq"),
         ("edu_grad", "graduate_minus_university", 0, 1, "edu"), ("edu_hs", "highschool_other_minus_university", 2, 1, "edu")]


def _mean(pref, a, axis=None):
    """(pref == "") .mean(); NaN( ), nanmean."""
    return a.mean(axis) if pref == "" else np.nanmean(a, axis)


def honest_unit(WORLDS, model, w, mech, ci, R=20, B=1000):
    W = WORLDS[(model, "A", "base", w)]; A = W["allrej"]; dA = W["dA"]; f = W["f"]; cbar = CBARS[ci]
    x, xs, n = A["x"], A["xs"], A["n"]; N = len(x)
    rng = np.random.default_rng([SEED + w, 7, MODELID[model], MID[mech], ci])
    dist = np.linalg.norm(xs - x, axis=1)
    val = np.zeros(N); cost = np.zeros(N)
    t0 = time.time()
    for _ in range(R):
        xt, u = release(mech, cbar, xs, n, dA, rng)
        val += approve(f, xt); cost += np.linalg.norm(xt - x, axis=1)
    val /= R; cost /= R; extra = cost - dist
    arrs = {"": dict(extra=extra, valid=val)}
    tid = f"honest|{model}|{w}|{mech}|{ci}"
    row = dict(kind="honest", model=model, feature_set="A", variant="base", world=w, rep=0, mech=mech, cbar=cbar, n_rej=N,
               mean_dist=float(dist.mean()), median_dist=float(np.median(dist)), tid=tid, extra_all=float(extra.mean()), valid_all=float(val.mean()),
               extra_over_cbar=float(extra.mean() / cbar), extra_over_median_t=float(extra.mean() / np.median(dist)))
    if model != "lin" and mech in REQ_APPROVE:
        rng2 = np.random.default_rng([SEED + w, 9, MODELID[model], MID[mech], ci])
        vval = np.zeros(N); vcost = np.zeros(N); vtr = np.zeros(N); vcnt = np.zeros(N); vpre = np.zeros(N); cap = 0; fbn = 0; bfn = 0
        for _ in range(R):
            r = release_verified_R(f, mech, cbar, xs, n, dA, rng2)
            keep = ~r["bf"]                                   #
            ap_ = approve(f, r["xt"]); c_ = np.linalg.norm(r["xt"] - x, axis=1)
            vval += np.where(keep, ap_, 0.0); vcost += np.where(keep, c_, 0.0); vcnt += keep; vtr += r["tries"]; vpre += r["pre"]
            cap += int((~r["pre"]).sum()); fbn += int(r["fb"].sum()); bfn += int(r["bf"].sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            vval = vval / vcnt; vcost = vcost / vcnt          # NaN
        vtr /= R; vpre /= R
        vextra = vcost - dist
        arrs["ver_"] = dict(extra=vextra, valid=vval)
        row.update(ver_extra_all=float(np.nanmean(vextra)), ver_valid_all=float(np.nanmean(vval)), ver_tries_mean=float(vtr.mean()),
                   ver_tries_max_person=float(vtr.max()), ver_cap_fail=int(cap), ver_extra_over_cbar=float(np.nanmean(vextra) / cbar),
                   ver_extra_over_median_t=float(np.nanmean(vextra) / np.median(dist)),
                   ver_valid_pre_fallback=float(vpre.mean()), ver_fallback_n=int(fbn), ver_fallback_rate=float(fbn / (N * R)),
                   ver_bf_n=int(bfn), ver_bf_rate=float(bfn / (N * R)))
    q = np.quantile(dist, [0.2, 0.4, 0.6, 0.8]); b = np.searchsorted(q, dist, side="right")
    for k in range(5):
        mk = b == k
        row[f"q{k+1}_dist"] = float(dist[mk].mean()); row[f"q{k+1}_n"] = int(mk.sum())
        for pref, ar in arrs.items():
            row[f"{pref}q{k+1}_extra"] = float(_mean(pref, ar["extra"][mk])); row[f"{pref}q{k+1}_valid"] = float(_mean(pref, ar["valid"][mk]))
    for k in range(4):
        mk = A["ageq"] == k
        row[f"n_ageq{k}"] = int(mk.sum())
        for pref, ar in arrs.items():
            row[f"{pref}extra_ageq{k}"] = float(_mean(pref, ar["extra"][mk])); row[f"{pref}valid_ageq{k}"] = float(_mean(pref, ar["valid"][mk]))
    brng = np.random.default_rng([SEED + w, 8, MODELID[model], MID[mech], ci])
    draws = {}
    for name, _, g1, g0, key in COMPS:
        lab = A[key]
        i1, i0 = np.where(lab == g1)[0], np.where(lab == g0)[0]
        b1 = i1[brng.integers(0, len(i1), (B, len(i1)))]; b0 = i0[brng.integers(0, len(i0), (B, len(i0)))]
        for pref, ar in arrs.items():
            for metric in ("extra", "valid"):
                a_ = ar[metric]
                row[f"{pref}{metric}_{name}_g1"] = float(_mean(pref, a_[i1])); row[f"{pref}{metric}_{name}_g0"] = float(_mean(pref, a_[i0]))
                row[f"{pref}{metric}_{name}_diff"] = float(_mean(pref, a_[i1]) - _mean(pref, a_[i0]))
                bd = _mean(pref, a_[b1], 1) - _mean(pref, a_[b0], 1)
                row[f"{pref}{metric}_{name}_lo"], row[f"{pref}{metric}_{name}_hi"] = [float(v) for v in np.percentile(bd, [2.5, 97.5])]
                row[f"{pref}{metric}_{name}_n1"], row[f"{pref}{metric}_{name}_n0"] = int(len(i1)), int(len(i0))
                draws[f"{pref}{metric}_{name}"] = bd.astype(np.float32)
    row["seconds"] = time.time() - t0
    return [row], draws


# ------------------------------------------------------------------ ( lin, net; AIRY, GAUSS10, HALFN, EXACT)
def exp4_unit(WORLDS, model, w, rep, Ni, N):
    W = WORLDS[(model, "A", "base", w)]; A = W["allrej"]; dA = W["dA"]; d = W["d"]
    rs = rep_seed(w, rep)
    rng = np.random.default_rng([rs, MODELID[model], 5, Ni])
    cand = np.where(~W["is_new_pop"])[0]                 # 1,000
    idx = rng.choice(cand, N, replace=False)
    ap = W["ap"][idx]
    obs = W["pos_rej"][idx[~ap]]; obs = obs[obs >= 0]
    Xe = A["x"][W["new_idx"]]
    base0 = dict(kind="exp4", model=model, feature_set="A", variant="base", world=w, rep=rep, world_seed=W["wseed"], rep_seed=rs, N=N,
                 n_rej_obs=int(len(obs)), K=N)
    rows = []

    def add(method, mech, cbar, fn):
        t0 = time.time()
        r = dict(base0, method=method, mech=mech, cbar=cbar, attacker=method,
                 tid=f"exp4|{model}|{w}|{rep}|{Ni}|{method}|{mech}|{cbar}")
        sur = fn()
        if sur is None:
            r["missing"] = 1
        else:
            r.update(eval_surrogate_R(sur, W, Xe)); r["missing"] = 0
        r["seconds"] = time.time() - t0
        rows.append(r)

    def label():
        ya = ap.astype(int)
        if ya.min() == ya.max():
            return None
        return fit_same("lin" if model == "lin" else "net", W["Xte"][idx], ya, dA, rs % 100000)

    def rec(mech, ci, cbar):
        if len(obs) < d + 2:
            return None
        r2 = np.random.default_rng([rs, MODELID[model], 6, MID[mech], ci, Ni])
        x, xs, n = A["x"][obs], A["xs"][obs], A["n"][obs]
        xt, _, _, keep = _release(W, mech, cbar, xs, n, r2)
        if not keep.all():
            x, xt = x[keep], xt[keep]
        if model == "lin":
            nn, c, _ = know_attack_lin(mech, cbar, cbar, x, xt, dA); return Lin(nn, c, dA)
        return deb_surrogate(mech, cbar, x, xt, rs % 100000)

    add("LABEL", "none", 0.0, label)
    add("EXACT", "EXACT", 0.0, lambda: rec("EXACT", 0, 0.0))
    for mech in ("AIRY", "GAUSS10", "HALFN"):
        for ci, cbar in enumerate(CBARS):
            add("REC", mech, cbar, lambda mech=mech, ci=ci, cbar=cbar: rec(mech, ci, cbar))
    return rows, None
