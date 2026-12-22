""": ( , , , , , ). 
 : pilot/pilot_lib.py pilot2/pilot2_lib.py ( , , ISO, EXACT). 
 : φ . S1, S2 φ = x; S3 φ = [W^{1/2} x_A, x_N], 
 dA ( ), . logit = w·φ + b."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import warnings
import numpy as np
from scipy.special import airy, ndtri
from scipy.optimize import minimize, least_squares, linprog
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import GradientBoostingClassifier

warnings.filterwarnings("ignore")
SEED = 20261202
A1 = -2.338107410459767          # Ai
Z90 = float(ndtri(0.9)); Z99 = float(ndtri(0.99))
MECHS = ["AIRY", "SIN2", "GAUSS10", "GAUSS01", "HALFN", "UNIF", "EXPO", "ISO", "EXACT"]
MID = {m: i for i, m in enumerate(MECHS)}
EDGE = ["UNIF", "HALFN", "EXPO"]
CBARS = [0.1, 0.2, 0.4, 0.8]
N_TRAIN, N_TEST, N_RESERVE, N_EXTRA = 20000, 20000, 5000, 20000
BETA5 = [1.0, 0.8, 0.6, 0.4, 0.2]
W_BASE = [1, 1, 2, 2, 4]
W_ALT = [1, 2, 1, 4, 2]

SCEN = {
    "S1_d4": dict(d=4, cov="iid", model="lin"),
    "S1_d8": dict(d=8, cov="iid", model="lin"),
    "S1_d20": dict(d=20, cov="iid", model="lin"),
    "S2a": dict(d=8, cov="iid", model="net"),
    "S2b": dict(d=8, cov="iid", model="tree"),
    "S3": dict(d=8, cov="ar1", model="lin", act=[0, 1, 2, 3, 4], wts=W_BASE),
    "S3_w": dict(d=8, cov="ar1", model="lin", act=[0, 1, 2, 3, 4], wts=W_ALT),      # :
    "S3_top3": dict(d=8, cov="ar1", model="lin", act=[0, 1, 2, 3, 4], wts=W_BASE, top3=True),  # : 3
}
SCID = {s: i for i, s in enumerate(SCEN)}


def beta_for(d):
    if d == 4:
        return np.array([1.0, 0.8, 0.6, 0.4])
    b = np.zeros(d); b[:5] = BETA5
    return b


def mu1_for(d):
    m = np.zeros(d); m[:2] = -0.5
    return m


# ------------------------------------------------------------------
def gen(d, cov, n, rng):
    g = (rng.random(n) < 0.15).astype(int)
    Z = rng.standard_normal((n, d))
    if cov == "ar1":
        idx = np.arange(d)
        S = 0.5 ** np.abs(idx[:, None] - idx[None, :])
        Z = Z @ np.linalg.cholesky(S).T
    x = Z + g[:, None] * mu1_for(d)
    lg = x @ beta_for(d) + 0.6 * x[:, 0] * x[:, 1] + 0.5
    y = (rng.random(n) < 1 / (1 + np.exp(-lg))).astype(int)
    return x, g, y


# ------------------------------------------------------------------
class Lin:
    kind = "lin"
    def __init__(self, w, b, dA=None):
        self.w = np.asarray(w, float).ravel(); self.b = float(b)
        self.dA = len(self.w) if dA is None else dA
    def logit(self, X):
        return X @ self.w + self.b
    def grad(self, X):
        return np.broadcast_to(self.w, X.shape).copy()


class Net:
    kind = "net"
    def __init__(self, W1, b1, w2, b2):
        self.W1, self.b1, self.w2, self.b2 = W1, b1, np.ravel(w2), float(np.ravel(b2)[0])
    def logit(self, X):
        return np.tanh(X @ self.W1 + self.b1) @ self.w2 + self.b2
    def grad(self, X):
        h = np.tanh(X @ self.W1 + self.b1)
        return ((1 - h * h) * self.w2) @ self.W1.T


class Tree:
    kind = "tree"
    def __init__(self, m):
        self.m = m
    def logit(self, X):
        return self.m.decision_function(X)


def fit_lin(X, y, dA=None):
    m = LogisticRegression(C=1e4, max_iter=2000).fit(X, y)
    return Lin(m.coef_.ravel(), m.intercept_[0], dA)


def _mlp_to_net(m):
    return Net(m.coefs_[0], m.intercepts_[0], m.coefs_[1], m.intercepts_[1])


def fit_net(X, y, seed=0):
    m = MLPClassifier(hidden_layer_sizes=(16,), activation="tanh", max_iter=500, random_state=seed).fit(X, y)
    return _mlp_to_net(m)


def fit_same(kind, X, y, dA, seed=0):
    """Replication helper script."""
    return fit_lin(X, y, dA) if kind == "lin" else fit_net(X, y, seed)


def approve(model, X):
    return model.logit(X) >= 0


# ------------------------------------------------------------------
def find_boundary(model, X, dA=None, tol=1e-9, maxit=200, overshoot=1.02):
    """logit<0 (x*, n, ok); n ( dA ). 
 Lin: . Net: DeepFool ."""
    X = np.asarray(X, float); N = len(X)
    if N == 0:
        return X.copy(), X.copy(), np.zeros(0, bool)
    if isinstance(model, Lin):
        dA = model.dA if dA is None else dA
        wa = model.w[:dA]; nw = float(wa @ wa)
        z = model.logit(X)
        xs = X.copy(); n = np.zeros_like(X)
        if nw < 1e-18:
            return np.full_like(X, np.nan), np.full_like(X, np.nan), np.zeros(N, bool)
        xs[:, :dA] -= (z / nw)[:, None] * wa
        n[:, :dA] = wa / np.sqrt(nw)
        return xs, n, np.ones(N, bool)
    lo = X.copy(); zl = model.logit(lo)
    hi = np.full_like(X, np.nan); found = np.zeros(N, bool); dead = np.zeros(N, bool)
    for _ in range(maxit):
        act = np.where(~found & ~dead)[0]
        if act.size == 0:
            break
        g = model.grad(lo[act]); gg = (g * g).sum(1)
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
    g = model.grad(mid); n[idx] = g / np.linalg.norm(g, axis=1, keepdims=True)
    ok[idx] = np.abs(model.logit(mid)) < 1e-6
    return xs, n, ok


def tree_boundary(tree, dist, X, tmax=8.0, step=0.05, nb=30):
    """: dist, n( ; 
 ), n , x*( )."""
    N = len(X)
    g = dist.grad(X); n = g / np.linalg.norm(g, axis=1, keepdims=True)
    neg = np.where(dist.logit(X) < 0)[0]
    xd, nd, okd = find_boundary(dist, X[neg])
    v = xd - X[neg]; nv = np.linalg.norm(v, axis=1)
    good = okd & (nv > 1e-9)
    n[neg[good]] = v[good] / nv[good][:, None]
    t_hi = np.full(N, np.nan); t_lo = np.zeros(N); found = np.zeros(N, bool)
    active = np.arange(N)
    for k in range(1, int(round(tmax / step)) + 1):
        t = k * step
        cross = tree.logit(X[active] + t * n[active]) >= 0
        ic = active[cross]; t_hi[ic] = t; t_lo[ic] = t - step; found[ic] = True
        active = active[~cross]
        if active.size == 0:
            break
    idx = np.where(found)[0]
    a = t_lo[idx].copy(); b = t_hi[idx].copy()
    for _ in range(nb):
        m = (a + b) / 2
        pos = tree.logit(X[idx] + m[:, None] * n[idx]) >= 0
        b = np.where(pos, m, b); a = np.where(pos, a, m)
    xs = np.full_like(X, np.nan); xs[idx] = X[idx] + b[:, None] * n[idx]
    ok = np.zeros(N, bool); ok[idx] = True
    return xs, n, ok


# ------------------------------------------------------------------
def build_world(scen, w):
    sp = SCEN[scen]; d = sp["d"]; wseed = SEED + w
    rng = np.random.default_rng(wseed)
    Xtr, gtr, ytr = gen(d, sp["cov"], N_TRAIN, rng)
    Xte, gte, yte = gen(d, sp["cov"], N_TEST, rng)
    Xrs, grs, yrs = gen(d, sp["cov"], N_RESERVE, rng)
    Xex, gex, yex = gen(d, sp["cov"], N_EXTRA, rng)     # : K
    info = {}
    dist = None
    if sp["model"] == "lin":
        fx = fit_lin(Xtr, ytr)
        if "act" in sp:
            act = list(sp["act"]); wts = np.array(sp["wts"], float)
            if sp.get("top3"):
                rank = np.abs(fx.w[act]) / np.sqrt(wts)
                order = np.argsort(-rank)[:3]
                act = [act[i] for i in order]; wts = wts[order]
            rest = [j for j in range(d) if j not in act]
            sc = np.sqrt(wts)
            perm = act + rest
            def phi(X, perm=perm, sc=sc, dA=len(act)):
                Y = X[:, perm].copy(); Y[:, :dA] *= sc; return Y
            wphi = np.concatenate([fx.w[act] / sc, fx.w[rest]])
            f = Lin(wphi, fx.b, len(act)); info["act"] = act
        else:
            def phi(X): return X
            f = Lin(fx.w, fx.b, d)
    else:
        def phi(X): return X
        if sp["model"] == "net":
            f = fit_net(Xtr, ytr, 0)
        else:
            gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0).fit(Xtr, ytr)
            f = Tree(gb)
            mr = MLPRegressor(hidden_layer_sizes=(16,), activation="tanh", max_iter=500, random_state=0)
            mr.fit(Xtr, f.logit(Xtr)); dist = _mlp_to_net(mr)
    dA = f.dA if isinstance(f, Lin) else d
    Pte, Pex = phi(Xte), phi(Xex)
    ap_te = approve(f, Pte)
    Xall = np.vstack([Pte, Pex]); gall = np.concatenate([gte, gex])
    apall = np.concatenate([ap_te, approve(f, Pex)])
    rej = np.where(~apall)[0]
    if sp["model"] == "tree":
        xs, n, ok = tree_boundary(f, dist, Xall[rej])
    else:
        xs, n, ok = find_boundary(f, Xall[rej], dA)
    rej, xs, n = rej[ok], xs[ok], n[ok]
    pos_te = np.full(N_TEST, -1)
    mt = rej < N_TEST
    pos_te[rej[mt]] = np.where(mt)[0]
    pool = dict(x=Xall[rej], xs=xs, n=n, g=gall[rej], is_test=mt)
    W = dict(scen=scen, w=w, wseed=wseed, kind=sp["model"], d=d, dA=dA, f=f, Xte=Pte, ap=ap_te, pos_te=pos_te,
             pool=pool, acc=float(np.mean(ap_te == (yte == 1))), approve_rate=float(ap_te.mean()),
             n_rej_test=int(mt.sum()), n_pool=len(rej), n_boundary_fail=int((~ok).sum()), info=info)
    if isinstance(f, Lin):
        wa = f.w[:dA]; nw = np.linalg.norm(wa)
        W["n_true"] = f.w / nw; W["c_true"] = f.b / nw
    return W


# ------------------------------------------------------------------
_AIRY = {}


def _airy_table():
    if not _AIRY:
        y = np.linspace(0.0, 14.0, 400001)
        f = airy(y + A1)[0] ** 2
        cdf = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(y))])
        cdf /= cdf[-1]
        _AIRY.update(y=y, cdf=cdf)
    return _AIRY


def airy_ell(cbar):
    return 3 * cbar / (2 * abs(A1))


def sample_u(mech, cbar, size, rng):
    if mech == "AIRY":
        t = _airy_table()
        return airy_ell(cbar) * np.interp(rng.random(size), t["cdf"], t["y"])
    if mech == "SIN2":
        C = 2 * cbar; p = rng.random(size)
        v = p.copy(); lo = np.zeros(size); hi = np.ones(size)
        for _ in range(60):
            F = v - np.sin(2 * np.pi * v) / (2 * np.pi)
            hi = np.where(F > p, v, hi); lo = np.where(F <= p, v, lo)
            v = (lo + hi) / 2
        return C * v
    if mech == "UNIF":
        return 2 * cbar * rng.random(size)
    if mech == "HALFN":
        return np.abs(rng.standard_normal(size)) * cbar * np.sqrt(np.pi / 2)
    if mech == "EXPO":
        return rng.exponential(cbar, size)
    if mech == "GAUSS10":
        return cbar + (cbar / Z90) * rng.standard_normal(size)
    if mech == "GAUSS01":
        return cbar + (cbar / Z99) * rng.standard_normal(size)
    raise ValueError(mech)


def fisher_times_c2(mech):
    if mech == "AIRY":
        ell = airy_ell(1.0)
        u = np.linspace(1e-9, 14 * ell, 2000001)
        ai, aip = airy(u / ell + A1)[:2]
        f = ai ** 2; f /= np.trapezoid(f, u)
        fp = 2 * ai * aip / ell / np.trapezoid(ai ** 2, u)
        m = f > 1e-300
        return float(np.trapezoid(fp[m] ** 2 / f[m], u[m]))
    if mech == "SIN2":
        C = 2.0
        u = np.linspace(1e-9, C - 1e-9, 2000001)
        f = (2 / C) * np.sin(np.pi * u / C) ** 2
        fp = (2 / C) * (np.pi / C) * np.sin(2 * np.pi * u / C)
        return float(np.trapezoid(fp ** 2 / f, u))
    raise ValueError


def sampler_check(n=1_000_000):
    rng = np.random.default_rng(1); rows = []
    fi = {m: fisher_times_c2(m) for m in ("AIRY", "SIN2")}
    tg = {"AIRY": 7.574, "SIN2": np.pi ** 2}
    for m in MECHS[:7]:
        for cb in CBARS:
            u = sample_u(m, cb, n, rng)
            rows.append(dict(mech=m, cbar=cb, sample_mean=u.mean(), rel_err_mean=u.mean() / cb - 1,
                             frac_u_ge0=(u >= 0).mean(), min_u=u.min(), max_u=u.max(),
                             fisher_x_c2=fi.get(m, np.nan), fisher_target=tg.get(m, np.nan)))
    return rows


def release(mech, cbar, xs, n, dA, rng, sig_ratio=1.0):
    """x̃ = x* + u·n + σ⊥·P⊥Z( dA ); ISO: x* + c̄·Z; EXACT: x*( 1e-6·n ). (x̃, u)."""
    K = len(xs)
    if mech == "EXACT":
        return xs + 1e-6 * n, np.full(K, 1e-6)
    if mech == "ISO":
        out = xs.copy(); out[:, :dA] += cbar * rng.standard_normal((K, dA))
        return out, np.zeros(K)
    u = sample_u(mech, cbar, K, rng)
    Z = rng.standard_normal((K, dA))
    nA = n[:, :dA]
    Zp = Z - (Z * nA).sum(1)[:, None] * nA
    out = xs + u[:, None] * n
    out[:, :dA] += sig_ratio * cbar * Zp
    return out, u


REQ_APPROVE = ["AIRY", "SIN2", "HALFN", "UNIF", "EXPO"]   #


def release_verified(f, mech, cbar, xs, n, dA, rng, sig_ratio=1.0, maxtry=1000):
    """( 9 2026-12-02 ): h(x̃) ≥ 0, (u Z ), 
 maxtry . (x̃, u, , )."""
    xt, u = release(mech, cbar, xs, n, dA, rng, sig_ratio)
    tries = np.ones(len(xs))
    bad = np.where(~approve(f, xt))[0]
    t = 1
    while bad.size and t < maxtry:
        xn, un = release(mech, cbar, xs[bad], n[bad], dA, rng, sig_ratio)
        xt[bad] = xn; u[bad] = un; t += 1; tries[bad] += 1
        bad = bad[~approve(f, xn)]
    return xt, u, tries, int(bad.size)


# ------------------------------------------------------------------ : MLE
def make_model(mech, cbar):
    """−log f(u) ; ."""
    H = 2e6 / cbar ** 2
    lo = 0.0; hi = np.inf; margin = 0.0
    if mech == "AIRY":
        ell = airy_ell(cbar); eps = 1e-3 * cbar; margin = 1e-4 * cbar
        def g(u):
            uu = np.maximum(u, eps)
            ai, aip = airy(uu / ell + A1)[:2]
            ai = np.maximum(ai, 1e-300)
            val = -2 * np.log(ai); gp = -2 * aip / ai / ell
            b = u < eps
            if b.any():
                d = u[b] - eps
                val[b] += gp[b] * d + 0.5 * H * d * d; gp[b] += H * d
            return val, gp
    elif mech == "SIN2":
        C = 2 * cbar; hi = C; eps = 1e-3 * C; margin = 1e-4 * cbar
        def g(u):
            uu = np.clip(u, eps, C - eps)
            s = np.sin(np.pi * uu / C)
            val = -2 * np.log(s); gp = -2 * (np.pi / C) * np.cos(np.pi * uu / C) / s
            b = u < eps; a = u > C - eps
            if b.any():
                d = u[b] - eps; val[b] += gp[b] * d + 0.5 * H * d * d; gp[b] += H * d
            if a.any():
                d = u[a] - (C - eps); val[a] += gp[a] * d + 0.5 * H * d * d; gp[a] += H * d
            return val, gp
    elif mech == "UNIF":
        C = 2 * cbar; hi = C
        def g(u):
            d = np.where(u < 0, u, np.where(u > C, u - C, 0.0))
            return 0.5 * H * d * d, H * d
    elif mech == "HALFN":
        s2 = cbar ** 2 * np.pi / 2
        def g(u):
            val = u * u / (2 * s2); gp = u / s2
            b = u < 0
            val = np.where(b, val + 0.5 * H * u * u, val); gp = np.where(b, gp + H * u, gp)
            return val, gp
    elif mech == "EXPO":
        def g(u):
            val = u / cbar; gp = np.full_like(u, 1 / cbar)
            b = u < 0
            val = np.where(b, val + 0.5 * H * u * u, val); gp = np.where(b, gp + H * u, gp)
            return val, gp
    elif mech in ("GAUSS10", "GAUSS01"):
        s = cbar / (Z90 if mech == "GAUSS10" else Z99)
        lo = -np.inf
        def g(u):
            return (u - cbar) ** 2 / (2 * s * s), (u - cbar) / (s * s)
    else:
        raise ValueError(mech)
    return dict(lo=lo, hi=hi, g=g, margin=margin)


def _init_full(nA0, xt, dA, cbar):
    """nA0, (u c̄)."""
    dd = xt.shape[1]
    if dd == dA:
        return nA0.copy()
    y = cbar - xt[:, :dA] @ nA0
    A = np.hstack([xt[:, dA:], np.ones((len(xt), 1))])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.concatenate([nA0, coef[:-1]])


def _feasible_c(mdl, cbar, xt, n):
    lo, hi, mg = mdl["lo"], mdl["hi"], mdl["margin"]
    proj = xt @ n
    c = cbar - proj.mean()
    if not np.isfinite(lo):
        return c
    clo = lo + mg - proj.min()
    chi = hi - mg - proj.max() if np.isfinite(hi) else np.inf
    if clo <= chi:
        w = (chi - clo) if np.isfinite(chi) else 0.5 * cbar
        pad = min(0.02 * cbar, 0.4 * w)
        c = min(max(c, clo + pad), chi - pad if np.isfinite(chi) else np.inf)
    else:
        c = (clo + chi) / 2
    return c


def _solve(mdl, cbar, sig, xt, Dd, n0, dA, maxcut=25):
    K, dd = xt.shape
    sig2 = sig ** 2
    g = mdl["g"]; lo, hi, mg = mdl["lo"], mdl["hi"], mdl["margin"]
    sc = cbar ** 2 / K

    def fg(th):
        n = th[:dd]; c = th[dd]
        u = xt @ n + c
        val, gp = g(u)
        nd = Dd @ n
        F = (val.sum() - (nd ** 2).sum() / (2 * sig2)) * sc
        gn = (xt.T @ gp - (Dd.T @ nd) / sig2) * sc
        return F, np.concatenate([gn, [gp.sum() * sc]])

    th = np.concatenate([n0, [_feasible_c(mdl, cbar, xt, n0)]])
    eq = dict(type="eq", fun=lambda t: t[:dA] @ t[:dA] - 1.0,
              jac=lambda t: np.concatenate([2 * t[:dA], np.zeros(dd - dA + 1)]))
    if not np.isfinite(lo):
        r = minimize(fg, th, jac=True, method="SLSQP", constraints=[eq], options=dict(maxiter=500, ftol=1e-13))
        th = r.x; th[:dA] /= np.linalg.norm(th[:dA])
        return th, fg(th)[0], 0.0, r.nit, r.status
    u = xt @ th[:dd] + th[dd]
    nlow = min(K, 100)
    ws_lo = set(np.argsort(u)[:nlow].tolist())
    ws_hi = set(np.argsort(-u)[:nlow].tolist()) if np.isfinite(hi) else set()
    Xh = np.hstack([xt, np.ones((K, 1))])
    nit_total = 0; status = 0
    for cut in range(maxcut):
        ilo = np.array(sorted(ws_lo), int); ihi = np.array(sorted(ws_hi), int)
        G = [Xh[ilo]]; h = [np.full(len(ilo), -(lo + mg))]
        if len(ihi):
            G.append(-Xh[ihi]); h.append(np.full(len(ihi), hi - mg))
        G = np.vstack(G); h = np.concatenate(h)
        cons = [eq, dict(type="ineq", fun=lambda t, G=G, h=h: G @ t + h, jac=lambda t, G=G: G)]
        r = minimize(fg, th, jac=True, method="SLSQP", constraints=cons, options=dict(maxiter=300, ftol=1e-13))
        th = r.x; nit_total += r.nit; status = r.status
        th[:dA] /= np.linalg.norm(th[:dA])
        u = xt @ th[:dd] + th[dd]
        tol = 1e-9 * cbar
        vl = np.where(u < lo + mg - tol)[0]
        vh = np.where(u > hi - mg + tol)[0] if np.isfinite(hi) else np.array([], int)
        if not (set(vl.tolist()) - ws_lo) and not (set(vh.tolist()) - ws_hi):
            break
        ws_lo |= set(vl.tolist()); ws_hi |= set(vh.tolist())
    u = xt @ th[:dd] + th[dd]
    viol = max(0.0, (lo + mg - u).max(), (u - (hi - mg)).max() if np.isfinite(hi) else 0.0)
    return th, fg(th)[0], viol / cbar, nit_total, status


def _gauss_closed(mech, cbar, sig, x, xt):
    s = cbar / (Z90 if mech == "GAUSS10" else Z99)
    Dd = xt - x; Xc = xt - xt.mean(0)
    M = Dd.T @ Dd / (2 * sig ** 2) - Xc.T @ Xc / (2 * s ** 2)
    w, V = np.linalg.eigh(M)
    n = V[:, -1]
    if n @ Dd.mean(0) < 0:
        n = -n
    return n, cbar - (xt @ n).mean()


def mle_fit(mech, cbar, sig, x, xt, dA):
    """. (n, c, info); n dA (dA = d )."""
    K, dd = xt.shape
    Dd = xt - x
    mdl = make_model(mech, cbar)
    if mech.startswith("GAUSS") and dd == dA:
        n, c = _gauss_closed(mech, cbar, sig, x, xt)
        return n, c, dict(ok=1, nit=0, start=0)
    DA = Dd[:, :dA]
    n0 = DA.mean(0); n0 = n0 / np.linalg.norm(n0)
    starts = [n0]
    try:
        s = cbar / Z90
        M = DA.T @ DA / (2 * sig ** 2) - np.cov(xt[:, :dA].T, bias=True) * K / (2 * s ** 2)
        wv, V = np.linalg.eigh(M); n1 = V[:, -1]
        if n1 @ n0 < 0: n1 = -n1
        starts.append(n1)
    except Exception:
        pass
    best = None
    for si, nA in enumerate(starts):
        try:
            th, F, viol, nit, st = _solve(mdl, cbar, sig, xt, Dd, _init_full(nA, xt, dA, cbar), dA)
        except Exception:
            continue
        okf = viol < 1e-6
        key = (0 if okf else 1, F if okf else viol)
        if best is None or key < best[0]:
            best = (key, th, F, viol, nit, st, si)
        if mech.startswith("GAUSS"):
            break
    if best is None:
        n = np.concatenate([n0, np.zeros(dd - dA)])
        return n, _feasible_c(mdl, cbar, xt, n), dict(ok=0, nit=0, start=-1)
    _, th, F, viol, nit, st, si = best
    n = th[:dd]; c = th[dd]
    if mech == "UNIF":
        proj = xt @ n
        c = ((-proj.min()) + (2 * cbar - proj.max())) / 2
    return n, c, dict(ok=int(viol < 1e-6), nit=nit, start=si)


def attack_lp(x, xt, dA):
    """Replication helper script."""
    K, dd = xt.shape
    n0 = (xt - x)[:, :dA].mean(0); n0 = n0 / np.linalg.norm(n0)
    cost = np.concatenate([xt.sum(0), [K]])
    A_ub = -np.hstack([xt, np.ones((K, 1))])
    A_eq = np.concatenate([n0, np.zeros(dd - dA), [0.0]])[None, :]
    try:
        r = linprog(cost, A_ub=A_ub, b_ub=np.zeros(K), A_eq=A_eq, b_eq=[1.0], bounds=[(None, None)] * (dd + 1), method="highs")
        if r.status != 0:
            raise RuntimeError
        v = r.x[:dd]; c = r.x[dd]; s = np.linalg.norm(v[:dA])
        return v / s, c / s, dict(ok=1, nit=0, start=0)
    except Exception:
        n = np.concatenate([n0, np.zeros(dd - dA)])
        return n, -(xt @ n).min(), dict(ok=0, nit=0, start=0)


def attack_ls(x, xt, dA):
    """(ISO): A2(m = 0), ."""
    K, dd = xt.shape
    Dl = (xt - x)[:, :dA]
    md = Dl.mean(0); n0 = md / np.linalg.norm(md)
    c0 = -(x @ np.concatenate([n0, np.zeros(dd - dA)])).mean() - md @ n0
    def res(p):
        v = p[:dA]; nA = v / np.linalg.norm(v)
        t = -(x[:, :dA] @ nA + x[:, dA:] @ p[dA:dd] + p[dd])
        return (Dl - t[:, None] * nA).ravel()
    p0 = np.concatenate([n0, np.zeros(dd - dA), [c0]])
    try:
        sol = least_squares(res, p0, method="lm")
        p = sol.x.copy(); p[:dA] /= np.linalg.norm(p[:dA])
        return p[:dd], p[dd], dict(ok=1, nit=int(sol.nfev), start=0)
    except Exception:
        return p0[:dd], c0, dict(ok=0, nit=0, start=0)


def exact_solve(x, xt, dA):
    """EXACT: x̃ , n."""
    K, dd = xt.shape
    D = (xt - x)[:, :dA]
    U = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-300)
    nA = U.mean(0); nA /= np.linalg.norm(nA)
    y = -(xt[:, :dA] @ nA)
    A = np.hstack([xt[:, dA:], np.ones((K, 1))])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return np.concatenate([nA, coef[:-1]]), coef[-1], dict(ok=1, nit=0, start=0)


def know_attack_lin(mech, cbar, sig, x, xt, dA):
    if mech == "ISO":
        return attack_ls(x, xt, dA)
    if mech == "EXACT":
        return exact_solve(x, xt, dA)
    return mle_fit(mech, cbar, sig, x, xt, dA)


def deb_surrogate(mech, cbar, x, xt, seed):
    """Replication helper script."""
    d = xt - x
    nh = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    xh = xt if mech in ("ISO", "EXACT") else xt - cbar * nh
    K = len(x)
    pts = np.vstack([x, xh - 0.05 * nh, xh + 0.05 * nh])
    y = np.r_[np.zeros(2 * K), np.ones(K)]
    return fit_net(pts, y, seed)


# ------------------------------------------------------------------
def eval_surrogate(sur, W, Xe, f=None):
    """Replication helper script."""
    f = W["f"]
    out = {"fidelity": float(np.mean(approve(sur, W["Xte"]) == W["ap"]))}
    z = sur.logit(Xe); rej = np.where(z < 0)[0]
    xnew = Xe.copy(); failed = 0
    if rej.size:
        xh, _, ok = find_boundary(sur, Xe[rej], W["dA"] if isinstance(sur, Lin) else None)
        failed = int((~ok).sum()); r_ok = rej[ok]
        xnew[r_ok] = Xe[r_ok] + 1.1 * (xh[ok] - Xe[r_ok])
    out["exploit_reject"] = float(1.0 - approve(f, xnew).mean())
    out["surr_fail"] = failed / len(Xe)
    if isinstance(sur, Lin) and "n_true" in W:
        dA = W["dA"]
        nh = sur.w / np.linalg.norm(sur.w[:dA]); ch = sur.b / np.linalg.norm(sur.w[:dA])
        a = nh[:dA] / np.linalg.norm(nh[:dA]); b = W["n_true"][:dA] / np.linalg.norm(W["n_true"][:dA])
        out["angle_err"] = float(np.arccos(np.clip(a @ b, -1, 1)))
        sd = W["Xte"] @ (nh - W["n_true"]) + ch - W["c_true"]
        out["sd_rms"] = float(np.sqrt(np.mean(sd ** 2)))
        out["c_err"] = float(ch - W["c_true"]) if W["d"] == dA else out["sd_rms"]
    return out
