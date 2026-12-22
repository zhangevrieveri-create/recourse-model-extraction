""": , , , . 
 03_code/sim/lib.py( import, ). S3: dA , ; , 
 . 
 lib : ; (build_world_emp), ."""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "sim")))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from lib import (SEED, MECHS, MID, EDGE, Lin, fit_lin, approve, find_boundary, release, know_attack_lin,
                 attack_lp, fit_same, eval_surrogate)

N_TRAIN, N_POP, N_NEW = 12000, 18000, 1000
APPROVE_RATE = 0.70
FS = {"A": 0, "B": 1}
PAYCOLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLC = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMC = [f"PAY_AMT{i}" for i in range(1, 7)]


def load_csv(path):
    df = pd.read_csv(path, skiprows=[0], header=0)
    df = df.rename(columns={"default payment next month": "Y"})
    return df


def edu_group(e):      # 0 , 1 , 2
    return np.where(e == 1, 0, np.where(e == 2, 1, 2))


def features(df, fs):
    """(X , , dA, ). dA ."""
    L = df["LIMIT_BAL"].to_numpy(float); age = df["AGE"].to_numpy(float)
    female = (df["SEX"].to_numpy() == 2).astype(float)
    eg = edu_group(df["EDUCATION"].to_numpy())
    mar = df["MARRIAGE"].to_numpy()
    edu_d = [(eg == 0).astype(float), (eg == 1).astype(float)]
    mar_d = [(mar == 1).astype(float), (mar == 2).astype(float)]
    PAY = np.clip(df[PAYCOLS].to_numpy(float), 0, None)
    BILL = df[BILLC].to_numpy(float); PA = np.clip(df[PAYAMC].to_numpy(float), 0, None)
    if fs == "A":
        act = [np.clip(BILL[:, 0] / L, 0, 1.5), np.clip(BILL.mean(1) / L, 0, 1.5),
               np.log1p(PA[:, 0]), np.log1p(PA.mean(1)),
               np.clip(PA.sum(1) / np.maximum(BILL.sum(1), 1.0), 0, 2.0), (PAY >= 1).sum(1).astype(float)]
        an = ["util_last", "util_avg6", "log_pay_last", "log_pay_avg6", "pay_bill_ratio", "n_delinq_months"]
        non = [np.log(L), age, female] + edu_d + mar_d + [PAY.max(1)]
        nn = ["log_limit", "age", "female", "edu_grad", "edu_univ", "mar_married", "mar_single", "max_delinq"]
    else:
        sl = lambda a: np.sign(a) * np.log1p(np.abs(a))
        act = [sl(BILL[:, i]) for i in range(6)] + [sl(PA[:, i]) for i in range(6)]
        an = [f"slog_bill{i+1}" for i in range(6)] + [f"slog_pay{i+1}" for i in range(6)]
        non = [L, age, female] + edu_d + mar_d + [PAY[:, i] for i in range(6)]
        nn = ["limit", "age", "female", "edu_grad", "edu_univ", "mar_married", "mar_single"] + [f"pay_status{i}" for i in range(6)]
    X = np.column_stack(act + non)
    return X, an + nn, len(act)


def build_world_emp(df, fs, w, rate=APPROVE_RATE):
    wseed = SEED + w
    rng = np.random.default_rng(wseed)
    perm = rng.permutation(len(df))
    itr, ipop = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_POP]
    X, names, dA = features(df, fs)
    y = (df["Y"].to_numpy() == 0).astype(int)        # 1 =
    mu, sd = X[itr].mean(0), X[itr].std(0); sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    f0 = fit_lin(Z[itr], y[itr], dA)
    Zp = Z[ipop]; yp = y[ipop]
    lg = f0.logit(Zp)
    thr = float(np.quantile(lg, 1 - rate, method="lower"))
    f = Lin(f0.w, f0.b - thr, dA)
    ap = approve(f, Zp)
    d = Z.shape[1]
    #
    sub = df.iloc[ipop]
    sex = (sub["SEX"].to_numpy() == 2).astype(int)          # 1 =
    age = sub["AGE"].to_numpy(); old = (age >= np.median(age)).astype(int)
    eg = edu_group(sub["EDUCATION"].to_numpy())
    rej = np.where(~ap)[0]
    xs, n, ok = find_boundary(f, Zp[rej], dA)
    assert ok.all()
    rng2 = np.random.default_rng([wseed, 11])
    pr = rng2.permutation(len(rej))
    new_idx, pool_idx = pr[:N_NEW], pr[N_NEW:]
    grp = dict(sex=sex[rej], old=old[rej], edu=eg[rej])
    W = dict(fs=fs, w=w, wseed=wseed, kind="lin", d=d, dA=dA, f=f, Xte=Zp, ap=ap, names=names,
             allrej=dict(x=Zp[rej], xs=xs, n=n, **grp),
             pool=dict(x=Zp[rej][pool_idx], xs=xs[pool_idx], n=n[pool_idx]),
             new=dict(x=Zp[rej][new_idx]),
             n_pool=len(pool_idx), n_rej=len(rej), approve_rate=float(ap.mean()), threshold_shift=thr,
             acc_05=float(((f0.logit(Zp) >= 0) == (yp == 1)).mean()), acc_thr=float((ap == (yp == 1)).mean()),
             auc=float(roc_auc_score(yp, lg)), train_acc_05=float(((f0.logit(Z[itr]) >= 0) == (y[itr] == 1)).mean()),
             base_notdefault=float(yp.mean()), dist=np.linalg.norm(xs - Zp[rej], axis=1))
    nw = np.linalg.norm(f.w[:dA]); W["n_true"] = f.w / nw; W["c_true"] = f.b / nw
    return W


def rep_seed(w, rep):
    return (SEED + w) * 1000 + rep


def attack_unit(WORLDS, fs, w, rep, mech, ci, K, cbars=(0.2, 0.8)):
    W = WORLDS[(fs, w)]; P = W["pool"]; dA = W["dA"]; cbar = cbars[ci]
    rs = rep_seed(w, rep)
    rng = np.random.default_rng([rs, FS[fs], MID[mech], ci, K])
    npool = len(P["x"])
    sel = rng.choice(npool, K, replace=K > npool)
    x, xs, n = P["x"][sel], P["xs"][sel], P["n"][sel]
    xt, u = release(mech, cbar, xs, n, dA, rng)
    Xe = W["new"]["x"]
    base = dict(kind="attack", feature_set=fs, world=w, rep=rep, world_seed=W["wseed"], rep_seed=rs, mech=mech, cbar=cbar,
                K=K, n_pool=npool, with_replacement=bool(K > npool), tid=f"attack|{fs}|{w}|{rep}|{mech}|{ci}|{K}")
    atts = ["KNOW", "SUR"] + (["LP"] if mech in EDGE else [])
    import time
    rows = []
    for att in atts:
        t0 = time.time(); extra = {}
        if att == "KNOW":
            nn, c, info = know_attack_lin(mech, cbar, cbar, x, xt, dA)
            sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=info["nit"])
        elif att == "LP":
            nn, c, info = attack_lp(x, xt, dA)
            sur = Lin(nn, c, dA); extra = dict(fit_ok=info["ok"], fit_nit=0)
        else:
            Xa = np.vstack([x, xt]); ya = np.r_[np.zeros(K), np.ones(K)]
            sur = fit_same("lin", Xa, ya, dA, rs % 100000)
        m = eval_surrogate(sur, W, Xe)
        rows.append(dict(base, attacker=att, **m, **extra, u_mean=float(u.mean()), seconds=time.time() - t0))
    return rows


def honest_unit(WORLDS, fs, w, mech, ci, cbars=(0.2, 0.8), R=20, B=1000):
    W = WORLDS[(fs, w)]; A = W["allrej"]; dA = W["dA"]; f = W["f"]; cbar = cbars[ci]
    x, xs, n = A["x"], A["xs"], A["n"]; N = len(x)
    rng = np.random.default_rng([SEED + w, 7, FS[fs], MID[mech], ci])
    dist = np.linalg.norm(xs - x, axis=1)
    val = np.zeros(N); cost = np.zeros(N)
    for _ in range(R):
        xt, u = release(mech, cbar, xs, n, dA, rng)
        val += approve(f, xt); cost += np.linalg.norm(xt - x, axis=1)
    val /= R; cost /= R; extra = cost - dist
    row = dict(kind="honest", feature_set=fs, world=w, rep=0, mech=mech, cbar=cbar, n_rej=N, mean_dist=float(dist.mean()),
               tid=f"honest|{fs}|{w}|{mech}|{ci}", extra_all=float(extra.mean()), valid_all=float(val.mean()),
               extra_over_cbar=float(extra.mean() / cbar), extra_over_median_t=float(extra.mean() / np.median(dist)))
    q = np.quantile(dist, [0.2, 0.4, 0.6, 0.8]); b = np.searchsorted(q, dist, side="right")
    for k in range(5):
        mk = b == k
        row[f"q{k+1}_extra"] = float(extra[mk].mean()); row[f"q{k+1}_dist"] = float(dist[mk].mean()); row[f"q{k+1}_valid"] = float(val[mk].mean())
    brng = np.random.default_rng([SEED + w, 8, FS[fs], MID[mech], ci])
    draws = {}
    def boot(ix):  # B , (B,)
        return ix[brng.integers(0, len(ix), (B, len(ix)))]
    comps = [("sex", "female_minus_male", 1, 0, A["sex"]), ("age", "older_minus_younger", 1, 0, A["old"]),
             ("edu_grad", "graduate_minus_university", 0, 1, A["edu"]), ("edu_hs", "highschool_other_minus_university", 2, 1, A["edu"])]
    for name, _, g1, g0, lab in comps:
        i1, i0 = np.where(lab == g1)[0], np.where(lab == g0)[0]
        b1, b0 = boot(i1), boot(i0)
        for metric, arr in (("extra", extra), ("valid", val)):
            row[f"{metric}_{name}_g1"] = float(arr[i1].mean()); row[f"{metric}_{name}_g0"] = float(arr[i0].mean())
            diff = arr[i1].mean() - arr[i0].mean()
            bd = arr[b1].mean(1) - arr[b0].mean(1)
            row[f"{metric}_{name}_diff"] = float(diff)
            row[f"{metric}_{name}_lo"], row[f"{metric}_{name}_hi"] = [float(v) for v in np.percentile(bd, [2.5, 97.5])]
            row[f"{metric}_{name}_n1"], row[f"{metric}_{name}_n0"] = int(len(i1)), int(len(i0))
            draws[f"{row['tid']}|{metric}_{name}"] = bd
    return [row], draws
