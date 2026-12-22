"""(2026-12-07 ): python summarize_headline.py , . 
1. : K ≥ 1,000 36 × 20 , ; , c̄ = 0.2 . 
 ( ) results/emp/summary/advantage.csv( ); C . 
2. : C , summarize_supp.py( interpolated, extrapolated). 
 results/emp_supp/summary/headline_worlds.csv, headline_cells.csv, equal_protection_cost_all.csv."""
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", "results"))
S = os.path.join(R, "emp_supp", "summary")
CTRL = ["HALFN", "UNIF", "EXPO"]


def load(path, kind):
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for l in fh:
            if '"kind": "%s"' % kind not in l: continue
            try: r = json.loads(l)
            except Exception: continue
            rows[(r["tid"], r.get("attacker"))] = r
    return pd.DataFrame(list(rows.values()))


def per_world(df, label):
    df = df[df.attacker.isin(["KNOW", "LP"])].copy(); df["sd2"] = df.sd_rms ** 2
    WL = df.groupby(["mech", "cbar", "K", "attacker", "world"]).agg(sd2=("sd2", "mean"), reject=("exploit_reject", "mean")).reset_index()
    cell = WL.groupby(["mech", "cbar", "K", "attacker"]).sd2.mean().reset_index()
    best = cell.loc[cell.groupby(["mech", "cbar", "K"]).sd2.idxmin()][["mech", "cbar", "K", "attacker"]]
    wl = WL.merge(best, on=["mech", "cbar", "K", "attacker"])
    idx = {k: v.set_index("world") for k, v in wl.groupby(["mech", "cbar", "K"])}
    out = []
    for (cb, K) in sorted(set((k[1], k[2]) for k in idx)):
        a = idx[("AIRY", cb, K)]
        for c_ in CTRL:
            c = idx[(c_, cb, K)]; w = a.index.intersection(c.index); n = len(w)
            th = lambda ws: np.sqrt(a.loc[ws, "sd2"].mean()) / np.sqrt(c.loc[ws, "sd2"].mean())
            loo = np.array([th(w.drop(x)) for x in w])
            rw = np.sqrt(a.loc[w, "sd2"] / c.loc[w, "sd2"])
            out.append(dict(data=label, cbar=cb, K=int(K), control=c_, err_ratio=th(w), err_ratio_se=float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())),
                            n_worlds=n, worlds_gt1=int((rw > 1).sum()), world_min=float(rw.min()), world_max=float(rw.max())))
    return pd.DataFrame(out)


A = pd.read_csv(os.path.join(R, "emp", "summary", "advantage.csv"))
A = A[(A.feature_set == "A") & (A.model == "lin") & A.control.isin(CTRL)]
A = pd.DataFrame(dict(data="card", cbar=A.cbar, K=A.K, control=A.control, err_ratio=A.err_ratio, err_ratio_se=A.err_ratio_se, n_worlds=A.n_worlds,
                      worlds_gt1=(A.share_worlds_ratio_gt1 * A.n_worlds).round().astype(int), world_min=A.err_ratio_world_lo, world_max=A.err_ratio_world_hi))
Cd = load(os.path.join(R, "emp_supp", "runs_supp.jsonl"), "attack")
Gd = load(os.path.join(R, "emp_german", "runs_german.jsonl"), "attack")
ALL = pd.concat([A, per_world(Cd, "card_blind"), per_world(Gd, "german")], ignore_index=True)
ALL.to_csv(os.path.join(S, "headline_cells.csv"), index=False)
m = ALL[ALL.K >= 1000]
W = m.groupby("data").agg(cells=("K", "size"), cells_ratio_gt1=("err_ratio", lambda x: int((x > 1).sum())), world_cells=("n_worlds", "sum"), world_cells_gt1=("worlds_gt1", "sum"),
                          cells_all_worlds=("worlds_gt1", lambda x: 0)).reset_index()
W["cells_all_worlds"] = [int((m[m.data == d].worlds_gt1 == m[m.data == d].n_worlds).sum()) for d in W.data]
W.to_csv(os.path.join(S, "headline_worlds.csv"), index=False)

# ----
SRC = {"card": (pd.read_csv(os.path.join(R, "emp", "summary", "cell_best.csv")).query("feature_set == 'A' and model == 'lin'"),
                pd.read_csv(os.path.join(R, "emp", "summary", "honest_summary.csv")).query("feature_set == 'A' and model == 'lin'")),
       "card_blind": (pd.read_csv(os.path.join(S, "C_cell_best.csv")), pd.read_csv(os.path.join(S, "C_honest_summary.csv"))),
       "german": (pd.read_csv(os.path.join(R, "emp_german", "summary", "G_cell_best.csv")), pd.read_csv(os.path.join(R, "emp_german", "summary", "G_honest_summary.csv")))}
eq = []
for d, (C0, H0) in SRC.items():
    for K in (1000, 3000, 10000):
        for c0 in (0.1, 0.2, 0.4):
            a = C0[(C0.K == K) & (C0.mech == "AIRY") & (C0.cbar == c0)].err.iloc[0]
            ta = H0[(H0.mech == "AIRY") & (H0.cbar == c0)].extra_all.iloc[0]
            for mch in CTRL:
                gq = C0[(C0.K == K) & (C0.mech == mch)].sort_values("err")
                r = dict(data=d, K=K, cbar_airy=c0, err_airy=a, total_airy=ta, control=mch)
                if gq.err.min() <= a <= gq.err.max():
                    cb = float(np.exp(np.interp(np.log(a), np.log(gq.err.values), np.log(gq.cbar.values))))
                    h = H0[H0.mech == mch].sort_values("cbar")
                    tot = float(np.exp(np.interp(np.log(cb), np.log(h.cbar.values), np.log(h.extra_all.values))))
                    r.update(cbar_needed=cb, cbar_multiple=cb / c0, total_needed=tot, total_multiple=tot / ta)
                eq.append(r)
EQ = pd.DataFrame(eq); EQ.to_csv(os.path.join(S, "equal_protection_cost_all.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(W)
print("\n== , c̄=0.2"); print(ALL[(ALL.K == 3000) & (ALL.cbar == 0.2)].round(3))
print("\n== K ≥ 1000 "); print(m[m.worlds_gt1 < m.n_worlds].round(3))
print("\n== "); print(EQ.round(3).to_string())
