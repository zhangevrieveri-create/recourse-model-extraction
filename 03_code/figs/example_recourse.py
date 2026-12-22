""": ( , , 0) , . 
 emp , . results/emp/example/example_recourse.json. 
 : python figs/example_recourse.py data/uci350/derived/default_of_credit_card_clients.csv"""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "emp")); sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import numpy as np
from emp_lib import load_csv, features, N_TRAIN, N_POP
from emp_full_lib import build_world_full
from lib import SEED, approve

df = load_csv(sys.argv[1])
W = build_world_full(df, "lin", "A", 0)
X, names, dA = features(df, "A")
rng = np.random.default_rng(SEED + 0); perm = rng.permutation(len(df))
itr, ipop = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_POP]
mu, sd = X[itr].mean(0), X[itr].std(0); sd[sd < 1e-12] = 1.0
R = W["allrej"]; z, zs, dist = R["x"], R["xs"], W["dist"]
assert np.allclose((z * sd + mu), X[ipop][W["pos_rej"] >= 0][np.argsort(W["pos_rej"][W["pos_rej"] >= 0])], atol=1e-8)
raw = lambda Z: Z * sd + mu
f = W["f"]
# ;
chk = approve(f, zs + 1e-6 * R["n"]).mean()
med = float(np.median(dist))
# , 0.5 , ( , )
cand = np.where((raw(z)[:, 0] > 0.5) & (raw(z)[:, 5] >= 1))[0]
i = int(cand[np.argmin(np.abs(dist[cand] - med))])
a, b = raw(z[i:i + 1])[0], raw(zs[i:i + 1])[0]
out = dict(world=0, model="lin", feature_set="A", n_rejected=int(len(dist)), median_dist=med, chosen_index=i, chosen_dist=float(dist[i]),
           approve_check_after_tiny_step=float(chk), names=names, dA=int(dA),
           applicant={k: float(v) for k, v in zip(names, a)}, recourse={k: float(v) for k, v in zip(names, b)},
           applicant_pay_last_NTD=float(np.expm1(a[2])), recourse_pay_last_NTD=float(np.expm1(b[2])),
           applicant_pay_avg6_NTD=float(np.expm1(a[3])), recourse_pay_avg6_NTD=float(np.expm1(b[3])),
           normal_actionable=[float(v) for v in R["n"][i][:dA]], n_nonzero_beyond_dA=int(np.count_nonzero(np.abs(R["n"][i][dA:]) > 1e-12)))
json.dump(out, open(os.path.join(HERE, "..", "results", "emp", "example", "example_recourse.json"), "w"), ensure_ascii=False, indent=1)
for k in names[:dA]:
    print(f"{k:18s} {out['applicant'][k]:10.3f} -> {out['recourse'][k]:10.3f}")
print("pay_last NTD", round(out["applicant_pay_last_NTD"]), "->", round(out["recourse_pay_last_NTD"]), "| pay_avg6 NTD", round(out["applicant_pay_avg6_NTD"]), "->", round(out["recourse_pay_avg6_NTD"]))
print(" :", bool(np.allclose(a[dA:], b[dA:])), "| dist", round(out["chosen_dist"], 3), "median", round(med, 3), "| ", chk, "| ", len(dist))
print({k: round(out["applicant"][k], 2) for k in names[dA:]})
