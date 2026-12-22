"""C9: (UCI 144), , K = 1,000, 3,000, 10,000. emp_german/summary/G_advantage.csv. 
 : python make_german_table.py <results > < 04_draft/tables>"""
import sys, os, csv
res, out = sys.argv[1], sys.argv[2]
g = {(float(r["cbar"]), int(r["K"]), r["control"]): r for r in csv.DictReader(open(os.path.join(res, "emp_german/summary/G_advantage.csv"), encoding="utf-8"))}
f2 = lambda x: f"{float(x):.2f}"
big = lambda x: (lambda v: f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}"))(float(x))
Ks = (1000, 3000, 10000); kh = [f"$K={K:,}$".replace(",", "{,}") for K in Ks]
t = [r"\begin{tabular}{ll" + "c" * 6 + "}", r"\toprule", r" & & \multicolumn{3}{c}{Error ratio} & \multicolumn{3}{c}{Rejection ratio} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Release rule & $\bar c$ & " + " & ".join(kh * 2) + r" \\", r"\midrule"]
for i, (k, kn) in enumerate([("HALFN", "Resample"), ("UNIF", "Uniform"), ("EXPO", "Exponential")]):
    if i: t.append(r"\addlinespace")
    for j, cb in enumerate((0.1, 0.2, 0.4, 0.8)):
        r_ = [g[(cb, K, k)] for K in Ks]
        t.append(" & ".join([kn if j == 0 else "", f"{cb:g}"] + [f2(x["err_ratio"]) for x in r_] + [big(x["reject_ratio"]) for x in r_]) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_online_emp_german.tex"), "w", encoding="utf-8").write("\n".join(t) + "\n"); print("\n".join(t))
