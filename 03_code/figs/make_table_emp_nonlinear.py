"""D : ( ) . honest_summary.csv, . 
 : python make_table_emp_nonlinear.py <results > < 04_draft/tables>
 : c̄ ( ), mean_draws, . 
 : × ( , sin², ). 
(12-03 : sin²; . )"""
import sys, os, csv

res, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(res, "emp", "summary", "honest_summary.csv"), encoding="utf-8")))
get = {(r["feature_set"], r["model"], r["mech"], float(r["cbar"])): r for r in rows}

MODELS = [("net", "Network"), ("tree", "Boosted trees")]
MECHS = [("AIRY", "One-sided Airy"), ("SIN2", "Sine-squared"), ("HALFN", "Resample"), ("UNIF", "Uniform"), ("EXPO", "Exponential")]
CB = [0.1, 0.2, 0.4, 0.8]
cbh = " & ".join(f"{c:g}" for c in CB)

t = [r"\begin{tabular}{ll" + "c" * 12 + "}", r"\toprule",
     r" & & \multicolumn{4}{c}{Approval of a single draw} & \multicolumn{4}{c}{Mean draws} & \multicolumn{4}{c}{Extra cost after verification} \\",
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
     r"Model & Release rule & " + " & ".join([cbh] * 3) + r" \\",
     r"\midrule"]
for j, (m, mname) in enumerate(MODELS):
    if j:
        t.append(r"\addlinespace")
    for i, (k, kname) in enumerate(MECHS):
        cells = []
        for col, fmt in (("valid_all", "{:.3f}"), ("ver_tries_mean", "{:.2f}"), ("ver_extra_all", "{:.3f}")):
            cells += [fmt.format(float(get[("A", m, k, c)][col])) for c in CB]
        t.append(" & ".join([mname if i == 0 else "", kname] + cells) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_emp_nonlinear.tex"), "w", encoding="utf-8").write("\n".join(t) + "\n")
print("\n".join(t))
