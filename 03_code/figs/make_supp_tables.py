"""(2026-12-07). CSV, . 
 : python make_supp_tables.py <results > < 04_draft/tables>
C7 , , , ( C): , K = 1,000, 3,000, 10,000. emp_supp/summary/C_advantage.csv
C8 , : . emp_supp/summary/equal_protection_cost.csv"""
import sys, os, csv

res, out = sys.argv[1], sys.argv[2]
R = lambda p: list(csv.DictReader(open(os.path.join(res, p), encoding="utf-8")))
f2 = lambda x: f"{float(x):.2f}"
RULES = [("HALFN", "Resample"), ("UNIF", "Uniform"), ("EXPO", "Exponential")]


def write(name, lines):
    open(os.path.join(out, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"--- {name}"); print("\n".join(lines))


def big(x):
    """; 10 , 100 , ."""
    v = float(x)
    return f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")


# ---------------- C7
g = {(float(r["cbar"]), int(r["K"]), r["control"]): r for r in R("emp_supp/summary/C_advantage.csv")}
Ks = (1000, 3000, 10000)
kh = [f"$K={K:,}$".replace(",", "{,}") for K in Ks]
t = [r"\begin{tabular}{ll" + "c" * 6 + "}", r"\toprule",
     r" & & \multicolumn{3}{c}{Error ratio} & \multicolumn{3}{c}{Rejection ratio} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Release rule & $\bar c$ & " + " & ".join(kh * 2) + r" \\", r"\midrule"]
first = True
for k, kn in RULES:
    if not first:
        t.append(r"\addlinespace")
    first = False
    for j, cb in enumerate((0.1, 0.2, 0.4, 0.8)):
        r_ = [g[(cb, K, k)] for K in Ks]
        t.append(" & ".join([kn if j == 0 else "", f"{cb:g}"] + [f2(x["err_ratio"]) for x in r_] + [big(x["reject_ratio"]) for x in r_]) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
write("tab_online_emp_blind.tex", t)

# ---------------- C8
e = {(int(r["K"]), float(r["cbar_airy"]), r["control"]): r for r in R("emp_supp/summary/equal_protection_cost.csv")}
ROWS = [(1000, 0.2), (3000, 0.2), (10000, 0.1)]
t = [r"\begin{tabular}{llcccc}", r"\toprule",
     r" & & \multicolumn{2}{c}{Mean normal extra cost} & \multicolumn{2}{c}{Mean total extra cost} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
     r"$K$ & Release rule & Level & Multiple & Level & Multiple \\", r"\midrule"]
first = True
for K, c0 in ROWS:
    if not first:
        t.append(r"\addlinespace")
    first = False
    a = e[(K, c0, "HALFN")]
    t.append(" & ".join([f"{K:,}".replace(",", "{,}"), "One-sided Airy", f"{c0:.2f}", "1", f2(a["total_airy"]), "1"]) + r" \\")
    for k, kn in RULES:
        x = e[(K, c0, k)]
        assert x["cbar_needed"], (K, c0, k)
        t.append(" & ".join(["", kn, f2(x["cbar_needed"]), f2(x["cbar_multiple"]), f2(x["total_needed"]), f2(x["total_multiple"])]) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
write("tab_online_emp_equalcost.tex", t)
