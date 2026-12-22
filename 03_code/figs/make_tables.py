"""1, 3, 4(LaTeX, booktabs). CSV, . 
 : python make_tables.py <results > < 04_draft/tables>
 1 ( ); 3 ( ); 4 ( , interpolated )."""
import sys, os, csv, math
from scipy.special import ai_zeros
from scipy.stats import norm

res, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
R = lambda p: list(csv.DictReader(open(os.path.join(res, p), encoding="utf-8")))
f2 = lambda x, n=2: f"{float(x):.{n}f}"

# ---------------- 1: ( c )
a1 = abs(ai_zeros(1)[0][0])
I_airy = 16 * a1 ** 3 / 27                      # I * c^2
I_sin2 = math.pi ** 2                           # C = 2c 4 pi^2 / C^2 = pi^2 / c^2
z10, z01 = norm.ppf(0.90), norm.ppf(0.99)
rows1 = [
    ("One-sided Airy (this paper)", r"$\propto \mathrm{Ai}(u/\ell+a_1)^2$, $u\ge 0$", "1", f2(I_airy, 3), rf"${f2(1/math.sqrt(I_airy),3)}\,\bar c/\sqrt{{K}}$"),
    (r"$\sin^2$ (bounded cost)", r"$(1/\bar c)\sin^2\{\pi u/(2\bar c)\}$, $0\le u\le 2\bar c$", "1", f2(I_sin2, 3), rf"${f2(1/math.sqrt(I_sin2),3)}\,\bar c/\sqrt{{K}}$"),
    (r"Gaussian buffer, $\alpha=0.10$", r"$N(\bar c,s^2)$, $s=\bar c/z_{0.90}$", "0.90", f2(z10 ** 2, 3), rf"${f2(1/z10,3)}\,\bar c/\sqrt{{K}}$"),
    (r"Gaussian buffer, $\alpha=0.01$", r"$N(\bar c,s^2)$, $s=\bar c/z_{0.99}$", "0.99", f2(z01 ** 2, 3), rf"${f2(1/z01,3)}\,\bar c/\sqrt{{K}}$"),
    ("Resample until approved", r"half-normal, mean $\bar c$", "1", r"$\infty$", rf"${f2(math.sqrt(2)*math.pi/2,2)}\,\bar c/K$"),
    ("Uniform", r"uniform on $[0,2\bar c]$", "1", r"$\infty$", rf"${f2(math.sqrt(2)*2,2)}\,\bar c/K$"),
    ("Exponential", r"exponential, mean $\bar c$", "1", r"$\infty$", rf"${f2(math.sqrt(2),2)}\,\bar c/K$"),
]
t1 = [r"\begin{tabular}{llccc}", r"\toprule",
      r"Release rule & Distance $u$ past the boundary & Approval & $I(f)\,\bar c^{2}$ & Leading error of the intermediary \\", r"\midrule"]
t1 += [" & ".join(r) + r" \\" for r in rows1] + [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_mechanisms.tex"), "w").write("\n".join(t1) + "\n")

# ---------------- 3: ( )
H = {(r["scenario"], r["mech"], r["cbar"]): r for r in R("sim/summary/honest.csv")}
A = {(r["scenario"], r["cbar"], r["K"], r["other"]): r for r in R("sim/summary/advantage.csv")}
mechs = [("AIRY", "One-sided Airy"), ("HALFN", "Resample"), ("UNIF", "Uniform"), ("EXPO", "Exponential")]
t3 = [r"\begin{tabular}{llcccccc}", r"\toprule",
      r" & & \multicolumn{2}{c}{Approval} & Mean & Capped & \multicolumn{2}{c}{Rejection ratio, one-sided Airy / rule} \\",
      r"Model, $\bar c$ & Release rule & pointwise & verified & draws & at 1{,}000 & $K=1{,}000$ & $K=3{,}000$ \\", r"\midrule"]
check3 = []
for sc, name in [("S2a", "Network"), ("S2b", "Boosted trees")]:
    for cb in ("0.1", "0.2"):
        for i, (m, mn) in enumerate(mechs):
            h = H[(sc, m, cb)]
            if m == "AIRY":
                r1 = r2 = "--"
            else:
                r1 = f2(A[(sc, cb, "1000", m)]["reject_ratio"]); r2 = f2(A[(sc, cb, "3000", m)]["reject_ratio"])
                check3 += [float(r1), float(r2)]
            lab = f"{name}, {cb}" if i == 0 else ""
            t3.append(" & ".join([lab, mn, f2(h["valid_all_mean"], 3), f2(h["ver_valid_all_mean"], 3), f2(h["ver_tries_mean_mean"], 3),
                                  str(int(float(h["ver_cap_fail_total"]))), r1, r2]) + r" \\")
        t3.append(r"\addlinespace")
t3 = t3[:-1] + [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_sim_nonlinear.tex"), "w").write("\n".join(t3) + "\n")

# ---------------- 4: ( , interpolated )
C = [r for r in R("emp/summary/conversion.csv") if r["how"] == "interpolated"]
t4 = [r"\begin{tabular}{rrccc}", r"\toprule",
      r"Recourses $K$ & Target error $\delta$ & Mean normal extra cost $\bar c$ & Mean total extra cost & Share of median distance \\", r"\midrule"]
for r in C:
    t4.append(" & ".join([f"{int(float(r['K'])):,}".replace(",", "{,}"), f2(r["delta"], 3), f2(r["cbar"], 2), f2(r["extra_cost"], 2), f2(r["extra_over_median_t"], 2)]) + r" \\")
t4 += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(out, "tab_conversion.tex"), "w").write("\n".join(t4) + "\n")
print(" 1 :", f2(I_airy, 3), f2(1 / math.sqrt(I_airy), 3), f2(1 / math.sqrt(I_sin2), 3), f2(1 / z10, 3), f2(1 / z01, 3),
      "| 3 :", min(check3), max(check3), "| 4 :", len(C))
