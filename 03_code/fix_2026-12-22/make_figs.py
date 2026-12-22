"""5(fig_sim_recourse_vs_decisions), 7(fig_emp_advantage, c ), 8(fig_emp_who_pays, b ). 
 03_code/figs/make_paper_figs.py, : figdata/, , , . 
 : python -B make_figs.py check , 04_draft/figures png ( , figcheck/)
 python -B make_figs.py real,sim : real = 7 8( 6, ), sim = 5; results/fix_2026-12-22/figures/"""
import os, sys, runpy
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); RES = os.path.join(CODE, "results"); FIX = os.path.join(RES, "fix_2026-12-22"); S = os.path.join(FIX, "summary")
OLD = os.path.join(os.path.dirname(CODE), "04_draft", "figures"); what = sys.argv[1].split(",")


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)


if what == ["check"]: res, out = RES, os.path.join(FIX, "figcheck"); what = ["real", "sim"]; check = True
else:
    res, out, check = os.path.join(FIX, "figdata"), os.path.join(FIX, "figures"), False; new = {"sim/summary/exp4_summary.csv": "sim_exp4_summary.csv", "emp/summary/honest_groups.csv": "honest_groups.csv", "emp_supp/summary/exp4_allN.csv": "exp4_allN.csv"}
    for f in ("sim/summary/theory_ratio.csv", "sim/summary/advantage.csv", "sim/summary/honest.csv", "sim/summary/exp4_summary.csv", "emp/summary/cell_best.csv", "emp/summary/advantage.csv", "emp/summary/honest_summary.csv", "emp/summary/honest_groups.csv", "emp_supp/summary/exp4_allN.csv"):
        n = os.path.join(S, new[f]) if f in new else None; link(n if n and os.path.exists(n) else os.path.join(RES, f), os.path.join(res, f)); print(f, "->", " " if n and os.path.exists(n) else " ")
sys.argv = ["make_paper_figs.py", res, out]; G = runpy.run_path(os.path.join(CODE, "figs", "make_paper_figs.py"), run_name="figs")
if "sim" in what: G["fig_sim_rec_vs_label"]()
if "real" in what: G["fig_emp"]()
import numpy as np, matplotlib.image as mi
for f in sorted(os.listdir(out)):
    if f.endswith(".png"):
        a, b = mi.imread(os.path.join(out, f)), mi.imread(os.path.join(OLD, f)); print(f, " ", (" " if np.array_equal(a, b) else f" {100*np.mean((a != b).any(-1)):.2f}%") if a.shape == b.shape else f" {a.shape} {b.shape}")
