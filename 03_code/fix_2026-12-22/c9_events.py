"""C3: C9( ) . results/emp_german/runs_german.jsonl , 36 . 
 60 ; 1,000, 3,000 200 , 10,000 100 . summary/c9_events.csv. : python3 -B c9_events.py"""
import os, json, csv, re, collections
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); R = os.path.join(CODE, "results", "emp_german"); S = os.path.join(CODE, "results", "fix_2026-12-22", "summary")
best = {(r["mech"], float(r["cbar"]), int(r["K"])): r["best_attacker"] for r in csv.DictReader(open(os.path.join(R, "summary", "G_cell_best.csv"), encoding="utf-8"))}; E = collections.Counter(); N = collections.Counter()
for l in open(os.path.join(R, "runs_german.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    if r["kind"] != "attack" or r["K"] < 1000 or best.get((r["mech"], r["cbar"], r["K"])) != r["attacker"]: continue
    k = (r["mech"], r["cbar"], r["K"]); v = r["exploit_reject"] * 60; assert abs(v - round(v)) < 1e-9; E[k] += round(v); N[k] += 60
T = {}; cur = None
for l in open(os.path.join(os.path.dirname(CODE), "04_draft", "tables", "tab_online_emp_german.tex"), encoding="utf-8"):
    m = re.match(r"(Resample|Uniform|Exponential)?\s*&\s*(0\.\d)\s*&(.*)\\\\", l)
    if m:
        cur = dict(Resample="HALFN", Uniform="UNIF", Exponential="EXPO").get(m.group(1), cur); v = [x.strip() for x in m.group(3).split("&")]
        for K, x in zip((1000, 3000, 10000), v[3:]): T[(cur, float(m.group(2)), K)] = x
assert len(T) == 36; o = []
for K in (1000, 3000, 10000):
    for m in ("HALFN", "UNIF", "EXPO"):
        for cb in (.1, .2, .4, .8):
            a, c = ("AIRY", cb, K), (m, cb, K); r = (E[a] / N[a]) / (E[c] / N[c]); t = T[c]; assert abs(r - float(t)) <= 0.5 * 10 ** -len(t.split(".")[1]) + 1e-9, (c, r, t)
            o.append(dict(control=m, cbar=cb, K=K, ratio_in_table=t, ratio=r, events_ctrl=E[c], events_airy=E[a], evaluations=N[c]))
w = csv.DictWriter(open(os.path.join(S, "c9_events.csv"), "w", encoding="utf-8", newline=""), list(o[0])); w.writeheader(); w.writerows(o)
for K in (1000, 3000, 10000): g = [x for x in o if x["K"] == K]; print(K, " ", sorted(x["events_ctrl"] for x in g), " ", {x["evaluations"] for x in g}, " 10 ", sum(x["events_ctrl"] < 10 for x in g))
print("36 ")
