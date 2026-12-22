""": exp4_sim.py , sim/runs_full.jsonl (seconds ). , ."""
import os, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results")
new = {}; dup = 0
for f in sorted(glob.glob(os.path.join(RES, "fix_2026-12-22", "exp4_sim", "part_*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); dup += r["tid"] in new; new[r["tid"]] = r
ADD = {"fid_new", "fid_seen", "fid_unseen"}; bad = collections.Counter(); worst = 0.0; hit = set(); nold = 0
for l in open(os.path.join(RES, "sim", "runs_full.jsonl"), encoding="utf-8"):
    if '"kind": "exp4"' not in l[:40] or '"scenario": "S1_d8"' not in l[:80]: continue
    o = json.loads(l); nold += 1; r = new.get(o["tid"])
    if r is None: continue
    hit.add(o["tid"]); assert set(r) - ADD == set(o), (o["tid"], set(r) ^ set(o))
    for k in o:
        if k != "seconds" and r[k] != o[k]:
            bad[k] += 1
            if isinstance(o[k], float): worst = max(worst, abs(r[k] - o[k]))
nan = sum(1 for r in new.values() if not r["missing"] and any(r[k] != r[k] for k in ADD))
print(" ", len(new), " ", nold, " ", dup, " ", len(set(new) - hit), " ", nold - len(hit), "NaN", nan)
print(" : ", dict(bad) or " ( seconds )", " ", worst)
