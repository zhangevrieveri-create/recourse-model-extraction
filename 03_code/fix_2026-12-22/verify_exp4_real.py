""": exp4_real.py , runs_emp.jsonl, runs_supp.jsonl (seconds ). 
 : python -B verify_exp4_real.py , , , , NaN."""
import os, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results")
new = {}; dup = 0
for f in sorted(glob.glob(os.path.join(RES, "fix_2026-12-22", "exp4_real", "part_*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); dup += r["tid"] in new; new[r["tid"]] = r
old = {}
for p in ("emp/runs_emp.jsonl", "emp_supp/runs_supp.jsonl"):
    for l in open(os.path.join(RES, p), encoding="utf-8"):
        if '"kind": "exp4"' in l[:60] and '"model": "lin"' in l[:120]:
            r = json.loads(l); old[r["tid"]] = r
ADD = {"fid_new", "fid_seen", "fid_unseen"}; bad = collections.Counter(); miss = 0; worst = 0.0
for t, r in new.items():
    o = old.get(t)
    if o is None: miss += 1; continue
    assert set(r) - ADD == set(o), (t, set(r) ^ set(o))
    for k in o:
        if k == "seconds": continue
        if r[k] != o[k]:
            bad[k] += 1
            if isinstance(o[k], float): worst = max(worst, abs(r[k] - o[k]))
nan = sum(1 for r in new.values() if not r["missing"] and any(r[k] != r[k] for k in ADD))
print(" ", len(new), " ", len(old), " ", dup, " ", miss, " ", len(set(old) - set(new)), "NaN", nan)
print(" : ", dict(bad) or " ( seconds )", " ", worst)
