"""UCI 144 german.data( , ) CSV. . 
 : python -I german_convert.py <raw/extracted/german.data> <derived/german_credit.csv>
 A1–A20 german.doc , CLASS(1 = good, 2 = bad)."""
import sys, csv
src, dst = sys.argv[1], sys.argv[2]
rows = [l.split() for l in open(src, encoding="ascii") if l.strip()]
assert all(len(r) == 21 for r in rows), " 21"
with open(dst, "w", newline="", encoding="ascii") as fh:
    w = csv.writer(fh); w.writerow([f"A{i}" for i in range(1, 21)] + ["CLASS"]); w.writerows(rows)
print(len(rows), "rows")
