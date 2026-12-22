"""boot_refit.py (12-22 ): 1,000 , boot_refit.Design, , ( 50 , [SEED, 97, , ], ). 
 boot_refit.py real 1000, summary/honest_groups_refit.csv. 
 : python -B boot_refit_part.py check 0 2 , 
 python -B boot_refit_part.py <lin|linC> < > < > ( , )"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from boot_refit import Design, gamma_grid, SEED, OUT
import honest_person as HP
from emp_lib import edu_group

grid = gamma_grid(200000, 11); df = HP.L.load_csv(HP.DATA); SETS = dict(lin=("A", 1), linC=("C", 2))


def design(tag):
    """boot_refit.py real ."""
    return Design(HP.L.features(df, SETS[tag][0])[0], (df.Y.to_numpy() == 0).astype(float), (df.SEX.to_numpy() == 2).astype(int), df.AGE.to_numpy(), edu_group(df.EDUCATION.to_numpy()), [np.random.default_rng(SEED + w).permutation(30000) for w in range(20)], grid)


def block(D, tag, b0, m):
    rng = np.random.default_rng([SEED, 97, SETS[tag][1], b0]); n = len(D.X)
    return np.array([D.est(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(m)])


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "check":
        for tag in SETS:
            x = block(design(tag), tag, 0, 2); y = np.load(os.path.join(OUT, f"{tag}_00000.npy"))[:2]
            print(tag, " 2 : ", bool(np.array_equal(x, y)), " ", float(np.abs(x - y).max()), round(time.time() - t0), " ", flush=True)
    else:
        tag, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = design(tag); print(tag, " ", round(time.time() - t0), " ", flush=True)
        for b0 in range(a, b, 50):
            g = os.path.join(OUT, f"{tag}_{b0:05d}.npy")
            if os.path.exists(g): continue
            x = block(D, tag, b0, 50); np.save(g + ".tmp.npy", x); os.replace(g + ".tmp.npy", g); print(tag, b0, " ", b0 + 50, "，", round(time.time() - t0), " ", flush=True)
        print(tag, " ", flush=True)
