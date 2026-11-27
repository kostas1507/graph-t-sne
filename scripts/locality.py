"""Degree and index locality of the neighbors of each graph -> results/locality.txt
    uv run --with h5py --with numpy python scripts/locality.py"""
import h5py
import numpy as np

for g in ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]:
    A = h5py.File(f"data/{g}.mat")["A"]
    jc = np.array(A["jc"]).astype(np.int64)
    ir = np.array(A["ir"]).astype(np.int64)
    deg = np.diff(jc)
    d = np.abs(np.repeat(np.arange(len(deg)), deg) - ir)
    print(g, "avg deg %.1f" % deg.mean(), "median |i-j| %d" % np.median(d),
          "frac |i-j|<64: %.2f" % (d < 64).mean(),
          "top 1%% rows hold %.0f%% of nnz" % (100 * np.sort(deg)[::-1][: len(deg) // 100].sum() / deg.sum()))
