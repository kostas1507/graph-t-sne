"""Figures and summary tables of the report, from results/*.csv.
    python3 scripts/plots.py      (needs matplotlib)"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)
GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
PHASES = [("tP", "P"), ("tattr", "attraction"), ("ttree", "quadtree"),
          ("tcom", "centers of mass"), ("twalk", "walk")]
MODELS = ["pthreads", "openmp", "cilk"]
COLORS = ["#2a6fdb", "#e8743b", "#19a979", "#945ecf", "#d64e67"]
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 7, "figure.dpi": 150})


def load(name):
    with open(f"{R}/{name}") as f:
        return [r for r in csv.DictReader(f)]


scal = load("scaling.csv")
T = {}  # (version, graph, p) -> row
for r in scal:
    T[(r["version"], r["graph"], int(r["p"]))] = r
ps = sorted({int(r["p"]) for r in scal if r["version"] == "openmp"})

# ---- Figure 1: speedup of each phase vs p, OpenMP; total for all models ----
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for a, g in zip(ax, GRAPHS):
    base = T[("seq", g, 1)]
    for (ph, lab), c in zip(PHASES, COLORS):
        a.plot(ps, [float(base[ph]) / float(T[("openmp", g, p)][ph]) for p in ps],
               "o-", color=c, ms=3, lw=1.2, label=lab)
    tot = lambda r: sum(float(r[ph]) for ph, _ in PHASES)
    for v, st in zip(MODELS, [":", "-", "--"]):
        a.plot(ps, [tot(base) / tot(T[(v, g, p)]) for p in ps], st, color="k",
               lw=1.6 if v == "openmp" else 1, label=f"total, {v}")
    a.plot(ps, ps, color="gray", lw=0.6)
    a.axvline(8, color="gray", lw=0.6, ls="--")
    a.set_title(g)
    a.set_xlabel("threads p")
    a.set_xticks([1, 2, 4, 6, 8, 12, 16])
    a.set_ylim(0, 16)
ax[0].set_ylabel("speedup over seq")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=6.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f"{OUT}/speedup.pdf")

# ---- Figure 2: leaf capacity, theta, direct vs Barnes-Hut ----
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
leaf = load("leaf.csv")
for g, c in zip(GRAPHS, COLORS):
    rr = [r for r in leaf if r["graph"] == g]
    ms = [int(r["m"]) for r in rr]
    t = [1e3 * (float(r["ttree"]) + float(r["tcom"]) + float(r["twalk"])) for r in rr]
    ax[0].plot(ms, [x / min(t) for x in t], "o-", color=c, ms=3, label=g)
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("leaf capacity m")
ax[0].set_ylabel("time / best time")
ax[0].set_title("(a) tree + com + walk, p = 16")
ax[0].legend(frameon=False)

th = load("theta.csv")
for g, c in zip(GRAPHS[:2], COLORS):
    rr = [r for r in th if r["graph"] == g]
    ax[1].plot([float(r["errFrep"]) for r in rr], [1e3 * float(r["twalk"]) for r in rr],
               "o-", color=c, ms=3, label=g)
    for r in rr:
        ax[1].annotate(r["theta"], (float(r["errFrep"]), 1e3 * float(r["twalk"])),
                       fontsize=6, xytext=(2, 2), textcoords="offset points")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("error of F_rep")
ax[1].set_ylabel("walk [ms]")
ax[1].set_title("(b) opening angle θ, p = 16")
ax[1].legend(frameon=False)

cr = load("crossover.csv")
for p, st in [(1, "--"), (16, "-")]:
    rr = [r for r in cr if int(r["p"]) == p]
    N = [int(r["N"]) for r in rr]
    ax[2].plot(N, [1e3 * (float(r["ttree"]) + float(r["tcom"]) + float(r["twalk"])) for r in rr],
               st, marker="o", ms=3, color=COLORS[0], label=f"Barnes-Hut, p={p}")
    ax[2].plot(N, [1e3 * float(r["tdirect"]) for r in rr], st, marker="s", ms=3,
               color=COLORS[1], label=f"direct, p={p}")
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xlabel("points N (of k49_norm_10NN)")
ax[2].set_ylabel("repulsion [ms]")
ax[2].set_title("(c) direct O(N²) vs Barnes-Hut")
ax[2].legend(frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/tree.pdf")

# ---- summary for the tables of the report ----
print("== times [ms]: seq, and each model at p = 16 (speedup)")
for g in GRAPHS:
    print(g)
    for ph, lab in PHASES + [("tgrad", "grad")]:
        s = float(T[("seq", g, 1)][ph])
        line = f"  {lab:16s} seq {1e3 * s:9.2f}"
        for v in MODELS:
            x = float(T[(v, g, 16)][ph])
            line += f" | {v} {1e3 * x:8.2f} ({s / x:4.1f}x)"
        print(line)
    tot = lambda r: sum(float(r[ph]) for ph, _ in PHASES + [("tgrad", "")])
    print(f"  {'total':16s} seq {1e3 * tot(T[('seq', g, 1)]):9.2f}" +
          "".join(f" | {v} {1e3 * tot(T[(v, g, 16)]):8.2f}" for v in MODELS))

print("\n== errors and hashes (all versions, all p)")
for g in GRAPHS:
    rr = [r for r in scal if r["graph"] == g]
    hs = {r["hash"] for r in rr}
    r = rr[0]
    print(f"  {g}: beta {r['errbeta']} Fattr {r['errFattr']} Frep {r['errFrep']} "
          f"Z {r['errZ']}  nodes {r['nodes']} levels {r['levels']}  "
          f"distinct hashes over {len(rr)} runs: {len(hs)}")

print("\n== prediction for coPapersDBLP vs measurement")
for r in load("prediction.csv"):
    meas = float(T[(r["version"], "coPapersDBLP", int(r["p"]))][r["phase"]])
    pr = float(r["predicted"])
    print(f"  {r['phase']:6s} {r['version']:6s} p={r['p']:2s} {r['driver']:8s} "
          f"pred {1e3 * pr:8.2f}  meas {1e3 * meas:8.2f}  meas/pred {meas / pr:5.2f}")

print("\n== direct vs Barnes-Hut, full k49_norm_10NN")
for r in load("direct.csv"):
    bh = float(r["ttree"]) + float(r["tcom"]) + float(r["twalk"])
    print(f"  p={r['p']}: direct {1e3 * float(r['tdirect']):.1f} ms, BH {1e3 * bh:.2f} ms, "
          f"ratio {float(r['tdirect']) / bh:.0f}x")
print("  crossover (BH total vs direct):")
for r in cr:
    bh = float(r["ttree"]) + float(r["tcom"]) + float(r["twalk"])
    print(f"    p={r['p']:2s} N={r['N']:6s} BH {1e3 * bh:8.3f} direct {1e3 * float(r['tdirect']):9.3f}")

print("\n== OpenMP schedule, p = 16 [ms]")
for r in load("schedule.csv"):
    print(f"  {r['schedule']:13s} {r['graph']:13s} P {1e3 * float(r['tP']):7.2f} "
          f"attr {1e3 * float(r['tattr']):6.2f} walk {1e3 * float(r['twalk']):7.2f}")

print("\n== theta")
for r in th:
    print(f"  {r['graph']:13s} theta {r['theta']:4s} walk {1e3 * float(r['twalk']):7.2f} ms "
          f"errFrep {r['errFrep']} errZ {r['errZ']}")
print("\n== leaf")
for r in leaf:
    print(f"  {r['graph']:13s} m {r['m']:4s} tree {1e3*float(r['ttree']):6.2f} com {1e3*float(r['tcom']):5.2f} "
          f"walk {1e3*float(r['twalk']):7.2f} nodes {r['nodes']} levels {r['levels']}")
