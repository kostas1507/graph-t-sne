"""Predict the phase times on coPapersDBLP from com-Amazon (the other
unweighted graph), scaling each phase by what its cost grows with."""
import csv, math, sys

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["kind"] == "RUN"]
size = {"com-Amazon": (334863, 1851744), "coPapersDBLP": (540486, 30491458)}
driver = {  # phase: (what the cost grows with, f(n, nnz))
    "tP": ("nnz", lambda n, z: z),
    "tattr": ("nnz", lambda n, z: z),
    "ttree": ("n log n", lambda n, z: n * math.log2(n)),
    "tcom": ("n", lambda n, z: n),
    "twalk": ("n log n", lambda n, z: n * math.log2(n)),
}
print("phase,driver,version,p,amazon,predicted")
for r in rows:
    if r["graph"] != "com-Amazon" or r["p"] not in ("1", "16") or r["version"] not in ("seq", "openmp"):
        continue
    for ph, (name, f) in driver.items():
        ratio = f(*size["coPapersDBLP"]) / f(*size["com-Amazon"])
        print(f"{ph},{name},{r['version']},{r['p']},{float(r[ph]):.6e},{float(r[ph]) * ratio:.6e}")
