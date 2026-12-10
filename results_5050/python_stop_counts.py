import pandas as pd

MODES = ["live", "hybrid", "hist"]
OUT = "results_5050/python_stop_counts.txt"
WIDTH = 25                                                         # najvyšší stĺpec = 25 znakov

results = pd.read_csv("results_5050/python_probe.csv")             # jeden riadok = režim × beh


def bar(n, scale):
    return ("█" * max(1, round(n * scale))) if n > 0 else ""


with open(OUT, "w") as out:
    for mode in MODES:
        r = results[results["mode"] == mode]
        c = r.c_stop.value_counts()                                # krok -> počet behov (C)
        py = r.py_stop.value_counts()                              # krok -> počet behov (Python)
        steps = sorted(set(c.index) | set(py.index))
        scale = WIDTH / max(c.max(), py.max())

        out.write(f"\n{mode}: {len(r)} behov | median C {r.c_stop.median():.0f}, Py {r.py_stop.median():.0f}\n")
        out.write(f"{'krok':>5} {'C':>5} {'Py':>5}  {'C':<{WIDTH}} | Py\n")
        for step in steps:
            nc, npy = int(c.get(step, 0)), int(py.get(step, 0))
            out.write(f"{step:5} {nc:5} {npy:5}  {bar(nc, scale):<{WIDTH}} | {bar(npy, scale)}\n")

print("uložené:", OUT)
