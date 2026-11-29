import glob
import sys

import pandas as pd
import ctypes
from real_probe import TUNER_LIBRARY, Tuner, find_stop, total_time
sys.path.insert(0, "python")            # priečinok s Jardovym budget_estimator.py
import budget_estimator_OG as budget_estimator

PROBE_DIR = "results_5050/sessions_probe_v1"
X = 10000
FIT_START = 10
OVERHEAD_US = 68220                     # Jardov Python: konštantný overhead


tuner = Tuner(TUNER_LIBRARY)
for name in ["tuner_hist_a", "tuner_hist_b"]:
    getattr(tuner.lib, name).restype = ctypes.c_double
    getattr(tuner.lib, name).argtypes = [ctypes.c_void_p]
tuner.lib.tuner_hist_optimal_steps.restype = ctypes.c_uint64
tuner.lib.tuner_hist_optimal_steps.argtypes = [ctypes.c_void_p]


hist_handle = tuner.create_handle("hist")
hybrid_handle = tuner.create_handle("hybrid")
HIST_A = tuner.lib.tuner_hist_a(hist_handle)
HIST_B = tuner.lib.tuner_hist_b(hist_handle)
O_HIST = tuner.lib.tuner_hist_optimal_steps(hybrid_handle)
print(f"História: a={HIST_A}, b={HIST_B}, O_hist={O_HIST}")

# parametre Jardovej funkcie pre každý režim (ako v jeho evaluator.py)
PARAMS = {
    "live":   {"default": -1,     "weight": 1,   "a": -1,     "b": -1},
    "hybrid": {"default": O_HIST, "weight": 0.5, "a": -1,     "b": -1},
    "hist":   {"default": -1,     "weight": 1,   "a": HIST_A, "b": HIST_B},
}


def python_stop(run, mode):
    p = PARAMS[mode]
    i = budget_estimator.tuning_length_recommendation(
            p["default"], list(run.kernel_us), None, None, X, p["weight"],
            FIT_START, OVERHEAD_US, p["a"], p["b"])
    return i + 1


def decline(T, stop):
    # o koľko % je celkovy cas pri stope horsi ako ideal
    return (T[stop - 1] / min(T) - 1) * 100


rows = []
no_stop_py = {mode: 0 for mode in ["live", "hybrid", "hist"]}
for mode in ["live", "hybrid", "hist"]:
    paths = glob.glob(PROBE_DIR + f"/{mode}_*/tuning_steps_*_probe.csv")
    for n, path in enumerate(paths, start=1):
        run = pd.read_csv(path)
        T = total_time(run)
        c_stop = find_stop(run)                 # C tuner na GPU (v tomto režime)
        py_stop = python_stop(run, mode)        # Jardov Python, rovnaký režim
        if py_stop >= 300:                      # Jarda nezastavil do 300 ("Oh snap!")
            no_stop_py[mode] = no_stop_py[mode] + 1
            continue
        rows.append({
            "mode": mode,
            "run": path.split("/")[-2],
            "c_stop": c_stop,
            "py_stop": py_stop,
            "ideal": T.index(min(T)) + 1,
            "c_decline": decline(T, c_stop),
            "py_decline": decline(T, py_stop),
        })
        if n % 100 == 0:
            print(f"  {mode} {n}/{len(paths)}")

results = pd.DataFrame(rows)
print()
print(f"{'režim':8} {'rovnaký stop':>13} {'stop C':>7} {'stop Py':>8} {'ideál':>6} {'horšie C':>9} {'horšie Py':>10}")
for mode in ["live", "hybrid", "hist"]:
    r = results[results["mode"] == mode]
    print(f"{mode:8} {(r.c_stop == r.py_stop).sum():8} z {len(r):<4}"
          f"{r.c_stop.median():7.0f} {r.py_stop.median():8.0f} {r.ideal.median():6.0f} "
          f"{r.c_decline.mean():8.1f}% {r.py_decline.mean():9.1f}%")
print("Python nezastavil do 300 (jardove): ", no_stop_py)
results.to_csv("results_5050/python_probe.csv", index=False)
