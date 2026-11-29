#!/usr/bin/env python3
# Overtune probe: keep tuning after tuner_api says stop, and after every step ask
# tuner_raw_recommendation how many more steps it would recommend right now.
#
# Usage (from the repo root, after build_cltunegemm.sh):
#   python3 results_5050/overtune_probe.py          1000 sessions (~14 min)
#   python3 results_5050/overtune_probe.py 100      quick test
import ctypes
import sys
from datetime import datetime
import os

import numpy as np
import pandas as pd

from analyze import (CONFIGS_PER_SESSION, MODES, RANDOM_SEED, TUNER_LIBRARY,
                     Tuner, cost_for_every_stop, read_reference_sweep)

PROBE_STEPS = 300                   # keep tuning this long after the start
REPORT_STEPS = [17, 30, 50, 100, 200, 300]
WANTS_MORE = 2                      # raw recommendation is often 1 when nothing is predicted


def probe(tuner, handle, kernels, totals):
    # Push every step without stopping; note the first stop and the raw advice after each step.
    tuner.lib.reset_kernel(handle)
    stop = len(kernels)
    advice = np.zeros(len(kernels), dtype=int)

    for step, (kernel, total) in enumerate(zip(kernels, totals), start=1):
        tuner.lib.push_result(handle, kernel, total)
        if stop == len(kernels) and tuner.lib.find_number_of_steps_that_should_be_tuning(handle) == 0:
            stop = step
        advice[step - 1] = tuner.lib.tuner_raw_recommendation(handle)

    return stop, advice


def session_row(mode, stop, advice, kernels, totals):
    cost, best_so_far = cost_for_every_stop(kernels, totals)
    return {
        "mode": mode,
        "stop": stop,
        "oracle_stop": cost.argmin() + 1,                         # the session's own best stop
        "changed_mind": (advice[stop:] >= WANTS_MORE).any(),       # wants more again after the stop
        "faster_after": best_so_far[-1] < best_so_far[stop - 1],  # a better kernel came later
    }


def main():
    sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

    tuner = Tuner(os.environ.get("TUNER_LIB", TUNER_LIBRARY))   # TUNER_LIB=... to test another build
    tuner.lib.tuner_raw_recommendation.restype = ctypes.c_uint64
    tuner.lib.tuner_raw_recommendation.argtypes = [ctypes.c_void_p]
    handles = {mode: tuner.create_handle(mode) for mode in MODES}

    sweep_kernels, sweep_totals = read_reference_sweep()
    rng = np.random.default_rng(RANDOM_SEED)                      # same sessions as analyze.py
    rows = []
    advice = {mode: [] for mode in MODES}

    for _ in range(sessions):
        order = rng.choice(len(sweep_kernels), CONFIGS_PER_SESSION, replace=False)[:PROBE_STEPS]
        kernels, totals = sweep_kernels[order], sweep_totals[order]
        for mode, handle in handles.items():
            stop, session_advice = probe(tuner, handle, kernels, totals)
            rows.append(session_row(mode, stop, session_advice, kernels, totals))
            advice[mode].append(session_advice)

    table = pd.DataFrame(rows)
    table["too_early"] = table.stop < table.oracle_stop
    summary = table.groupby("mode", sort=False).agg(
        stop_median=("stop", "median"),
        oracle_median=("oracle_stop", "median"),
        too_early=("too_early", "mean"),
        changed_mind=("changed_mind", "mean"),
        faster_after=("faster_after", "mean"),
    )
    print(summary.round(2).to_string())

    median_advice = pd.DataFrame(
        {mode: np.median(np.array(advice[mode])[:, [s - 1 for s in REPORT_STEPS]], axis=0)
         for mode in MODES},
        index=pd.Index(REPORT_STEPS, name="step"))
    print("\nmedian raw recommendation (more steps) at each step:")
    print(median_advice.to_string())

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    table.to_csv(f"results_5050/overtune_sessions_{stamp}.csv", index=False)
    median_advice.to_csv(f"results_5050/overtune_advice_{stamp}.csv")
    print(f"\nsaved: results_5050/overtune_sessions_{stamp}.csv, results_5050/overtune_advice_{stamp}.csv")


if __name__ == "__main__":
    main()
