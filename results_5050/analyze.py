# Compare the deployed tuner (libtuner.so) on real KTT sessions vs. offline simulated ones,
# optionally with the overtune probe (keep tuning after the stop, ask the raw recommendation).
#
# Usage (from the repo root):
#   python3 results_5050/analyze.py                         comparison table
#   python3 results_5050/analyze.py --probe                 + overtune probe (~11 min)
#   python3 results_5050/analyze.py --probe --sessions 100  quick probe test
#   TUNER_LIB=libtuner_fix.so python3 results_5050/analyze.py --probe   test another build
import argparse
import ctypes
import glob
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

SESSIONS_DIR = "results_5050/sessions_1000_v2"
REFERENCE_CSV = "results_5050/ref_5050_run2/5050-reference_steps.csv"
TUNER_LIBRARY = "libtuner.so"

TOTAL_RUNS = 10000
OVERHEAD_US = 68220
FIT_START = 10
HISTORY_GPU = b"5050"
HISTORY_FILE = b"gemm-reduced_output.csv"
HISTORY_TESTS = 1000

SIMULATED_SESSIONS = 1000
CONFIGS_PER_SESSION = 2000
RANDOM_SEED = 1

MODES = ["live", "hybrid", "hist"]
FIRST_DECISION_STEP = FIT_START + 5 + 2

# overtune probe: keep tuning after the stop and ask the raw recommendation every step
PROBE_STEPS = 300                   # keep tuning at least this long
REPORT_STEPS = [17, 30, 50, 100, 200, 300]
WANTS_MORE = 2                      # raw recommendation is often 1 when nothing is predicted

SESSION_FOLDER = re.compile(r".*/(live|hybrid|hist)_(\d+)/")

US_PER_S = 1e6       # microseconds per second
US_PER_MS = 1e3      # microseconds per millisecond

# comparison table: header and rows share one layout, so the columns line up
TABLE_HEADER = (f"{'mode':7} {'':8} {'TS med':>8} {'TS mean':>9} {'best ms':>8} "
                f"{'cost s':>8} {'decl fixed %':>13} {'perf decline %':>17}")
TABLE_ROW = ("{mode:7} {label:8} {stop_median:8.0f} {stop_mean:9.1f} {best_ms:8.2f} "
             "{cost_s:8.1f} {vs_fixed:12.1f}% {vs_hindsight:16.1f}%")


def total_cost_us(tuning_us, steps_tuned, best_kernel_us):
    production_runs = TOTAL_RUNS - steps_tuned
    return tuning_us + production_runs * best_kernel_us


def read_one_session(path):
    match = SESSION_FOLDER.match(path)
    if match is None:
        raise ValueError(f"not a session folder: {path}")

    mode, run = match.groups()
    steps = pd.read_csv(path)

    steps_tuned = len(steps)
    best_kernel_us = steps.kernel_us.min()
    tuning_us = steps.total_us.sum()
    cost_us = total_cost_us(tuning_us, steps_tuned, best_kernel_us)
    overhead_without_first_step = steps.overhead_us.iloc[1:]
    ended_by_library = steps.budget.iloc[-1] == 0

    return {
        "mode": mode,
        "run": int(run),
        "stop": steps_tuned,
        "best": best_kernel_us,
        "tune_s": tuning_us / US_PER_S,
        "cost_s": cost_us / US_PER_S,
        "oh_med": overhead_without_first_step.median(),
        "bad": not ended_by_library,
    }


def read_real_sessions():
    # it will match on sessions_1000_v2 directory and its content
    paths = glob.glob(SESSIONS_DIR + "/*/tuning_steps_*.csv")
    paths = [path for path in paths if "/test_" not in path]
    return pd.DataFrame([read_one_session(path) for path in paths])



# Python copy of KernelConfig from src/tuner_api.h: same fields, same order, same types.
class KernelConfig(ctypes.Structure):
    _fields_ = [("total_kernel_runs", ctypes.c_uint64),
                ("overhead", ctypes.c_uint64),
                ("fit_start", ctypes.c_uint64),
                ("mode", ctypes.c_int),               # TunerMode enum
                ("k", ctypes.c_double),
                ("hist_HW", ctypes.c_char_p),
                ("file_name", ctypes.c_char_p),
                ("hist_number_of_tests", ctypes.c_uint64)]


# TunerMode values from tuner_api.h, and the k of each mode
TUNER_MODES = {
    "live":   {"mode": 0, "k": 1.0},
    "hybrid": {"mode": 2, "k": 0.5},
    "hist":   {"mode": 1, "k": 0.0},
}


class Tuner:
    # The deployed tuner_api (libtuner.so), used exactly like ClTuneGemm uses it.
    def __init__(self, library_path):
        u64 = ctypes.c_uint64
        double = ctypes.c_double
        text = ctypes.c_char_p
        handle = ctypes.c_void_p

        self.lib = ctypes.CDLL(os.path.abspath(library_path))

        self.lib.initiate_kernel.restype = handle
        self.lib.initiate_kernel.argtypes = [ctypes.POINTER(KernelConfig), text, ctypes.c_void_p]
        self.lib.push_result.argtypes = [handle, double, double]
        self.lib.find_number_of_steps_that_should_be_tuning.restype = u64
        self.lib.find_number_of_steps_that_should_be_tuning.argtypes = [handle]
        self.lib.reset_kernel.argtypes = [handle]
        self.lib.release_kernel.argtypes = [handle]
        self.lib.tuner_raw_recommendation.restype = u64
        self.lib.tuner_raw_recommendation.argtypes = [handle]

        self.lib.tuner_raw_recommendation.restype = u64
        self.lib.tuner_raw_recommendation.argtypes = [handle]

        # what the handles actually use (from the cache or computed in initiate_kernel)
        self.lib.tuner_hist_optimal_steps.restype = u64
        self.lib.tuner_hist_optimal_steps.argtypes = [handle]
        self.lib.tuner_hist_a.restype = double
        self.lib.tuner_hist_a.argtypes = [handle]
        self.lib.tuner_hist_b.restype = double
        self.lib.tuner_hist_b.argtypes = [handle]

    def create_handle(self, mode_name):
        settings = TUNER_MODES[mode_name]
        config = KernelConfig(
            total_kernel_runs=TOTAL_RUNS,
            overhead=OVERHEAD_US,
            fit_start=FIT_START,
            mode=settings["mode"],
            k=settings["k"],
            hist_HW=HISTORY_GPU,
            file_name=HISTORY_FILE,
            hist_number_of_tests=HISTORY_TESTS,
        )
        return self.lib.initiate_kernel(ctypes.byref(config), mode_name.encode(), None)

    def run_session(self, handle, kernels_us, totals_us, probe_steps=0):
        # Push one step at a time and ask after every step, like ClTuneGemm.
        # Returns the 1-based step where the library says stop (or the last step),
        # and the raw recommendation after every step (empty without the probe).
        # probe_steps > 0: keep tuning after the stop until that step (overtune probe).
        self.lib.reset_kernel(handle)
        stop = None
        advice = []
        for step, (kernel, total) in enumerate(zip(kernels_us, totals_us), start=1):
            self.lib.push_result(handle, kernel, total)
            if probe_steps:
                advice.append(self.lib.tuner_raw_recommendation(handle))
            if stop is None and self.lib.find_number_of_steps_that_should_be_tuning(handle) == 0:
                stop = step
            done_tuning = stop is not None                # the tuner has said stop
            done_probing = step >= probe_steps            # probed long enough (always true without probe)
            if done_tuning and done_probing:
                break
        return stop or len(kernels_us), np.array(advice)


def print_history(tuner, handles):
    # the historical values the handles really use: O_hist (hybrid), frozen a, b (hist)
    o_hist = tuner.lib.tuner_hist_optimal_steps(handles["hybrid"])
    a = tuner.lib.tuner_hist_a(handles["hist"])
    b = tuner.lib.tuner_hist_b(handles["hist"])
    print(f"history ({HISTORY_GPU.decode()}, OH={OVERHEAD_US}): O_hist={o_hist}  a={a:.3f} b={b:.0f}")


def read_reference_sweep():
    # Every config measured once on the GPU: its kernel time and its real per-step total.
    # Step 1 is dropped: its overhead includes one-off setup.
    sweep = pd.read_csv(REFERENCE_CSV).iloc[1:]
    return sweep.kernel_us.values, sweep.total_us.values


def cost_for_every_stop(kernels, totals):
    # Total cost (us) of stopping after each step 1..N: tuning so far + (X - s) * best kernel so far.
    # Tuning so far uses the measured per-step totals (kernel + real overhead).
    steps = np.arange(1, len(kernels) + 1) # [1, 2, 3, ..., 2000]
    tuning_us = np.cumsum(totals)
    best_so_far = np.minimum.accumulate(kernels)
    return total_cost_us(tuning_us, steps, best_so_far), best_so_far


def simulate(tuner, sweep_kernels, sweep_totals, sessions, probe_steps=0):
    handles = {name: tuner.create_handle(name) for name in MODES}
    print_history(tuner, handles)
    rng = np.random.default_rng(RANDOM_SEED)

    offline_rows = [] # one row per session and mode, 3000 in total.
    oracle_rows = [] # one (best cost, best stop) pair per session, 1000 in total.
    summed_cost_curve = np.zeros(CONFIGS_PER_SESSION) # 2000 zeros. Each session’s cost curve gets added in here, for the average later.
    advice = {name: [] for name in MODES} # probe only: raw recommendation for the first probe_steps steps

    for _ in range(sessions):
        # one fake session: random configs without repeats, like KTT's random searcher
        order = rng.choice(len(sweep_kernels), CONFIGS_PER_SESSION, replace=False)
        kernels = sweep_kernels[order] # kernel_us
        totals = sweep_totals[order] # total_us
        cost, best_so_far = cost_for_every_stop(kernels, totals)
        summed_cost_curve += cost

        # oracle: best possible stop for this session, with hindsight
        oracle_cost = cost.min()
        oracle_stop = cost.argmin() + 1 # gives the position of that value, + 1 == step number
        oracle_rows.append((oracle_cost, oracle_stop))

        # Ask the deployed tuner_api, step by step, where each mode (live, hybrid, hist) stops,
        # then store that stop, the best kernel found by then, its total cost and the oracle's cost.
        for name, handle in handles.items():
            stop, session_advice = tuner.run_session(handle, kernels, totals, probe_steps)
            row = {
                "mode": name,
                "stop": stop,
                "best": best_so_far[stop - 1],
                "cost_s": cost[stop - 1] / US_PER_S,
                "orc_s": oracle_cost / US_PER_S,
                "orc_stop": oracle_stop,
            }
            if probe_steps:
                # what the tuner said after its stop, up to the end of the probe
                advice_after_stop = session_advice[stop:probe_steps]
                row["changed_mind"] = (advice_after_stop >= WANTS_MORE).any()

                # did tuning on find a faster kernel than the one we had at the stop?
                best_at_stop = best_so_far[stop - 1]
                best_at_probe_end = best_so_far[probe_steps - 1]
                row["faster_after"] = stop < probe_steps and best_at_probe_end < best_at_stop

                advice[name].append(session_advice[:probe_steps])   # first probe_steps steps, for the median table
            offline_rows.append(row)

    for handle in handles.values():
        tuner.lib.release_kernel(handle)

    # average curve over all sessions; its minimum is the best fixed stop
    mean_cost_curve = summed_cost_curve / sessions
    oracle = pd.DataFrame(oracle_rows, columns=["cost_us", "stop"])
    return pd.DataFrame(offline_rows), oracle, mean_cost_curve, advice


def percent_worse(cost, reference):
    return (cost / reference - 1) * 100


def print_comparison(real, offline, oracle, mean_cost_curve):
    hindsight_cost = oracle.cost_us.mean() / US_PER_S
    hindsight_stop = oracle.stop.mean()
    fixed_cost = mean_cost_curve.min() / US_PER_S
    fixed_stop = mean_cost_curve.argmin() + 1

    print(f"oracle (GT): mean cost {hindsight_cost:.1f} s "
          f"(average GT TS {hindsight_stop:.0f}) | "
          f"best fixed TS {fixed_stop} -> {fixed_cost:.1f} s")
    print()

    print(TABLE_HEADER)

    for mode in MODES:
        is_this_mode = real["mode"] == mode      # True/False for each row
        real_sessions = real[is_this_mode]       # keep only the True rows

        is_this_mode = offline["mode"] == mode    # True/False for each row
        offline_sessions = offline[is_this_mode]  # keep only the True rows

        for label, sessions in [("REAL", real_sessions), ("offline", offline_sessions)]:
            mean_cost = sessions.cost_s.mean()

            # % more expensive than always stopping at the best fixed step
            vs_fixed = percent_worse(mean_cost, fixed_cost)

            # % more expensive than a perfect stop
            if label == "offline":
                # each simulated session vs. its own oracle, then averaged
                vs_hindsight = percent_worse(sessions.cost_s, sessions.orc_s).mean()
            else:
                # real sessions have no oracle of their own: average vs. average oracle
                vs_hindsight = percent_worse(mean_cost, hindsight_cost)

            print(TABLE_ROW.format(
                mode=mode,
                label=label,
                stop_median=sessions.stop.median(),
                stop_mean=sessions.stop.mean(),
                best_ms=sessions.best.mean() / US_PER_MS,
                cost_s=mean_cost,
                vs_fixed=vs_fixed,
                vs_hindsight=vs_hindsight,
            ))
    print()


def stop_percentiles(sessions):
    return np.percentile(sessions.stop, [10, 50, 90]).round(0)


def share_stopped_at_first_decision(sessions):
    return (sessions.stop == FIRST_DECISION_STEP).mean().round(2)


def print_spread(real, offline):

    for mode in MODES:
        sessions = real[real["mode"] == mode]
        cost_sd = sessions.cost_s.std()
        cost_se = cost_sd / np.sqrt(len(sessions))
        print(mode, "REAL stop p10/p50/p90:", stop_percentiles(sessions),
              f" cost sd {cost_sd:.1f} s, se {cost_se:.2f} s",
              f" stopped at first decision ({FIRST_DECISION_STEP}):",
              share_stopped_at_first_decision(sessions))

    for mode in MODES:
        sessions = offline[offline["mode"] == mode]
        print(mode, "OFFL stop p10/p50/p90:", stop_percentiles(sessions),
              f" at {FIRST_DECISION_STEP}:", share_stopped_at_first_decision(sessions))


def print_overtune(offline, advice):
    # Overtune probe: each mode's stop vs. the oracle, and what the raw recommendation
    # says when tuning goes on after the stop.
    offline = offline.assign(too_early=offline.stop < offline.orc_stop,
                             decline=percent_worse(offline.cost_s, offline.orc_s))
    summary = offline.groupby("mode", sort=False).agg(
        stop_median=("stop", "median"),
        oracle_median=("orc_stop", "median"),
        too_early=("too_early", "mean"),
        perf_decline=("decline", "mean"),
        changed_mind=("changed_mind", "mean"),
        faster_after=("faster_after", "mean"),
    )
    print("\novertune probe:")
    print(summary.round(2).to_string())

    report_columns = [step - 1 for step in REPORT_STEPS]
    median_advice = pd.DataFrame(
        {mode: np.median(np.array(advice[mode])[:, report_columns], axis=0) for mode in MODES},
        index=pd.Index(REPORT_STEPS, name="step"))
    print("\nmedian raw recommendation (more steps) at each step:")
    print(median_advice.to_string())

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sessions_csv = f"results_5050/overtune_sessions_{stamp}.csv"
    advice_csv = f"results_5050/overtune_advice_{stamp}.csv"
    offline.to_csv(sessions_csv, index=False)
    median_advice.to_csv(advice_csv)
    print(f"\nsaved: {sessions_csv}, {advice_csv}")


def print_session_overview(real):
    # Sanity check: sessions per mode, sessions not stopped by the library, median step overhead.
    sessions_per_mode = real.groupby("mode").size().to_dict()
    print("sessions per mode:", sessions_per_mode)
    broken = real.bad.sum()
    if broken == 0:
        print(f"all {len(real)} sessions ended properly (library said stop)")
    else:
        print(f"WARNING: {broken} of {len(real)} sessions did not end by the library's stop")

    print(f"per-step overhead median over sessions: {real.oh_med.median():.0f} us")


def main():
    parser = argparse.ArgumentParser(description="real vs. offline sessions of the deployed tuner")
    parser.add_argument("--probe", action="store_true", help="only the overtune probe")
    parser.add_argument("--sessions", type=int, default=SIMULATED_SESSIONS,
                        help=f"simulated sessions (default {SIMULATED_SESSIONS})")
    args = parser.parse_args()
    probe_steps = PROBE_STEPS if args.probe else 0

    # Kernel time and real per-step total (us) of every config; offline sessions are drawn from it.
    sweep_kernels, sweep_totals = read_reference_sweep()
    tuner = Tuner(os.environ.get("TUNER_LIB", TUNER_LIBRARY))
    offline, oracle, mean_cost_curve, advice = simulate(
        tuner, sweep_kernels, sweep_totals, args.sessions, probe_steps)

    if args.probe:
        print_overtune(offline, advice)          # overtune results only
        return

    # without --probe: real vs. offline comparison
    real = read_real_sessions()
    real.to_csv(os.path.join(SESSIONS_DIR, "..", "real_sessions.csv"), index=False)
    print_session_overview(real)
    print_comparison(real, offline, oracle, mean_cost_curve)
    print_spread(real, offline)


if __name__ == "__main__":
    main()
