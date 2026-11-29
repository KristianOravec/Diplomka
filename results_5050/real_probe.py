import glob
import ctypes
import os
import pandas as pd


TUNER_LIBRARY = "libtuner.so"
OVERHEAD_US = 68220
FIT_START = 10
HISTORY_GPU = b"5050"
HISTORY_FILE = b"gemm-reduced_output.csv"
HISTORY_TESTS = 1000

TUNER_MODES = {
    "live":   {"mode": 0, "k": 1.0},
    "hybrid": {"mode": 2, "k": 0.5},
    "hist":   {"mode": 1, "k": 0.0},
}
PROBE_DIR = "results_5050/sessions_probe_v1"
X = 10000                       # koľkokrát aplikácia celkovo spustí kernel
WANTS_MORE = 2                  # raw_est >= 2 = tuner by chcel tunovat dalej (1 = prakticky nic)


class KernelConfig(ctypes.Structure):
    _fields_ = [("total_kernel_runs", ctypes.c_uint64),
                ("overhead", ctypes.c_uint64),
                ("fit_start", ctypes.c_uint64),
                ("mode", ctypes.c_int),
                ("k", ctypes.c_double),
                ("hist_HW", ctypes.c_char_p),
                ("file_name", ctypes.c_char_p),
                ("hist_number_of_tests", ctypes.c_uint64)]


class Tuner:
    # knižnica libtuner.so: tie isté funkcie, aké volá ClTuneGemm
    def __init__(self, library_path):
        u64 = ctypes.c_uint64
        double = ctypes.c_double
        handle = ctypes.c_void_p

        self.lib = ctypes.CDLL(os.path.abspath(library_path))
        self.lib.initiate_kernel.restype = handle
        self.lib.initiate_kernel.argtypes = [ctypes.POINTER(KernelConfig), ctypes.c_char_p, ctypes.c_void_p]
        self.lib.push_result.argtypes = [handle, double, double]
        self.lib.find_number_of_steps_that_should_be_tuning.restype = u64
        self.lib.find_number_of_steps_that_should_be_tuning.argtypes = [handle]
        self.lib.tuner_raw_recommendation.restype = u64
        self.lib.tuner_raw_recommendation.argtypes = [handle]
        self.lib.reset_kernel.argtypes = [handle]

    def create_handle(self, mode_name):
        settings = TUNER_MODES[mode_name]
        config = KernelConfig(
            total_kernel_runs=X,
            overhead=OVERHEAD_US,
            fit_start=FIT_START,
            mode=settings["mode"],
            k=settings["k"],
            hist_HW=HISTORY_GPU,
            file_name=HISTORY_FILE,
            hist_number_of_tests=HISTORY_TESTS,
        )
        return self.lib.initiate_kernel(ctypes.byref(config), mode_name.encode(), None)



def find_stop(run):
    # prvý krok, kde je budget 0 = kde tuner zastavil
    for step, budget in zip(run.step, run.budget):
        if budget == 0:
            return step
    return None                 # tuner v 300 krokoch nezastavil


def total_time(run):
    # T pre stop po kroku 1, 2, ..., 300 (zoznam 300 čísel)
    T = []
    spent_on_tuning = 0
    best_so_far = float("inf")
    for step, kernel_us, total_us in zip(run.step, run.kernel_us, run.total_us):
        spent_on_tuning = spent_on_tuning + total_us
        best_so_far = min(kernel_us, best_so_far)
        T.append(spent_on_tuning + (X - step) * best_so_far)
    return T


def after_stop(run, stop, raw_est):
    # čo sa stalo po stope: prišiel rýchlejší kernel? chcel tuner tunovať ďalej?
    best_at_stop = float("inf")
    faster_after = False
    changed_mind = False
    for step, kernel_us in zip(run.step, run.kernel_us):
        if step <= stop:
            best_at_stop = min(best_at_stop, kernel_us)
        else:
            if kernel_us < best_at_stop:
                faster_after = True
            if raw_est[step - 1] >= WANTS_MORE:
                changed_mind = True
    return faster_after, changed_mind

def evaluate(mode, run, T, stop, raw):
    best_T = min(T)
    faster_after, changed_mind = after_stop(run, stop, raw)
    return {
        "mode": mode,
        "stop": stop,
        "ideal": T.index(best_T) + 1,
        "decline": (T[stop - 1] / best_T - 1) * 100,
        "faster_after": faster_after,
        "changed_mind": changed_mind,
    }

def replay(tuner, handle, run):
    tuner.lib.reset_kernel(handle)
    kernels_us = list(run.kernel_us)
    overheads_us = list(run.overhead_us)
    totals_us = list(run.total_us)

    stop = None
    raw = []

    def ask(step):
        nonlocal stop
        if stop is None and tuner.lib.find_number_of_steps_that_should_be_tuning(handle) == 0: # getter na budget je find_number_of..
            stop = step # prvy stop si zapamatame, zvysne ignorujeme
        raw.append(tuner.lib.tuner_raw_recommendation(handle))

    for i in range(len(kernels_us)): # prejde vsetkych 300 krokov
        step = i + 1
        if step == 1:
            continue # kedze v ClTuneGemm
        if step == 2:
            tuner.lib.push_result(handle, kernels_us[0], kernels_us[0] + overheads_us[1]) # posleme kernel kroku 1 a overhead kroku 2 namiesto jeho vlastneho ktory je nafuknuty (realne to je asi overengineering)
            ask(1) # nie je tu continue lebo treba poslat aj druhy krok, nie len odlozeny prvy krok
        tuner.lib.push_result(handle, kernels_us[i], totals_us[i])
        ask(step)

    return stop, raw

def print_table(results, title):
    early = "podiel behov kde zastavil pred idealom"
    faster = "kde po stope prisiel rychlejsi kernel"
    wanted = "kde tuner po stope chcel pokracovat (raw_est >= 2)"
    print()
    print(title)
    print(f"{'rezim':8} {'stop':>5} {'ideal':>6} {'horsie':>8} {early:>{len(early)}} {faster:>{len(faster)}} {wanted:>{len(wanted)}}")
    for mode in results["mode"].unique():
        r = results[results["mode"] == mode]
        print(f"{mode:8} {r.stop.median():5.0f} {r.ideal.median():6.0f} "
              f"{r.decline.mean():7.1f}% "
              f"{(r.stop < r.ideal).mean() * 100:{len(early) - 1}.1f}% "
              f"{r.faster_after.mean() * 100:{len(faster) - 1}.1f}% "
              f"{r.changed_mind.mean() * 100:{len(wanted) - 1}.1f}%")


if __name__ == "__main__":
    MODES = ["live", "hybrid", "hist"]
    tuner = Tuner(TUNER_LIBRARY)
    handles = {mode: tuner.create_handle(mode) for mode in MODES}   # jeden tuner na režim

    """
    # --- 1. replay: všetky režimy na tých istých 1000 live behoch (párové porovnanie) ---
    live_paths = glob.glob(PROBE_DIR + "/live_*/tuning_steps_*_probe.csv")
    print("Počet live behov:", len(live_paths))

    rows = []
    no_stop = {mode: 0 for mode in MODES}
    for path in live_paths:
        run = pd.read_csv(path)                      # 300 krokov
        T = total_time(run)                          # T(s) závisí len od dát, nie od režimu -> raz
        for mode in MODES:
            stop, raw = replay(tuner, handles[mode], run)
            if stop is None:                         # v 300 krokoch nezastavil
                no_stop[mode] = no_stop[mode] + 1
                continue
            rows.append(evaluate(mode, run, T, stop, raw))

    results = pd.DataFrame(rows)
    print_table(results, "Replay (všetky režimy na tých istých 1000 live behoch):")
    print("Nezastavil v 300 krokoch:", no_stop)
    print("Ideál presne na kroku 300:", (results.ideal == 300).sum())
    results.to_csv("results_5050/real_probe_results.csv", index=False)
    """


    # --- 2. GPU: každý režim na svojich 1000 behoch, stop a raw_est z CSV ---
    #        + kontrola: dá replay rovnaký stop ako GPU?
    gpu_rows = []
    replay_matches_gpu = {mode: 0 for mode in MODES}
    no_stop = {mode: 0 for mode in MODES}
    for mode in MODES:
        mode_paths = glob.glob(PROBE_DIR + f"/{mode}_*/tuning_steps_*_probe.csv")
        for path in mode_paths:
            run = pd.read_csv(path)
            stop = find_stop(run)                                  # stop, ktorý tuner povedal na GPU
            replay_stop, replay_raw = replay(tuner, handles[mode], run)
            if replay_stop == stop:
                replay_matches_gpu[mode] = replay_matches_gpu[mode] + 1
            if stop is None:                                       # GPU do 300 krokov nezastavilo
                no_stop[mode] = no_stop[mode] + 1
                continue
            T = total_time(run)
            row = evaluate(mode, run, T, stop, list(run.raw_est))  # GPU stop + GPU odhady
            row["replay_stop"] = replay_stop                       # check replay vs GPU
            row["run"] = path.split("/")[-2]                       # napr. hybrid_104
            gpu_rows.append(row)

    gpu_results = pd.DataFrame(gpu_rows)
    print_table(gpu_results, "GPU (kazdy rezim na vlastnych 1000 behoch):")
    print("Replay = stop na GPU:", replay_matches_gpu)
    print("Nezastavil v 300 krokoch:", no_stop)
    print("Ideal presne na kroku 300:", (gpu_results.ideal == 300).sum())
    gpu_results.to_csv("results_5050/real_probe_gpu_results.csv", index=False)
    print("\nulozene: results_5050/real_probe_gpu_results.csv")


    # --- 3. zig-zag: každý režim (replay) na dátach každého režimu, 3 × 3 ---
    cross_rows = []
    for data in MODES:                                             # z ktorého priečinka sú dáta
        data_paths = glob.glob(PROBE_DIR + f"/{data}_*/tuning_steps_*_probe.csv")
        for n, path in enumerate(data_paths, start=1):
            run = pd.read_csv(path)
            T = total_time(run)                                    # raz pre beh, rovnaké pre všetky režimy
            for mode in MODES:
                stop, raw = replay(tuner, handles[mode], run)
                if stop is None:                                   # replay do 300 nezastavil
                    continue
                row = evaluate(mode, run, T, stop, raw)
                row["data"] = data
                row["run"] = path.split("/")[-2]
                cross_rows.append(row)
            if n % 250 == 0:
                print(f"  dáta {data}: {n}/{len(data_paths)}", flush=True)

    cross = pd.DataFrame(cross_rows)
    cross.to_csv("results_5050/real_probe_cross_results.csv", index=False)

    print("\nZig-zag: horsie % (riadok = rezim, stĺpec = data)")
    print(cross.pivot_table(index="mode", columns="data", values="decline", aggfunc="mean")
                   .reindex(index=MODES, columns=MODES).round(1).to_string())
    print("\nZig-zag: median stopu (riadok = režim, stĺpec = dáta)")
    print(cross.pivot_table(index="mode", columns="data", values="stop", aggfunc="median")
                   .reindex(index=MODES, columns=MODES).to_string())
    print("\nMedián idealu pre kazde data:")
    print(cross.groupby("data").ideal.median().reindex(MODES).to_string())
    print_table(cross, "Vsetky data spolu (3000 behov na rezim):")
    print("\nulozené: results_5050/real_probe_cross_results.csv")
