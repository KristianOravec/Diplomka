import glob
import pandas as pd
from analyze import TUNER_LIBRARY, Tuner
import numpy as np
from analyze import PROBE_STEPS, read_reference_sweep, cost_for_every_stop

SESSION_DIR = "results_5050/sessions_1000_v2"

path = glob.glob(SESSION_DIR + "/live_1/tuning_steps_*.csv")[0]
print("File: ", path)

steps = pd.read_csv(path)


from analyze import TUNER_LIBRARY, Tuner

# ten istý tuner, ktorý používa analyze.py (a ClTuneGemm na GPU)
tuner = Tuner(TUNER_LIBRARY)
handle = tuner.create_handle("live")       # tento beh bol live
tuner.lib.reset_kernel(handle)

for step, kernel, total, real_budget in zip(steps.step, steps.kernel_us, steps.total_us, steps.budget):
    tuner.lib.push_result(handle, kernel, total)
    our_budget = tuner.lib.find_number_of_steps_that_should_be_tuning(handle)
    print(step, kernel, total, real_budget, our_budget)



sweep_kernels, sweep_totals = read_reference_sweep()
rng = np.random.default_rng(1)
real_stop = len(steps)
missing = PROBE_STEPS - real_stop


order = rng.choice(len(sweep_kernels), missing, replace=False)
extra_kernels = sweep_kernels[order]
extra_totals = sweep_totals[order]

print("Missing:", missing)
print("EXTRA KERNELS: ", extra_kernels)
print("EXTRA TOTALS: ", extra_totals)
assert len(extra_totals) == missing
assert len(extra_kernels) == missing


advice_after_stop = []
for kernel, total in zip(extra_kernels, extra_totals):
    tuner.lib.push_result(handle, kernel, total)
    advice_after_stop.append(tuner.lib.tuner_raw_recommendation(handle))

print("realny stop: ", real_stop)
print("pokracovanie krokov:", len(extra_kernels))
print("raw_est po stope: ", advice_after_stop)


kernels = np.concatenate([steps.kernel_us.values, extra_kernels])
totals = np.concatenate([steps.total_us.values, extra_totals])


cost, best_so_far = cost_for_every_stop(kernels, totals)

oracle_stop = cost.argmin() + 1 # index
oracle_cost = cost.min() # minimalna hodnota v poli
real_cost = cost[real_stop - 1]

print("ideálny stop:", oracle_stop)
print(f"cena pri reálnom stope: {real_cost / 1e6:.1f} s")
print(f"cena pri ideálnom stope: {oracle_cost / 1e6:.1f} s")
print(f"o koľko horšie: {(real_cost / oracle_cost - 1) * 100:.1f} %")
