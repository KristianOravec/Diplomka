# 3 obrázky (live, hybrid, hist): X = krok 1..300, Y = celkový čas (priemer cez 1000 behov),
# vyznačený celkový čas v mediáne krokov tuner_api a v mediáne ideálneho kroku.
#
# Potrebuje results_5050/real_probe_results.csv (výstup real_probe.py).
# Spustenie (z koreňa repa):  python3 results_5050/plot_modes_total_time.py
import glob

import matplotlib.pyplot as plt
import pandas as pd

from real_probe import PROBE_DIR, total_time

results = pd.read_csv("results_5050/real_probe_results.csv")
paths = glob.glob(PROBE_DIR + "/live_*/tuning_steps_*_probe.csv")
all_T = [total_time(pd.read_csv(path)) for path in paths]
mean_T = [sum(T[i] for T in all_T) / len(all_T) / 1e6 for i in range(300)]     # s
steps = list(range(1, 301))

for mode in results["mode"].unique():
    r = results[results["mode"] == mode]
    tuner_step = int(r.stop.median())
    ideal_step = int(r.ideal.median())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, mean_T, color="black")
    ax.plot(tuner_step, mean_T[tuner_step - 1], "o", color="tab:red", markersize=9,
            label=f"tuner_api (medián): krok {tuner_step}, {mean_T[tuner_step - 1]:.1f} s")
    ax.plot(ideal_step, mean_T[ideal_step - 1], "o", color="tab:green", markersize=9,
            label=f"ideálny krok (medián): krok {ideal_step}, {mean_T[ideal_step - 1]:.1f} s")
    ax.set_xlabel("krok")
    ax.set_ylabel("celkový čas [s]")
    ax.set_title(mode)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"results_5050/total_time_{mode}.png", dpi=150)
    print(f"ulozene: results_5050/total_time_{mode}.png")
