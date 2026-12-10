
import pandas as pd

MODES = ["live", "hybrid", "hist"]
OUT = "results_5050/stop_counts.txt"

results = pd.read_csv("results_5050/real_probe_gpu_results.csv")   # jeden riadok = režim × beh

with open(OUT, "w") as out:
    for mode in MODES:
        stops = results[results["mode"] == mode].stop
        counts = stops.value_counts().sort_index()                 # krok -> počet behov

        out.write(f"\n{mode}: súčet {counts.sum()} behov, {len(counts)} rôznych stopov, medián {stops.median():.0f}\n")
        out.write(f"{'krok':>5} {'behov':>6}\n")
        scale = 50 / counts.max()                                  # najvyšší stĺpec = 50 znakov
        for step, n in counts.items():
            out.write(f"{step:5} {n:6}  {'█' * max(1, round(n * scale))}\n")

print("uložené:", OUT)
