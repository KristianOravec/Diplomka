# results_5050

Real-hardware experiments on the RTX 5050 (KTT ClTuneGemm, X = 10000, overhead 68 220 µs, fit_start 10).

| file | what |
|---|---|
| `sessions_1000_v2.tgz` | 3000 real sessions (1000 per mode), GSL fitter; main results |
| `sessions_1000_old.tgz` | first batch of 3000 sessions (older binary) |
| `ref_5050_run2/` | reference sweep over all 5788 configs: pool + per-step overhead (CUDA cache off) |
| `ref_nocache_full/`, `cache_on/` | reference sweeps with the CUDA JIT cache off / on (cache-effect comparison) |
| `analyze.py` | real sessions vs. offline C engine vs. oracle |
| `overhead_median.py` | median per-step overhead from a reference sweep |
| `cache_histograms.sh` | overhead histograms, cache on vs. off |

Run from the repo root (needs `libevaluator.so` and `raw-data/`):
```bash
tar xzf results_5050/sessions_1000_v2.tgz -C results_5050/
python3 results_5050/overhead_median.py results_5050/ref_5050_run2/5050-reference_steps.csv
python3 results_5050/analyze.py          # SESSIONS_DIR = "results_5050/sessions_1000_v2"
```
