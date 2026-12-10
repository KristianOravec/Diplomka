#!/usr/bin/env python3
# Why does live stop at 17? Replay a few sessions in one mode and show the first
# decisions (needs libtuner_debug.so built with -DTUNER_DEBUG=1, debug goes to stderr).
#
# Usage (from the repo root):
#   python3 results_5050/live_stop_debug.py [sessions=3] [mode=live] [steps=30]
import sys

import numpy as np

from analyze import CONFIGS_PER_SESSION, RANDOM_SEED, Tuner, read_reference_sweep

sessions = int(sys.argv[1]) if len(sys.argv) > 1 else 3
mode = sys.argv[2] if len(sys.argv) > 2 else "live"
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30

tuner = Tuner("libtuner_debug.so")
handle = tuner.create_handle(mode)
sweep_kernels, sweep_totals = read_reference_sweep()
rng = np.random.default_rng(RANDOM_SEED)                 # same sessions as analyze/probe

for session in range(sessions):
    order = rng.choice(len(sweep_kernels), CONFIGS_PER_SESSION, replace=False)[:steps]
    print(f"\n===== session {session}, {mode} =====", file=sys.stderr, flush=True)
    tuner.lib.reset_kernel(handle)
    for kernel, total in zip(sweep_kernels[order], sweep_totals[order]):
        tuner.lib.push_result(handle, kernel, total)
