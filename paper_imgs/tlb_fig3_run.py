#!/usr/bin/env python
"""Dedicated data run for Fig. 3 (temp_vary): gamma=1, N_s=1, f(x)=cos(x),
T in logspace(-1, 2, 5) (uniform log steps, as in the published figure), and
8x10^3 trajectories per configuration for a stable Jarzynski estimate and
stable kNN KL lines. Common random numbers (fixed seed) across k values keep
neighbouring estimates correlated, which further smooths the curves.

Writes data/tlb_fig3.pkl. Run from the repo root.
"""
import os
import sys
import pickle

sys.setrecursionlimit(100000)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import tlb_jarzynski
from tlb_jarzynski import run_config, K_VALUES

tlb_jarzynski.N_TRAJ = 8000

TEMPS = np.logspace(-1, 2, 5)


def main():
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    result_file = os.path.join(REPO, 'data', 'tlb_fig3.pkl')

    jobs = [(1, 1.0, float(T), float(k)) for T in TEMPS for k in K_VALUES]
    results = {}
    if os.path.exists(result_file):
        with open(result_file, 'rb') as f:
            results = pickle.load(f)
        jobs = [j for j in jobs if j not in results]
        print(f"resuming: {len(results)} done, {len(jobs)} left")

    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=4) as ex:
        fut2job = {ex.submit(run_config, j): j for j in jobs}
        for n_done, fut in enumerate(as_completed(fut2job), 1):
            results[fut2job[fut]] = fut.result()
            if n_done % 10 == 0 or n_done == len(fut2job):
                with open(result_file, 'wb') as f:
                    pickle.dump(results, f)
    with open(result_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"saved {len(results)} configs to {result_file}")


if __name__ == '__main__':
    main()
