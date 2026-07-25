#!/usr/bin/env python
"""Approximation-error scaling at progressively lower temperature.

Reviewer 2, point 5(ii): the empirical error-vs-N_s slopes in the universality
figure deviate from the theoretical -2 (e.g. -2.15 for sin(x)); confirm the
deviation is thermal by re-running at progressively lower T and showing the
slope approaches -2.

Same protocol as error_plots.py (friction 10, k=1, M=1, 20 data points,
t in [0,100]), repeated for T in TEMPS. Prediction evaluation is vectorized
(one lambdify per model instead of one per grid point), which does not change
any result.

Run from the repo root:  python paper_imgs/error_lowT.py
"""
import os
import sys
import json

sys.setrecursionlimit(100000)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torchsde
from scipy.stats import linregress

from src.model import GS3DE

TEMPS = [1e-2, 1e-3, 1e-4]
N_STICKS_LIST = [3, 4, 5, 6, 7, 8, 9]
BATCH = 8
N_POINTS = 20


def f_x2(x):
    return x ** 2


def f_x3(x):
    return x ** 3


def f_sin(x):
    return torch.sin(x)


def f_exp(x):
    return torch.exp(x / np.pi)


FUNCS = {'x^2': f_x2, 'x^3': f_x3, 'sin(x)': f_sin, 'exp(x)': f_exp}


def compute_error(args):
    func_name, ns, temp = args
    torch.manual_seed(0)
    func = FUNCS[func_name]
    u_i = torch.linspace(0, 2 * torch.pi, N_POINTS).reshape(-1, 1)
    y_i = func(u_i)
    bound = (torch.min(u_i, dim=0).values, torch.max(u_i, dim=0).values)

    sde = GS3DE([ns], bound, y_i.shape[1], friction=10, temp=temp, k=1, M=1)
    sde.update_data(u_i, y_i)
    ts = torch.linspace(0, 100, 100)
    theta0 = (torch.rand(size=(BATCH, sde.state_size)) - 0.5) * 3
    with torch.no_grad():
        thetas = torchsde.sdeint(sde, theta0, ts, method='euler')

    xg = torch.linspace(0, 2 * np.pi, 1000).reshape(-1, 1)
    pred_fn = sde.ypred(xg)
    y_true = func(xg.flatten()).numpy()
    errs = []
    for b in range(BATCH):
        q = [float(v) for v in thetas[-1, b, :sde.N]]
        pred = np.asarray(pred_fn(*q), dtype=float).ravel()
        errs.append(np.sum(np.abs(pred - y_true)) * (2 * np.pi / 1000))
    errs = np.array(errs)
    print(f"done {func_name} ns={ns} T={temp:g}: E={errs.mean():.4g}", flush=True)
    return {'func': func_name, 'ns': ns, 'temp': temp,
            'err_mean': float(errs.mean()), 'err_std': float(errs.std())}


def main():
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    result_file = os.path.join(REPO, 'data', 'error_lowT.json')

    jobs = [(fn, ns, T) for fn in FUNCS for ns in N_STICKS_LIST for T in TEMPS]
    results = []
    if os.path.exists(result_file):
        with open(result_file) as f:
            results = json.load(f)
        done = {(r['func'], r['ns'], r['temp']) for r in results}
        jobs = [j for j in jobs if j not in done]

    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(compute_error, j) for j in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())
            with open(result_file, 'w') as f:
                json.dump(results, f)

    # slopes
    slopes = {}
    for fn in FUNCS:
        for T in TEMPS:
            sel = sorted([r for r in results if r['func'] == fn and r['temp'] == T],
                         key=lambda r: r['ns'])
            lx = np.log10([r['ns'] for r in sel])
            ly = np.log10([r['err_mean'] for r in sel])
            fit = linregress(lx, ly)
            slopes[f"{fn}|{T:g}"] = {'slope': fit.slope, 'stderr': fit.stderr}
    with open(os.path.join(REPO, 'data', 'error_lowT_slopes.json'), 'w') as f:
        json.dump(slopes, f, indent=2)
    for key, v in slopes.items():
        print(f"{key}: slope = {v['slope']:.3f} +- {v['stderr']:.3f}")


if __name__ == '__main__':
    main()
