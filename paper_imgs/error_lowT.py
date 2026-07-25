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

import matplotlib.pyplot as plt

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




# --------------------------------------------------------------- plotting
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": "Times New Roman",
})
plt.rc('text.latex', preamble=r'\usepackage{amsmath, upgreek}')

CMAP = plt.cm.inferno
LABELS = {'x^2': r'x^2', 'x^3': r'x^3', 'sin(x)': r'\sin(x)', 'exp(x)': r'\exp(x/\pi)'}
MARKERS = {'x^2': 'o', 'x^3': 's', 'sin(x)': '^', 'exp(x)': 'd'}
NP_FUNCS = {'x^2': lambda x: x ** 2, 'x^3': lambda x: x ** 3,
            'sin(x)': np.sin, 'exp(x)': lambda x: np.exp(x / np.pi)}

XG = np.linspace(0, 2 * np.pi, 4000)
DX = 2 * np.pi / 4000


def design(u, ns):
    ell = 2 * np.pi / ns
    i = np.clip((u / ell).astype(int), 0, ns - 1)
    lam = (u - i * ell) / ell
    Phi = np.zeros((len(u), ns + 1))
    Phi[np.arange(len(u)), i] = 1 - lam
    Phi[np.arange(len(u)), i + 1] = lam
    return Phi


def lsq_error(f, ns, n_data=20):
    """L1 error of the least-squares linear-spline fit (= SS equilibrium)."""
    u = np.linspace(0, 2 * np.pi, n_data)
    c = np.linalg.lstsq(design(u, ns), f(u), rcond=None)[0]
    return np.sum(np.abs(design(XG, ns) @ c - f(XG))) * DX


def make_plots():
    with open(os.path.join(REPO, 'data', 'error_lowT.json')) as f:
        results = json.load(f)
    temps = sorted({r['temp'] for r in results}, reverse=True)
    tcolors = [CMAP(0.2 + 0.5 * i / max(len(temps) - 1, 1)) for i in range(len(temps))]
    tmarkers = ['o', 's', '^']

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))

    # left: sin(x) SS curves per temperature + exact LSQ optimum
    ns_all = sorted({r['ns'] for r in results})
    for i, T in enumerate(temps):
        sel = sorted([r for r in results if r['func'] == 'sin(x)' and r['temp'] == T],
                     key=lambda r: r['ns'])
        ns = [r['ns'] for r in sel]
        e = np.array([r['err_mean'] for r in sel])
        es = np.array([r['err_std'] for r in sel])
        fit = linregress(np.log10(ns), np.log10(e))
        axs[0].errorbar(ns, e, yerr=es, marker=tmarkers[i], ls='none',
                        color=tcolors[i], capsize=3, ms=8, markeredgecolor='k',
                        markeredgewidth=0.3,
                        label=rf"SS, $T=10^{{{int(np.log10(T))}}}$ [{fit.slope:.2f}$\pm${fit.stderr:.2f}]")
    e_lsq = [lsq_error(np.sin, ns) for ns in ns_all]
    fit = linregress(np.log10(ns_all), np.log10(e_lsq))
    axs[0].plot(ns_all, e_lsq, 'k-', lw=1.4,
                label=rf"least-squares optimum [{fit.slope:.2f}$\pm${fit.stderr:.2f}]")
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[0].set_xlabel(r'$N_{\text{s}}$', fontsize=22)
    axs[0].set_ylabel(r'$E$', fontsize=22)
    axs[0].set_title(r'$f(x) = \sin(x)$', fontsize=20)
    axs[0].set_xticks(ns_all)
    axs[0].set_xticklabels([str(n) for n in ns_all])
    axs[0].legend(fontsize=13)

    # right: fitted slope of the exact optimum vs upper end of the N_s range
    nmax_list = [9, 15, 25, 40, 60, 90]
    for j, func in enumerate(['x^2', 'x^3', 'sin(x)', 'exp(x)']):
        f = NP_FUNCS[func]
        slopes, errs = [], []
        for nmax in nmax_list:
            ns_list = np.unique(np.round(
                np.logspace(np.log10(3), np.log10(nmax), 10)).astype(int))
            e = [lsq_error(f, ns, n_data=max(200, 4 * nmax)) for ns in ns_list]
            fit = linregress(np.log10(ns_list), np.log10(e))
            slopes.append(fit.slope)
            errs.append(fit.stderr)
        ci = 0.2 + 0.6 * j / 3
        axs[1].errorbar(nmax_list, slopes, yerr=errs, marker=MARKERS[func], ls='-',
                        color=CMAP(ci), capsize=3, ms=7, markeredgecolor='k',
                        markeredgewidth=0.3, label=rf"${LABELS[func]}$")
    axs[1].axhline(-2, color='k', ls='--', lw=1.2)
    axs[1].set_xscale('log')
    axs[1].set_xticks(nmax_list)
    axs[1].set_xticklabels([str(n) for n in nmax_list])
    axs[1].set_xlabel(r'upper end of $N_{\text{s}}$ fit range', fontsize=20)
    axs[1].set_ylabel(r'fitted slope', fontsize=22)
    axs[1].legend(fontsize=14)

    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=16)
    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'error_analysis_lowT.pdf')
    plt.savefig(out, bbox_inches='tight')
    print("saved", out)

    # print SS vs LSQ agreement across temps for the record
    for func in ['x^2', 'x^3', 'sin(x)', 'exp(x)']:
        for T in temps:
            sel = sorted([r for r in results if r['func'] == func and r['temp'] == T],
                         key=lambda r: r['ns'])
            e_ss = np.array([r['err_mean'] for r in sel])
            e_th = np.array([lsq_error(NP_FUNCS[func], r['ns']) for r in sel])
            rel = np.max(np.abs(e_ss - e_th) / e_th)
            print(f"{func:8s} T={T:g}: max rel. diff SS vs LSQ optimum = {rel:.3%}")



if __name__ == '__main__':
    main()
    make_plots()
