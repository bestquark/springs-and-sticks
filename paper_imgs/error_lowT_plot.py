#!/usr/bin/env python
"""Plot the low-temperature error-scaling study from data/error_lowT.json.

Produces figs/error_analysis_lowT.pdf:
  left  — E vs N_s for sin(x) at each temperature (log-log, with slopes)
  right — fitted slope vs T for all four target functions, dashed line at -2

Run from the repo root:  python paper_imgs/error_lowT_plot.py
"""
import os
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": "Times New Roman",
})
plt.rc('text.latex', preamble=r'\usepackage{amsmath, upgreek}')

CMAP = plt.cm.inferno
LABELS = {'x^2': r'x^2', 'x^3': r'x^3', 'sin(x)': r'\sin(x)', 'exp(x)': r'\exp(x/\pi)'}
MARKERS = {'x^2': 'o', 'x^3': 's', 'sin(x)': '^', 'exp(x)': 'd'}


def main():
    with open(os.path.join(REPO, 'data', 'error_lowT.json')) as f:
        results = json.load(f)
    temps = sorted({r['temp'] for r in results}, reverse=True)
    funcs = ['x^2', 'x^3', 'sin(x)', 'exp(x)']
    tcolors = [CMAP(0.2 + 0.6 * i / max(len(temps) - 1, 1)) for i in range(len(temps))]

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))

    # left: sin(x) curves per temperature
    for i, T in enumerate(temps):
        sel = sorted([r for r in results if r['func'] == 'sin(x)' and r['temp'] == T],
                     key=lambda r: r['ns'])
        ns = [r['ns'] for r in sel]
        e = np.array([r['err_mean'] for r in sel])
        es = np.array([r['err_std'] for r in sel])
        fit = linregress(np.log10(ns), np.log10(e))
        axs[0].errorbar(ns, e, yerr=es, marker='o', ls='-', color=tcolors[i], capsize=3,
                        label=rf"$T=10^{{{int(np.log10(T))}}}$ [{fit.slope:.2f}$\pm${fit.stderr:.2f}]")
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[0].set_xlabel(r'$N_{\text{s}}$', fontsize=22)
    axs[0].set_ylabel(r'$E$', fontsize=22)
    axs[0].set_title(r'$f(x) = \sin(x)$', fontsize=20)
    axs[0].legend(title=r"$T$ [slope $\pm$ std.]", fontsize=13, title_fontsize=14)
    sel_ns = sorted({r['ns'] for r in results})
    axs[0].set_xticks(sel_ns)
    axs[0].set_xticklabels([str(n) for n in sel_ns])

    # right: slope vs T for all functions
    for func in funcs:
        slopes, errs = [], []
        for T in temps:
            sel = sorted([r for r in results if r['func'] == func and r['temp'] == T],
                         key=lambda r: r['ns'])
            fit = linregress(np.log10([r['ns'] for r in sel]),
                             np.log10([r['err_mean'] for r in sel]))
            slopes.append(fit.slope)
            errs.append(fit.stderr)
        ci = 0.2 + 0.6 * funcs.index(func) / (len(funcs) - 1)
        axs[1].errorbar(temps, slopes, yerr=errs, marker=MARKERS[func], ls='-',
                        color=CMAP(ci), capsize=3, ms=7,
                        label=rf"${LABELS[func]}$")
    axs[1].axhline(-2, color='k', ls='--', lw=1.2)
    axs[1].text(temps[len(temps)//2], -2, r'theory slope $-2$', fontsize=13,
                va='bottom', ha='center')
    axs[1].set_xscale('log')
    axs[1].set_xlabel(r'$T$', fontsize=22)
    axs[1].set_ylabel(r'fitted slope', fontsize=22)
    axs[1].legend(fontsize=14)

    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=16)
    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'error_analysis_lowT.pdf')
    plt.savefig(out, bbox_inches='tight')
    print("saved", out)


if __name__ == '__main__':
    main()
