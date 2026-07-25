#!/usr/bin/env python
"""Plot multi-seed SS vs baselines comparison from data/baseline_compare.json.

Produces:
  figs/grid_plot_sde_vs_baselines.pdf  (2x4 grid, test-loss curves, mean +- std)
  data/baseline_table.json             (final train/test mean +- std, wall times)

Run from the repo root:  python paper_imgs/baseline_compare_plot.py
"""
import os
import sys
import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": "Times New Roman",
})
plt.rc('text.latex', preamble=r'\usepackage{amsmath, upgreek, nicefrac}')

# inferno-sampled categorical palette (CVD-separation validated); identity is
# additionally encoded with distinct markers and linestyles.
C_SS, C_SS0, C_MLP, C_ADAM = '#420a68', '#a82e5f', '#ea632a', '#fcae12'
C_SPL, C_GP, C_KRR = '#420a68', '#a82e5f', '#ea632a'

FUNC_ORDER = [
    r"\sin(x)+\cos(y)", r"x \cdot y", r"x^2 - y^2", r"\exp(-x^2-y^2)",
    r"\log(1+|x|)-\log(1+|y|)", r"\tanh(x \cdot y)", r"\sin(x \cdot y)",
    r"\cos(x)+\sin(y)",
]


def curves(runs, model, split):
    return np.array([r[model][split] for r in runs])


def finals(runs, model, split):
    return np.array([r[model][split] for r in runs])


def main():
    with open(os.path.join(REPO, 'data', 'baseline_compare.json')) as f:
        results = json.load(f)

    by_func = {}
    for r in results:
        by_func.setdefault(r['func'], []).append(r)

    n_epochs = len(results[0]['ss']['test'])
    epochs = np.arange(1, n_epochs + 1)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, func in enumerate(FUNC_ORDER):
        ax = axes[idx]
        runs = by_func[func]

        for model, color, marker, ls, label in [
                ('ss', C_SS, 'o', '-', 'SS'),
                ('ss_T0', C_SS0, 's', '--', r'SS ($T{=}0$)'),
                ('mlp_sgd', C_MLP, '^', '-.', 'MLP (SGD)'),
                ('mlp_adam', C_ADAM, 'v', ':', 'MLP (Adam)')]:
            cs = curves(runs, model, 'test')
            mean, std = cs.mean(axis=0), cs.std(axis=0)
            ax.plot(epochs, mean, marker=marker, linestyle=ls, color=color,
                    label=label, ms=5, markeredgecolor='k', markeredgewidth=0.3)
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18, lw=0)

        for model, color, ls, label in [
                ('spline', C_SPL, (0, (6, 2)), 'Spline (grid)'),
                ('gp', C_GP, (0, (1, 1)), r'GP Mat\'ern-$\nicefrac{1}{2}$'),
                ('krr', C_KRR, (0, (4, 1, 1, 1)), 'KRR (RBF)')]:
            fs = finals(runs, model, 'test')
            ax.axhline(fs.mean(), color=color, linestyle=ls, lw=1.2)
            ax.axhspan(fs.mean() - fs.std(), fs.mean() + fs.std(), color=color, alpha=0.08, lw=0)
            if idx == 0:
                ax.plot([], [], color=color, linestyle=ls, lw=1.2, label=label)

        ax.set_yscale('log')
        ax.set_title(rf"${func}$", fontsize=18)
        ax.tick_params(axis='both', which='major', labelsize=16)
        # three evenly-spaced integer ticks regardless of epoch count
        # (3/6/9 for 10 epochs, 6/12/18 for 20)
        ax.set_xticks([3 * n_epochs // 10, 6 * n_epochs // 10, 9 * n_epochs // 10])
        if idx // 4 == 1:
            ax.set_xlabel("Epoch", fontsize=18)
        if idx % 4 == 0:
            ax.set_ylabel("Test loss", fontsize=18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02),
               ncol=7, fontsize=14, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(REPO, 'figs', 'grid_plot_sde_vs_baselines.pdf')
    plt.savefig(out, bbox_inches='tight')
    print("saved", out)

    # ------- summary table (final-epoch losses and wall times, mean +- std)
    table = {}
    for model in ['ss', 'ss_T0', 'mlp_sgd', 'mlp_adam', 'spline', 'gp', 'krr', 'nn1']:
        rows = {}
        for func in FUNC_ORDER:
            runs = by_func[func]
            if model in ('ss', 'ss_T0', 'mlp_sgd', 'mlp_adam'):
                te = np.array([r[model]['test'][-1] for r in runs])
                tr = np.array([r[model]['train'][-1] for r in runs])
            else:
                te = finals(runs, model, 'test')
                tr = finals(runs, model, 'train')
            wall = np.array([r[model]['wall'] for r in runs])
            rows[func] = {'test_mean': te.mean(), 'test_std': te.std(),
                          'train_mean': tr.mean(), 'train_std': tr.std(),
                          'wall_mean': wall.mean(), 'wall_std': wall.std()}
        table[model] = rows
    with open(os.path.join(REPO, 'data', 'baseline_table.json'), 'w') as f:
        json.dump(table, f, indent=2)
    print("saved data/baseline_table.json")

    # quick text summary
    print(f"\n{'model':10s} {'test loss (avg over funcs)':28s} {'wall time [s]':>14s}")
    for model in table:
        te = np.mean([table[model][f]['test_mean'] for f in FUNC_ORDER])
        wl = np.mean([table[model][f]['wall_mean'] for f in FUNC_ORDER])
        print(f"{model:10s} {te:28.4f} {wl:14.2f}")


if __name__ == '__main__':
    main()
