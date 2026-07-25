#!/usr/bin/env python
"""Multi-seed comparison of the SS model against MLPs and classical baselines
(runs the sweep, then produces figs/grid_plot_sde_vs_baselines.pdf and the
summary table data/baseline_table.json).

Addresses reviewer requests (Comms Phys, round 1):
  - multiple seeds with mean +- std error bands (R2.2i, R2.7i)
  - classical baselines: fixed-knot linear-spline least squares on the same
    grid, GP regression with a Matern-1/2 kernel, kernel ridge regression,
    and 1-nearest-neighbour (R2.2ii, R2.2iii)
  - a deterministic (T=0) SS variant (R1, role of stochasticity)
  - explicit MLP optimizer settings (R2.2iv) and wall-time per model (R2.2v)

Run from the repo root:  python paper_imgs/baseline_compare.py
"""
import os
import sys
import json
import time

sys.setrecursionlimit(100000)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchsde
from torch.utils.data import TensorDataset, DataLoader

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor

from src.model import FastGS3DE

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


N_TRAIN = 160
N_TEST = 160
N_EPOCHS = 20
BATCH_SIZE = 16
N_STICKS = torch.tensor([4, 4])
SEEDS = list(range(8))
EPS = 0.01

# MLP settings (reported in Methods): PyTorch default (Kaiming-uniform) init,
# MSE loss, batch size 16, N_EPOCHS epochs, no early stopping.
MLP_SGD_LR = 0.1
MLP_ADAM_LR = 0.01


def functions():
    return {
        r"\sin(x)+\cos(y)": lambda u: torch.sin(u[:, 0]) + torch.cos(u[:, 1]),
        r"x \cdot y": lambda u: u[:, 0] * u[:, 1],
        r"x^2 - y^2": lambda u: u[:, 0] ** 2 - u[:, 1] ** 2,
        r"\exp(-x^2-y^2)": lambda u: torch.exp(-(u[:, 0] ** 2 + u[:, 1] ** 2)),
        r"\log(1+|x|)-\log(1+|y|)": lambda u: torch.log1p(torch.abs(u[:, 0])) - torch.log1p(torch.abs(u[:, 1])),
        r"\tanh(x \cdot y)": lambda u: torch.tanh(u[:, 0] * u[:, 1]),
        r"\sin(x \cdot y)": lambda u: torch.sin(u[:, 0] * u[:, 1]),
        r"\cos(x)+\sin(y)": lambda u: torch.cos(u[:, 0]) + torch.sin(u[:, 1]),
    }


def make_data(func, seed):
    torch.manual_seed(seed)
    u_tr = torch.rand(N_TRAIN, 2)
    y_tr = (func(u_tr) + EPS * torch.randn(N_TRAIN)).unsqueeze(1)
    u_te = torch.rand(N_TEST, 2)
    y_te = (func(u_te) + EPS * torch.randn(N_TEST)).unsqueeze(1)
    return u_tr, y_tr, u_te, y_te


def mse(pred, y):
    pred = np.asarray(pred, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    return float(np.mean((pred - y) ** 2))


# ---------------------------------------------------------------- SS model
def train_ss(u_tr, y_tr, u_te, y_te, seed, temp):
    torch.manual_seed(seed + 10_000)
    u_cat = torch.cat([u_tr, u_te], dim=0)
    bound = (torch.min(u_cat, dim=0).values, torch.max(u_cat, dim=0).values)

    t0 = time.time()
    # FastGS3DE implements the identical equations of motion with numeric
    # design matrices instead of per-batch symbolic reconstruction (verified
    # to reproduce GS3DE trajectories to floating-point accuracy).
    sde = FastGS3DE(N_STICKS, bound, 1, friction=10, temp=temp, k=1, M=1)
    init_time = time.time() - t0

    # Prediction design matrices built once; reused at every epoch-end eval.
    pred_tr_fn = sde.ypred(u_tr)
    pred_te_fn = sde.ypred(u_te)

    loader = DataLoader(TensorDataset(u_tr, y_tr), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    ts = torch.linspace(0, 0.1, 2)
    theta0 = torch.rand(1, sde.state_size)

    train_curve, test_curve = [], []
    t0 = time.time()
    for _ in range(N_EPOCHS):
        for u_b, y_b in loader:
            sde.update_data(u_b, y_b)
            with torch.no_grad():
                thetas = torchsde.sdeint(sde, theta0, ts, method='euler')
            theta0 = thetas[-1, :]
        q = [float(v) for v in theta0[0, :sde.N]]
        train_curve.append(mse(pred_tr_fn(*q), y_tr))
        test_curve.append(mse(pred_te_fn(*q), y_te))
    wall = time.time() - t0
    return train_curve, test_curve, wall, init_time


# ---------------------------------------------------------------- MLPs
def train_mlp(u_tr, y_tr, u_te, y_te, seed, optimizer_name):
    torch.manual_seed(seed + 20_000)
    mlp = nn.Sequential(nn.Linear(2, int(torch.prod(N_STICKS))), nn.ReLU(),
                        nn.Linear(int(torch.prod(N_STICKS)), 1))
    if optimizer_name == 'sgd':
        opt = optim.SGD(mlp.parameters(), lr=MLP_SGD_LR)
    else:
        opt = optim.Adam(mlp.parameters(), lr=MLP_ADAM_LR)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(u_tr, y_tr), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    train_curve, test_curve = [], []
    t0 = time.time()
    for _ in range(N_EPOCHS):
        for u_b, y_b in loader:
            opt.zero_grad()
            loss = crit(mlp(u_b), y_b)
            loss.backward()
            opt.step()
        with torch.no_grad():
            train_curve.append(float(crit(mlp(u_tr), y_tr)))
            test_curve.append(float(crit(mlp(u_te), y_te)))
    wall = time.time() - t0
    return train_curve, test_curve, wall


# ------------------------------------------------------- classical baselines
def bilinear_design_matrix(u, bound, n_sticks):
    """Tensor-product piecewise-(bi)linear basis on the same fixed-knot grid
    used by the SS model. Least squares on this basis is exactly the SS
    equilibrium configuration."""
    u = np.asarray(u, dtype=float)
    lo = np.asarray(bound[0], dtype=float)
    hi = np.asarray(bound[1], dtype=float)
    ns = np.asarray(n_sticks, dtype=int)
    ell = (hi - lo) / ns
    n_vert = ns + 1
    i = np.clip(((u - lo) / ell).astype(int), 0, ns - 1)
    lam = (u - lo - i * ell) / ell
    N, d = u.shape
    n_basis = int(np.prod(n_vert))
    Phi = np.zeros((N, n_basis))
    from itertools import product as iproduct
    for offset in iproduct([0, 1], repeat=d):
        off = np.array(offset)
        w = np.prod(np.where(off == 0, 1 - lam, lam), axis=1)
        idx = np.ravel_multi_index(tuple((i + off).T), tuple(n_vert))
        np.add.at(Phi, (np.arange(N), idx), w)
    return Phi


def fit_spline(u_tr, y_tr, u_te, y_te, bound):
    t0 = time.time()
    Phi = bilinear_design_matrix(u_tr, bound, N_STICKS.numpy())
    # tiny ridge for vertices whose cells contain no data
    lam = 1e-8
    A = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
    coef = np.linalg.solve(A, Phi.T @ y_tr.numpy())
    wall = time.time() - t0
    Phi_te = bilinear_design_matrix(u_te, bound, N_STICKS.numpy())
    return mse(Phi @ coef, y_tr), mse(Phi_te @ coef, y_te), wall


def fit_gp(u_tr, y_tr, u_te, y_te):
    t0 = time.time()
    kern = ConstantKernel(1.0) * Matern(length_scale=0.3, nu=0.5) + WhiteKernel(1e-4)
    gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, n_restarts_optimizer=2)
    gp.fit(u_tr.numpy(), y_tr.numpy().ravel())
    wall = time.time() - t0
    return (mse(gp.predict(u_tr.numpy()), y_tr),
            mse(gp.predict(u_te.numpy()), y_te), wall)


def fit_krr(u_tr, y_tr, u_te, y_te):
    t0 = time.time()
    grid = {'alpha': [1e-4, 1e-2, 1.0], 'gamma': [0.5, 2.0, 8.0]}
    krr = GridSearchCV(KernelRidge(kernel='rbf'), grid, cv=3)
    krr.fit(u_tr.numpy(), y_tr.numpy().ravel())
    wall = time.time() - t0
    return (mse(krr.predict(u_tr.numpy()), y_tr),
            mse(krr.predict(u_te.numpy()), y_te), wall)


def fit_1nn(u_tr, y_tr, u_te, y_te):
    t0 = time.time()
    knn = KNeighborsRegressor(n_neighbors=1)
    knn.fit(u_tr.numpy(), y_tr.numpy().ravel())
    wall = time.time() - t0
    return (mse(knn.predict(u_tr.numpy()), y_tr),
            mse(knn.predict(u_te.numpy()), y_te), wall)


# ---------------------------------------------------------------- one run
def run_one(args):
    func_key, seed = args
    func = functions()[func_key]
    u_tr, y_tr, u_te, y_te = make_data(func, seed)
    u_cat = torch.cat([u_tr, u_te], dim=0)
    bound = (torch.min(u_cat, dim=0).values, torch.max(u_cat, dim=0).values)

    out = {'func': func_key, 'seed': seed}
    ss_tr, ss_te, ss_wall, ss_init = train_ss(u_tr, y_tr, u_te, y_te, seed, temp=1e-3)
    out['ss'] = {'train': ss_tr, 'test': ss_te, 'wall': ss_wall, 'init': ss_init}
    s0_tr, s0_te, s0_wall, s0_init = train_ss(u_tr, y_tr, u_te, y_te, seed, temp=0.0)
    out['ss_T0'] = {'train': s0_tr, 'test': s0_te, 'wall': s0_wall, 'init': s0_init}
    m_tr, m_te, m_wall = train_mlp(u_tr, y_tr, u_te, y_te, seed, 'sgd')
    out['mlp_sgd'] = {'train': m_tr, 'test': m_te, 'wall': m_wall}
    a_tr, a_te, a_wall = train_mlp(u_tr, y_tr, u_te, y_te, seed, 'adam')
    out['mlp_adam'] = {'train': a_tr, 'test': a_te, 'wall': a_wall}

    for name, fit in [('spline', lambda: fit_spline(u_tr, y_tr, u_te, y_te, bound)),
                      ('gp', lambda: fit_gp(u_tr, y_tr, u_te, y_te)),
                      ('krr', lambda: fit_krr(u_tr, y_tr, u_te, y_te)),
                      ('nn1', lambda: fit_1nn(u_tr, y_tr, u_te, y_te))]:
        tr, te, wall = fit()
        out[name] = {'train': tr, 'test': te, 'wall': wall}

    print(f"done: {func_key} seed {seed} "
          f"(SS test {ss_te[-1]:.4f}, spline {out['spline']['test']:.4f}, "
          f"GP {out['gp']['test']:.4f})", flush=True)
    return out


def main():
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    result_file = os.path.join(REPO, 'data', 'baseline_compare.json')
    jobs = [(fk, s) for fk in functions().keys() for s in SEEDS]

    results = []
    if os.path.exists(result_file):
        with open(result_file) as f:
            results = json.load(f)
        done = {(r['func'], r['seed']) for r in results}
        jobs = [j for j in jobs if j not in done]
        print(f"resuming: {len(done)} done, {len(jobs)} left")

    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())
            with open(result_file, 'w') as f:
                json.dump(results, f)
    print(f"saved {len(results)} runs to {result_file}")




# --------------------------------------------------------------- plotting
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


def make_plots():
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
    make_plots()
