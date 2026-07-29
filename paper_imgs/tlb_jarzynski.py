#!/usr/bin/env python
"""TLB scaling with expressivity/environment + Jarzynski estimator diagnostics.

Addresses reviewer requests (Comms Phys, round 1):
  - R2.4(i): explicit timescale in Delta F_min ~ kb T gamma nu tau (units)
  - R2.4(ii): Landauer/KL decomposition of the measured free energy
  - R2.4(iii): number of trajectories, work computation, convergence
    diagnostics of the Jarzynski estimator (sample-size dependence and
    cumulant estimator)

Protocol (same as the paper): f(x)=cos(x) sampled at N=20 points in [0,2pi],
one-dimensional sticks grid, random uniform initialization theta_0 ~ U[0,1),
relaxation for tau=5 time units (1000 Euler-Maruyama steps), work computed by
integrating dW/dt = M(a . v) along each trajectory, free energy from the
Jarzynski equality over n_traj=1000 trajectories.

Stage A: N_s in 1..6, k=M in logspace(-30,-15,12), gamma=1, T=1.
Stage B: gamma in logspace(-1,1,5) x T in logspace(-1,2,5), N_s=1, same k sweep.

Run from the repo root:  python paper_imgs/tlb_jarzynski.py
"""
import os
import sys
import pickle

sys.setrecursionlimit(100000)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torchsde
from scipy.integrate import simpson

from src.model import GS3DE, FastGS3DE

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import logsumexp, digamma
from sklearn.neighbors import NearestNeighbors


N_TRAJ = 1000
T_SIZE = 1000
TAU = 5.0
N_POINTS = 20
K_VALUES = np.logspace(-30, -15, 12)

NS_LIST = [1, 2, 3, 4, 5, 6]          # stage A (gamma=1, T=1)
GAMMAS = np.logspace(-1, 1, 5)        # stage B (N_s=1)
TEMPS_B = np.logspace(-1, 2, 5)


def run_config(args):
    ns, gamma, temp, k = args
    torch.manual_seed(0)
    u_i = torch.linspace(0, 2 * torch.pi, N_POINTS).reshape(-1, 1)
    y_i = torch.cos(u_i)
    bound = (torch.min(u_i, dim=0).values, torch.max(u_i, dim=0).values)

    sde = GS3DE([ns], bound, 1, friction=gamma, temp=temp, k=k, M=k)
    sde.update_data(u_i, y_i)
    ts = torch.linspace(0, TAU, T_SIZE)
    theta0 = torch.rand(size=(N_TRAJ, sde.state_size))
    with torch.no_grad():
        thetas = torchsde.sdeint(sde, theta0, ts, method='euler')

    dworks = torch.stack([sde.dw(thetas[:, i, :]) for i in range(N_TRAJ)], dim=1)
    works = simpson(dworks.numpy(), x=ts.numpy(), axis=0)

    losses = np.array([float(sde.loss(thetas[-1:, i, :], u_i, y_i)) for i in range(N_TRAJ)])
    out = {
        'ns': ns, 'gamma': gamma, 'temp': temp, 'k': k,
        'works': works.astype(np.float64),
        'loss_mean': float(losses.mean()), 'loss_std': float(losses.std()),
        'theta_init': theta0.numpy().astype(np.float32),
        'theta_final': thetas[-1].numpy().astype(np.float32),
        'nu_v': int(sde.state_size) // 2, 'kb': float(sde.kb), 'tau': TAU,
    }
    print(f"done ns={ns} gamma={gamma:g} T={temp:g} k={k:.2e} "
          f"loss={out['loss_mean']:.3f}", flush=True)
    return out


def main():
    os.makedirs(os.path.join(REPO, 'data'), exist_ok=True)
    result_file = os.path.join(REPO, 'data', 'tlb_jarzynski.pkl')

    jobs = [(ns, 1.0, 1.0, k) for ns in NS_LIST for k in K_VALUES]
    jobs += [(1, g, T, k) for g in GAMMAS for T in TEMPS_B for k in K_VALUES]
    # dedupe (stage B contains gamma=1,T=1,ns=1 which stage A already has)
    jobs = sorted(set(jobs))

    results = {}
    if os.path.exists(result_file):
        with open(result_file, 'rb') as f:
            results = pickle.load(f)
        jobs = [j for j in jobs if j not in results]
        print(f"resuming: {len(results)} done, {len(jobs)} left")

    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=10) as ex:
        fut2job = {ex.submit(run_config, j): j for j in jobs}
        n_done = 0
        for fut in as_completed(fut2job):
            results[fut2job[fut]] = fut.result()
            n_done += 1
            if n_done % 20 == 0 or n_done == len(fut2job):
                with open(result_file, 'wb') as f:
                    pickle.dump(results, f)
    with open(result_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"saved {len(results)} configs to {result_file}")




# ---------------------------------------------------- fig 3 high-statistics run
FIG3_N_TRAJ = 8000
FIG3_TEMPS = np.logspace(-1, 2, 5)   # uniform log steps, as in the paper


def run_fig3():
    """Dedicated data for the temp_vary figure: gamma=1, N_s=1, 8x10^3
    trajectories per configuration for stable Jarzynski/KL estimates."""
    global N_TRAJ
    result_file = os.path.join(REPO, 'data', 'tlb_fig3.pkl')
    jobs = [(1, 1.0, float(T), float(k)) for T in FIG3_TEMPS for k in K_VALUES]
    results = {}
    if os.path.exists(result_file):
        with open(result_file, 'rb') as f:
            results = pickle.load(f)
        jobs = [j for j in jobs if j not in results]
        print(f"fig3: resuming, {len(results)} done, {len(jobs)} left")
    if jobs:
        n_traj_orig, N_TRAJ = N_TRAJ, FIG3_N_TRAJ
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=4) as ex:
            fut2job = {ex.submit(run_config, j): j for j in jobs}
            for fut in as_completed(fut2job):
                results[fut2job[fut]] = fut.result()
                with open(result_file, 'wb') as f:
                    pickle.dump(results, f)
        N_TRAJ = n_traj_orig
    print(f"fig3: {len(results)} configs in {result_file}")


# ------------------------------------------------- fig 4 high-statistics runs
# Protocol for the TLB figure: tau = 50 so that the observation window covers
# many relaxation times for every gamma shown (at tau = 5 the small-gamma
# cells are not equilibrated, which suppresses the dissipated work by the
# computable transient factor f(gamma*tau) below and bends the heatmap level
# sets). Uses FastGS3DE (identical dynamics, no symbolic algebra) and many
# trajectories; the plateau Delta F is extracted with the second-order
# cumulant estimator, which is exact for the Gaussian work statistics at the
# plateau and converges as 1/sqrt(n) without the tail-sampling bias of the
# exponential estimator.
FIG4_TAU = 50.0
FIG4_TSIZE = 10000
FIG4_KS = K_VALUES[:4]                  # plateau (smallest scales) only
FIG4A_NTRAJ = 8000
FIG4B_NTRAJ = 2000   # cumulant s.e. ~ dF*sqrt(2/n): <2% per cell after k-averaging
GAMMAS9 = np.logspace(-1, 1, 9)         # dense heatmap grid
TEMPS9 = np.logspace(-1, 2, 9)
CHUNK = 2000                            # trajectories per sdeint call (memory)


def tau_eff_factor(gamma, tau):
    """Finite-window transient factor: <friction work> = gamma nu kbT tau * f,
    f(x) = 1 - (1 - exp(-2x))/(2x) with x = gamma*tau (OU velocity variance
    relaxing from a cold start at rate 2*gamma)."""
    x = gamma * tau
    return 1.0 - (1.0 - np.exp(-2.0 * x)) / (2.0 * x)


def works_from_paths(sde, thetas, ts):
    """Vectorized work integral W = int M (a . v) dt for a batch of paths
    thetas of shape (t_size, n_traj, state)."""
    t_size, n_traj, _ = thetas.shape
    N = sde.N
    dwdt = np.empty((t_size, n_traj))
    for lo in range(0, t_size, 1000):
        hi = min(lo + 1000, t_size)
        blk = thetas[lo:hi].reshape(-1, 2 * N)
        acc = sde._accel(blk[:, :N], blk[:, N:]).reshape(hi - lo, n_traj, N)
        v = blk[:, N:].reshape(hi - lo, n_traj, N).to(torch.float64)
        dwdt[lo:hi] = ((acc * v).sum(-1) * sde.M).numpy()
    return simpson(dwdt, x=ts.numpy(), axis=0)


def run_config_fig4(args):
    ns, gamma, temp, k, n_traj = args
    u_i = torch.linspace(0, 2 * torch.pi, N_POINTS).reshape(-1, 1)
    y_i = torch.cos(u_i)
    bound = (torch.min(u_i, dim=0).values, torch.max(u_i, dim=0).values)
    sde = FastGS3DE([ns], bound, 1, friction=gamma, temp=temp, k=k, M=k)
    sde.update_data(u_i, y_i)
    ts = torch.linspace(0, FIG4_TAU, FIG4_TSIZE)

    works = []
    for ci in range(0, n_traj, CHUNK):
        torch.manual_seed(1000 + ci)
        theta0 = torch.rand(size=(min(CHUNK, n_traj - ci), sde.state_size))
        with torch.no_grad():
            thetas = torchsde.sdeint(sde, theta0, ts, method='euler')
        works.append(works_from_paths(sde, thetas, ts))
        del thetas
    works = np.concatenate(works)
    out = {'ns': ns, 'gamma': gamma, 'temp': temp, 'k': k,
           'works': works.astype(np.float64), 'nu_v': int(sde.state_size) // 2,
           'kb': float(sde.kb), 'tau': FIG4_TAU}
    print(f"fig4 done ns={ns} gamma={gamma:g} T={temp:g} k={k:.2e}", flush=True)
    return out


def _run_fig4_stage(result_file, jobs, workers):
    results = {}
    if os.path.exists(result_file):
        with open(result_file, 'rb') as f:
            results = pickle.load(f)
        jobs = [j for j in jobs if j not in results]
        print(f"{os.path.basename(result_file)}: resuming, {len(results)} done, {len(jobs)} left")
    if jobs:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut2job = {ex.submit(run_config_fig4, j): j for j in jobs}
            for n_done, fut in enumerate(as_completed(fut2job), 1):
                results[fut2job[fut]] = fut.result()
                if n_done % 10 == 0 or n_done == len(fut2job):
                    with open(result_file, 'wb') as f:
                        pickle.dump(results, f)
    with open(result_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"{os.path.basename(result_file)}: {len(results)} configs")


def run_fig4():
    jobs_a = [(ns, 1.0, 1.0, float(k), FIG4A_NTRAJ) for ns in NS_LIST for k in FIG4_KS]
    _run_fig4_stage(os.path.join(REPO, 'data', 'tlb_fig4a.pkl'), jobs_a, workers=6)
    jobs_b = [(1, float(g), float(T), float(k), FIG4B_NTRAJ)
              for g in GAMMAS9 for T in TEMPS9 for k in FIG4_KS]
    _run_fig4_stage(os.path.join(REPO, 'data', 'tlb_fig4b.pkl'), jobs_b, workers=8)


# --------------------------------------------------------------- plotting
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": "Times New Roman",
})
plt.rc('text.latex', preamble=r'\usepackage{amsmath, upgreek}')

KB = 1.38064852e-23
TAU = 5.0
CMAP = plt.cm.inferno


def df_jarzynski(works, temp):
    """Paper convention: DF = F_i - F_f = kbT ln <exp(-W/kbT)>."""
    beta = 1.0 / (KB * temp)
    return KB * temp * (logsumexp(-beta * works) - np.log(len(works)))


def df_cumulant(works, temp):
    beta = 1.0 / (KB * temp)
    return -works.mean() + beta * np.var(works) / 2.0


def kl_knn(X, Y, k=10, jitter=1e-10):
    """kNN KL(p||q) estimator (Kozachenko-Leonenko / Wang et al.), as in the
    exploratory notebook: pooled z-scoring plus jitter for stability."""
    Z = np.vstack([X, Y])
    mean, std = Z.mean(axis=0), Z.std(axis=0) + 1e-12
    X = (X - mean) / std
    Y = (Y - mean) / std
    rng = np.random.default_rng(0)
    X = X + jitter * rng.normal(size=X.shape)
    Y = Y + jitter * rng.normal(size=Y.shape)
    N, d = X.shape
    M = Y.shape[0]
    rho = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1]
    nu = NearestNeighbors(n_neighbors=k).fit(Y).kneighbors(X)[0][:, -1]
    return digamma(M) - digamma(N) + d * np.mean(np.log(nu / rho))


def load():
    with open(os.path.join(REPO, 'data', 'tlb_jarzynski.pkl'), 'rb') as f:
        return pickle.load(f)


def fmt_sci(x):
    if not np.isfinite(x) or x <= 0:
        return "0"
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    if abs(m - 1) < 1e-9:
        return rf"10^{{{e}}}"
    return rf"{m:.1f}\times 10^{{{e}}}"


# ------------------------------------------------------------- fig temp_vary
def plot_temp_vary(results):
    # gamma=1 (the notebook protocol): tau=5 covers ~2.5 relaxation times, so
    # the measured dF reflects the released free energy and the kbT*D_KL lines
    # mark the learning onset. At gamma=0.1 the window is far shorter than the
    # ~1/(gamma/2)=20 relaxation time and the (gamma-scaled) dF plateau sits an
    # order of magnitude below the gamma-independent KL lines.
    #
    # Data comes from the dedicated high-statistics run (tlb_fig3_run.py:
    # 8x10^3 trajectories, T uniform in log space) when available.
    fig3_file = os.path.join(REPO, 'data', 'tlb_fig3.pkl')
    if os.path.exists(fig3_file):
        with open(fig3_file, 'rb') as f:
            results = pickle.load(f)
    gamma0 = 1.0
    entries = {key: v for key, v in results.items()
               if key[0] == 1 and abs(key[1] - gamma0) < 1e-12}
    temps = sorted({key[2] for key in entries})
    colors = [CMAP(i / len(temps)) for i in range(len(temps))]

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for i, T in enumerate(temps):
        sub = sorted([v for key, v in entries.items() if key[2] == T], key=lambda v: v['k'])
        ks = np.array([v['k'] for v in sub])
        dfs = np.array([df_jarzynski(v['works'], T) for v in sub])
        losses = np.array([v['loss_mean'] for v in sub])
        errs = np.array([v['loss_std'] / np.sqrt(len(v['works'])) for v in sub])

        axs[0].errorbar(ks, losses, yerr=errs, marker='o', ls='-', color=colors[i],
                        ms=7, capsize=2, label=rf"${fmt_sci(T)}$")
        axs[1].errorbar(dfs, losses, yerr=errs, marker='o', ls='-', color=colors[i],
                        ms=7, capsize=2)

        # kbT * KL(p0 || peq): kNN estimate averaged over the 3 smallest k
        # (as in the exploratory notebook); large-k values printed for reference
        kls = [KB * T * kl_knn(v['theta_init'], v['theta_final']) for v in sub[:3]]
        kls_large = [KB * T * kl_knn(v['theta_init'], v['theta_final']) for v in sub[-3:]]
        print(f"T={T:g}: kbT*KL small-k = {np.mean(kls):.3e}, "
              f"large-k = {np.mean(kls_large):.3e}")
        axs[1].axvline(np.mean(kls), color=colors[i], linestyle='--', lw=1.5)

    for ax in axs:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.tick_params(axis='both', which='major', labelsize=20)
    axs[0].set_xlabel(r"$k$", fontsize=28)
    axs[0].set_ylabel(r"$\langle L \rangle$", fontsize=28)
    axs[1].set_xlabel(r"$\Delta F$", fontsize=28)
    axs[0].legend(title=r"$T$", fontsize=17, title_fontsize=20)

    kl_handle = Line2D([0], [0], color='black', linestyle='--',
                       label=r"$k_b T \, D_{\mathrm{KL}}(p_0 \| p_{\mathrm{eq}})$")
    axs[1].legend(handles=[kl_handle], fontsize=18, loc='upper right')

    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'temp_vary_revised.pdf')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("saved", out)


# --------------------------------------------------------- fig ns_vs_fes_min
def plot_ns_scaling(results):
    # prefer the high-statistics tau=50 run (run_fig4); the plateau Delta F is
    # extracted with the cumulant estimator (exact for Gaussian work, cf.
    # the diagnostics figure), which converges as 1/sqrt(n_traj).
    fig4a_file = os.path.join(REPO, 'data', 'tlb_fig4a.pkl')
    tau = TAU
    if os.path.exists(fig4a_file):
        with open(fig4a_file, 'rb') as f:
            results = pickle.load(f)
        tau = FIG4_TAU
    entries = {key: v for key, v in results.items()
               if abs(key[1] - 1.0) < 1e-12 and abs(key[2] - 1.0) < 1e-12}
    ns_list = sorted({key[0] for key in entries})

    tlbs, tlb_errs = [], []
    for ns in ns_list:
        sub = sorted([v for key, v in entries.items() if key[0] == ns], key=lambda v: v['k'])
        plateau = [df_cumulant(v['works'], v['temp']) for v in sub[:3]]
        tlbs.append(np.mean(plateau))
        # error: spread over the plateau k values + estimator standard error
        n = len(sub[0]['works'])
        se = np.mean(plateau) * np.sqrt(2.0 / n)
        tlb_errs.append(np.sqrt(np.std(plateau) ** 2 + se ** 2))
    tlbs, tlb_errs = np.array(tlbs), np.array(tlb_errs)

    nu = np.array(ns_list) + 1  # nu = N_s + 1 position dofs (1D, m=1)
    bound = 1.0 * nu * KB * 1.0 * tau                       # gamma nu kb T tau
    pred = 2.0 * bound * tau_eff_factor(1.0, tau)           # mean + fluctuations

    plt.figure(figsize=(7, 6))
    plt.errorbar(ns_list, tlbs, yerr=tlb_errs, marker='o', ls='-', ms=8,
                 color=CMAP(0.2), capsize=3, label=r"$\Delta F_{\text{min}}$ (simulation)")
    plt.plot(ns_list, pred, 'k:', lw=1.8,
             label=r"prediction $2\gamma \nu k_b T \tau$")
    plt.plot(ns_list, bound, 'k--', lw=1.5,
             label=r"housekeeping bound $\gamma \nu k_b T \tau$")
    plt.xlabel(r"$N_s$", fontsize=26)
    plt.ylabel(r"$\Delta F_{\text{min}}$", fontsize=26)
    plt.xticks(ns_list, fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=18)
    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'ns_vs_fes_min_revised.pdf')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("saved", out)
    for ns, t, th in zip(ns_list, tlbs, pred):
        print(f"  Ns={ns}: TLB={t:.3e}  prediction={th:.3e}  ratio={t/th:.2f}")


# ------------------------------------------------------------- fig heatmap
def plot_heatmap(results):
    # prefer the dense tau=50 grid (run_fig4), where the window covers many
    # relaxation times for every gamma and the level sets are straight lines
    # of constant gamma*T (up to the small transient factor at gamma=0.1).
    fig4b_file = os.path.join(REPO, 'data', 'tlb_fig4b.pkl')
    tau = TAU
    if os.path.exists(fig4b_file):
        with open(fig4b_file, 'rb') as f:
            results = pickle.load(f)
        tau = FIG4_TAU
    entries = {key: v for key, v in results.items() if key[0] == 1}
    gammas = sorted({key[1] for key in entries})
    temps = sorted({key[2] for key in entries})

    def cell(g, T):
        return sorted([v for key, v in entries.items()
                       if abs(key[1] - g) < 1e-12 and abs(key[2] - T) < 1e-12],
                      key=lambda v: v['k'])

    # keep only temperatures covered for every gamma (drops the stage-A T=1 row)
    temps = [T for T in temps if all(len(cell(g, T)) >= 3 for g in gammas)]

    tlb = np.zeros((len(temps), len(gammas)))
    for i, T in enumerate(temps):
        for j, g in enumerate(gammas):
            sub = cell(g, T)
            tlb[i, j] = np.mean([df_cumulant(v['works'], T) for v in sub[:3]])

    fig, ax = plt.subplots(figsize=(7.5, 6))
    G, Tm = np.meshgrid(gammas, temps)
    pcm = ax.contourf(G, Tm, tlb, levels=12, cmap=CMAP,
                      norm=matplotlib.colors.LogNorm())
    theory = 2.0 * G * 2 * KB * Tm * tau * tau_eff_factor(G, tau)  # nu = 2
    lo, hi = np.log10(theory.min()), np.log10(theory.max())
    lvls = 10 ** np.linspace(lo + 0.8, hi - 0.8, 4)
    cs = ax.contour(G, Tm, theory, levels=lvls, colors='w',
                    linestyles='--', linewidths=1.2)
    ax.clabel(cs, fmt=lambda v: rf"${fmt_sci(v)}$", fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\gamma$", fontsize=26)
    ax.set_ylabel(r"$T$", fontsize=26)
    ax.tick_params(axis='both', which='major', labelsize=20)
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(r"$\Delta F_{\text{min}}$", fontsize=22)
    cbar.ax.tick_params(labelsize=16)
    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'fe_min_heatmap_revised.pdf')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("saved", out)


# ------------------------------------------------------ fig jarzynski diag
def plot_diagnostics(results):
    keys = sorted([key for key in results if key[0] == 1
                   and abs(key[1] - 1.0) < 1e-12 and abs(key[2] - 1.0) < 1e-12],
                  key=lambda kk: kk[3])
    key_plateau, key_learning = keys[0], keys[-1]

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    rng = np.random.default_rng(0)
    colors = {'learning': CMAP(0.25), 'plateau': CMAP(0.65)}

    for name, key in [('learning', key_learning), ('plateau', key_plateau)]:
        v = results[key]
        works, T = v['works'], v['temp']
        n_grid = np.unique(np.logspace(0.5, np.log10(len(works)), 15).astype(int))
        med, lo, hi = [], [], []
        for n in n_grid:
            est = [df_jarzynski(rng.choice(works, size=n, replace=True), T)
                   for _ in range(200)]
            med.append(np.median(est))
            lo.append(np.percentile(est, 2.5))
            hi.append(np.percentile(est, 97.5))
        c = colors[name]
        lab = rf"$k = {fmt_sci(key[3])}$ ({name})"
        axs[0].plot(n_grid, med, 'o-', color=c, ms=5, label=lab)
        axs[0].fill_between(n_grid, lo, hi, color=c, alpha=0.2, lw=0)
        axs[0].axhline(df_cumulant(works, T), color=c, ls='--', lw=1.2)
        axs[0].axhline(-works.mean(), color=c, ls=':', lw=1.2)

        # weight concentration: cumulative share of the exponential weights
        # e^{-beta W} carried by the top-x fraction of trajectories
        beta = 1.0 / (KB * T)
        lw_ = -beta * works
        lw_ = np.sort(lw_)[::-1]  # heaviest weight first
        lw_ -= lw_.max()          # stabilize
        w = np.exp(lw_)
        cum = np.cumsum(w) / w.sum()
        frac = np.arange(1, len(w) + 1) / len(w)
        axs[1].plot(frac, cum, color=c, lw=2, label=lab)

    axs[1].plot([0, 1], [0, 1], color='gray', ls=':', lw=1.2,
                label="uniform weights")

    axs[0].set_xscale('log')
    axs[0].set_xlabel(r"number of trajectories $n$", fontsize=22)
    axs[0].set_ylabel(r"$\Delta F$", fontsize=24)
    axs[0].set_yscale('log')
    handles, labels = axs[0].get_legend_handles_labels()
    handles += [Line2D([0], [0], color='k', ls='--'), Line2D([0], [0], color='k', ls=':')]
    labels += [r"cumulant $-\langle W\rangle + \beta\mathrm{Var}(W)/2$", r"Jensen $-\langle W \rangle$"]
    axs[0].legend(handles, labels, fontsize=14, loc='best')

    axs[1].set_xscale('log')
    axs[1].set_xlabel(r"fraction of trajectories (sorted by weight)", fontsize=19)
    axs[1].set_ylabel(r"share of $\sum_i e^{-\beta W_i}$", fontsize=21)
    axs[1].legend(fontsize=14, loc='lower right')
    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=18)

    plt.tight_layout()
    out = os.path.join(REPO, 'figs', 'jarzynski_convergence.pdf')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("saved", out)



if __name__ == '__main__':
    main()
    run_fig3()
    run_fig4()
    res = load()
    plot_ns_scaling(res)
    plot_temp_vary(res)
    plot_heatmap(res)
    plot_diagnostics(res)
