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

from src.model import GS3DE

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


if __name__ == '__main__':
    main()
