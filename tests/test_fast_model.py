"""Verify FastGS3DE reproduces GS3DE exactly (dynamics, trajectories, preds).

Run from the repo root:  python tests/test_fast_model.py
"""
import sys, os, time
sys.setrecursionlimit(100000)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch, torchsde
from src.model import GS3DE, FastGS3DE

def check(name, a, b, tol=1e-8):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    d = np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-30)
    status = "OK " if d < tol else "FAIL"
    print(f"  [{status}] {name}: max rel diff = {d:.2e}")
    return d < tol

all_ok = True
for cfg_name, n_sticks, d in [("2D 4x4", torch.tensor([4, 4]), 2),
                              ("1D 5", [5], 1),
                              ("2D 3x5", torch.tensor([3, 5]), 2)]:
    print(f"--- {cfg_name} ---")
    torch.manual_seed(0)
    bound = (torch.zeros(d), torch.ones(d))
    slow = GS3DE(n_sticks, bound, 1, friction=10, temp=1e-3, k=1, M=1)
    fast = FastGS3DE(n_sticks, bound, 1, friction=10, temp=1e-3, k=1, M=1)

    # mass matrix
    Mslow = np.array(slow.mass_matrix.tolist(), dtype=float)
    all_ok &= check("mass matrix", Mslow, fast.mass_matrix_num)
    all_ok &= check("inv mass matrix", np.array(slow.inv_mass_matrix.tolist(), dtype=float),
                    fast.inv_mass_matrix_num)

    # forcing_nonpot must be zero for k2=0
    fnp = np.array(slow.forcing_nonpot.tolist(), dtype=float)
    all_ok &= check("forcing_nonpot == 0", fnp, np.zeros_like(fnp), tol=1e-12)

    # dynamics parity on random batch data
    u = torch.rand(16, d); y = torch.rand(16, 1)
    slow.update_data(u, y); fast.update_data(u, y)
    theta = torch.rand(7, slow.state_size, dtype=torch.float64)
    f_slow = slow.f(0.0, theta)
    f_fast = fast.f(0.0, theta)
    all_ok &= check("drift f(t,theta)", f_slow, f_fast)
    all_ok &= check("cost", slow.cost(theta), fast.cost(theta))
    all_ok &= check("dw", slow.dw(theta), fast.dw(theta))

    # prediction parity
    ug = torch.rand(50, d)
    q = [float(v) for v in theta[0, :slow.N]]
    all_ok &= check("ypred", np.asarray(slow.ypred(ug)(*q), dtype=float).ravel(),
                    np.asarray(fast.ypred(ug)(*q), dtype=float).ravel())

    # trajectory parity (same Brownian noise via same seed)
    ts = torch.linspace(0, 0.5, 6)
    th0 = torch.rand(3, slow.state_size)
    torch.manual_seed(42)
    with torch.no_grad():
        tr_slow = torchsde.sdeint(slow, th0, ts, method='euler')
    torch.manual_seed(42)
    with torch.no_grad():
        tr_fast = torchsde.sdeint(fast, th0, ts, method='euler')
    all_ok &= check("trajectories (T=1e-3)", tr_slow.numpy(), tr_fast.numpy(), tol=1e-5)

print("--- strong-noise regime (plateau config: k=M=1e-30, T=1) ---")
# Under torchsde the two implementations realize independent (equally valid)
# noise paths, so we check (i) exact parity under SHARED noise increments and
# (ii) statistical identity of the work distributions.
u_i = torch.linspace(0, 2 * torch.pi, 20).reshape(-1, 1)
y_i = torch.cos(u_i)
bnd = (torch.min(u_i, dim=0).values, torch.max(u_i, dim=0).values)
ms = {}
for cls in (GS3DE, FastGS3DE):
    m = cls([1], bnd, 1, friction=1.0, temp=1.0, k=1e-30, M=1e-30)
    m.update_data(u_i, y_i)
    ms[cls.__name__] = m
# (i) hand-stepped Euler with shared dW
torch.manual_seed(0)
th = torch.rand(64, int(ms['GS3DE'].state_size)).to(torch.float64)
th_s, th_f = th.clone(), th.clone()
gen = torch.Generator().manual_seed(7)
dt = 0.005
for _ in range(1000):
    dW = torch.randn(th_s.shape, generator=gen, dtype=torch.float64) * dt ** 0.5
    th_s = th_s + torch.as_tensor(np.asarray(ms['GS3DE'].f(0., th_s), dtype=float)) * dt \
        + ms['GS3DE'].g(0., th_s) * dW
    th_f = th_f + ms['FastGS3DE'].f(0., th_f).to(torch.float64) * dt \
        + ms['FastGS3DE'].g(0., th_f) * dW
all_ok &= check("shared-noise paths (1000 steps)", th_s.numpy(), th_f.numpy(), tol=1e-10)
# (ii) work-distribution statistics
from scipy.integrate import simpson
works = {}
for name, m in ms.items():
    torch.manual_seed(0)
    th0 = torch.rand(1000, int(m.state_size))
    torch.manual_seed(1)
    ts_w = torch.linspace(0, 5.0, 1000)
    with torch.no_grad():
        paths = torchsde.sdeint(m, th0, ts_w, method='euler')
    dw = torch.stack([m.dw(paths[:, i, :]) for i in range(1000)], dim=1)
    works[name] = simpson(dw.numpy(), x=ts_w.numpy(), axis=0)
a, b = works['GS3DE'], works['FastGS3DE']
se = np.std(a) / np.sqrt(len(a)) * 2 ** 0.5
ok_stats = abs(a.mean() - b.mean()) < 3 * se and abs(np.var(a) - np.var(b)) < 3 * np.var(a) * (2 / len(a)) ** 0.5
print(f"  [{'OK ' if ok_stats else 'FAIL'}] work statistics: |d mean| = "
      f"{abs(a.mean()-b.mean()):.2e} (3 se = {3*se:.2e}), Var {np.var(a):.2e} vs {np.var(b):.2e}")
all_ok &= ok_stats

print("--- speed (2D 4x4, one epoch = 10 batches) ---")
torch.manual_seed(0)
bound = (torch.zeros(2), torch.ones(2))
u_all = torch.rand(160, 2); y_all = torch.rand(160, 1)
for name, cls in [("GS3DE", GS3DE), ("FastGS3DE", FastGS3DE)]:
    t0 = time.time()
    m = cls(torch.tensor([4, 4]), bound, 1, friction=10, temp=1e-3, k=1, M=1)
    t_init = time.time() - t0
    th = torch.rand(1, m.state_size)
    ts = torch.linspace(0, 0.1, 2)
    t0 = time.time()
    for b in range(10):
        m.update_data(u_all[b*16:(b+1)*16], y_all[b*16:(b+1)*16])
        with torch.no_grad():
            th = torchsde.sdeint(m, th, ts, method='euler')[-1]
    t_epoch = time.time() - t0
    print(f"  {name:10s}: init {t_init:6.3f}s, epoch {t_epoch:6.3f}s")

print("ALL OK" if all_ok else "SOME CHECKS FAILED")
sys.exit(0 if all_ok else 1)
