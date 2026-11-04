#!/usr/bin/env python3
"""Symbolic and numerical verification of the thermodynamic-learning-barrier (TLB) proof.

Checks every step of the revised manuscript's Supplementary section
"Information free energy and the thermodynamic learning barrier" (sections/tlb_proof.tex,
tlb_main.tex, thermal_protocol.tex) that can be stated as an identity or inequality of
elementary functions, plus the Figure-3 constants against the actual dataset.

Run:  python verify_tlb_sympy.py          (exit code 0 = every check passed)
      pytest test_tlb_proof.py            (same checks as unit tests)

Each check prints PASS/FAIL. Symbolic checks use sympy; the dataset checks use numpy.
Measure-theoretic facts (non-negativity of relative entropy, the H-theorem for the
Fokker-Planck equation, the second law) are standard results and are NOT re-proved here;
they are listed as ASSUMED with references in PROOF_REVIEW.md.
"""
import sys, math
import numpy as np
import sympy as sp

RESULTS = []
def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('PASS' if ok else 'FAIL'), '|', name, ('| ' + detail) if detail else '')
    return bool(ok)

# ───────────────────────── symbols ─────────────────────────
kB, T, r, a, R, eta, k, A0, V0, detG, N = sp.symbols('k_B T r a R eta k A_0 V_0 detG N', positive=True)
beta = 1/(kB*T)

# ═══════════ 1. Gibbs identity  F[p] − F_eq = k_BT D_KL(p‖p_eq)  (integrand level) ═══════════
# p_eq = exp(-βH)/Z.  ln(p/p_eq) = ln p + βH + ln Z.  Integrate against p:
#   k_BT ∫p ln(p/p_eq) = k_BT∫p ln p + ⟨H⟩ + k_BT ln Z = -T S[p] + ⟨H⟩ - F_eq  (S = -k_B∫p ln p, F_eq = -k_BT ln Z)
p, H, Z = sp.symbols('p H Z', positive=True)
lhs_integrand = kB*T*p*sp.log(p/(sp.exp(-beta*H)/Z))
rhs_integrand = kB*T*p*sp.log(p) + p*H + kB*T*p*sp.log(Z)
check('1 Gibbs identity integrand: k_BT p ln(p/p_eq) = k_BT p ln p + pH + k_BT p ln Z',
      sp.simplify(sp.expand_log(lhs_integrand - rhs_integrand, force=True)) == 0)

# ═══════════ 2. Chain rule of KL for a product reference p_eq(x,v) = q_eq(x) φ(v) ═══════════
q0, qeq, pv, phi = sp.symbols('q_0 q_eq p_v varphi', positive=True)   # p0(x,v) = q0(x) p_v(v|x)
integrand = q0*pv*sp.log(q0*pv/(qeq*phi))
split = q0*pv*sp.log(q0/qeq) + q0*pv*sp.log(pv/phi)
check('2 KL chain rule integrand splits into position part + conditional velocity part',
      sp.simplify(sp.expand_log(integrand - split, force=True)) == 0)

# ═══════════ 3. Equipartition and the thermal floor (Eq. 4) ═══════════
# For a quadratic excess energy ½ dᵀH d with Cov(d) = k_BT H⁻¹:  ⟨½dᵀHd⟩ = ½Tr(H k_BT H⁻¹) = r k_BT/2.
# Verify on a generic symmetric positive-definite 3×3 H (symbolic entries) via the trace identity.
h11,h22,h33,h12,h13,h23 = sp.symbols('h11 h22 h33 h12 h13 h23', real=True)
Hm = sp.Matrix([[h11,h12,h13],[h12,h22,h23],[h13,h23,h33]])
Cov = kB*T*Hm.inv()
expect_quad = sp.Rational(1,2)*(Hm*Cov).trace()
check('3a equipartition ⟨½dᵀHd⟩ = r k_BT/2 for a generic symmetric 3×3 H (r = 3)',
      sp.simplify(expect_quad - 3*kB*T/2) == 0)
# ε_eq = (2/(Nk)) ⟨U-U*⟩_eq = r k_BT/(Nk)
check('3b thermal floor ε_eq = (2/(Nk))·(r k_BT/2) = r k_BT/(Nk)',
      sp.simplify(2/(N*k)*(r*kB*T/2) - r*kB*T/(N*k)) == 0)

# ═══════════ 4. Gaussian lemma  D(q‖g) = D(q‖g_a) + (r/2)(a − 1 − ln a) ═══════════
# g = N(0, I_r), g_a = N(0, a I_r).  ln(g_a/g) = -(r/2) ln a + ½(1 - 1/a)‖z‖².
# E_q[‖z‖²] = r a  ⇒  E_q ln(g_a/g) = -(r/2) ln a + ½(1-1/a) r a = (r/2)(a - 1 - ln a).
z2 = sp.symbols('z2', positive=True)  # ‖z‖²
log_ratio = -sp.Rational(1,2)*r*sp.log(a) + sp.Rational(1,2)*(1 - 1/a)*z2
# density check of the log-ratio for r=2 explicitly
z1,z2s = sp.symbols('z1 z2s', real=True)
g  = sp.exp(-(z1**2+z2s**2)/2)/(2*sp.pi)
ga = sp.exp(-(z1**2+z2s**2)/(2*a))/(2*sp.pi*a)
check('4a ln(g_a/g) = −(r/2) ln a + ½(1−1/a)‖z‖²  (explicit r = 2 densities)',
      sp.simplify(sp.expand_log(sp.log(ga/g), force=True) - log_ratio.subs({r:2, z2:z1**2+z2s**2})) == 0)
E_log_ratio = log_ratio.subs(z2, r*a)
check('4b E_q[ln(g_a/g)] with E‖z‖² = r a equals (r/2)(a − 1 − ln a)',
      sp.simplify(E_log_ratio - r/2*(a - 1 - sp.log(a))) == 0)
# D(q‖g) = ∫q ln(q/g) = ∫q ln(q/g_a) + ∫q ln(g_a/g) = D(q‖g_a) + (r/2)(a-1-ln a):  identity of integrands
qz, gz, gaz = sp.symbols('q g g_a', positive=True)
check('4c integrand identity q ln(q/g) = q ln(q/g_a) + q ln(g_a/g)',
      sp.simplify(sp.expand_log(qz*sp.log(qz/gz) - qz*sp.log(qz/gaz) - qz*sp.log(gaz/gz), force=True)) == 0)

# ═══════════ 5. f(a) = a − 1 − ln a: non-negative, zero only at 1, monotone ═══════════
f = a - 1 - sp.log(a)
fp = sp.diff(f, a)
check('5a f′(a) = 1 − 1/a', sp.simplify(fp - (1 - 1/a)) == 0)
check('5b f″(a) = 1/a² > 0 (strictly convex) ⇒ unique minimum at a = 1 with f(1) = 0',
      sp.simplify(sp.diff(f, a, 2) - 1/a**2) == 0 and f.subs(a, 1) == 0)
# numeric sanity on a grid
grid = np.concatenate([np.geomspace(1e-6, 1, 2000), np.geomspace(1, 1e6, 2000)])
fv = grid - 1 - np.log(grid)
check('5c f(a) ≥ 0 on a ∈ [1e−6, 1e6] and increasing for a > 1',
      np.all(fv >= -1e-12) and np.all(np.diff(fv[grid > 1]) > 0))
# ⇒ Eq. 5: a ≥ R > 1 ⇒ (r k_BT/2) f(a) ≥ (r k_BT/2) f(R) > 0   (monotonicity on a>1)
Rv, av = 10.0, 13.0
check('5d Eq. 5 instance: a = 13 ≥ R = 10 ⇒ f(a) ≥ f(R) > 0',
      (av-1-np.log(av)) >= (Rv-1-np.log(Rv)) > 0)
# numbers quoted in the manuscript: r=4, T=1, R=10 → 13.3948298
bound_R10 = float((4*1/2)*(10 - 1 - math.log(10)))
check('5e (r k_BT/2)(R−1−ln R) at r = 4, T = 1, R = 10 equals 13.3948298',
      abs(bound_R10 - 13.3948298) < 1e-6, f'{bound_R10:.7f}')

# ═══════════ 6. Gaussian family: entropy, heat, release (Eq. 3) ═══════════
# q0 = N(x*, a k_BT H⁻¹), velocities thermal; q_eq = N(x*, k_BT H⁻¹).
# S difference: ½ k_B ln det(a I_r) = (r k_B/2) ln a.  Heat: ⟨U⟩0 − ⟨U⟩eq = ½Tr(H a k_BT H⁻¹) − r k_BT/2.
S_diff = sp.Rational(1,2)*kB*sp.log(a**r)
Q      = sp.Rational(1,2)*(Hm*(a*kB*T*Hm.inv())).trace() - 3*kB*T/2        # r = 3 instance
check('6a Gaussian family: T·ΔS = (r k_BT/2) ln a', sp.simplify(T*S_diff - r*kB*T/2*sp.log(a)) == 0)
check('6b Gaussian family: ⟨Q_bath⟩ = (r k_BT/2)(a − 1)  (r = 3 instance)', sp.simplify(Q - 3*kB*T/2*(a-1)) == 0)
check('6c ΔF = Q − TΔS = (r k_BT/2)(a − 1 − ln a)',
      sp.simplify((r*kB*T/2*(a-1) - r*kB*T/2*sp.log(a)) - r*kB*T/2*(a-1-sp.log(a))) == 0)
check('6d manuscript example r = 4, a = 10: 18 − 4.605170 = 13.394830',
      abs((4/2)*(10-1) - 18) < 1e-12 and abs((4/2)*math.log(10) - 4.605170) < 1e-6 and abs(18 - 2*math.log(10) - 13.394830) < 1e-6)
# KL between the Gaussians directly equals ΔF/k_BT (independent route)
KL_gauss = sp.Rational(1,2)*(r*a - r - sp.log(a**r))      # ½[Tr(Σ_eq⁻¹Σ_0) − r − ln det(Σ_0 Σ_eq⁻¹)]
check('6e D_KL(N(x*,aΣ)‖N(x*,Σ)) = (r/2)(a − 1 − ln a) (closed form)',
      sp.simplify(KL_gauss - r/2*(a-1-sp.log(a))) == 0)

# ═══════════ 7. η-counterexample: ΔF → 0 as R → 1⁺ ═══════════
rel = r*kB*T/2*(eta - sp.log(1+eta))
series = sp.series(rel, eta, 0, 4).removeO()
check('7 q_η release = (r k_BT/2)(η − ln(1+η)) = (r k_BT/4) η² − (r k_BT/6) η³ + O(η⁴)',
      sp.simplify(series - (r*kB*T/4*eta**2 - r*kB*T/6*eta**3)) == 0)

# ═══════════ 8. Uniform box: exact KL (Eq. uniform_initial_kl) and the (r/2) ln(πe/6) gap ═══════════
# r = 2 explicit integration over a box of widths w1,w2 centred at m, against q_eq = N(x*, k_BT H⁻¹) with diagonal H.
w1, w2, m1, m2, s1, s2, H1, H2 = sp.symbols('w1 w2 m1 m2 s1 s2 H1 H2', positive=True)
x1, x2 = sp.symbols('x1 x2', real=True)
V = w1*w2
qeq2 = sp.sqrt(H1*H2)/(2*sp.pi*kB*T)*sp.exp(-(H1*(x1-s1)**2 + H2*(x2-s2)**2)/(2*kB*T))
box_mean = lambda e: sp.integrate(sp.integrate(e/V, (x1, m1-w1/2, m1+w1/2)), (x2, m2-w2/2, m2+w2/2))
KL_box = -sp.log(V) - box_mean(sp.expand_log(sp.log(qeq2), force=True))
formula = (sp.Rational(1,2)*((m1-s1)**2*H1 + (m2-s2)**2*H2 + (H1*w1**2 + H2*w2**2)/12)
           + kB*T/2*sp.log((2*sp.pi*kB*T)**2/((H1*H2)*V**2)))/(kB*T)
check('8a uniform-box KL (r = 2, explicit integral) = [½((m−x*)ᵀH(m−x*) + Tr(H C₀)) + (k_BT/2) ln((2πk_BT)^r/(det H V₀²))]/k_BT',
      sp.simplify(sp.expand_log(KL_box - formula, force=True)) == 0)
# D(uniform ‖ moment-matched Gaussian) = −ln V0 + ½ ln((2πe)^r det C0),  det C0 = V0²/12^r  ⇒ (r/2) ln(πe/6)
gap = -sp.log(V0) + sp.Rational(1,2)*sp.log((2*sp.pi*sp.E)**r * V0**2/12**r)
check('8b D(U‖g₀) = (r/2) ln(πe/6) for any box', sp.simplify(sp.expand_log(gap - r/2*sp.log(sp.pi*sp.E/6), force=True)) == 0)
check('8c (1/2) ln(πe/6) = 0.176485 per mode', abs(0.5*math.log(math.pi*math.e/6) - 0.176485) < 1e-6)
# Pythagorean split D(q0‖q_eq) = D(q0‖g0) + D(g0‖q_eq) needs E_q0[ln q_eq] = E_g0[ln q_eq]: ln q_eq is quadratic,
# so it depends only on the first two moments, which q0 and g0 share by construction. (Checked symbolically for r=2.)
g0_2 = sp.exp(-((x1-m1)**2/(2*w1**2/12) + (x2-m2)**2/(2*w2**2/12)))/(2*sp.pi*sp.sqrt(w1**2/12*w2**2/12))
gauss_mean = lambda e: sp.integrate(sp.integrate(e*g0_2, (x1, -sp.oo, sp.oo)), (x2, -sp.oo, sp.oo))
lnqeq = sp.expand_log(sp.log(qeq2), force=True)
check('8d E_q0[ln q_eq] = E_g0[ln q_eq] (same first and second moments; r = 2 explicit)',
      sp.simplify(box_mean(lnqeq) - gauss_mean(lnqeq)) == 0)

# ═══════════ 9. Figure-3 curve minimum (Eq. 6) ═══════════
dF = k*A0 + kB*T/2*sp.log((2*sp.pi*kB*T)**r/(k**r*detG*V0**2))
kmin = sp.solve(sp.diff(dF, k), k)[0]
check('9a dΔF/dk = 0 ⇒ k_min = r k_BT/(2A₀)', sp.simplify(kmin - r*kB*T/(2*A0)) == 0)
check('9b d²ΔF/dk² = r k_BT/(2k²) > 0 (unique global minimum)', sp.simplify(sp.diff(dF, k, 2) - r*kB*T/(2*k**2)) == 0)
dFmin_formula = r*kB*T/2 + kB*T/2*sp.log((4*sp.pi*A0/r)**r/(detG*V0**2))
check('9c ΔF(k_min) = r k_BT/2 + (k_BT/2) ln[(4πA₀/r)^r/(det G V₀²)]',
      sp.simplify(sp.expand_log(dF.subs(k, kmin) - dFmin_formula, force=True)) == 0)
check('9d ΔF(k) − ΔF_min = (r k_BT/2)(a − 1 − ln a) with a = k/k_min',
      sp.simplify(sp.expand_log(dF - dFmin_formula - r*kB*T/2*(k/kmin - 1 - sp.log(k/kmin)), force=True)) == 0)
# a = k/k_min equals B0/ε_eq:  B0 = 2A0/N (since kA0 = (Nk/2)B0),  ε_eq = r k_BT/(Nk)
B0 = 2*A0/N; eps_eq = r*kB*T/(N*k)
check('9e a = k/k_min = B₀/ε_eq', sp.simplify(k/kmin - B0/eps_eq) == 0)
# target-restricted minimum: min over k with ε_eq ≤ B0/R  ⇔ a ≥ R  → attained at a = R
check('9f min over a ≥ R of ΔF_min + (r k_BT/2)f(a) is at a = R (f increasing on a > 1)',
      all((x-1-np.log(x)) >= (10-1-np.log(10)) for x in np.linspace(10, 1000, 500)))
# heat at the star: ⟨Q⟩ = kA0 − r k_BT/2 = (r k_BT/2)(a−1) → 0 at a = 1
check('9g ⟨Q_bath(∞)⟩ = kA₀ − r k_BT/2 = (r k_BT/2)(a − 1), zero at the star',
      sp.simplify((k*A0 - r*kB*T/2) - r*kB*T/2*(k/kmin - 1)) == 0)

# ═══════════ 10. Heat-rate identity and matrix fluctuation–dissipation ═══════════
# Itô: K = ½vᵀMv, dv = −M⁻¹∇U dt − γv dt + B dW with BBᵀ = 2γk_BT M⁻¹.
# dK = vᵀM dv + ½ Tr(M BBᵀ) dt = (−vᵀ∇U − 2γK + γ k_BT Tr(I_r)) dt + noise;  dU = ∇Uᵀ v dt
# ⇒ d⟨H⟩/dt = −2γ⟨K⟩ + γ r k_BT  ⇒ heat to bath rate = γ(2⟨K⟩ − r k_BT).   (r = 2 explicit matrices)
gam = sp.symbols('gamma', positive=True)
M11, M22, M12 = sp.symbols('M11 M22 M12', real=True)
Mm = sp.Matrix([[M11, M12],[M12, M22]])
BBt = 2*gam*kB*T*Mm.inv()
ito_term = sp.Rational(1,2)*(Mm*BBt).trace()
check('10a Itô correction ½Tr(M BBᵀ) = γ r k_BT (r = 2)', sp.simplify(ito_term - 2*gam*kB*T) == 0)
# Lyapunov: Ċ = −2γC + BBᵀ = 0 at C = k_BT M⁻¹
Ceq = kB*T*Mm.inv()
check('10b Lyapunov stationarity −2γC_eq + BBᵀ = 0 with C_eq = k_BT M⁻¹', sp.simplify(-2*gam*Ceq + BBt) == sp.zeros(2,2))
# scalar noise σ²I is stationary only if M ∝ I
sig = sp.symbols('sigma', positive=True)
resid = sp.simplify(-2*gam*Ceq + sig**2*sp.eye(2))
sol = sp.solve([resid[0,0], resid[1,1], resid[0,1]], [sig, M12], dict=True)
check('10c scalar noise σ²I is stationary at k_BT M⁻¹ only if M₁₂ = 0 and M₁₁ = M₂₂ (M ∝ I)',
      all(s.get(M12, 0) == 0 for s in sol) and all(sp.simplify(resid.subs(s).subs(M11, M22)) == sp.zeros(2,2) for s in sol))

# ═══════════ 11. Encoding quench (the question raised 2026-10-16) ═══════════
# Start canonical in H0, switch instantly to H_data: W_q = U_d − U_0; p0 unchanged ⇒ same entropy.
# ⟨W_q⟩ = F_d[p0] − F_0[p0] = (F_eq^d − F_eq^0) + k_BT D(p0‖p_eq^d).   Check for the uniform box (hard-wall H0):
#   ⟨W_q⟩ = U* + kA0 ;  F_eq^d − F_eq^0 = U* − (k_BT/2) ln((2πk_BT)^r/(det H V0²))  ⇒  dissipated = Eq. uniform_initial_kl.
Ustar = sp.symbols('U_star', real=True)
detH = k**r*detG
Wq = Ustar + k*A0
dFeq = (Ustar - kB*T/2*sp.log((2*sp.pi*kB*T)**r/detH)) - (-kB*T*sp.log(V0))
check('11a uniform-box quench: ⟨W_q⟩ − ΔF_eq = kA₀ + (k_BT/2) ln((2πk_BT)^r/(det H V₀²)) = Eq. (uniform KL)',
      sp.simplify(sp.expand_log((Wq - dFeq) - dF, force=True)) == 0)
# Gaussian family: H0 = H/a (trap of covariance a k_BT H⁻¹), quench to H.  W_q(x) = ½dᵀHd − ½dᵀ(H/a)d.
#   ⟨W_q⟩ = (r k_BT/2)(a − 1);  ΔF_eq = −(k_BT/2) ln det(H⁻¹) + (k_BT/2) ln det((H/a)⁻¹)... = −(r k_BT/2) ln a
#   ⇒ dissipated = (r k_BT/2)(a − 1 − ln a) = ΔF of Eq. 3.
Wq_g = sp.Rational(1,2)*(Hm*(a*kB*T*Hm.inv())).trace() - sp.Rational(1,2)*((Hm/a)*(a*kB*T*Hm.inv())).trace()
dFeq_g = (-kB*T/2*sp.log((2*sp.pi*kB*T)**3/Hm.det())) - (-kB*T/2*sp.log((2*sp.pi*kB*T)**3/(Hm/a).det()))
check('11b Gaussian quench H/a → H (r = 3): ⟨W_q⟩ − ΔF_eq = (r k_BT/2)(a − 1 − ln a)',
      sp.simplify(sp.expand_log((Wq_g - dFeq_g) - 3*kB*T/2*(a-1-sp.log(a)), force=True)) == 0)
# Jarzynski for the quench: ⟨e^{−βW_q}⟩ = Z_d/Z_0 exactly (single-shot; r = 1 Gaussian case, H0 = h/a → h)
h, xx = sp.symbols('h x', positive=True), sp.symbols('x', real=True)
h = sp.symbols('h', positive=True)
p_eq0 = sp.sqrt(h/(2*sp.pi*a*kB*T))*sp.exp(-h*xx**2/(2*a*kB*T))
Wq1 = sp.Rational(1,2)*h*xx**2 - sp.Rational(1,2)*(h/a)*xx**2
lhs = sp.integrate(p_eq0*sp.exp(-Wq1/(kB*T)), (xx, -sp.oo, sp.oo))
Zratio = sp.sqrt(2*sp.pi*kB*T/h)/sp.sqrt(2*sp.pi*a*kB*T/h)
check('11c Jarzynski holds for the quench: ⟨e^{−βW_q}⟩ = Z_data/Z₀ (r = 1 Gaussian)',
      sp.simplify(lhs - Zratio) == 0)

# ═══════════ 12. Figure-3 constants from the actual dataset ═══════════
def hat_design(u, n_cells):
    """Piecewise-linear (hat-function) design on [0,1] with n_cells cells; last cell closed at u=1."""
    u = np.asarray(u, float); n = len(u); Phi = np.zeros((n, n_cells+1))
    cell = np.minimum((u*n_cells).astype(int), n_cells-1)
    lam = u*n_cells - cell
    Phi[np.arange(n), cell] = 1-lam; Phi[np.arange(n), cell+1] = lam
    return Phi
import os
csv = os.path.join(os.path.dirname(__file__), '..', '..', 'revision', 'source_data', 'inputs', 'thermo_training_data.csv')
if not os.path.exists(csv):
    uu = np.linspace(0, 1, 64); yy = np.cos(2*np.pi*uu) + 0.25*uu
    src = 'regenerated: 64 equally spaced inputs, y = cos(2πu) + 0.25u'
else:
    d = np.loadtxt(csv, delimiter=',', skiprows=1); uu, yy = d[:,0], d[:,1]; src = 'revision/source_data/inputs/thermo_training_data.csv'
Phi = hat_design(uu, 3); Nn, rr = Phi.shape
G = Phi.T @ Phi
xstar = np.linalg.lstsq(Phi, yy, rcond=None)[0]
Lstar = np.mean((Phi@xstar - yy)**2)
A0v = 0.5*(xstar @ G @ xstar + np.trace(G)/3)          # box [-1,1]^4: m0 = 0, C0 = I/3
B0v = 2*A0v/Nn
detGv = np.linalg.det(G); V0v = 2.0**rr
kminv = rr*1.0/(2*A0v)
dFminv = rr/2 + 0.5*np.log((4*np.pi*A0v/rr)**rr/(detGv*V0v**2))
boundv = rr/2*(10-1-np.log(10)); uniform_target = dFminv + boundv
ref = dict(A0=23.13453061595496, B0=0.7229540817485925, Lstar=0.033969694706433795, detG=7968.262314684835,
           kmin=0.08645085708463347, dFmin=3.3079128560644846, bound=13.394829814011908, utm=16.702742670076393)
print(f'   dataset: {src} · N = {Nn}, r = {rr}')
for name, val, key in [('A₀', A0v, 'A0'), ('B₀', B0v, 'B0'), ('L*', Lstar, 'Lstar'), ('det G', detGv, 'detG'),
                       ('k_min', kminv, 'kmin'), ('ΔF_min', dFminv, 'dFmin'), ('Eq.5 bound R=10', boundv, 'bound'), ('uniform target minimum', uniform_target, 'utm')]:
    check(f'12 Fig. 3 constant {name} = {val:.7g} matches audit/independent_thermo_check.json ({ref[key]:.7g})',
          abs(val - ref[key]) <= 1e-7*max(1, abs(ref[key])))
# the five temperatures: everything ∝ T
for Tv, kmin_t, dfmin_t in [(0.2, 0.0172902, 0.661583), (0.447214, 0.0386620, 1.479344), (2.236068, 0.1933100, 7.396718), (5.0, 0.4322543, 16.539564)]:
    check(f'12 T = {Tv}: k_min = {kminv*Tv:.7g}, ΔF_min = {dFminv*Tv:.6f} match thermal_protocol.tex table',
          abs(kminv*Tv - kmin_t) < 1e-6 and abs(dFminv*Tv - dfmin_t) < 2e-6)

# ═══════════ summary ═══════════
npass = sum(ok for _, ok, _ in RESULTS); nfail = len(RESULTS) - npass
print(f'\n{npass} passed, {nfail} failed')
sys.exit(0 if nfail == 0 else 1)
