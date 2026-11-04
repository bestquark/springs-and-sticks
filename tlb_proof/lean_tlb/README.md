# Lean 4 proof of a general thermodynamic learning barrier

This library proves a loss-dependent free-energy bound for general Gibbs systems,
derives the associated preparation-work inequality, and specializes both to the
springs-and-sticks (SS) quadratic learner in its original design coordinates.
Lean and Mathlib are pinned to v4.35.0.

## General theorem

Let `θ = k_B T > 0`, let `μ` be a fixed reference measure, and let
`ρ(dx) = Z⁻¹ exp(-U(x)/θ) μ(dx)` be the system's Gibbs equilibrium. For a loss `L`,
write `ψ(t) = log E_ρ[exp(t L)]`. For every real `t` with a finite exponential
moment, `physical_variational_tlb` proves

\[
 F[p]-F_{\rm eq}\ge\theta\{t\,\mathbb E_p L-\psi(t)\}.
\]

The Hamiltonian, loss, and measurable state space are arbitrary. No quadratic
energy or mechanical equations are assumed. Probability laws must satisfy the
explicit absolute-continuity and finite energy, entropy, and loss conditions.

The proof integrates the Gibbs log density to establish
`F[p] - F_eq = θ D_KL(p || ρ)`. It then constructs the tilted probability law
`ρ_t(dx) = exp(t L(x) - ψ(t)) ρ(dx)` and proves the exact decomposition

\[
 D_{\rm KL}(p\Vert\rho)
 =D_{\rm KL}(p\Vert\rho_t)+t\,\mathbb E_pL-\psi(t).
\]

KL nonnegativity gives the inequality. The theorem holds for every admissible
`t`, so different choices can be compared or optimized; a separate supremum
definition is not part of the formal library.

### System size

If `r` measured modes are independent and identically distributed at equilibrium
with law `ρ₁`, their total loss is additive, and its initial mean is `r b`, then
`physical_extensive_tlb` proves

\[
 F[p]-F_{\rm eq}\ge
 r\theta\{t b-\log\mathbb E_{\rho_1} e^{t\ell}\}.
\]

Initial modes may be correlated, and the physical system may contain unobserved
variables. The equilibrium factorization is the assumption that gives linear
scaling with `r`. For correlated equilibrium modes, the general theorem still
applies using their joint log moment; linear scaling is not asserted.

`binary_system_tlb` supplies a nonquadratic example: `r` equiprobable two-state
modes, with loss counting states equal to one. Its bound is
`r θ [t b - log((1 + exp(t))/2)]`.

### Work and dynamics

For a finite isothermal preparation starting at equilibrium and restoring its
initial Hamiltonian, `cyclic_preparation_work_ge` proves

\[
 \mathbb E W_{\rm prepare}\ge F[p_{\rm final}]-F_{\rm eq}.
\]

A preparation alternates Hamiltonian changes at fixed state with Markov
transitions preserving the current Gibbs law. Work is the integral of each
Hamiltonian change. Free-energy contraction follows from KL data processing;
summing the changes proves the work inequality. Intermediate Hamiltonians are
arbitrary. The work inequality is a conclusion, not an assumed second law.

`variational_preparation_work` combines this result with the general loss bound.
For a target `E[L] ≤ B`, `preparation_work_for_loss_target` instead uses `t ≤ 0`
and proves `E[W_prepare] ≥ θ[t B - ψ(t)]`. This gives a positive necessary work
cost whenever the bracket is positive.

At fixed Hamiltonian, `release_eq_kl_difference` proves the exact finite-time
identity `F[p₀] - F[p_t] = θ[D(p₀ || ρ) - D(p_t || ρ)]`.
`gibbs_dynamics_release_nonneg` derives nonnegative release for Gibbs-preserving
Markov transitions. `finite_time_variational_tlb` retains the final KL term in
the loss bound. `complete_release_limit` proves convergence of the release to
`F[p₀] - F_eq` under explicit convergence of `D(p_t || ρ)` to zero. Gibbs
preservation alone does not imply that convergence. The abstract results allow
discrete or continuous time and do not require reversibility.

## SS specialization

For `N > 0` observations and `r > 0` fitted coordinates, take an arbitrary
full-column-rank design `Φ`, targets `y`, stiffness `k > 0`, and a constant
positive-definite mass matrix `M`. The modeled Hamiltonian is

\[
 \mathcal L(x)=\frac{\|\Phi x-y\|^2}{N},\qquad
 \mathcal H(x,v)=\frac{k}{2}\|\Phi x-y\|^2+\frac12v^TMv.
\]

The library constructs the least-squares minimizer, proves the normal equations
and loss decomposition, constructs whitening, transports the actual Gibbs law,
and proves integrability of the Gaussian partition functions. In particular,

\[
 \epsilon_{\rm eq}=\mathbb E_{\rm eq}\mathcal L-\mathcal L_*
 =\frac{r\theta}{Nk}.
\]

For initial mean excess loss `B₀` and requested equilibrium excess loss `ε`,
assuming `0 < ε < B₀` and `ε_eq ≤ ε`, `ss_original_phase_tlb` proves

\[
 F[p_0]-F_{\rm eq}\ge\frac{r\theta}{2}
 \left[\frac{B_0}{\varepsilon}-1-\log\!\left(\frac{B_0}{\varepsilon}\right)\right].
\]

Initial positions and velocities can be correlated and non-Gaussian. The caller
supplies full column rank, positive mass, and finite physical energy and entropy;
whitening, normal equations, and a Gaussian marginal are derived. The result
also holds with positions only (`ss_original_tlb`).

`ss_original_preparation_work` gives the same bound directly on preparation work,
with `B₀` evaluated on the prepared state that will subsequently learn passively.
`gaussian_bound_from_variational` recovers the quadratic barrier from the general
loss theorem. Gaussian free-energy attainment is proved, as is the absence of a
universal positive floor when unspecified strict improvements tend to zero.

The count `r` is the number of fitted coordinates, whereas `N` is the sample
count. A rank-deficient design needs a physical restriction to its identifiable
subspace or a different confining potential; an unconfined Gibbs law on all
original coordinates is not asserted.

## Verification

From this directory, run:

```sh
python3 verify_lean.py
```

The verifier runs `lake build` and `Audit.lean`, then checks the dependency lists
of 33 public results. Only Lean's standard `propext`, `Classical.choice`, and
`Quot.sound` axioms are permitted. `sorryAx` and custom axioms are rejected.
Logs, source hashes, and a timestamped report are written to `verification/`.
All KL divergences are Mathlib's `InformationTheory.klDiv`; the proof uses actual
probability measures and integrals. Explicit integrability conditions prevent
totalized integrals from disguising undefined energy or entropy.

## Source map

| Files | Formal content |
|---|---|
| `Variational.lean`, `AdditiveLoss.lean` | General loss bound, target-loss work bound, and system-size scaling. |
| `GaussianVariational.lean`, `BinarySystem.lean` | Gaussian and two-state specializations of the general theorem. |
| `GibbsPrinciple.lean`, `GeneralProtocol.lean`, `Dynamics.lean` | Physical free energy, KL data processing, protocol work, and finite-time and asymptotic release. |
| `LeastSquares.lean`, `Whitening.lean`, `CoordinateTransport.lean` | Least-squares geometry and transport of Gibbs measures. |
| `OriginalCoordinates.lean`, `OriginalPhaseSpace.lean`, `SSPreparation.lean` | Original-coordinate SS loss floor, full phase-space TLB, and preparation cost. |
| `Probability.lean`, `Gaussian.lean`, `Learning.lean` | Gaussian normalization, moments, entropy, loss bounds, and attainment. |
| `PhaseSpace.lean`, `Thermodynamics.lean` | Standardized phase-space and stiffness-protocol results. |
| `QuadraticLoss.lean`, `EndToEnd.lean`, `Basic.lean` | Earlier centered-design and scalar components, retained as proved results. |

## Boundary of the formal result

This is a theorem for Gibbs systems and specified thermal operations. Applying
its dynamics statements to a particular evolution requires showing that the
evolution satisfies those hypotheses. The library does not construct the
manuscript's underdamped Langevin SDE, prove its Gibbs invariance or mixing from
the SDE, or formalize its stochastic heat-rate formula.

It also does not yet construct a sequence of preparation protocols whose work
approaches the Gaussian bound. Gaussian free-energy attainment is proved; work
attainment in the quasistatic limit is a separate claim. Uniform-box entropy
refinements, exact equality classifications, and manuscript-specific numerical
constants are not all formalized at the probability-measure level. Scalar
identities in `Basic.lean` do not imply that coverage.

The positive bound is conditional on the specified ensemble, accuracy target,
equilibrium model, and preparation cycle. It concerns excess free energy and
preparation work. It is not a universal heat cost per learned function, a
generalization-error bound, or a cost of data acquisition and encoding. The
historical `../PROOF_REVIEW.md` is a symbolic/manual audit, not the current Lean
coverage checklist.
