# Thermodynamic learning barrier: what the Lean proof establishes

This folder contains a Lean 4 proof connecting learning loss, system size, and
free energy. Lean checks each mathematical step against its logical kernel.
The result applies to the stated thermal models and preparation protocols.

## What is proved

**A general loss–energy bound.** A state's mean loss gives a lower bound on
its free energy above thermal equilibrium. The bound depends on the loss
statistics at equilibrium. The proof derives this from probability measures,
entropy, and their integrals. It applies to nonquadratic systems as well as springs-and-sticks
(SS); the code includes a two-state example. Linear scaling with the number of
modes is proved when their equilibrium statistics factorize and loss is additive.

**The SS bound in the original coordinates.** Suppose the initial mean excess
training loss is `B₀`, the requested equilibrium excess loss is `ε`, and
`R = B₀/ε > 1`. If thermal equilibrium meets that target, the proof gives

$$
F[p_0]-F_{\mathrm{eq}}\;\ge\;
\frac{r k_B T}{2}\bigl(R-1-\ln R\bigr).
$$

Here `r` counts independent fitted coordinates and `T` is bath temperature.
“Excess loss” means loss above the best least-squares fit. The equilibrium excess
loss is also proved to be `r k_B T / (N k)`, with `N` samples and stiffness `k`.
The proof derives the least-squares center and coordinate transformation from a
full-column-rank design. It allows any positive-definite mass matrix and
non-Gaussian initial states with finite energy and entropy.

**A preparation-work bound.** Starting at equilibrium, preparing the initial
state isothermally, and restoring the same Hamiltonian requires at least
`F[p₀] − F_eq` in mean work. The code derives this inequality for sequences of
Hamiltonian changes and thermal transitions that preserve Gibbs equilibrium.
It also proves a general work bound for preparing a state below a chosen loss
target.

## What this does not claim

The bound concerns free energy and preparation work; it is not a universal heat
cost per learned function. Unspecified, arbitrarily small improvements need not
have a common positive energy cost. At finite time, unreleased free energy must
be retained in the accounting. Complete release requires convergence to equilibrium.

The code does not construct the SS Langevin stochastic differential equation or
prove its convergence, and it does not yet prove that preparation work can
approach the bound in a quasistatic limit. See the
[detailed theorem map and assumptions](lean_tlb/README.md) for the exact scope.

## Check the proof

With Lean's `elan` toolchain manager installed, run from the repository root:

```sh
cd tlb_proof/lean_tlb
lake exe cache get
python3 verify_lean.py
```

The project pins Lean and Mathlib to version 4.35.0. The verification script builds
the library and audits 33 principal results. The recorded audit passed with only
Lean's standard logical axioms and no `sorry` or custom axioms. Its
[report](lean_tlb/verification/report.json) includes hashes of the checked sources.

The main proofs are the [general theorem](lean_tlb/LeanTlb/Variational.lean),
[SS phase-space bound](lean_tlb/LeanTlb/OriginalPhaseSpace.lean), and
[SS preparation-work bound](lean_tlb/LeanTlb/SSPreparation.lean).
[PROOF_REVIEW.md](PROOF_REVIEW.md), `verify_tlb_sympy.py`, and `test_tlb_proof.py`
preserve the earlier symbolic/manual audit; some numerical checks require the
manuscript data outside this folder. They are separate from the Lean verification.
