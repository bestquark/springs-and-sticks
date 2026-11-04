# Review of the thermodynamic-learning-barrier (TLB) proof

Scope: Supplementary section "Information free energy and the thermodynamic learning barrier" of the revised
manuscript (`revision/sections/tlb_proof.tex`), the main-text paragraph (`tlb_main.tex`, Eqs. 2–6) and the
numerical protocol (`thermal_protocol.tex`). Reviewed 2026-10-16. Each step is marked

- **VERIFIED (sympy)**: an identity or inequality of elementary functions, checked symbolically or by exact
  integration in `verify_tlb_sympy.py` (check number in brackets);
- **VERIFIED (Lean)**: formalized and compiled in `lean_tlb/TlbProof/Basic.lean` (lemma name in brackets);
- **NUMERIC**: the manuscript's quoted constants, recomputed from the dataset;
- **ASSUMED (standard)**: a measure-theoretic or stochastic-thermodynamic theorem used as a black box, with
  the reference it is taken from.

Verdict: **no step is wrong**. Every algebraic step checks out, the quoted constants reproduce from the raw data,
and the four black-box facts are textbook results whose hypotheses the manuscript states explicitly
(fixed Hamiltonian, fluctuation–dissipation, thermal initial velocities, complete relaxation). One genuine
clarification is recommended (section "Encoding quench" below): the switch-on of the data-encoded
Hamiltonian is protocol work, and its dissipated part is exactly the ΔF that the TLB bounds.

## Step by step

| # | Statement in the manuscript | Status | Where |
|---|---|---|---|
| 1 | Langevin dynamics with mass matrix M; stationary density ∝ e^{−βℋ} requires B_vB_vᵀ = 2γk_BT M⁻¹ | VERIFIED (sympy) [10b]; scalar noise works only for M ∝ I [10c] | Eq. (langevin_app) |
| 2 | F[p] − F_eq = k_BT D_KL(p‖p_eq) | VERIFIED (sympy) [1], integrand identity from p_eq = e^{−βℋ}/Z and F_eq = −k_BT ln Z | Eq. (info_term) |
| 3 | For a fixed Hamiltonian, protocol work W = ∫∂_tℋ dt = 0; first law ⇒ ⟨Q_bath⟩ = ⟨ℋ⟩₀ − ⟨ℋ⟩_t | definition (Sekimoto 1998) | |
| 4 | ΔF(t) = k_BT[D(p₀‖p_eq) − D(p_t‖p_eq)] = TΣ_tot(t) ≥ 0 | algebra from 2 + 3 (verified); the inequality D(p_t‖p_eq) ≤ D(p₀‖p_eq) is **ASSUMED (standard)**: H-theorem for the Fokker–Planck equation with detailed balance / data-processing inequality (Risken 1989 §6.1; Esposito & Van den Broeck 2011 Eq. 10; Seifert 2012 §4) | Eq. (tlb_free_energy_balance) |
| 5 | ⟨Q_bath⟩ ≥ T{S[p₀] − S[p_t]} with the full phase-space entropy | equivalent to 4 (ΔF ≥ 0 ⇔ Q ≥ TΔS), verified algebraically; Landauer in the general form of Esposito & Van den Broeck 2011 | Eq. (tlb_landauer) |
| 6 | Chain rule D(p₀‖p_eq) = D(q₀‖q_eq) + E_{q₀} D(p₀(v|x)‖φ_M) because p_eq = q_eq φ_M | VERIFIED (sympy) [2] (integrand identity; Cover & Thomas Thm 2.5.3) | Eq. (tlb_phase_chain_rule) |
| 7 | Eq. 2: ΔF = k_BT D(q₀‖q_eq) when velocities are Maxwellian and relaxation is complete; lower bound otherwise | follows from 4 + 6 with the second term = 0 (Maxwellian) or ≥ 0 (**ASSUMED (standard)**: D ≥ 0, Gibbs' inequality) | Eq. (tlb_parameter_identity) |
| 8 | ⟨W_init⟩ ≥ F[p₀] − F_eq for preparation from equilibrium with the same Hamiltonian at both ends | **ASSUMED (standard)**: work form of the second law for arbitrary end states, ⟨W⟩ ≥ F[p_f] − F[p_i] (Esposito & Van den Broeck 2011 Eq. 10; Parrondo, Horowitz & Sagawa 2015) | Eq. (tlb_initialization_work) |
| 9 | Uniform box: exact KL formula with ½[(m₀−x*)ᵀH(m₀−x*) + Tr(HC₀)] + (k_BT/2) ln[(2πk_BT)^r/(det H V₀²)] | VERIFIED (sympy) [8a], exact integral for r = 2 with general diagonal H, box centre and widths | Eq. (uniform_initial_kl) |
| 10 | Fig. 3 box: ⟨Q_bath(∞)⟩ = kA₀ − r k_BT/2 = (r k_BT/2)(a − 1), zero at the star | VERIFIED (sympy) [9g] | |
| 11 | Uniform-box floor: D(q₀‖q_eq) = D(q₀‖g₀) + D(g₀‖q_eq), D(q₀‖g₀) = (r/2) ln(πe/6) = 0.176485 r | VERIFIED (sympy) [8b, 8c]; the Pythagorean split needs E_{q₀} ln q_eq = E_{g₀} ln q_eq, true because ln q_eq is quadratic and the two laws share first and second moments [8d] | |
| 12 | Uniform floor with improvement: ΔF ≥ (r k_BT/2)[ln(πe/6) + R − 1 − ln R]; sharp for Φ = I_r, k = 12R k_BT/w² | follows from 11 + 16; the equality example gives C₀ = R k_BT H⁻¹ (checked by hand: w²/12 = R k_BT/k) | |
| 13 | Gaussian family q₀ = N(x*, a k_BT H⁻¹): TΔS = (r k_BT/2) ln a, Q = (r k_BT/2)(a−1), ΔF = (r k_BT/2)(a−1−ln a) | VERIFIED (sympy) [6a–6e]; r = 4, a = 10: 18 − 4.605170 = 13.394830 [6d] | Eqs. (tlb_gaussian_*) |
| 14 | Equipartition ⟨U − U*⟩_eq = r k_BT/2; ε_eq = r k_BT/(Nk) | VERIFIED (sympy) [3a, 3b] on a generic symmetric 3×3 H | Eq. (tlb_thermal_floor) |
| 15 | Bias–variance split of ⟨𝓛⟩_t − 𝓛* | standard identity E‖Φ(x−x*)‖² = ‖Φ(m−x*)‖² + Tr(ΦΣΦᵀ) (checked by hand) | Eq. (tlb_bias_variance) |
| 16 | Gaussian lemma D(q‖g) = D(q‖g_a) + (r/2)(a − 1 − ln a) for E_q‖z‖² = ra | VERIFIED (sympy) [4a–4c]; VERIFIED (Lean) [`gaussian_lemma_algebra`] | Eq. (tlb_gaussian_lemma) |
| 17 | F[p] − F_eq ≥ k_BT D(q‖g) (position marginal has no larger relative entropy) | = 6 with the conditional term ≥ 0 (**ASSUMED (standard)**, Gibbs' inequality) | Eq. (tlb_energy_accuracy) |
| 18 | Eq. 5: a ≥ R > 1 and a − 1 − ln a increasing on (1,∞) ⇒ ΔF ≥ (r k_BT/2)(R − 1 − ln R) > 0 | VERIFIED (sympy) [5a–5e]; VERIFIED (Lean) [`f_nonneg`, `f_mono_on_ge_one`, `tlb_bound`, `tlb_bound_pos`] | Eq. (tlb_passive_bound) |
| 19 | Sharpness: equality for q = N(x*, a k_BT H⁻¹) with Maxwellian velocities and ε_eq = ε | equality case of 16 (D(q‖g_a) = 0) and of 6 (conditional term 0): verified by construction | |
| 20 | η-counterexample: ΔF = (r k_BT/2)(η − ln(1+η)) = (r k_BT/4)η² + O(η³) → 0 | VERIFIED (sympy) [7]; VERIFIED (Lean) [`eta_release_le`]: ΔF ≤ (r k_BT/2)η² | |
| 21 | Preparation below the floor: ⟨W_prep⟩ ≥ (r k_BT/2)(a_ε − 1 − ln a_ε), a_ε < 1, f decreasing on (0,1) | f′ = 1 − 1/a < 0 on (0,1) [5a]; work bound from 8 | Eq. (tlb_preparation_bound) |
| 22 | Heat rate d⟨Q⟩/dt = γ(2⟨K⟩ − r k_BT), zero at equilibrium; no γ r k_BT τ housekeeping term | VERIFIED (sympy) [10a] (Itô correction ½Tr(M BBᵀ) = γ r k_BT); housekeeping = 0 under detailed balance is **ASSUMED (standard)** (Hatano & Sasa 2001; Seifert 2012 Eq. 22) | Eq. (tlb_heat_rate) |
| 23 | Eq. 6: k_min = r k_BT/(2A₀); ΔF_min = r k_BT/2 + (k_BT/2) ln[(4πA₀/r)^r/(det G V₀²)]; ΔF(k) = ΔF_min + (r k_BT/2)(a−1−ln a), a = k/k_min = B₀/ε_eq; target-restricted minimum at a = R | VERIFIED (sympy) [9a–9f]; VERIFIED (Lean) [`curve_min`] (k_min is the unique global minimizer) | Eq. (uniform_curve_minimum) |
| 24 | Quoted constants: A₀ = 23.1345, B₀ = 0.722954, 𝓛* = 0.0339697, det G = 7968.26, k_min = 0.0864509, ΔF_min = 3.30791, Eq. 5 bound 13.3948, uniform target minimum 16.7027, and the five-temperature table | NUMERIC [12]: recomputed from `source_data/inputs/thermo_training_data.csv` with an independent hat-function design matrix; all agree to 7 significant digits | thermal_protocol.tex Table |
| 25 | Jarzynski's equality does not apply to the v1 observable (W = 0 for fixed ℋ, non-canonical start) | correct by the definitions in 3; see also "Encoding quench" for where Jarzynski *does* apply | tlb_proof.tex, last paragraph |

Minor wording notes (not errors): (i) in `tlb_proof.tex` the sentence "The position marginal cannot have larger relative entropy than the full phase-space distribution" is the chain rule plus Gibbs' inequality; citing Cover & Thomas there would help a reader. (ii) `tlb_main.tex` says the preparation work bound holds "with the same Hamiltonian at the beginning and end of the preparation"; the quench version below shows how the statement reads when the Hamiltonian is *not* the same at both ends.

## Encoding quench (the question of 2026-10-16)

Question: relaxation has W = 0 because ℋ is fixed, but switching the data-encoded Hamiltonian on is itself a change of ℋ. Is that the work we pay for learning?

Answer: yes, and it is already the quantity the TLB bounds. Let the system start in equilibrium of a data-free Hamiltonian ℋ₀ = U₀ + K (for the Figure-3 box, U₀ is a hard-wall potential; for the Gaussian family, U₀ = ½dᵀ(H/a)d). Switch instantaneously to ℋ_data = U_data + K. The protocol work is single-shot, W_q(x₀) = U_data(x₀) − U₀(x₀), and the distribution immediately after the switch is still p₀ = p_eq(ℋ₀), so its entropy is unchanged. Hence

    ⟨W_q⟩ = F_data[p₀] − F₀[p₀] = (F_eq^data − F_eq^0) + k_BT D_KL(p₀ ‖ p_eq^data).

The first term is the equilibrium free-energy difference between the two Hamiltonians (recoverable in principle by a quasi-static reversal; it can be negative). The second term is exactly the ΔF of Eq. 2, which relaxation then releases as entropy production. VERIFIED (sympy) [11a] for the uniform box: ⟨W_q⟩ = U* + kA₀ and ⟨W_q⟩ − ΔF_eq reproduces Eq. (uniform_initial_kl) term by term; [11b] for the Gaussian family: ⟨W_q⟩ − ΔF_eq = (r k_BT/2)(a − 1 − ln a); [11c] Jarzynski's equality holds exactly for the quench, ⟨e^{−βW_q}⟩ = Z_data/Z₀, because the start is canonical and W_q is protocol work.

Consequences: (1) the TLB is a lower bound on the *dissipated* part of the encoding-plus-initialization work; the reversible part ΔF_eq is the price of changing the Hamiltonian, not of learning. (2) The manuscript's sharpness protocol ("reduce the stiffness to H/a quasistatically, restore H instantaneously") is this quench. (3) What stays outside the bound is unchanged: acquiring the data and physically placing the spring anchors, and the batch-switching work U_new − U_old of mini-batching.

Suggested paragraph for Sec. F (and for the R1.3 / R2.4 replies):

> *Encoding quench.* If the data-encoded potential is switched on instantaneously from an equilibrium state of a data-free Hamiltonian ℋ₀, the switch performs protocol work W_q = U − U₀ on each configuration, and ⟨W_q⟩ = (F_eq − F_eq^0) + k_BT D_KL(p₀‖p_eq). The first term is the equilibrium free-energy difference between the two Hamiltonians; the second is the nonequilibrium free energy of Eq. (2), which passive relaxation subsequently releases. The bound of Eq. (5) is therefore a lower bound on the dissipated part of the switch-on work. For the uniform box of Fig. 3, ℋ₀ is a hard-wall confinement and ⟨W_q⟩ = U_* + kA₀; for the Gaussian family, ℋ₀ = U/a + K. Jarzynski's equality applies to this quench, ⟨e^{−βW_q}⟩ = Z/Z₀, because the initial ensemble is canonical and W_q is protocol work; it does not apply to the subsequent relaxation, during which ∂_tℋ = 0.

## What is not claimed

The checks above establish the mathematics of the stated model (quadratic potential, full-rank design, fluctuation–dissipation bath, thermal initial velocities, complete relaxation). They do not validate the rigid-rod mechanism, the small-angle approximation, or any hardware energy claim; those are outside the theorem, as the manuscript says.

## Entropy versus divergence (the question of 2026-11-04)

Objection: "learning is reduction of entropy; the broadening counterexample just forgets information it already had (a Maxwell-demon-like accounting)". Resolution: three different quantities are in play.

1. The ensemble entropy S[q] in Eq. 3 is the Gibbs entropy of the physical parameter distribution, defined relative to the Liouville measure (coordinate-invariant only for canonical changes; for the heights, any linear map). A confidently wrong initialization is low-entropy, i.e. it carries information, false information. It is a resource and it cost work: ⟨W_init⟩ ≥ k_BT D(q₀‖q_eq) (step 8). The objection is right that this information "came from somewhere"; the proof already charges for it.
2. Along relaxation the invariant quantity k_BT D(q_t‖q_eq) decreases monotonically (step 4). S[q_t] may rise or fall. For the displaced narrow ensemble S rises, ⟨Q_bath⟩ = ΔF − T(S_eq − S₀) can be negative (heat absorbed), and Σ_tot = ΔF/T > 0: no work is extracted, no cycle closes for free, no demon.
3. In Bayesian terms (q_eq is the posterior of the squared loss with flat prior and noise variance set by k_BT/k): conditioning reduces entropy only in expectation, H(X|Y) ≤ H(X); a datum that contradicts a confident prior yields a posterior that is more accurate and more uncertain. "Learning = entropy reduction" holds for uninformative starts (the erasure case, Eq. 3's Gaussian example) and on average, not for every start.

Recommended wording (applied to the video's Landauer scene and both decks on 2026-11-04): "Learning always shrinks the divergence from the target; it need not shrink the entropy of the parameter ensemble. A confidently wrong start is low-entropy too, cost work to prepare, and is corrected by broadening. Erasure is the special case of an uninformative start." Suggested manuscript sentence after the broadening remark in Sec. F: "Such an ensemble has a larger relative entropy to equilibrium than a broad one, and hence a larger initialization cost in Eq. (tlb_initialization_work); the quantity that decreases monotonically during relaxation is D(q_t‖q_eq), not S[q_t]."
