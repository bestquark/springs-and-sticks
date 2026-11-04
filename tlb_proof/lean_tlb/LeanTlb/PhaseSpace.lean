import LeanTlb.GibbsPrinciple

/-! Position/velocity Gibbs factorization and the full phase-space energy bound. -/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

lemma tilted_prod {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (μ : Measure α) (ν : Measure β) [SigmaFinite μ] [SigmaFinite ν]
    (f : α → ℝ) (g : β → ℝ) (hf : Measurable f) (hg : Measurable g) :
    (μ.prod ν).tilted (fun x ↦ f x.1 + g x.2) = (μ.tilted f).prod (ν.tilted g) := by
  have hZ : (∫ x, exp (f x.1 + g x.2) ∂μ.prod ν) =
      (∫ x, exp (f x) ∂μ) * (∫ y, exp (g y) ∂ν) := by
    simp_rw [exp_add]
    exact integral_prod_mul (fun x ↦ exp (f x)) (fun y ↦ exp (g y))
  unfold Measure.tilted
  rw [prod_withDensity (by fun_prop) (by fun_prop)]
  congr 1
  funext x
  rw [hZ, exp_add, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  ring

abbrev PhaseSpace (r s : ℕ) := Configuration r × Configuration s

/-- In whitened phase coordinates the Hamiltonian contains both potential and
kinetic energy. `s` counts velocity modes. -/
noncomputable def phaseHamiltonian {r s : ℕ} (θ : ℝ) (x : PhaseSpace r s) : ℝ :=
  θ / 2 * (squaredRadius x.1 + squaredRadius x.2)

lemma phase_logWeight {r s : ℕ} {θ : ℝ} (hθ : θ ≠ 0) (x : PhaseSpace r s) :
    -phaseHamiltonian θ x / θ = logWeight r 1 x.1 + logWeight s 1 x.2 := by
  unfold phaseHamiltonian logWeight
  field_simp
  ring

lemma phase_partition_integrable (r s : ℕ) {θ : ℝ} (hθ : θ ≠ 0) :
    Integrable (fun x : PhaseSpace r s ↦ exp (-phaseHamiltonian θ x / θ)) volume := by
  simp_rw [phase_logWeight hθ, exp_add]
  exact (integrable_exp_logWeight r (by norm_num : (0 : ℝ) < 1)).mul_prod
    (integrable_exp_logWeight s (by norm_num : (0 : ℝ) < 1))

/-- The normalized phase Gibbs law factors into independent position and
Maxwell velocity distributions. -/
theorem phase_gibbs_factorization (r s : ℕ) {θ : ℝ} (hθ : θ ≠ 0) :
    physicalGibbs (volume : Measure (PhaseSpace r s)) (phaseHamiltonian θ) θ =
      (gibbs r 1).prod (gibbs s 1) := by
  unfold physicalGibbs
  simp_rw [phase_logWeight hθ]
  exact tilted_prod volume volume (logWeight r 1) (logWeight s 1)
    (by unfold logWeight squaredRadius; fun_prop)
    (by unfold logWeight squaredRadius; fun_prop)

theorem phase_equilibrium_marginal (r s : ℕ) {θ : ℝ} (hθ : θ ≠ 0) :
    (physicalGibbs (volume : Measure (PhaseSpace r s)) (phaseHamiltonian θ) θ).map
      Prod.fst = gibbs r 1 := by
  let := gibbs_probability s (by norm_num : (0 : ℝ) < 1)
  rw [phase_gibbs_factorization r s hθ, Measure.map_fst_prod]
  simp

/-- Nonthermal initial velocities cannot invalidate the learning barrier.
Both physical free energies use the full position/velocity Hamiltonian and
the full phase-space entropy, with ordinary Lebesgue reference measure. -/
theorem phase_space_learning_tlb {r s : ℕ} (hr : 0 < r)
    {p : Measure (PhaseSpace r s)} [IsProbabilityMeasure p] {θ N k ε : ℝ}
    (hθ : 0 < θ) (hN : 0 < N) (hk : 0 < k) (hε : 0 < ε)
    (hp : p ≪ volume) (hU : Integrable (phaseHamiltonian θ) p)
    (hS : Integrable (llr p volume) p) (hq : Regular (p.map Prod.fst))
    (hTarget : meanExcessLoss θ N k (gibbs r 1) ≤ ε)
    (hImprove : ε < meanExcessLoss θ N k (p.map Prod.fst)) :
    (r * θ / 2) * f (meanExcessLoss θ N k (p.map Prod.fst) / ε) ≤
      physicalFreeEnergy volume (phaseHamiltonian θ) θ p -
        physicalEquilibriumFreeEnergy (volume : Measure (PhaseSpace r s)) (phaseHamiltonian θ) θ :=
  physical_learning_tlb volume hθ hN hk hε hp hU hS
    (phase_partition_integrable r s hθ.ne') hr Prod.fst measurable_fst
    (phase_equilibrium_marginal r s hθ.ne') hq hTarget hImprove

/-- Independent equilibrium velocities contribute no additional relative
entropy. This is a probability-theoretic equality, not a density heuristic. -/
theorem thermal_velocities_kl (r s : ℕ) (q : Measure (Configuration r))
    [IsProbabilityMeasure q] :
    InformationTheory.klDiv (q.prod (gibbs s 1)) ((gibbs r 1).prod (gibbs s 1)) =
      InformationTheory.klDiv q (gibbs r 1) := by
  let := gibbs_probability r (by norm_num : (0 : ℝ) < 1)
  let := gibbs_probability s (by norm_num : (0 : ℝ) < 1)
  simpa only [Measure.compProd_const] using
    InformationTheory.klDiv_compProd_left q (gibbs r 1) (Kernel.const _ (gibbs s 1))

end TLB
