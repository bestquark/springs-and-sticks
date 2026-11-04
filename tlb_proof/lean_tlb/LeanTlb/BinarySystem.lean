import LeanTlb.AdditiveLoss
import Mathlib.Probability.Distributions.Bernoulli

/-!
# A nonmechanical example: two-state modes

Each mode has two equiprobable equilibrium states, represented by 0 and 1.
The loss counts the modes in state 1. The Hamiltonian is zero and the fixed
reference measure assigns equal weight to the two states. Changing to counting
measure only adds a common constant to free energy, leaving its difference unchanged.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

noncomputable def bitEquilibrium : Measure ℝ :=
  bernoulliMeasure 1 0 ⟨1 / 2, by constructor <;> norm_num⟩

instance bitEquilibrium_probability : IsProbabilityMeasure bitEquilibrium := by
  unfold bitEquilibrium
  infer_instance

lemma bit_exp_integrable (t : ℝ) : Integrable (fun x : ℝ ↦ exp (t * x)) bitEquilibrium :=
  integrable_bernoulliMeasure _ _ _ _

theorem bit_logMoment (t : ℝ) :
    logMoment bitEquilibrium (fun x ↦ x) t = log ((1 + exp t) / 2) := by
  unfold logMoment bitEquilibrium
  rw [integral_bernoulliMeasure]
  congr 1
  simp only [mul_one, mul_zero, exp_zero, smul_eq_mul]
  norm_num
  ring

/-- A size-dependent energy/loss bound for two-state modes, with no quadratic
potential or Langevin dynamics. The initial distribution can have correlations. -/
theorem binary_system_tlb (r : ℕ) (p : Measure (Fin r → ℝ)) [IsProbabilityMeasure p]
    {θ t b : ℝ} (hθ : 0 < θ)
    (hp : p ≪ Measure.pi (fun _ : Fin r ↦ bitEquilibrium))
    (hS : Integrable (llr p (Measure.pi (fun _ : Fin r ↦ bitEquilibrium))) p)
    (hL : Integrable (fun x ↦ ∑ i, x i) p)
    (hMean : (∫ x, ∑ i, x i ∂p) = (r : ℝ) * b) :
    (r : ℝ) * θ * (t * b - log ((1 + exp t) / 2)) ≤
      physicalFreeEnergy (Measure.pi (fun _ : Fin r ↦ bitEquilibrium)) (fun _ ↦ 0) θ p -
      physicalEquilibriumFreeEnergy (Measure.pi (fun _ : Fin r ↦ bitEquilibrium))
        (fun _ ↦ 0) θ := by
  let ρ := Measure.pi (fun _ : Fin r ↦ bitEquilibrium)
  have hG : physicalGibbs ρ (fun _ ↦ 0) θ = ρ := by
    simp [physicalGibbs, tilted_zero]
  have hExp : Integrable (fun x ↦ exp (t * ∑ i, x i)) (physicalGibbs ρ (fun _ ↦ 0) θ) := by
    rw [hG]
    exact additive_exp_integrable (fun _ : Fin r ↦ bitEquilibrium) (fun _ x ↦ x) t
      (fun _ ↦ bit_exp_integrable t)
  have hZ : Integrable (fun _ : Fin r → ℝ ↦ exp (-(0 : ℝ) / θ)) ρ := integrable_const _
  have h := physical_variational_tlb ρ hθ hp (integrable_const 0) hS hZ hL hExp
  rw [hG, identical_modes_logMoment r bitEquilibrium (fun x ↦ x) t (bit_exp_integrable t),
    bit_logMoment, hMean] at h
  convert h using 1 <;> ring

end TLB
