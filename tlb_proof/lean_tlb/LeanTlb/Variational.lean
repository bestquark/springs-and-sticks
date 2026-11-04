import LeanTlb.GeneralProtocol

/-!
# A loss-based thermodynamic barrier for general systems

No quadratic potential, mechanical coordinates, or linear dynamics are required.
The equilibrium log moment-generating function of the learning loss determines
the bound. The Gaussian SS formula is a specialization of this principle.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

noncomputable def logMoment {Ω : Type*} [MeasurableSpace Ω]
    (ρ : Measure Ω) (L : Ω → ℝ) (t : ℝ) : ℝ :=
  log (∫ x, exp (t * L x) ∂ρ)

/-- Exact exponential-tilting decomposition. The nonnegative first term on
the right is the gap in the variational loss bound. -/
theorem kl_loss_decomposition {Ω : Type*} [MeasurableSpace Ω]
    (p ρ : Measure Ω) [IsProbabilityMeasure p] [IsProbabilityMeasure ρ]
    (L : Ω → ℝ) (t : ℝ) (hp : p ≪ ρ) (hKL : Integrable (llr p ρ) p)
    (hL : Integrable L p) (hExp : Integrable (fun x ↦ exp (t * L x)) ρ) :
    (InformationTheory.klDiv p ρ).toReal =
      (InformationTheory.klDiv p (ρ.tilted (fun x ↦ t * L x))).toReal +
        t * (∫ x, L x ∂p) - logMoment ρ L t := by
  let := isProbabilityMeasure_tilted hExp
  have hp' := hp.trans (absolutelyContinuous_tilted hExp)
  rw [InformationTheory.toReal_klDiv_of_measure_eq hp (by simp),
    InformationTheory.toReal_klDiv_of_measure_eq hp' (by simp),
    integral_llr_tilted_right (f := fun x ↦ t * L x) hp (hL.const_mul t) hExp hKL,
    integral_const_mul]
  unfold logMoment
  ring

/-- A lower bound on relative entropy from any integrable learning observable. -/
theorem kl_loss_lower_bound {Ω : Type*} [MeasurableSpace Ω]
    (p ρ : Measure Ω) [IsProbabilityMeasure p] [IsProbabilityMeasure ρ]
    (L : Ω → ℝ) (t : ℝ) (hp : p ≪ ρ) (hKL : Integrable (llr p ρ) p)
    (hL : Integrable L p) (hExp : Integrable (fun x ↦ exp (t * L x)) ρ) :
    t * (∫ x, L x ∂p) - logMoment ρ L t ≤ (InformationTheory.klDiv p ρ).toReal := by
  rw [kl_loss_decomposition p ρ L t hp hKL hL hExp]
  have := ENNReal.toReal_nonneg
    (a := InformationTheory.klDiv p (ρ.tilted (fun x ↦ t * L x)))
  linarith

section Physical

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [SigmaFinite μ] [NeZero μ]

/-- The general thermodynamic learning barrier. It applies to any Gibbs model
and any measurable loss with the stated finite integrals. `t` can have either
sign, so the theorem handles both upper and lower deviations from equilibrium. -/
theorem physical_variational_tlb {p : Measure Ω} [IsProbabilityMeasure p]
    {U L : Ω → ℝ} {θ t : ℝ} (hθ : 0 < θ) (hp : p ≪ μ)
    (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) (hL : Integrable L p)
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ U θ)) :
    θ * (t * (∫ x, L x ∂p) - logMoment (physicalGibbs μ U θ) L t) ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ := by
  let : IsProbabilityMeasure (physicalGibbs μ U θ) := isProbabilityMeasure_tilted hZ
  have hac := hp.trans (absolutelyContinuous_tilted hZ)
  have hKL := integrable_llr_tilted_right hp (hU.neg.div_const θ) hS hZ
  rw [physical_freeEnergy_eq_kl μ hθ.ne' hp hU hS hZ]
  exact mul_le_mul_of_nonneg_left
    (kl_loss_lower_bound p (physicalGibbs μ U θ) L t hac hKL hL hExp) hθ.le

/-- A specified loss constraint gives a strictly positive resource requirement
whenever it lies beyond the equilibrium log-moment bound. -/
theorem physical_variational_target {p : Measure Ω} [IsProbabilityMeasure p]
    {U L : Ω → ℝ} {θ t B : ℝ} (hθ : 0 < θ) (hp : p ≪ μ)
    (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) (hL : Integrable L p)
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ U θ))
    (hTarget : t * B ≤ t * (∫ x, L x ∂p)) :
    θ * (t * B - logMoment (physicalGibbs μ U θ) L t) ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ := by
  have h := physical_variational_tlb μ hθ hp hU hS hZ hL hExp
  exact (mul_le_mul_of_nonneg_left (sub_le_sub_right hTarget _) hθ.le).trans h

/-- A target upper bound on loss uses a nonpositive tilt. This covers preparing
an accurate state below its equilibrium loss, as well as discrete-state learners. -/
theorem physical_low_loss_tlb {p : Measure Ω} [IsProbabilityMeasure p]
    {U L : Ω → ℝ} {θ t B : ℝ} (hθ : 0 < θ) (ht : t ≤ 0) (hp : p ≪ μ)
    (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) (hL : Integrable L p)
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ U θ))
    (hTarget : (∫ x, L x ∂p) ≤ B) :
    θ * (t * B - logMoment (physicalGibbs μ U θ) L t) ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ :=
  physical_variational_target μ hθ hp hU hS hZ hL hExp
    (mul_le_mul_of_nonpos_left hTarget ht)

/-- Work bound for a general loss after any finite isothermal preparation
cycle. This is the general-system counterpart of the SS work theorem. -/
theorem variational_preparation_work (n : ℕ) {θ t : ℝ} (hθ : 0 < θ)
    (U : ℕ → Ω → ℝ) (q : ℕ → Measure Ω) [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel Ω Ω) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ μ)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) μ) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) μ)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs μ (U (j + 1)) θ = physicalGibbs μ (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = physicalGibbs μ (U 0) θ) (hCycle : U 0 = U n)
    (L : Ω → ℝ) (hL : Integrable L (q n))
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ (U n) θ)) :
    θ * (t * (∫ x, L x ∂q n) - logMoment (physicalGibbs μ (U n) θ) L t) ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hwork := cyclic_preparation_work_ge μ n hθ U q κ hac hS hU hNext hZ
    hGibbs hStep hStart hCycle
  exact (physical_variational_tlb μ hθ (hac n le_rfl) (hU n le_rfl) (hS n le_rfl)
    (hZ n le_rfl) hL hExp).trans hwork

/-- Minimum work to reach a specified upper bound on expected loss. This is an
active preparation theorem: the final state itself meets the target. The bound
is positive whenever `t * B` exceeds the equilibrium log moment. -/
theorem preparation_work_for_loss_target (n : ℕ) {θ t B : ℝ} (hθ : 0 < θ) (ht : t ≤ 0)
    (U : ℕ → Ω → ℝ) (q : ℕ → Measure Ω) [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel Ω Ω) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ μ)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) μ) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) μ)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs μ (U (j + 1)) θ = physicalGibbs μ (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = physicalGibbs μ (U 0) θ) (hCycle : U 0 = U n)
    (L : Ω → ℝ) (hL : Integrable L (q n))
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ (U n) θ))
    (hTarget : (∫ x, L x ∂q n) ≤ B) :
    θ * (t * B - logMoment (physicalGibbs μ (U n) θ) L t) ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hwork := cyclic_preparation_work_ge μ n hθ U q κ hac hS hU hNext hZ
    hGibbs hStep hStart hCycle
  exact (physical_low_loss_tlb μ hθ ht (hac n le_rfl) (hU n le_rfl) (hS n le_rfl)
    (hZ n le_rfl) hL hExp hTarget).trans hwork

end Physical

end TLB
