import LeanTlb.Thermodynamics

/-! Gibbs free energy on an arbitrary reference measure and observable marginals. -/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal

namespace TLB

section GeneralGibbs

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [SigmaFinite μ]

/-- Physical Helmholtz free energy with Hamiltonian `U` and `θ = k_B T`. -/
noncomputable def physicalFreeEnergy (U : Ω → ℝ) (θ : ℝ) (p : Measure Ω) : ℝ :=
  (∫ x, U x ∂p) + θ * ∫ x, llr p μ x ∂p

noncomputable def physicalGibbs (U : Ω → ℝ) (θ : ℝ) : Measure Ω :=
  μ.tilted (fun x ↦ -U x / θ)

noncomputable def physicalEquilibriumFreeEnergy (U : Ω → ℝ) (θ : ℝ) : ℝ :=
  -θ * log (∫ x, exp (-U x / θ) ∂μ)

/-- General free-energy/KL identity, including all analytic domain conditions. -/
theorem physical_freeEnergy_eq_kl [NeZero μ] {p : Measure Ω} [IsProbabilityMeasure p]
    {U : Ω → ℝ} {θ : ℝ} (hθ : θ ≠ 0) (hp : p ≪ μ)
    (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) :
    physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ =
      θ * (InformationTheory.klDiv p (physicalGibbs μ U θ)).toReal := by
  let : IsProbabilityMeasure (physicalGibbs μ U θ) := isProbabilityMeasure_tilted hZ
  have hac : p ≪ physicalGibbs μ U θ := hp.trans (absolutelyContinuous_tilted hZ)
  rw [InformationTheory.toReal_klDiv_of_measure_eq hac (by simp)]
  rw [physicalGibbs, integral_llr_tilted_right (f := fun x ↦ -U x / θ)
    hp (hU.neg.div_const θ) hZ hS]
  simp only [physicalFreeEnergy, physicalEquilibriumFreeEnergy, integral_div, integral_neg]
  field_simp
  ring

/-- Observing fitted positions can only lower the free-energy resource. This
also covers nonthermal or position-dependent initial velocities. -/
theorem physical_freeEnergy_ge_marginal [NeZero μ]
    {p : Measure Ω} [IsProbabilityMeasure p] {U : Ω → ℝ} {θ : ℝ} (hθ : 0 < θ)
    (hp : p ≪ μ) (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    {r : ℕ} (z : Ω → Configuration r) (hz : Measurable z)
    (hEquilibrium : (physicalGibbs μ U θ).map z = gibbs r 1)
    (hq : Regular (p.map z)) :
    freeEnergy θ (p.map z) - equilibriumFreeEnergy r θ ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ := by
  let : IsProbabilityMeasure (physicalGibbs μ U θ) := isProbabilityMeasure_tilted hZ
  let : IsProbabilityMeasure (p.map z) := inferInstance
  have hac : p ≪ physicalGibbs μ U θ := hp.trans (absolutelyContinuous_tilted hZ)
  have hint : Integrable (llr p (physicalGibbs μ U θ)) p :=
    integrable_llr_tilted_right hp (hU.neg.div_const θ) hS hZ
  have h := InformationTheory.klDiv_map_le p (physicalGibbs μ U θ) hz
  rw [hEquilibrium] at h
  have hreal := ENNReal.toReal_mono (InformationTheory.klDiv_ne_top hac hint) h
  rw [freeEnergy_eq_kl hq, physical_freeEnergy_eq_kl μ hθ.ne' hp hU hS hZ]
  exact mul_le_mul_of_nonneg_left hreal hθ.le

/-- General physical TLB from the expected loss of the fitted coordinates. -/
theorem physical_learning_tlb [NeZero μ]
    {p : Measure Ω} [IsProbabilityMeasure p] {U : Ω → ℝ} {θ N k ε : ℝ}
    (hθ : 0 < θ) (hN : 0 < N) (hk : 0 < k) (hε : 0 < ε)
    (hp : p ≪ μ) (hU : Integrable U p) (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    {r : ℕ} (hr : 0 < r) (z : Ω → Configuration r) (hz : Measurable z)
    (hEquilibrium : (physicalGibbs μ U θ).map z = gibbs r 1)
    (hq : Regular (p.map z))
    (hTarget : meanExcessLoss θ N k (gibbs r 1) ≤ ε)
    (hImprove : ε < meanExcessLoss θ N k (p.map z)) :
    (r * θ / 2) * f (meanExcessLoss θ N k (p.map z) / ε) ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ := by
  let : IsProbabilityMeasure (p.map z) := inferInstance
  have h := learning_tlb hr hq hθ hN hk hε hTarget hImprove
  rw [freeEnergy_gibbs_one] at h
  exact h.trans (physical_freeEnergy_ge_marginal μ hθ hp hU hS hZ z hz hEquilibrium hq)

end GeneralGibbs

/-- Relative entropy is unchanged under an invertible measurable coordinate map. -/
theorem kl_map_equiv {Ω Ξ : Type*} [MeasurableSpace Ω] [MeasurableSpace Ξ]
    (p g : Measure Ω) [IsFiniteMeasure p] [IsFiniteMeasure g] (e : Ω ≃ᵐ Ξ) :
    InformationTheory.klDiv (p.map e) (g.map e) = InformationTheory.klDiv p g := by
  apply le_antisymm (InformationTheory.klDiv_map_le p g e.measurable)
  have h := InformationTheory.klDiv_map_le (p.map e) (g.map e) e.symm.measurable
  simpa only [Measure.map_map e.symm.measurable e.measurable,
    e.symm_comp_self, Measure.map_id] using h

end TLB
