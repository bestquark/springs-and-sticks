import LeanTlb.Variational

/-!
# System size for independent equilibrium modes

Equilibrium mode laws and losses are arbitrary. The initial law may correlate
the modes. Additive loss makes the equilibrium log-moment function extensive.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

theorem additive_logMoment {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω]
    (ρ : ι → Measure Ω) [∀ i, IsProbabilityMeasure (ρ i)]
    (L : ι → Ω → ℝ) (t : ℝ)
    (hExp : ∀ i, Integrable (fun x ↦ exp (t * L i x)) (ρ i)) :
    logMoment (Measure.pi ρ) (fun x ↦ ∑ i, L i (x i)) t =
      ∑ i, logMoment (ρ i) (L i) t := by
  have hfun : ∀ x : ι → Ω, exp (t * ∑ i, L i (x i)) =
      ∏ i, exp (t * L i (x i)) := by
    intro x
    rw [Finset.mul_sum, Real.exp_sum]
  unfold logMoment
  simp_rw [hfun]
  rw [integral_fintype_prod_eq_prod (f := fun i x ↦ exp (t * L i x))]
  exact Real.log_prod (fun i _ ↦ (integral_exp_pos (hExp i)).ne')

theorem additive_exp_integrable {ι Ω : Type*} [Fintype ι] [MeasurableSpace Ω]
    (ρ : ι → Measure Ω) [∀ i, IsProbabilityMeasure (ρ i)]
    (L : ι → Ω → ℝ) (t : ℝ)
    (hExp : ∀ i, Integrable (fun x ↦ exp (t * L i x)) (ρ i)) :
    Integrable (fun x ↦ exp (t * ∑ i, L i (x i))) (Measure.pi ρ) := by
  simp_rw [Finset.mul_sum, Real.exp_sum]
  exact Integrable.fintype_prod hExp

/-- For identical equilibrium modes, the log-moment function scales exactly
with mode count, even for nonquadratic, discrete, or nonlinear losses. -/
theorem identical_modes_logMoment {Ω : Type*} [MeasurableSpace Ω]
    (r : ℕ) (ρ : Measure Ω) [IsProbabilityMeasure ρ] (L : Ω → ℝ) (t : ℝ)
    (hExp : Integrable (fun x ↦ exp (t * L x)) ρ) :
    logMoment (Measure.pi (fun _ : Fin r ↦ ρ)) (fun x ↦ ∑ i, L (x i)) t =
      (r : ℝ) * logMoment ρ L t := by
  rw [additive_logMoment (fun _ : Fin r ↦ ρ) (fun _ ↦ L) t (fun _ ↦ hExp)]
  simp

/-- An extensive information bound for arbitrary initial distributions and
identically distributed equilibrium modes. `b` is mean loss per mode. -/
theorem extensive_loss_bound {Ω : Type*} [MeasurableSpace Ω]
    (r : ℕ) (ρ : Measure Ω) [IsProbabilityMeasure ρ] (L : Ω → ℝ) (t b : ℝ)
    (p : Measure (Fin r → Ω)) [IsProbabilityMeasure p]
    (hp : p ≪ Measure.pi (fun _ : Fin r ↦ ρ))
    (hKL : Integrable (llr p (Measure.pi (fun _ : Fin r ↦ ρ))) p)
    (hL : Integrable (fun x ↦ ∑ i, L (x i)) p)
    (hExp : Integrable (fun x ↦ exp (t * L x)) ρ)
    (hMean : (∫ x, ∑ i, L (x i) ∂p) = (r : ℝ) * b) :
    (r : ℝ) * (t * b - logMoment ρ L t) ≤
      (InformationTheory.klDiv p (Measure.pi (fun _ : Fin r ↦ ρ))).toReal := by
  have h := kl_loss_lower_bound p (Measure.pi (fun _ : Fin r ↦ ρ))
    (fun x ↦ ∑ i, L (x i)) t hp hKL hL
    (additive_exp_integrable (fun _ : Fin r ↦ ρ) (fun _ ↦ L) t (fun _ ↦ hExp))
  rw [identical_modes_logMoment r ρ L t hExp, hMean] at h
  convert h using 1 <;> ring

/-- The physical size-dependent bound for any system whose measured modes are
independent and identically distributed at equilibrium. The system may contain
additional unobserved variables, and its initial modes may be correlated. -/
theorem physical_extensive_tlb {Ξ Ω : Type*} [MeasurableSpace Ξ] [MeasurableSpace Ω]
    (μ : Measure Ξ) [SigmaFinite μ] [NeZero μ]
    (r : ℕ) (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (L : Ω → ℝ) (t b : ℝ) (z : Ξ → (Fin r → Ω)) (hz : Measurable z)
    {p : Measure Ξ} [IsProbabilityMeasure p] {U : Ξ → ℝ} {θ : ℝ}
    (hθ : 0 < θ) (hp : p ≪ μ) (hU : Integrable U p)
    (hS : Integrable (llr p μ) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    (hEquilibrium : (physicalGibbs μ U θ).map z = Measure.pi (fun _ : Fin r ↦ ρ))
    (hL : Integrable (fun x ↦ ∑ i, L (x i)) (p.map z))
    (hExp : Integrable (fun x ↦ exp (t * L x)) ρ)
    (hMean : (∫ x, ∑ i, L (x i) ∂p.map z) = (r : ℝ) * b) :
    (r : ℝ) * θ * (t * b - logMoment ρ L t) ≤
      physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ := by
  let : IsProbabilityMeasure (physicalGibbs μ U θ) := isProbabilityMeasure_tilted hZ
  have hac : p ≪ physicalGibbs μ U θ := hp.trans (absolutelyContinuous_tilted hZ)
  have hKL : Integrable (llr p (physicalGibbs μ U θ)) p :=
    integrable_llr_tilted_right hp (hU.neg.div_const θ) hS hZ
  have ham := hac.map hz
  have hkm := InformationTheory.integrable_llr_map hac hz hKL
  have hdata := InformationTheory.klDiv_map_le p (physicalGibbs μ U θ) hz
  rw [hEquilibrium] at ham hkm hdata
  have hbound := extensive_loss_bound r ρ L t b (p.map z) ham hkm hL hExp hMean
  have hreal := ENNReal.toReal_mono (InformationTheory.klDiv_ne_top hac hKL) hdata
  rw [physical_freeEnergy_eq_kl μ hθ.ne' hp hU hS hZ]
  have h := mul_le_mul_of_nonneg_left (hbound.trans hreal) hθ.le
  convert h using 1 <;> ring

end TLB
