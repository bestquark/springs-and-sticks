import LeanTlb.GibbsPrinciple
import LeanTlb.Whitening
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-! Transport of Gibbs laws through affine changes of physical coordinates. -/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

theorem map_tilted_equiv {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (μ : Measure α) (e : α ≃ᵐ β) (f : α → ℝ) (hf : Measurable f) :
    (μ.tilted f).map e = (μ.map e).tilted (fun y ↦ f (e.symm y)) := by
  have hZ : (∫ y, exp (f (e.symm y)) ∂μ.map e) = ∫ x, exp (f x) ∂μ := by
    rw [integral_map_equiv]
    simp
  ext s hs
  rw [Measure.map_apply e.measurable hs, tilted_apply' _ _ (e.measurable hs),
    tilted_apply' _ _ hs, hZ, setLIntegral_map hs (by fun_prop) e.measurable]
  simp

theorem tilted_smul_reference {α : Type*} [MeasurableSpace α]
    (μ : Measure α) (f : α → ℝ) {c : ℝ} (hc : 0 < c) :
    ((ENNReal.ofReal c) • μ).tilted f = μ.tilted f := by
  unfold Measure.tilted
  rw [integral_smul_measure]
  simp only [ENNReal.toReal_ofReal hc.le, smul_eq_mul]
  rw [withDensity_smul_measure, ← withDensity_smul' _ _ ENNReal.ofReal_ne_top]
  congr 1
  funext x
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [← ENNReal.ofReal_mul hc.le]
  congr 1
  rw [← mul_div_assoc, mul_div_mul_left _ _ hc.ne']

theorem tilted_add_constant {α : Type*} [MeasurableSpace α]
    (μ : Measure α) [NeZero μ] (f : α → ℝ)
    (hf : Integrable (fun x ↦ exp (f x)) μ) (c : ℝ) :
    μ.tilted (fun x ↦ f x + c) = μ.tilted f := by
  let := isProbabilityMeasure_tilted hf
  have h := tilted_tilted hf (fun _ ↦ c)
  rw [tilted_const] at h
  exact h.symm

/-- Normalized Gibbs distributions ignore the constant Jacobian of an affine
coordinate change and the arbitrary additive energy reference. -/
theorem map_tilted_of_reference_scaling {α β : Type*}
    [MeasurableSpace α] [MeasurableSpace β]
    (μ : Measure α) (ν : Measure β) [NeZero ν] (e : α ≃ᵐ β)
    (f : α → ℝ) (g : β → ℝ) (hf : Measurable f)
    (hg : Integrable (fun y ↦ exp (g y)) ν)
    {c d : ℝ} (hc : 0 < c) (hmap : μ.map e = (ENNReal.ofReal c) • ν)
    (hfg : ∀ x, f x = g (e x) + d) :
    (μ.tilted f).map e = ν.tilted g := by
  rw [map_tilted_equiv μ e f hf, hmap, tilted_smul_reference ν _ hc]
  have hfun : (fun y ↦ f (e.symm y)) = fun y ↦ g y + d := by
    funext y
    rw [hfg, e.apply_symm_apply]
  rw [hfun, tilted_add_constant ν g hg d]

theorem integrable_exp_of_reference_scaling {α β : Type*}
    [MeasurableSpace α] [MeasurableSpace β]
    (μ : Measure α) (ν : Measure β) (e : α ≃ᵐ β)
    (f : α → ℝ) (g : β → ℝ)
    (hg : Integrable (fun y ↦ exp (g y)) ν)
    {c d : ℝ} (hmap : μ.map e = (ENNReal.ofReal c) • ν)
    (hfg : ∀ x, f x = g (e x) + d) : Integrable (fun x ↦ exp (f x)) μ := by
  have ht : Integrable (fun y ↦ exp (g y + d)) (μ.map e) := by
    rw [hmap]
    simp_rw [Real.exp_add]
    exact (hg.mul_const (exp d)).smul_measure ENNReal.ofReal_ne_top
  have h := (integrable_map_equiv e (fun y ↦ exp (g y + d))).mp ht
  simpa only [Function.comp_def, ← hfg] using h

noncomputable def affineCoordinates {r : ℕ}
    (e : Configuration r ≃ₗ[ℝ] Configuration r) (center : Configuration r) :
    Configuration r ≃ᵐ Configuration r :=
  (Homeomorph.addRight (-center)).toMeasurableEquiv.trans
    e.toContinuousLinearEquiv.toHomeomorph.toMeasurableEquiv

lemma affineCoordinates_apply {r : ℕ}
    (e : Configuration r ≃ₗ[ℝ] Configuration r) (center x : Configuration r) :
    affineCoordinates e center x = e (x - center) := by
  rfl

/-- Affine whitening rescales ordinary Lebesgue measure by a positive constant. -/
theorem affineCoordinates_volume {r : ℕ}
    (e : Configuration r ≃ₗ[ℝ] Configuration r) (center : Configuration r) :
    ∃ c : ℝ, 0 < c ∧ volume.map (affineCoordinates e center) = ENNReal.ofReal c • volume := by
  have hd : LinearMap.det e.toLinearMap ≠ 0 := by
    rw [← LinearEquiv.coe_det]
    exact Units.ne_zero _
  refine ⟨abs (LinearMap.det e.toLinearMap)⁻¹, by positivity, ?_⟩
  have he : Measurable e := e.toContinuousLinearEquiv.continuous.measurable
  have hfun : (affineCoordinates e center : Configuration r → Configuration r) =
      e ∘ (fun x ↦ x + -center) := rfl
  rw [hfun, ← Measure.map_map he (by fun_prop), map_add_right_eq_self]
  exact Real.map_linearMap_volume_pi_eq_smul_volume_pi hd

end TLB
