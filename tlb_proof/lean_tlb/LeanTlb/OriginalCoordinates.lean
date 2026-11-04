import LeanTlb.CoordinateTransport
import LeanTlb.LeastSquares

/-!
# SS energy bound in the original fitted coordinates

The design matrix may have arbitrary full column rank. Its least-squares center,
quadratic whitening, Gibbs marginal, and finite-energy domain are derived here.
-/

open MeasureTheory ProbabilityTheory Real Matrix
open scoped ENNReal BigOperators Matrix

namespace TLB

noncomputable def ssPotential {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) (k : ℝ) (x : Configuration r) : ℝ :=
  k / 2 * squaredRadius (Φ *ᵥ x - y)

lemma regular_of_kl_moment {r : ℕ} {p : Measure (Configuration r)}
    [IsProbabilityMeasure p] (hac : p ≪ gibbs r 1)
    (hKL : Integrable (llr p (gibbs r 1)) p) (hm : Integrable squaredRadius p) : Regular p := by
  have hp : p ≪ volume := hac.trans (tilted_absolutelyContinuous _ _)
  have hlog := llr_tilted_right (f := logWeight r 1) hp
    (integrable_exp_logWeight r (by norm_num : (0 : ℝ) < 1))
  refine ⟨hp, hm, ?_⟩
  have hi : Integrable (fun x ↦ llr p (gibbs r 1) x + logWeight r 1 x -
      log (partition r 1)) p :=
    (hKL.add (hm.neg.div_const (2 * 1))).sub (integrable_const _)
  apply hi.congr
  filter_upwards [hlog] with x hx
  change llr p (gibbs r 1) x = -logWeight r 1 x + log (partition r 1) + llr p volume x at hx
  linarith

lemma mean_loss_in_coordinates {r : ℕ} {p : Measure (Configuration r)}
    [IsProbabilityMeasure p] (z : Configuration r ≃ᵐ Configuration r)
    (hq : Regular (p.map z)) (θ N k Lstar : ℝ) (L : Configuration r → ℝ)
    (hL : ∀ x, L x = Lstar + excessLoss θ N k (z x)) :
    (∫ x, L x ∂p) - Lstar = meanExcessLoss θ N k (p.map z) := by
  have h := mean_training_loss hq θ N k Lstar (fun w ↦ L (z.symm w)) (by
    intro w
    rw [hL, z.apply_symm_apply])
  rw [integral_map_equiv] at h
  simpa only [z.symm_apply_apply] using h

/-- Constructing the actual SS Gibbs law in standardized fitted coordinates. -/
theorem ss_gibbs_coordinates {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ)
    {θ k : ℝ} (hθ : 0 < θ) (hk : 0 < k) :
    ∃ z : Configuration r ≃ᵐ Configuration r,
      (∀ x, ssPotential Φ y k x = ssPotential Φ y k (leastSquaresCenter Φ y) +
        θ / 2 * squaredRadius (z x)) ∧
      (∀ x, empiricalLoss Φ y x = empiricalLoss Φ y (leastSquaresCenter Φ y) +
        excessLoss θ N k (z x)) ∧
      Integrable (fun x ↦ exp (-ssPotential Φ y k x / θ)) volume ∧
      (physicalGibbs volume (ssPotential Φ y k) θ).map z = gibbs r 1 := by
  obtain ⟨e, he⟩ := ss_exists_whitening Φ hΦ hθ hk
  let m := leastSquaresCenter Φ y
  let z := affineCoordinates e m
  have hz : ∀ x, squaredRadius (z x) = k / θ * squaredRadius (Φ *ᵥ (x - m)) := by
    intro x
    exact he (x - m)
  have hPotential : ∀ x, ssPotential Φ y k x = ssPotential Φ y k m +
      θ / 2 * squaredRadius (z x) := by
    intro x
    rw [hz]
    unfold ssPotential
    rw [residual_decomposition Φ hΦ y x]
    dsimp [m]
    field_simp
  have hLoss : ∀ x, empiricalLoss Φ y x = empiricalLoss Φ y m + excessLoss θ N k (z x) := by
    intro x
    rw [original_empiricalLoss_decomposition Φ hΦ y x]
    unfold excessLoss
    rw [hz]
    dsimp [m]
    field_simp
  obtain ⟨c, hc, hmap⟩ := affineCoordinates_volume e m
  have hweight : ∀ x, -ssPotential Φ y k x / θ =
      logWeight r 1 (z x) + -ssPotential Φ y k m / θ := by
    intro x
    rw [hPotential x]
    unfold logWeight
    field_simp
    ring
  have hExp := integrable_exp_logWeight r (by norm_num : (0 : ℝ) < 1)
  have hZ := integrable_exp_of_reference_scaling volume volume z
    (fun x ↦ -ssPotential Φ y k x / θ) (logWeight r 1) hExp hmap hweight
  refine ⟨z, hPotential, hLoss, hZ, ?_⟩
  exact map_tilted_of_reference_scaling volume volume z
    (fun x ↦ -ssPotential Φ y k x / θ) (logWeight r 1)
    (by unfold ssPotential squaredRadius Matrix.mulVec dotProduct; fun_prop)
    hExp hc hmap hweight

/-- The equilibrium loss floor in the original design coordinates. -/
theorem ss_equilibrium_loss {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ)
    {θ k : ℝ} (hθ : 0 < θ) (hk : 0 < k) :
    (∫ x, empiricalLoss Φ y x ∂physicalGibbs volume (ssPotential Φ y k) θ) -
      empiricalLoss Φ y (leastSquaresCenter Φ y) = (r : ℝ) * θ / (N * k) := by
  obtain ⟨z, _, hLoss, hZ, hG⟩ := ss_gibbs_coordinates Φ hΦ y hθ hk
  let : IsProbabilityMeasure (physicalGibbs volume (ssPotential Φ y k) θ) :=
    isProbabilityMeasure_tilted hZ
  have hq : Regular ((physicalGibbs volume (ssPotential Φ y k) θ).map z) := by
    rw [hG]
    exact gibbs_regular r (by norm_num : (0 : ℝ) < 1)
  rw [mean_loss_in_coordinates z hq θ N k _ _ hLoss, hG, equilibrium_loss]

/-- Regularity in fitted coordinates follows from finite physical energy and
entropy; it need not be independently assumed for the unknown whitening. -/
lemma regular_in_energy_coordinates {r : ℕ} {p : Measure (Configuration r)}
    [IsProbabilityMeasure p] {U : Configuration r → ℝ} {θ C : ℝ}
    (hθ : 0 < θ) (hp : p ≪ volume) (hU : Integrable U p) (hS : Integrable (llr p volume) p)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) volume)
    (z : Configuration r ≃ᵐ Configuration r)
    (hUform : ∀ x, U x = C + θ / 2 * squaredRadius (z x))
    (hG : (physicalGibbs volume U θ).map z = gibbs r 1) : Regular (p.map z) := by
  let : IsProbabilityMeasure (physicalGibbs volume U θ) := isProbabilityMeasure_tilted hZ
  have hac : p ≪ physicalGibbs volume U θ := hp.trans (absolutelyContinuous_tilted hZ)
  have hKL : Integrable (llr p (physicalGibbs volume U θ)) p :=
    integrable_llr_tilted_right hp (hU.neg.div_const θ) hS hZ
  have ham := hac.map z.measurable
  have hkm := InformationTheory.integrable_llr_map hac z.measurable hKL
  rw [hG] at ham hkm
  apply regular_of_kl_moment ham hkm
  rw [integrable_map_equiv]
  have hmodel : (squaredRadius ∘ z) = fun x ↦ (2 / θ) * (U x - C) := by
    funext x
    rw [hUform]
    dsimp only [Function.comp_apply]
    field_simp
    ring
  rw [hmodel]
  exact (hU.sub (integrable_const C)).const_mul _

/-- The SS TLB for an arbitrary original full-rank design and arbitrary initial
continuous distribution of finite physical energy and entropy. No whitening,
normal equations or Gaussian-reference hypotheses are supplied by the caller. -/
theorem ss_original_tlb {N r : ℕ} (hN : 0 < N) (hr : 0 < r)
    (Φ : Matrix (Fin N) (Fin r) ℝ) (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ)
    {θ k ε : ℝ} (hθ : 0 < θ) (hk : 0 < k) (hε : 0 < ε)
    {p : Measure (Configuration r)} [IsProbabilityMeasure p]
    (hp : p ≪ volume) (hU : Integrable (ssPotential Φ y k) p)
    (hS : Integrable (llr p volume) p)
    (hTarget : (r : ℝ) * θ / (N * k) ≤ ε)
    (hImprove : ε < (∫ x, empiricalLoss Φ y x ∂p) - empiricalLoss Φ y (leastSquaresCenter Φ y)) :
    (r * θ / 2) * f (((∫ x, empiricalLoss Φ y x ∂p) -
      empiricalLoss Φ y (leastSquaresCenter Φ y)) / ε) ≤
      physicalFreeEnergy volume (ssPotential Φ y k) θ p -
        physicalEquilibriumFreeEnergy (volume : Measure (Configuration r)) (ssPotential Φ y k) θ := by
  obtain ⟨z, hPotential, hLoss, hZ, hG⟩ := ss_gibbs_coordinates Φ hΦ y hθ hk
  have hq := regular_in_energy_coordinates hθ hp hU hS hZ z hPotential hG
  have hmean := mean_loss_in_coordinates z hq θ N k
    (empiricalLoss Φ y (leastSquaresCenter Φ y)) (empiricalLoss Φ y) hLoss
  rw [hmean] at hImprove ⊢
  exact physical_learning_tlb volume hθ (by exact_mod_cast hN) hk hε hp hU hS hZ
    hr z z.measurable hG hq (by simpa [equilibrium_loss] using hTarget) hImprove

end TLB
