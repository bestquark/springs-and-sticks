import LeanTlb.QuadraticLoss
import LeanTlb.Whitening
import Mathlib.LinearAlgebra.Matrix.PosDef

/-! Construction of the SS least-squares optimum and whitening from its original design. -/

open MeasureTheory Real Matrix
open scoped BigOperators Matrix

namespace TLB

noncomputable def gram {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ) : Matrix (Fin r) (Fin r) ℝ :=
  Φᵀ * Φ

noncomputable def leastSquaresCenter {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) : Configuration r := (gram Φ)⁻¹ *ᵥ (Φᵀ *ᵥ y)

lemma gram_posDef {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) : (gram Φ).PosDef := by
  have hct : Φᴴ = Φᵀ := by ext i j; simp
  simpa only [gram, hct] using Matrix.PosDef.conjTranspose_mul_self Φ hΦ

/-- The normal equations are derived from full column rank, rather than supplied. -/
theorem leastSquares_normal {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ) :
    Φᵀ *ᵥ (Φ *ᵥ leastSquaresCenter Φ y - y) = 0 := by
  have hinv : gram Φ * (gram Φ)⁻¹ = 1 :=
    Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp (gram_posDef Φ hΦ).isUnit)
  rw [mulVec_sub, mulVec_mulVec]
  change gram Φ *ᵥ ((gram Φ)⁻¹ *ᵥ (Φᵀ *ᵥ y)) - Φᵀ *ᵥ y = 0
  rw [mulVec_mulVec, hinv, one_mulVec, sub_self]

/-- Orthogonal splitting of the squared residual in the original coordinates. -/
theorem residual_decomposition {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ) (x : Configuration r) :
    squaredRadius (Φ *ᵥ x - y) = squaredRadius (Φ *ᵥ leastSquaresCenter Φ y - y) +
      squaredRadius (Φ *ᵥ (x - leastSquaresCenter Φ y)) := by
  let m := leastSquaresCenter Φ y
  let residual := Φ *ᵥ m - y
  have hNormal : ∀ j, (∑ i, Φ i j * residual i) = 0 := by
    intro j
    exact congrFun (leastSquares_normal Φ hΦ y) j
  have hCross := sum_predict_residual Φ residual hNormal (x - m)
  have hv : ∀ i, (Φ *ᵥ x - y) i = predict Φ (x - m) i + residual i := by
    intro i
    change (Φ *ᵥ x) i - y i = (Φ *ᵥ (x - m)) i + ((Φ *ᵥ m) i - y i)
    rw [mulVec_sub]
    simp only [Pi.sub_apply]
    ring
  have hs : ∀ i, ((Φ *ᵥ x - y) i) ^ 2 = (predict Φ (x - m) i) ^ 2 +
      (residual i) ^ 2 + 2 * (predict Φ (x - m) i * residual i) := by
    intro i
    rw [hv]
    ring
  unfold squaredRadius
  simp_rw [hs, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hCross]
  change (∑ i, (Φ *ᵥ (x - m)) i ^ 2) + (∑ i, residual i ^ 2) + 2 * 0 = _
  ring

noncomputable def learningQuadratic {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (θ k : ℝ) : QuadraticForm ℝ (Configuration r) := ((k / θ) • gram Φ).toQuadraticForm'

lemma learningQuadratic_apply {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (θ k : ℝ) (x : Configuration r) :
    learningQuadratic Φ θ k x = k / θ * squaredRadius (Φ *ᵥ x) := by
  simp only [learningQuadratic, Matrix.toQuadraticForm', LinearMap.BilinMap.toQuadraticMap_apply,
    Matrix.toLinearMap₂'_apply', smul_mulVec, dotProduct_smul, smul_eq_mul]
  rw [gram, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  simp [dotProduct, squaredRadius, pow_two]

/-- Every full-rank SS design admits fitted coordinates with the exact physical
loss scaling; the original design need not have orthogonal columns. -/
theorem ss_exists_whitening {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) {θ k : ℝ} (hθ : 0 < θ) (hk : 0 < k) :
    ∃ e : Configuration r ≃ₗ[ℝ] Configuration r,
      ∀ x, squaredRadius (e x) = k / θ * squaredRadius (Φ *ᵥ x) := by
  have hpos : (learningQuadratic Φ θ k).PosDef :=
    ((gram_posDef Φ hΦ).smul (div_pos hk hθ)).toQuadraticForm'
  obtain ⟨e, he⟩ := exists_whitening (learningQuadratic Φ θ k) hpos
  exact ⟨e, fun x ↦ (he x).trans (learningQuadratic_apply Φ θ k x)⟩

/-- Empirical squared error equals its optimum plus the squared prediction
displacement divided by the sample count. -/
theorem original_empiricalLoss_decomposition {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ) (x : Configuration r) :
    empiricalLoss Φ y x = empiricalLoss Φ y (leastSquaresCenter Φ y) +
      squaredRadius (Φ *ᵥ (x - leastSquaresCenter Φ y)) / N := by
  change squaredRadius (Φ *ᵥ x - y) / N =
    squaredRadius (Φ *ᵥ leastSquaresCenter Φ y - y) / N + _
  rw [residual_decomposition Φ hΦ y x, add_div]

theorem leastSquares_is_minimum {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ) (x : Configuration r) :
    empiricalLoss Φ y (leastSquaresCenter Φ y) ≤ empiricalLoss Φ y x := by
  rw [original_empiricalLoss_decomposition Φ hΦ y x]
  apply le_add_of_nonneg_right
  unfold squaredRadius
  positivity

end TLB
