import LeanTlb.Learning

/-!
# Empirical squared loss in fitted coordinates

The columns of `A` are the whitened design and `y` is the least-squares residual.
The two hypotheses are the normal equations and the (scaled identity) Gram
matrix. The quadratic loss identity is proved from finite sums, not assumed.
-/

open MeasureTheory ProbabilityTheory Real
open scoped BigOperators

namespace TLB

noncomputable def predict {N r : ℕ} (A : Fin N → Fin r → ℝ)
    (z : Configuration r) (i : Fin N) : ℝ := ∑ j, A i j * z j

noncomputable def empiricalLoss {N r : ℕ} (A : Fin N → Fin r → ℝ)
    (y : Fin N → ℝ) (z : Configuration r) : ℝ :=
  (∑ i, (predict A z i - y i) ^ 2) / N

lemma sum_predict_sq {N r : ℕ} (A : Fin N → Fin r → ℝ) (c : ℝ)
    (hGram : ∀ j l, (∑ i, A i j * A i l) = c * (if j = l then 1 else 0))
    (z : Configuration r) :
    (∑ i, (predict A z i) ^ 2) = c * squaredRadius z := by
  have hexpand : ∀ i, (predict A z i) ^ 2 =
      ∑ j, ∑ l, (A i j * A i l) * (z j * z l) := by
    intro i
    simp only [predict, pow_two, Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro l _
    ring
  simp_rw [hexpand]
  rw [Finset.sum_comm]
  have hinner : ∀ j, (∑ i, ∑ l, A i j * A i l * (z j * z l)) =
      ∑ l, (∑ i, A i j * A i l) * (z j * z l) := by
    intro j
    rw [Finset.sum_comm]
    simp_rw [Finset.sum_mul]
  simp_rw [hinner, hGram]
  simp [mul_ite, ite_mul, squaredRadius, Finset.mul_sum, pow_two]

lemma sum_predict_residual {N r : ℕ} (A : Fin N → Fin r → ℝ) (y : Fin N → ℝ)
    (hNormal : ∀ j, (∑ i, A i j * y i) = 0) (z : Configuration r) :
    (∑ i, predict A z i * y i) = 0 := by
  simp only [predict, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro j _
  calc
    (∑ i, A i j * z j * y i) = (∑ i, A i j * y i) * z j := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = 0 := by rw [hNormal]; ring

/-- The actual mean-squared-error objective is a quadratic plus its residual. -/
theorem empiricalLoss_decomposition {N r : ℕ} (A : Fin N → Fin r → ℝ)
    (y : Fin N → ℝ) (c : ℝ)
    (hGram : ∀ j l, (∑ i, A i j * A i l) = c * (if j = l then 1 else 0))
    (hNormal : ∀ j, (∑ i, A i j * y i) = 0) (z : Configuration r) :
    empiricalLoss A y z = empiricalLoss A y 0 + c / N * squaredRadius z := by
  have hexpand : ∀ i, (predict A z i - y i) ^ 2 =
      (predict A z i) ^ 2 - 2 * (predict A z i * y i) + (y i) ^ 2 := by
    intro i
    ring
  unfold empiricalLoss
  simp_rw [hexpand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [sum_predict_sq A c hGram, sum_predict_residual A y hNormal]
  simp only [predict, Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_sub, neg_sq]
  ring

/-- Instantiation of the physical loss relation used by `learning_tlb`. -/
theorem empiricalLoss_eq_excess {N r : ℕ} (A : Fin N → Fin r → ℝ)
    (y : Fin N → ℝ) (θ k : ℝ)
    (hGram : ∀ j l, (∑ i, A i j * A i l) = θ / k * (if j = l then 1 else 0))
    (hNormal : ∀ j, (∑ i, A i j * y i) = 0) (z : Configuration r) :
    empiricalLoss A y z = empiricalLoss A y 0 + excessLoss θ N k z := by
  rw [empiricalLoss_decomposition A y (θ / k) hGram hNormal]
  unfold excessLoss
  congr 1
  ring

end TLB
