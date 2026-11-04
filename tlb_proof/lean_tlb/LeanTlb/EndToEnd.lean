import LeanTlb.QuadraticLoss
import LeanTlb.Thermodynamics

/-! The TLB stated directly for empirical mean squared training loss. -/

open MeasureTheory ProbabilityTheory Real
open scoped BigOperators

namespace TLB

/-- Expected excess empirical loss equals the physical quadratic loss used by
the free-energy theorem. -/
theorem expected_empirical_excess {N r : ℕ} (A : Fin N → Fin r → ℝ)
    (y : Fin N → ℝ) (θ k : ℝ)
    (hGram : ∀ j l, (∑ i, A i j * A i l) = θ / k * (if j = l then 1 else 0))
    (hNormal : ∀ j, (∑ i, A i j * y i) = 0)
    {q : Measure (Configuration r)} [IsProbabilityMeasure q] (hq : Regular q) :
    (∫ x, empiricalLoss A y x ∂q) - empiricalLoss A y 0 =
      meanExcessLoss θ N k q :=
  mean_training_loss hq θ N k (empiricalLoss A y 0) (empiricalLoss A y)
    (empiricalLoss_eq_excess A y θ k hGram hNormal)

/-- The energy bound in terms of a dataset's empirical loss and fitted dimension.
`A` and `y` describe the centered, whitened least-squares model. -/
theorem empirical_loss_tlb {N r : ℕ} (hN : 0 < N) (hr : 0 < r)
    (A : Fin N → Fin r → ℝ) (y : Fin N → ℝ) {θ k ε : ℝ}
    (hθ : 0 < θ) (hk : 0 < k) (hε : 0 < ε)
    (hGram : ∀ j l, (∑ i, A i j * A i l) = θ / k * (if j = l then 1 else 0))
    (hNormal : ∀ j, (∑ i, A i j * y i) = 0)
    {q : Measure (Configuration r)} [IsProbabilityMeasure q] (hq : Regular q)
    (hTarget : (∫ x, empiricalLoss A y x ∂gibbs r 1) - empiricalLoss A y 0 ≤ ε)
    (hImprove : ε < (∫ x, empiricalLoss A y x ∂q) - empiricalLoss A y 0) :
    (r * θ / 2) * f (((∫ x, empiricalLoss A y x ∂q) - empiricalLoss A y 0) / ε) ≤
      freeEnergy θ q - freeEnergy θ (gibbs r 1) := by
  let := gibbs_probability r (by norm_num : (0 : ℝ) < 1)
  rw [expected_empirical_excess A y θ k hGram hNormal hq] at hImprove ⊢
  rw [expected_empirical_excess A y θ k hGram hNormal
    (gibbs_regular r (a := 1) (by norm_num))] at hTarget
  exact learning_tlb hr hq hθ (by exact_mod_cast hN) hk hε hTarget hImprove

end TLB
