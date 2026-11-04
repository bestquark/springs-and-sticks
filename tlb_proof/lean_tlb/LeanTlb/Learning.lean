import LeanTlb.Gaussian

/-!
# Loss, system size, and free energy

In whitened coordinates the excess empirical quadratic loss is
`k_B T / (N k) * ∑ zᵢ²`, since `U-U* = (Nk/2)(L-L*)`.
`r` is the number of fitted modes; `N` is the number of training samples.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

noncomputable def excessLoss {r : ℕ} (θ N k : ℝ) (x : Configuration r) : ℝ :=
  θ / (N * k) * squaredRadius x

noncomputable def meanExcessLoss {r : ℕ} (θ N k : ℝ)
    (q : Measure (Configuration r)) : ℝ := ∫ x, excessLoss θ N k x ∂q

lemma meanExcessLoss_eq {r : ℕ} (θ N k : ℝ) (q : Measure (Configuration r)) :
    meanExcessLoss θ N k q = θ / (N * k) * meanRadius q := by
  exact integral_const_mul _ _

/-- Exact equilibrium training-loss floor. -/
theorem equilibrium_loss (r : ℕ) (θ N k : ℝ) :
    meanExcessLoss θ N k (gibbs r 1) = r * θ / (N * k) := by
  rw [meanExcessLoss_eq, gibbs_meanRadius r (by norm_num : (0 : ℝ) < 1)]
  ring

/-- The bound in terms of the actual expected initial loss, desired stationary
loss, temperature and number of modes. The initial law need not be Gaussian. -/
theorem learning_tlb {r : ℕ} (hr : 0 < r) {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {θ N k ε : ℝ}
    (hθ : 0 < θ) (hN : 0 < N) (hk : 0 < k) (hε : 0 < ε)
    (hTarget : meanExcessLoss θ N k (gibbs r 1) ≤ ε)
    (hImprove : ε < meanExcessLoss θ N k q) :
    (r * θ / 2) * f (meanExcessLoss θ N k q / ε) ≤
      freeEnergy θ q - freeEnergy θ (gibbs r 1) := by
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  let b := meanExcessLoss θ N k q
  let e := (r : ℝ) * θ / (N * k)
  have he : 0 < e := by dsimp [e]; positivity
  have heε : e ≤ ε := by simpa [equilibrium_loss, e] using hTarget
  have hb : 0 < b := lt_trans hε hImprove
  have hR : 1 < b / ε := (one_lt_div hε).mpr hImprove
  have hRa : b / ε ≤ b / e := div_le_div_of_nonneg_left hb.le he heε
  have hm : meanRadius q = (r : ℝ) * (b / e) := by
    dsimp [b, e]
    rw [meanExcessLoss_eq]
    field_simp
  rw [freeEnergy_gibbs_one]
  exact distribution_tlb hr hq hθ hR hRa hm

theorem learning_barrier_positive {r : ℕ} (hr : 0 < r)
    {q : Measure (Configuration r)} {θ N k ε : ℝ}
    (hθ : 0 < θ) (hε : 0 < ε) (hImprove : ε < meanExcessLoss θ N k q) :
    0 < (r * θ / 2) * f (meanExcessLoss θ N k q / ε) :=
  tlb_bound_pos (by exact_mod_cast hr) hθ ((one_lt_div hε).mpr hImprove)

/-- The same theorem for a supplied training-loss function satisfying the
quadratic-model identity, with its irreducible residual loss retained. -/
theorem mean_training_loss {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) (θ N k Lstar : ℝ)
    (L : Configuration r → ℝ)
    (hL : ∀ x, L x = Lstar + excessLoss θ N k x) :
    (∫ x, L x ∂q) - Lstar = meanExcessLoss θ N k q := by
  simp_rw [hL]
  have he : Integrable (excessLoss θ N k) q := hq.moment.const_mul _
  rw [integral_add (integrable_const Lstar) he]
  simp [meanExcessLoss]

end TLB
