import LeanTlb.Probability
import Mathlib.LinearAlgebra.QuadraticForm.Real
import Mathlib.Analysis.Normed.Module.FiniteDimension

/-! Existence of fitted coordinates for any positive-definite real quadratic form. -/

open MeasureTheory Real
open scoped BigOperators

namespace TLB

/-- Whitening is available for every positive-definite quadratic form; it is
not a restriction to a diagonal or isotropic original stiffness matrix. -/
theorem exists_whitening {r : ℕ} (Q : QuadraticForm ℝ (Configuration r))
    (hQ : Q.PosDef) :
    ∃ e : Configuration r ≃ₗ[ℝ] Configuration r,
      ∀ x, squaredRadius (e x) = Q x := by
  have hn : Module.finrank ℝ (Configuration r) = r := by simp [Configuration]
  obtain ⟨w, hw, ⟨e⟩⟩ := Q.equivalent_one_zero_neg_one_weighted_sum_squared
  have hpos : ∀ i, 0 < w i := by
    intro i
    have hsingle : (Pi.single i (1 : ℝ) : Fin (Module.finrank ℝ (Configuration r)) → ℝ) ≠ 0 := by
      intro h
      have := congrFun h i
      simpa using this
    have hne : e.symm (Pi.single i (1 : ℝ)) ≠ 0 := by
      intro h
      apply hsingle
      have := congrArg e h
      simpa using this
    have h := hQ _ hne
    rw [e.symm.map_app] at h
    simpa [QuadraticMap.weightedSumSquares_apply, Pi.single_apply] using h
  have hone : w = fun _ ↦ 1 := by
    funext i
    rcases hw i with h | h | h
    · linarith [hpos i]
    · linarith [hpos i]
    · exact h
  have he : ∀ x, (∑ i, (e x i) ^ 2) = Q x := by
    intro x
    have h := e.map_app x
    simpa [hone, QuadraticMap.weightedSumSquares_apply, pow_two] using h
  let cast : (Fin (Module.finrank ℝ (Configuration r)) → ℝ) ≃ₗ[ℝ] Configuration r :=
    LinearEquiv.funCongrLeft ℝ ℝ (finCongr hn).symm
  refine ⟨e.toLinearEquiv.trans cast, ?_⟩
  intro x
  change squaredRadius (cast (e x)) = Q x
  rw [← he x]
  unfold squaredRadius cast
  exact Equiv.sum_comp (finCongr hn).symm (fun i ↦ (e x i) ^ 2)

end TLB
