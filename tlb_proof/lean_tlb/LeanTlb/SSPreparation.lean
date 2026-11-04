import LeanTlb.OriginalPhaseSpace
import LeanTlb.GeneralProtocol

/-!
# Preparation cost for the SS model in original coordinates

The empirical training loss is evaluated on the final prepared ensemble, which
is the initial ensemble for subsequent passive learning. Intermediate
Hamiltonians are arbitrary. The preparation starts at Gibbs equilibrium and
ends with the same physical SS Hamiltonian.
-/

open MeasureTheory ProbabilityTheory Real Matrix
open scoped ENNReal BigOperators Matrix

namespace TLB

/-- End-to-end minimum preparation-work bound in original SS design coordinates.
Full column rank and positive masses replace any assumed whitening or Gaussian
marginal. The second law is derived from the specified thermal operations. -/
theorem ss_original_preparation_work {N r s : ℕ} (hN : 0 < N) (hr : 0 < r)
    (Φ : Matrix (Fin N) (Fin r) ℝ) (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ)
    (M : Matrix (Fin s) (Fin s) ℝ) (hM : M.PosDef)
    (n : ℕ) {θ k ε : ℝ} (hθ : 0 < θ) (hk : 0 < k) (hε : 0 < ε)
    (U : ℕ → PhaseSpace r s → ℝ) (q : ℕ → Measure (PhaseSpace r s))
    [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel (PhaseSpace r s) (PhaseSpace r s)) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ volume)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) volume) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) volume)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs volume (U (j + 1)) θ = physicalGibbs volume (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = physicalGibbs volume (U 0) θ)
    (hCycle : U 0 = U n) (hFinal : U n = ssHamiltonian Φ y k M)
    (hTarget : (r : ℝ) * θ / (N * k) ≤ ε)
    (hImprove : ε < (∫ x, empiricalLoss Φ y x.1 ∂q n) -
      empiricalLoss Φ y (leastSquaresCenter Φ y)) :
    (r * θ / 2) * f (((∫ x, empiricalLoss Φ y x.1 ∂q n) -
      empiricalLoss Φ y (leastSquaresCenter Φ y)) / ε) ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hwork := cyclic_preparation_work_ge volume n hθ U q κ hac hS hU hNext hZ
    hGibbs hStep hStart hCycle
  have hEnergy : Integrable (ssHamiltonian Φ y k M) (q n) := by
    simpa only [hFinal] using hU n le_rfl
  rw [hFinal] at hwork
  exact (ss_original_phase_tlb hN hr Φ hΦ y M hM hθ hk hε (hac n le_rfl)
    hEnergy (hS n le_rfl) hTarget hImprove).trans hwork

end TLB
