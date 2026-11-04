import LeanTlb.GibbsPrinciple

/-!
# Work and heat for general Gibbs-preserving protocols

Hamiltonians may change arbitrarily between steps. The assumptions specify
finite energies and entropies, normalized Gibbs states, and thermal operations
preserving those states. The second-law inequalities are proved by data processing.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [SigmaFinite μ] [NeZero μ]

theorem physical_thermal_freeEnergy_le {p q : Measure Ω}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q] {U : Ω → ℝ} {θ : ℝ}
    (hθ : 0 < θ) (hp : p ≪ μ) (hq : q ≪ μ)
    (hUp : Integrable U p) (hUq : Integrable U q)
    (hSp : Integrable (llr p μ) p) (hSq : Integrable (llr q μ) q)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    (κ : Kernel Ω Ω) [IsMarkovKernel κ]
    (hGibbs : κ ∘ₘ physicalGibbs μ U θ = physicalGibbs μ U θ) (hStep : κ ∘ₘ p = q) :
    physicalFreeEnergy μ U θ q ≤ physicalFreeEnergy μ U θ p := by
  let : IsProbabilityMeasure (physicalGibbs μ U θ) := isProbabilityMeasure_tilted hZ
  have hac : p ≪ physicalGibbs μ U θ := hp.trans (absolutelyContinuous_tilted hZ)
  have hint : Integrable (llr p (physicalGibbs μ U θ)) p :=
    integrable_llr_tilted_right hp (hUp.neg.div_const θ) hSp hZ
  have h := InformationTheory.klDiv_comp_right_le p (physicalGibbs μ U θ) κ
  rw [hGibbs, hStep] at h
  have hreal := ENNReal.toReal_mono (InformationTheory.klDiv_ne_top hac hint) h
  have hm := mul_le_mul_of_nonneg_left hreal hθ.le
  rw [← physical_freeEnergy_eq_kl μ hθ.ne' hq hUq hSq hZ,
    ← physical_freeEnergy_eq_kl μ hθ.ne' hp hUp hSp hZ] at hm
  linarith

/-- Expected work performed by changing the Hamiltonian at fixed state. -/
noncomputable def physicalQuenchWork (U V : Ω → ℝ) (p : Measure Ω) : ℝ :=
  ∫ x, V x - U x ∂p

lemma physical_quenchWork_eq {p : Measure Ω} {U V : Ω → ℝ}
    (hU : Integrable U p) (hV : Integrable V p) (θ : ℝ) :
    physicalQuenchWork U V p = physicalFreeEnergy μ V θ p - physicalFreeEnergy μ U θ p := by
  rw [physicalQuenchWork, integral_sub hV hU]
  unfold physicalFreeEnergy
  ring

/-- Finite-time first-law/entropy accounting at a fixed Hamiltonian. Entropies
are divided by `k_B`, so `θ = k_B T` multiplies the entropy difference. -/
theorem physical_heat_entropy_balance (p q : Measure Ω) (U : Ω → ℝ) (θ : ℝ) :
    physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ q =
      ((∫ x, U x ∂p) - ∫ x, U x ∂q) -
        θ * ((-∫ x, llr p μ x ∂p) - (-∫ x, llr q μ x ∂q)) := by
  unfold physicalFreeEnergy
  ring

/-- Work bound for an arbitrary finite sequence of Hamiltonian quenches and
thermal operations; no scalar-stiffness restriction. -/
theorem general_preparation_work_ge (n : ℕ) {θ : ℝ} (hθ : 0 < θ)
    (U : ℕ → Ω → ℝ) (q : ℕ → Measure Ω) [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel Ω Ω) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ μ)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) μ) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) μ)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs μ (U (j + 1)) θ = physicalGibbs μ (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1)) :
    physicalFreeEnergy μ (U n) θ (q n) - physicalFreeEnergy μ (U 0) θ (q 0) ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hs : ∀ j ∈ Finset.range n,
      physicalFreeEnergy μ (U (j + 1)) θ (q (j + 1)) - physicalFreeEnergy μ (U j) θ (q j) ≤
        physicalQuenchWork (U j) (U (j + 1)) (q j) := by
    intro j hj
    have hjn := Finset.mem_range.mp hj
    have hjle : j ≤ n := by omega
    have hj1 : j + 1 ≤ n := by omega
    have hc := physical_thermal_freeEnergy_le μ hθ (hac j hjle) (hac (j + 1) hj1)
      (hNext j hjn) (hU (j + 1) hj1) (hS j hjle) (hS (j + 1) hj1)
      (hZ (j + 1) hj1) (κ j) (hGibbs j hjn) (hStep j hjn)
    rw [physical_quenchWork_eq μ (hU j hjle) (hNext j hjn) θ]
    linarith
  have hsum := Finset.sum_le_sum hs
  rwa [Finset.sum_range_sub (f := fun j ↦ physicalFreeEnergy μ (U j) θ (q j))] at hsum

/-- Preparing a nonequilibrium state from equilibrium and restoring the initial
Hamiltonian costs at least the state's excess free energy. -/
theorem cyclic_preparation_work_ge (n : ℕ) {θ : ℝ} (hθ : 0 < θ)
    (U : ℕ → Ω → ℝ) (q : ℕ → Measure Ω) [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel Ω Ω) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ μ)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) μ) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) μ)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs μ (U (j + 1)) θ = physicalGibbs μ (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = physicalGibbs μ (U 0) θ) (hCycle : U 0 = U n) :
    physicalFreeEnergy μ (U n) θ (q n) - physicalEquilibriumFreeEnergy μ (U n) θ ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hwork := general_preparation_work_ge μ n hθ U q κ hac hS hU hNext hZ hGibbs hStep
  have hF0 := physical_freeEnergy_eq_kl μ hθ.ne' (hac 0 (Nat.zero_le n))
    (hU 0 (Nat.zero_le n)) (hS 0 (Nat.zero_le n)) (hZ 0 (Nat.zero_le n))
  have hself : InformationTheory.klDiv (q 0) (physicalGibbs μ (U 0) θ) = 0 := by
    rw [← hStart, InformationTheory.klDiv_self]
  rw [hself] at hF0
  have hF0' : physicalFreeEnergy μ (U 0) θ (q 0) =
      physicalEquilibriumFreeEnergy μ (U 0) θ := by
    simpa only [ENNReal.toReal_zero, mul_zero, sub_eq_zero] using hF0
  rwa [hF0', hCycle] at hwork

/-- Full preparation-work TLB for arbitrary intermediate Hamiltonians. The
initial state is equilibrium and the original Hamiltonian is restored at the
end. The desired subsequent learning improvement is specified by its loss. -/
theorem general_preparation_learning_bound (n : ℕ) {θ N k ε : ℝ}
    (hθ : 0 < θ) (hN : 0 < N) (hk : 0 < k) (hε : 0 < ε)
    (U : ℕ → Ω → ℝ) (q : ℕ → Measure Ω) [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel Ω Ω) [∀ j, IsMarkovKernel (κ j)]
    (hac : ∀ j, j ≤ n → q j ≪ μ)
    (hS : ∀ j, j ≤ n → Integrable (llr (q j) μ) (q j))
    (hU : ∀ j, j ≤ n → Integrable (U j) (q j))
    (hNext : ∀ j, j < n → Integrable (U (j + 1)) (q j))
    (hZ : ∀ j, j ≤ n → Integrable (fun x ↦ exp (-U j x / θ)) μ)
    (hGibbs : ∀ j, j < n →
      κ j ∘ₘ physicalGibbs μ (U (j + 1)) θ = physicalGibbs μ (U (j + 1)) θ)
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = physicalGibbs μ (U 0) θ) (hCycle : U 0 = U n)
    {r : ℕ} (hr : 0 < r) (z : Ω → Configuration r) (hz : Measurable z)
    (hEquilibrium : (physicalGibbs μ (U n) θ).map z = gibbs r 1)
    (hObserved : Regular ((q n).map z))
    (hTarget : meanExcessLoss θ N k (gibbs r 1) ≤ ε)
    (hImprove : ε < meanExcessLoss θ N k ((q n).map z)) :
    (r * θ / 2) * f (meanExcessLoss θ N k ((q n).map z) / ε) ≤
      ∑ j ∈ Finset.range n, physicalQuenchWork (U j) (U (j + 1)) (q j) := by
  have hwork := cyclic_preparation_work_ge μ n hθ U q κ hac hS hU hNext hZ
    hGibbs hStep hStart hCycle
  exact (physical_learning_tlb μ hθ hN hk hε (hac n le_rfl) (hU n le_rfl) (hS n le_rfl)
    (hZ n le_rfl) hr z hz hEquilibrium hObserved hTarget hImprove).trans hwork

end TLB
