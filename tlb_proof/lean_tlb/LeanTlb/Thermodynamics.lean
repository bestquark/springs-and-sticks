import LeanTlb.Learning
import Mathlib.InformationTheory.KullbackLeibler.DataProcessing

/-!
# Work cost of isothermal preparation

A protocol alternates instantaneous changes of quadratic stiffness and Markov
thermal steps preserving the Gibbs law of the current Hamiltonian. Work is the
expected change of potential at a quench. The work inequality is derived using
KL data processing and telescoping energy accounting, not assumed as a premise.
No assertion about all possible learning algorithms or data-encoding costs is made.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

noncomputable def potentialAt {r : ℕ} (θ a : ℝ) (x : Configuration r) : ℝ :=
  θ / (2 * a) * squaredRadius x

noncomputable def freeEnergyAt {r : ℕ} (θ a : ℝ) (q : Measure (Configuration r)) : ℝ :=
  θ / (2 * a) * meanRadius q - θ * entropy q

lemma freeEnergyAt_one {r : ℕ} (θ : ℝ) (q : Measure (Configuration r)) :
    freeEnergyAt θ 1 q = freeEnergy θ q := by simp [freeEnergyAt, freeEnergy]

lemma freeEnergyAt_eq_kl {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {a : ℝ} (ha : 0 < a) (θ : ℝ) :
    freeEnergyAt θ a q + θ * log (partition r a) =
      θ * (InformationTheory.klDiv q (gibbs r a)).toReal := by
  rw [kl_gibbs_eq hq ha]
  unfold freeEnergyAt
  ring

/-- A Gibbs-preserving thermal operation cannot increase free energy. -/
theorem thermal_freeEnergy_le {r : ℕ} {p q : Measure (Configuration r)}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q]
    (hp : Regular p) (hq : Regular q) {θ a : ℝ} (hθ : 0 ≤ θ) (ha : 0 < a)
    (κ : Kernel (Configuration r) (Configuration r)) [IsMarkovKernel κ]
    (hGibbs : κ ∘ₘ gibbs r a = gibbs r a) (hStep : κ ∘ₘ p = q) :
    freeEnergyAt θ a q ≤ freeEnergyAt θ a p := by
  let := gibbs_probability r ha
  have h := InformationTheory.klDiv_comp_right_le p (gibbs r a) κ
  rw [hGibbs, hStep] at h
  have hfin := InformationTheory.klDiv_ne_top (hp.ac_gibbs ha) (hp.integrable_llr_gibbs ha)
  have hm := mul_le_mul_of_nonneg_left (ENNReal.toReal_mono hfin h) hθ
  rw [← freeEnergyAt_eq_kl hq ha θ, ← freeEnergyAt_eq_kl hp ha θ] at hm
  linarith

/-- Work done on the system when its stiffness changes instantaneously. -/
noncomputable def quenchWork {r : ℕ} (θ a b : ℝ) (q : Measure (Configuration r)) : ℝ :=
  ∫ x, potentialAt θ b x - potentialAt θ a x ∂q

lemma quenchWork_eq {r : ℕ} {q : Measure (Configuration r)} (hq : Regular q)
    (θ a b : ℝ) :
    quenchWork θ a b q = freeEnergyAt θ b q - freeEnergyAt θ a q := by
  unfold quenchWork potentialAt
  rw [integral_sub (hq.moment.const_mul _) (hq.moment.const_mul _),
    integral_const_mul, integral_const_mul]
  unfold freeEnergyAt meanRadius
  ring

/-- One quench followed by thermal relaxation obeys the work inequality. -/
theorem preparation_step {r : ℕ} {p q : Measure (Configuration r)}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q]
    (hp : Regular p) (hq : Regular q) {θ a b : ℝ} (hθ : 0 ≤ θ) (hb : 0 < b)
    (κ : Kernel (Configuration r) (Configuration r)) [IsMarkovKernel κ]
    (hGibbs : κ ∘ₘ gibbs r b = gibbs r b) (hStep : κ ∘ₘ p = q) :
    freeEnergyAt θ b q - freeEnergyAt θ a p ≤ quenchWork θ a b p := by
  rw [quenchWork_eq hp]
  have := thermal_freeEnergy_le hp hq hθ hb κ hGibbs hStep
  linarith

/-- A finite isothermal preparation protocol: each thermal step is a genuine
Markov kernel with the appropriate invariant Gibbs measure. -/
theorem preparation_work_ge {r : ℕ} (n : ℕ) (θ : ℝ) (hθ : 0 ≤ θ)
    (a : ℕ → ℝ) (q : ℕ → Measure (Configuration r))
    [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel (Configuration r) (Configuration r)) [∀ j, IsMarkovKernel (κ j)]
    (hreg : ∀ j, j ≤ n → Regular (q j))
    (ha : ∀ j, j ≤ n → 0 < a j)
    (hGibbs : ∀ j, j < n → κ j ∘ₘ gibbs r (a (j + 1)) = gibbs r (a (j + 1)))
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1)) :
    freeEnergyAt θ (a n) (q n) - freeEnergyAt θ (a 0) (q 0) ≤
      ∑ j ∈ Finset.range n, quenchWork θ (a j) (a (j + 1)) (q j) := by
  have hs : ∀ j ∈ Finset.range n,
      freeEnergyAt θ (a (j + 1)) (q (j + 1)) - freeEnergyAt θ (a j) (q j) ≤
        quenchWork θ (a j) (a (j + 1)) (q j) := by
    intro j hj
    have hjn := Finset.mem_range.mp hj
    exact preparation_step (hreg j (by omega)) (hreg (j + 1) (by omega))
      hθ (ha (j + 1) (by omega)) (κ j) (hGibbs j hjn) (hStep j hjn)
  have hsum := Finset.sum_le_sum hs
  rwa [Finset.sum_range_sub (f := fun j ↦ freeEnergyAt θ (a j) (q j))] at hsum

/-- Minimum preparation work for an ensemble capable of the specified passive
learning improvement, starting at equilibrium and restoring the same Hamiltonian. -/
theorem preparation_learning_bound {r : ℕ} (hr : 0 < r) (n : ℕ)
    {θ N k ε : ℝ} (hθ : 0 < θ) (hN : 0 < N) (hk : 0 < k) (hε : 0 < ε)
    (a : ℕ → ℝ) (q : ℕ → Measure (Configuration r))
    [∀ j, IsProbabilityMeasure (q j)]
    (κ : ℕ → Kernel (Configuration r) (Configuration r)) [∀ j, IsMarkovKernel (κ j)]
    (hreg : ∀ j, j ≤ n → Regular (q j)) (ha : ∀ j, j ≤ n → 0 < a j)
    (hGibbs : ∀ j, j < n → κ j ∘ₘ gibbs r (a (j + 1)) = gibbs r (a (j + 1)))
    (hStep : ∀ j, j < n → κ j ∘ₘ q j = q (j + 1))
    (hStart : q 0 = gibbs r 1) (haStart : a 0 = 1) (haEnd : a n = 1)
    (hTarget : meanExcessLoss θ N k (gibbs r 1) ≤ ε)
    (hImprove : ε < meanExcessLoss θ N k (q n)) :
    (r * θ / 2) * f (meanExcessLoss θ N k (q n) / ε) ≤
      ∑ j ∈ Finset.range n, quenchWork θ (a j) (a (j + 1)) (q j) := by
  have hwork := preparation_work_ge n θ hθ.le a q κ hreg ha hGibbs hStep
  rw [haStart, haEnd, hStart, freeEnergyAt_one, freeEnergyAt_one] at hwork
  exact (learning_tlb hr (hreg n le_rfl) hθ hN hk hε hTarget hImprove).trans hwork

end TLB
