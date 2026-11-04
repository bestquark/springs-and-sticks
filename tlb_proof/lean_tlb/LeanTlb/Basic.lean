import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
  Thermodynamic learning barrier (TLB): the elementary real-analysis core of the proof,
  formalized in Lean 4 / Mathlib.

  Everything measure-theoretic (non-negativity of relative entropy, the H-theorem, the
  second law) is taken as given in the manuscript and in PROOF_REVIEW.md; what is
  formalized here is the algebra and the inequalities of elementary functions that the
  manuscript's Eqs. (2)–(6) reduce to:

  * `f a = a - 1 - log a` is non-negative for a > 0, zero exactly at a = 1, and monotone
    on [1, ∞)  — this is the whole content of Eq. (5) once the Gaussian lemma holds;
  * the Gaussian lemma's algebra: −(r/2) log a + ½(1 − 1/a)·E = (r/2) f a when E = r a;
  * the Gaussian family: Q − TΔS = (rk_BT/2) f a;
  * Eq. (5) and its positivity;
  * the η-counterexample: the release is ≤ (rk_BT/2) η², hence → 0 as R → 1⁺;
  * the uniform-box gap: −log V + ½ log((2πe)^r V²/12^r) = (r/2) log(πe/6);
  * Eq. (6): k_min = r k_BT/(2A₀) is the unique global minimizer of
    k ↦ k A₀ − (r k_BT/2) log k, with ΔF(k) − ΔF_min = (r k_BT/2) f(k/k_min).
-/

open Real

namespace TLB

/-- The barrier function `f a = a - 1 - log a`. -/
noncomputable def f (a : ℝ) : ℝ := a - 1 - Real.log a

lemma f_one : f 1 = 0 := by simp [f]

/-- `f a ≥ 0` for every `a > 0`  (Gibbs' inequality in one variable). -/
lemma f_nonneg {a : ℝ} (ha : 0 < a) : 0 ≤ f a := by
  have := Real.log_le_sub_one_of_pos ha
  unfold f; linarith

/-- `f a > 0` for `a > 0`, `a ≠ 1`. -/
lemma f_pos {a : ℝ} (ha : 0 < a) (ha1 : a ≠ 1) : 0 < f a := by
  have := Real.log_lt_sub_one_of_pos ha ha1
  unfold f; linarith

/-- `f a = 0 ↔ a = 1` on `a > 0`. -/
lemma f_eq_zero_iff {a : ℝ} (ha : 0 < a) : f a = 0 ↔ a = 1 := by
  constructor
  · intro h
    by_contra hne
    exact absurd h (ne_of_gt (f_pos ha hne))
  · rintro rfl; exact f_one

/-- Monotonicity on `[1, ∞)`: if `1 ≤ R ≤ a` then `f R ≤ f a`.
Elementary proof: `f a - f R = (a - R) - log (a / R)` and `log (a/R) ≤ a/R - 1 ≤ a - R`
because `R ≥ 1`. -/
lemma f_mono_on_ge_one {R a : ℝ} (hR : 1 ≤ R) (hRa : R ≤ a) : f R ≤ f a := by
  have hRpos : 0 < R := by linarith
  have hapos : 0 < a := by linarith
  have hdiv : 0 < a / R := div_pos hapos hRpos
  have hlog : Real.log (a / R) ≤ a / R - 1 := Real.log_le_sub_one_of_pos hdiv
  have hsplit : Real.log (a / R) = Real.log a - Real.log R := Real.log_div (ne_of_gt hapos) (ne_of_gt hRpos)
  -- a/R - 1 = (a - R)/R ≤ a - R since R ≥ 1 and a - R ≥ 0
  have hfrac : a / R - 1 ≤ a - R := by
    have h1 : a / R - 1 = (a - R) / R := by field_simp
    rw [h1]
    have hnum : 0 ≤ a - R := by linarith
    calc (a - R) / R ≤ (a - R) / 1 := by
          apply div_le_div_of_nonneg_left hnum (by norm_num) hR
      _ = a - R := by simp
  unfold f
  linarith [hlog, hsplit, hfrac]

/-- The Gaussian lemma's algebra: with `E = r a` (the prescribed second moment),
`−(r/2) log a + ½ (1 − 1/a) E = (r/2) f a`. -/
lemma gaussian_lemma_algebra {r a E : ℝ} (ha : 0 < a) (hE : E = r * a) :
    -(r / 2) * Real.log a + (1 / 2) * (1 - 1 / a) * E = (r / 2) * f a := by
  subst hE
  unfold f
  field_simp
  ring

/-- The Gaussian family (Eq. 3): heat minus `T·ΔS` equals the released free energy. -/
lemma gaussian_family_release (r kT a : ℝ) :
    (r * kT / 2) * (a - 1) - (r * kT / 2) * Real.log a = (r * kT / 2) * f a := by
  unfold f; ring

/-- Eq. (5): if the achieved ratio `a` is at least the required `R > 1`, the released free
energy `(r kT/2) f a` is at least the barrier `(r kT/2) f R`. -/
theorem tlb_bound {r kT R a : ℝ} (hr : 0 < r) (hkT : 0 < kT) (hR : 1 < R) (hRa : R ≤ a) :
    (r * kT / 2) * f R ≤ (r * kT / 2) * f a := by
  have hc : 0 ≤ r * kT / 2 := by positivity
  exact mul_le_mul_of_nonneg_left (f_mono_on_ge_one (le_of_lt hR) hRa) hc

/-- The barrier is strictly positive for every fixed `R > 1`, `r > 0`, `T > 0`. -/
theorem tlb_bound_pos {r kT R : ℝ} (hr : 0 < r) (hkT : 0 < kT) (hR : 1 < R) :
    0 < (r * kT / 2) * f R := by
  have hc : 0 < r * kT / 2 := by positivity
  exact mul_pos hc (f_pos (by linarith) (ne_of_gt hR))

/-- The η-counterexample: for `η ≥ 0` the release `(r kT/2)(η − log(1+η))` is at most
`(r kT/2) η²`; in particular it tends to zero with the improvement.  Uses
`1 − 1/x ≤ log x`. -/
theorem eta_release_le {r kT η : ℝ} (hr : 0 ≤ r) (hkT : 0 ≤ kT) (hη : 0 ≤ η) :
    (r * kT / 2) * (η - Real.log (1 + η)) ≤ (r * kT / 2) * η ^ 2 := by
  have hpos : 0 < 1 + η := by linarith
  have hlog : 1 - (1 + η)⁻¹ ≤ Real.log (1 + η) := Real.one_sub_inv_le_log_of_pos hpos
  have hkey : η - Real.log (1 + η) ≤ η ^ 2 := by
    have h1 : η - (1 - (1 + η)⁻¹) = η ^ 2 / (1 + η) := by field_simp; ring
    have h2 : η ^ 2 / (1 + η) ≤ η ^ 2 := by
      apply div_le_self (by positivity) (by linarith)
    linarith
  have hc : 0 ≤ r * kT / 2 := by positivity
  exact mul_le_mul_of_nonneg_left hkey hc

/-- The uniform-box gap: `D(U ‖ g₀) = −log V + ½ log((2πe)^r V² / 12^r) = (r/2) log(πe/6)`
for every box volume `V > 0` and every `r : ℕ`. -/
theorem uniform_box_gap (r : ℕ) {V : ℝ} (hV : 0 < V) :
    -Real.log V + (1 / 2) * Real.log ((2 * π * exp 1) ^ r * V ^ 2 / 12 ^ r)
      = ((r : ℝ) / 2) * Real.log (π * exp 1 / 6) := by
  have h2pe : 0 < 2 * π * exp 1 := by positivity
  have h12 : (0 : ℝ) < 12 := by norm_num
  have hpe6 : 0 < π * exp 1 / 6 := by positivity
  have hA : 0 < (2 * π * exp 1) ^ r := pow_pos h2pe r
  have hB : 0 < V ^ 2 := by positivity
  have hC : 0 < (12 : ℝ) ^ r := pow_pos h12 r
  rw [Real.log_div (ne_of_gt (mul_pos hA hB)) (ne_of_gt hC), Real.log_mul (ne_of_gt hA) (ne_of_gt hB),
      Real.log_pow, Real.log_pow, Real.log_pow]
  have hsplit : Real.log (π * exp 1 / 6) = Real.log (2 * π * exp 1) - Real.log 12 := by
    have : π * exp 1 / 6 = (2 * π * exp 1) / 12 := by ring
    rw [this, Real.log_div (ne_of_gt h2pe) (ne_of_gt h12)]
  rw [hsplit]
  push_cast
  ring

/-- Eq. (6): with `A₀ > 0` and `kmin = r kT / (2 A₀)`, the function
`g k = k A₀ − (r kT/2) log k` satisfies `g k − g kmin = (r kT/2) f (k / kmin)` for `k > 0`,
so `kmin` is its unique global minimizer. -/
theorem curve_min {r kT A₀ k kmin : ℝ} (hr : 0 < r) (hkT : 0 < kT) (hA : 0 < A₀) (hk : 0 < k)
    (hkmin : kmin = r * kT / (2 * A₀)) :
    (k * A₀ - (r * kT / 2) * Real.log k) - (kmin * A₀ - (r * kT / 2) * Real.log kmin)
      = (r * kT / 2) * f (k / kmin) := by
  have hkminpos : 0 < kmin := by rw [hkmin]; positivity
  have hlog : Real.log (k / kmin) = Real.log k - Real.log kmin :=
    Real.log_div (ne_of_gt hk) (ne_of_gt hkminpos)
  have hkA : kmin * A₀ = r * kT / 2 := by
    rw [hkmin]; field_simp
  have hk2 : (r * kT / 2) * (k / kmin) = k * A₀ := by
    rw [hkmin]; field_simp
  unfold f
  rw [hlog]
  linear_combination -hk2 - hkA

/-- Corollary: `kmin` minimizes the release curve globally. -/
theorem curve_min_global {r kT A₀ k kmin : ℝ} (hr : 0 < r) (hkT : 0 < kT) (hA : 0 < A₀) (hk : 0 < k)
    (hkmin : kmin = r * kT / (2 * A₀)) :
    kmin * A₀ - (r * kT / 2) * Real.log kmin ≤ k * A₀ - (r * kT / 2) * Real.log k := by
  have h := curve_min hr hkT hA hk hkmin
  have hkminpos : 0 < kmin := by rw [hkmin]; positivity
  have hf : 0 ≤ f (k / kmin) := f_nonneg (div_pos hk hkminpos)
  have hc : 0 ≤ r * kT / 2 := by positivity
  have := mul_nonneg hc hf
  linarith

end TLB
