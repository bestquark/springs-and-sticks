import LeanTlb.Basic
import Mathlib.InformationTheory.KullbackLeibler.Basic
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

/-!
# Distribution-level thermodynamic learning barrier

The reference measure is Lebesgue measure on the `r` whitened fitted coordinates.
`gibbs r a` is the normalized density proportional to `exp (-∑ xᵢ² / (2a))`.
All relative entropies below are Mathlib's `InformationTheory.klDiv`, not scalar
stand-ins. Integrability hypotheses prevent the totalized Bochner integral from
silently assigning zero to an undefined entropy or moment.
-/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

abbrev Configuration (r : ℕ) := Fin r → ℝ

noncomputable def squaredRadius {r : ℕ} (x : Configuration r) : ℝ :=
  ∑ i, (x i) ^ 2

noncomputable def logWeight (r : ℕ) (a : ℝ) (x : Configuration r) : ℝ :=
  -squaredRadius x / (2 * a)

noncomputable def partition (r : ℕ) (a : ℝ) : ℝ :=
  ∫ x : Configuration r, exp (logWeight r a x)

noncomputable def gibbs (r : ℕ) (a : ℝ) : Measure (Configuration r) :=
  volume.tilted (logWeight r a)

lemma exp_logWeight (r : ℕ) (a : ℝ) (x : Configuration r) :
    exp (logWeight r a x) = ∏ i, exp (-(2 * a)⁻¹ * (x i) ^ 2) := by
  rw [← Real.exp_sum]
  congr 1
  simp only [logWeight, squaredRadius, ← Finset.mul_sum]
  ring

lemma integrable_exp_logWeight (r : ℕ) {a : ℝ} (ha : 0 < a) :
    Integrable (fun x ↦ exp (logWeight r a x)) volume := by
  simp_rw [exp_logWeight]
  exact Integrable.fintype_prod (fun _ ↦ integrable_exp_neg_mul_sq (by positivity))

lemma partition_eq (r : ℕ) {a : ℝ} (ha : 0 < a) :
    partition r a = (Real.sqrt (2 * Real.pi * a)) ^ r := by
  simp_rw [partition, exp_logWeight]
  rw [integral_fintype_prod_volume_eq_prod
    (f := fun (_ : Fin r) (x : ℝ) ↦ exp (-(2 * a)⁻¹ * x ^ 2))]
  simp_rw [integral_gaussian]
  simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  congr 2
  field_simp

lemma log_partition (r : ℕ) {a : ℝ} (ha : 0 < a) :
    log (partition r a) = (r : ℝ) / 2 * log (2 * Real.pi * a) := by
  rw [partition_eq r ha, Real.log_pow, Real.log_sqrt (by positivity)]
  ring

lemma gibbs_probability (r : ℕ) {a : ℝ} (ha : 0 < a) :
    IsProbabilityMeasure (gibbs r a) :=
  isProbabilityMeasure_tilted (integrable_exp_logWeight r ha)

/-- Regularity of a continuous initial ensemble. These are analytic domain
conditions, not assumptions of the desired bound. -/
structure Regular {r : ℕ} (q : Measure (Configuration r)) : Prop where
  ac : q ≪ volume
  moment : Integrable squaredRadius q
  entropy : Integrable (llr q volume) q

noncomputable def meanRadius {r : ℕ} (q : Measure (Configuration r)) : ℝ :=
  ∫ x, squaredRadius x ∂q

/-- Differential entropy divided by Boltzmann's constant, with a fixed reference
Lebesgue measure. -/
noncomputable def entropy {r : ℕ} (q : Measure (Configuration r)) : ℝ :=
  -∫ x, llr q volume x ∂q

/-- Expected quadratic energy minus temperature times entropy; `θ = k_B T`. -/
noncomputable def freeEnergy {r : ℕ} (θ : ℝ) (q : Measure (Configuration r)) : ℝ :=
  θ / 2 * meanRadius q - θ * entropy q

noncomputable def equilibriumFreeEnergy (r : ℕ) (θ : ℝ) : ℝ :=
  -θ * log (partition r 1)

lemma Regular.ac_gibbs {r : ℕ} {q : Measure (Configuration r)} (hq : Regular q)
    {a : ℝ} (ha : 0 < a) : q ≪ gibbs r a :=
  hq.ac.trans (absolutelyContinuous_tilted (integrable_exp_logWeight r ha))

lemma Regular.integrable_llr_gibbs {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {a : ℝ} (ha : 0 < a) :
    Integrable (llr q (gibbs r a)) q := by
  apply integrable_llr_tilted_right hq.ac _ hq.entropy (integrable_exp_logWeight r ha)
  exact hq.moment.neg.div_const (2 * a)

/-- The KL to a Gaussian reference, derived by integration of its log density. -/
theorem kl_gibbs_eq {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {a : ℝ} (ha : 0 < a) :
    (InformationTheory.klDiv q (gibbs r a)).toReal =
      -entropy q + meanRadius q / (2 * a) + log (partition r a) := by
  let := gibbs_probability r ha
  rw [InformationTheory.toReal_klDiv_of_measure_eq (hq.ac_gibbs ha) (by simp)]
  rw [gibbs, integral_llr_tilted_right (f := logWeight r a) hq.ac
    (hq.moment.neg.div_const (2 * a)) (integrable_exp_logWeight r ha) hq.entropy]
  simp only [logWeight, integral_div, integral_neg, entropy, meanRadius, partition]
  ring

/-- The actual Gibbs free-energy identity, not an assumed scalar equality. -/
theorem freeEnergy_eq_kl {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) (θ : ℝ) :
    freeEnergy θ q - equilibriumFreeEnergy r θ =
      θ * (InformationTheory.klDiv q (gibbs r 1)).toReal := by
  rw [kl_gibbs_eq hq (by norm_num : (0 : ℝ) < 1)]
  unfold freeEnergy equilibriumFreeEnergy
  ring

/-- The Gaussian KL decomposition for an arbitrary regular probability law
with the specified second moment. -/
theorem gaussian_kl_decomposition {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {a : ℝ} (ha : 0 < a)
    (hm : meanRadius q = (r : ℝ) * a) :
    (InformationTheory.klDiv q (gibbs r 1)).toReal =
      (InformationTheory.klDiv q (gibbs r a)).toReal + (r : ℝ) / 2 * f a := by
  rw [kl_gibbs_eq hq (by norm_num : (0 : ℝ) < 1), kl_gibbs_eq hq ha,
    log_partition r (by norm_num : (0 : ℝ) < 1), log_partition r ha, hm]
  rw [Real.log_mul (by positivity : (2 * Real.pi) ≠ 0) ha.ne']
  simp only [mul_one]
  unfold f
  field_simp
  ring

/-- Distribution-level energy barrier at a fixed achieved improvement. -/
theorem freeEnergy_lower_bound {r : ℕ} {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {θ a : ℝ} (hθ : 0 ≤ θ) (ha : 0 < a)
    (hm : meanRadius q = (r : ℝ) * a) :
    θ * ((r : ℝ) / 2 * f a) ≤ freeEnergy θ q - equilibriumFreeEnergy r θ := by
  rw [freeEnergy_eq_kl hq, gaussian_kl_decomposition hq ha hm]
  exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_left ENNReal.toReal_nonneg) hθ

/-- The TLB for an arbitrary continuous initial ensemble in whitened coordinates. -/
theorem distribution_tlb {r : ℕ} (hr : 0 < r) {q : Measure (Configuration r)}
    [IsProbabilityMeasure q] (hq : Regular q) {θ R a : ℝ}
    (hθ : 0 < θ) (hR : 1 < R) (hRa : R ≤ a)
    (hm : meanRadius q = (r : ℝ) * a) :
    (r * θ / 2) * f R ≤ freeEnergy θ q - equilibriumFreeEnergy r θ := by
  have ha : 0 < a := lt_of_lt_of_le (by linarith : 0 < R) hRa
  have h := freeEnergy_lower_bound hq hθ.le ha hm
  have hmono := tlb_bound (r := (r : ℝ)) (by exact_mod_cast hr) hθ hR hRa
  nlinarith

end TLB
