import LeanTlb.Probability
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Function.L2Space

/-! Gaussian moments, admissibility, and attainment of the distribution-level bound. -/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal NNReal BigOperators

namespace TLB

private noncomputable def weight1 (a x : ℝ) : ℝ := exp (-(2 * a)⁻¹ * x ^ 2)

private lemma weight1_integrable {a : ℝ} (ha : 0 < a) : Integrable (weight1 a) :=
  integrable_exp_neg_mul_sq (by positivity)

private lemma weight1_sq_integrable {a : ℝ} (ha : 0 < a) :
    Integrable (fun x ↦ weight1 a x * x ^ 2) := by
  simpa [weight1, Real.rpow_two, mul_comm] using
    (integrable_rpow_mul_exp_neg_mul_sq (by positivity : 0 < (2 * a)⁻¹)
      (by norm_num : (-1 : ℝ) < 2))

private lemma weight1_integral {a : ℝ} (ha : 0 < a) :
    ∫ x, weight1 a x = sqrt (2 * Real.pi * a) := by
  simp only [weight1]
  rw [integral_gaussian]
  congr 1
  field_simp

private lemma weight1_sq_integral {a : ℝ} (ha : 0 < a) :
    ∫ x, weight1 a x * x ^ 2 = a * sqrt (2 * Real.pi * a) := by
  let v : ℝ≥0 := ⟨a, ha.le⟩
  have hcoe : (v : ℝ) = a := rfl
  have hv : v ≠ 0 := by
    intro h
    have he := congrArg (fun t : ℝ≥0 ↦ (t : ℝ)) h
    exact ha.ne' he
  have hsecond : ∫ x, x ^ 2 ∂gaussianReal 0 v = a := by
    have h := variance_fun_id_gaussianReal (μ := 0) (v := v)
    rw [variance_eq_integral (by fun_prop)] at h
    simpa only [integral_id_gaussianReal, sub_zero, hcoe] using h
  rw [integral_gaussianReal_eq_integral_smul hv] at hsecond
  have hpdf : ∀ x, gaussianPDFReal 0 v x = (sqrt (2 * Real.pi * a))⁻¹ * weight1 a x := by
    intro x
    simp only [gaussianPDFReal, sub_zero, hcoe, weight1]
    congr 2
    ring
  simp_rw [hpdf, smul_eq_mul, mul_assoc] at hsecond
  rw [integral_const_mul] at hsecond
  have hs : sqrt (2 * Real.pi * a) ≠ 0 := ne_of_gt (by positivity)
  field_simp at hsecond
  nlinarith [hsecond]

private lemma coordinate_product {r : ℕ} (a : ℝ) (i : Fin r) (x : Configuration r) :
    (∏ j, weight1 a (x j) * (if j = i then (x j) ^ 2 else 1)) =
      exp (logWeight r a x) * (x i) ^ 2 := by
  rw [Finset.prod_mul_distrib, exp_logWeight]
  simp [weight1]

lemma integrable_weight_coordinate {r : ℕ} {a : ℝ} (ha : 0 < a) (i : Fin r) :
    Integrable (fun x : Configuration r ↦ exp (logWeight r a x) * (x i) ^ 2) := by
  simp_rw [← coordinate_product a i]
  apply Integrable.fintype_prod (f := fun j (t : ℝ) ↦
    weight1 a t * (if j = i then t ^ 2 else 1))
  intro j
  by_cases hji : j = i
  · simpa [hji] using weight1_sq_integrable ha
  · simpa [hji] using weight1_integrable ha

lemma integral_weight_coordinate {r : ℕ} {a : ℝ} (ha : 0 < a) (i : Fin r) :
    ∫ x : Configuration r, exp (logWeight r a x) * (x i) ^ 2 =
      a * partition r a := by
  simp_rw [← coordinate_product a i]
  rw [integral_fintype_prod_volume_eq_prod
    (f := fun j (t : ℝ) ↦ weight1 a t * (if j = i then t ^ 2 else 1))]
  have heach : ∀ j : Fin r,
      (∫ t : ℝ, weight1 a t * (if j = i then t ^ 2 else 1)) =
        sqrt (2 * Real.pi * a) * (if j = i then a else 1) := by
    intro j
    by_cases hji : j = i
    · simp only [hji, ↓reduceIte]
      rw [weight1_sq_integral ha, mul_comm]
    · simp only [hji, ↓reduceIte, mul_one]
      exact weight1_integral ha
  simp_rw [heach]
  rw [Finset.prod_mul_distrib]
  simp [partition_eq r ha, mul_comm]

lemma gibbs_coordinate_integrable {r : ℕ} {a : ℝ} (ha : 0 < a) (i : Fin r) :
    Integrable (fun x : Configuration r ↦ (x i) ^ 2) (gibbs r a) := by
  rw [gibbs, integrable_tilted_iff (integrable_exp_logWeight r ha)]
  exact integrable_weight_coordinate ha i

lemma gibbs_coordinate_moment {r : ℕ} {a : ℝ} (ha : 0 < a) (i : Fin r) :
    ∫ x : Configuration r, (x i) ^ 2 ∂gibbs r a = a := by
  rw [gibbs, integral_tilted]
  simp only [smul_eq_mul]
  simp_rw [div_mul_eq_mul_div]
  rw [integral_div, integral_weight_coordinate ha i]
  change a * partition r a / partition r a = a
  have hz : partition r a ≠ 0 := by rw [partition_eq r ha]; positivity
  exact mul_div_cancel_right₀ a hz

lemma gibbs_moment_integrable (r : ℕ) {a : ℝ} (ha : 0 < a) :
    Integrable squaredRadius (gibbs r a) := by
  exact integrable_finsetSum _ (fun i _ ↦ gibbs_coordinate_integrable ha i)

/-- Equipartition, proved from the Gaussian integrals in every finite dimension. -/
theorem gibbs_meanRadius (r : ℕ) {a : ℝ} (ha : 0 < a) :
    meanRadius (gibbs r a) = (r : ℝ) * a := by
  simp only [meanRadius, squaredRadius]
  rw [integral_finsetSum]
  · simp [gibbs_coordinate_moment ha]
  · exact fun i _ ↦ gibbs_coordinate_integrable ha i

theorem gibbs_regular (r : ℕ) {a : ℝ} (ha : 0 < a) : Regular (gibbs r a) := by
  let := gibbs_probability r ha
  have hac : gibbs r a ≪ volume := tilted_absolutelyContinuous _ _
  refine ⟨hac, gibbs_moment_integrable r ha, ?_⟩
  have hlog : llr (gibbs r a) volume =ᵐ[gibbs r a]
      fun x ↦ logWeight r a x - log (partition r a) :=
    hac.ae_le (log_rnDeriv_tilted_left_self (integrable_exp_logWeight r ha))
  exact (((gibbs_moment_integrable r ha).neg.div_const (2 * a)).sub
    (integrable_const (log (partition r a)))).congr hlog.symm

/-- The partition-function free energy is the free energy of the equilibrium law. -/
theorem freeEnergy_gibbs_one (r : ℕ) (θ : ℝ) :
    freeEnergy θ (gibbs r 1) = equilibriumFreeEnergy r θ := by
  let := gibbs_probability r (by norm_num : (0 : ℝ) < 1)
  have h := freeEnergy_eq_kl (gibbs_regular r (a := 1) (by norm_num)) θ
  rw [InformationTheory.klDiv_self] at h
  simpa only [ENNReal.toReal_zero, mul_zero, sub_eq_zero] using h

/-- The bound is attained by a genuine Gaussian probability distribution. -/
theorem gaussian_attains_bound (r : ℕ) {a : ℝ} (ha : 0 < a) (θ : ℝ) :
    freeEnergy θ (gibbs r a) - equilibriumFreeEnergy r θ =
      (r * θ / 2) * f a := by
  let := gibbs_probability r ha
  rw [freeEnergy_eq_kl (gibbs_regular r ha),
    gaussian_kl_decomposition (gibbs_regular r ha) ha (gibbs_meanRadius r ha),
    InformationTheory.klDiv_self]
  simp only [ENNReal.toReal_zero, zero_add]
  ring

/-- Strict improvement alone has no distribution-independent positive energy
floor: genuine improving Gaussian ensembles can release arbitrarily little. -/
theorem arbitrarily_small_positive_release {r : ℕ} (hr : 0 < r) {θ δ : ℝ}
    (hθ : 0 < θ) (hδ : 0 < δ) :
    ∃ a : ℝ, 1 < a ∧
      0 < freeEnergy θ (gibbs r a) - equilibriumFreeEnergy r θ ∧
      freeEnergy θ (gibbs r a) - equilibriumFreeEnergy r θ < δ := by
  let c := (r : ℝ) * θ / 2
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  have hc : 0 < c := by dsimp [c]; positivity
  let η := min 1 (δ / (2 * c))
  have hη : 0 < η := lt_min (by norm_num) (by positivity)
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηδ : η * (2 * c) ≤ δ :=
    (le_div_iff₀ (by positivity : 0 < 2 * c)).mp (min_le_right _ _)
  have hηsq : η ^ 2 ≤ η := by nlinarith
  have hsmall : c * η ^ 2 < δ := by nlinarith
  refine ⟨1 + η, by linarith, ?_, ?_⟩
  · rw [gaussian_attains_bound r (by linarith : 0 < 1 + η)]
    exact tlb_bound_pos hr' hθ (by linarith)
  · rw [gaussian_attains_bound r (by linarith : 0 < 1 + η)]
    have h := eta_release_le hr'.le hθ.le hη.le
    have hf : f (1 + η) = η - log (1 + η) := by unfold f; ring
    rw [hf]
    exact h.trans_lt hsmall

end TLB
