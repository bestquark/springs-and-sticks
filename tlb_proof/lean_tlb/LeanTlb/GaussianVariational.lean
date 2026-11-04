import LeanTlb.Variational

/-! The SS Gaussian barrier as an instance of the general loss variational theorem. -/

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal BigOperators

namespace TLB

lemma gaussian_tilt_weight (r : ℕ) {a : ℝ} (ha : 0 < a) (x : Configuration r) :
    logWeight r 1 x + ((1 - 1 / a) / 2) * squaredRadius x = logWeight r a x := by
  unfold logWeight
  field_simp
  ring

lemma gaussian_exp_moment_integrable (r : ℕ) {a : ℝ} (ha : 0 < a) :
    Integrable (fun x ↦ exp (((1 - 1 / a) / 2) * squaredRadius x)) (gibbs r 1) := by
  rw [gibbs, integrable_tilted_iff (integrable_exp_logWeight r (by norm_num : (0 : ℝ) < 1))]
  simp only [smul_eq_mul, ← Real.exp_add, gaussian_tilt_weight r ha]
  exact integrable_exp_logWeight r ha

/-- The equilibrium log-moment function giving the quadratic SS barrier. -/
theorem gaussian_logMoment (r : ℕ) {a : ℝ} (ha : 0 < a) :
    logMoment (gibbs r 1) squaredRadius ((1 - 1 / a) / 2) = (r : ℝ) / 2 * log a := by
  unfold logMoment gibbs
  rw [integral_exp_tilted]
  simp only [Pi.add_apply, gaussian_tilt_weight r ha]
  change log (partition r a / partition r 1) = _
  have hza : partition r a ≠ 0 := by rw [partition_eq r ha]; positivity
  have hz1 : partition r 1 ≠ 0 := by rw [partition_eq r (by norm_num)]; positivity
  rw [Real.log_div hza hz1, log_partition r ha,
    log_partition r (by norm_num : (0 : ℝ) < 1),
    Real.log_mul (by positivity : (2 * Real.pi) ≠ 0) ha.ne']
  simp only [mul_one]
  ring

/-- The old Gaussian TLB follows from the same general theorem that applies
to other equilibrium losses and other Gibbs-preserving dynamics. -/
theorem gaussian_bound_from_variational {r : ℕ} {p : Measure (Configuration r)}
    [IsProbabilityMeasure p] (hp : Regular p) {a : ℝ} (ha : 0 < a)
    (hMean : meanRadius p = (r : ℝ) * a) :
    (r : ℝ) / 2 * f a ≤ (InformationTheory.klDiv p (gibbs r 1)).toReal := by
  let := gibbs_probability r (by norm_num : (0 : ℝ) < 1)
  have h := kl_loss_lower_bound p (gibbs r 1) squaredRadius ((1 - 1 / a) / 2)
    (hp.ac_gibbs (by norm_num)) (hp.integrable_llr_gibbs (by norm_num)) hp.moment
    (gaussian_exp_moment_integrable r ha)
  rw [gaussian_logMoment r ha] at h
  change ((1 - 1 / a) / 2) * meanRadius p - (r : ℝ) / 2 * log a ≤ _ at h
  rw [hMean] at h
  have hid : ((1 - 1 / a) / 2) * ((r : ℝ) * a) - (r : ℝ) / 2 * log a =
      (r : ℝ) / 2 * f a := by
    unfold f
    field_simp
  rwa [hid] at h

end TLB
