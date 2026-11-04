import LeanTlb.OriginalCoordinates
import LeanTlb.PhaseSpace

/-! The physical SS bound with an arbitrary positive-definite mass matrix. -/

open MeasureTheory ProbabilityTheory Real Matrix
open scoped ENNReal BigOperators Matrix

namespace TLB

noncomputable def kineticEnergy {s : ℕ} (M : Matrix (Fin s) (Fin s) ℝ)
    (v : Configuration s) : ℝ := M.toQuadraticForm' v / 2

lemma measurable_kineticEnergy {s : ℕ} (M : Matrix (Fin s) (Fin s) ℝ) :
    Measurable (kineticEnergy M) := by
  change Measurable (fun v ↦ M.toQuadraticForm' v / 2)
  simp only [Matrix.toQuadraticForm', LinearMap.BilinMap.toQuadraticMap_apply,
    Matrix.toLinearMap₂'_apply']
  unfold Matrix.mulVec dotProduct
  fun_prop

lemma continuous_ssPotential {N r : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) (k : ℝ) : Continuous (ssPotential Φ y k) := by
  change Continuous (fun x : Configuration r ↦ k / 2 * ∑ i, ((∑ j, Φ i j * x j) - y i) ^ 2)
  fun_prop

lemma kineticEnergy_nonneg {s : ℕ} {M : Matrix (Fin s) (Fin s) ℝ} (hM : M.PosDef)
    (v : Configuration s) : 0 ≤ kineticEnergy M v :=
  div_nonneg (hM.toQuadraticForm'.nonneg v) (by norm_num)

/-- Positive-definite masses give a finite Maxwell partition function. -/
theorem mass_partition_integrable {s : ℕ} (M : Matrix (Fin s) (Fin s) ℝ)
    (hM : M.PosDef) {θ : ℝ} (hθ : 0 < θ) :
    Integrable (fun v ↦ exp (-kineticEnergy M v / θ)) volume := by
  let Q := (1 / θ) • M.toQuadraticForm'
  obtain ⟨e, he⟩ := exists_whitening Q (hM.toQuadraticForm'.smul (by positivity))
  let z := affineCoordinates e 0
  have he' : ∀ v, squaredRadius (z v) = (1 / θ) * M.toQuadraticForm' v := by
    intro v
    simpa [z, affineCoordinates_apply, Q] using he v
  obtain ⟨c, _, hmap⟩ := affineCoordinates_volume e 0
  apply integrable_exp_of_reference_scaling volume volume z
    (fun v ↦ -kineticEnergy M v / θ) (logWeight s 1)
    (integrable_exp_logWeight s (by norm_num : (0 : ℝ) < 1)) hmap (d := 0)
  intro v
  rw [show logWeight s 1 (z v) = -squaredRadius (z v) / 2 by simp [logWeight], he']
  unfold kineticEnergy
  ring

noncomputable def ssHamiltonian {N r s : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) (k : ℝ) (M : Matrix (Fin s) (Fin s) ℝ) (x : PhaseSpace r s) : ℝ :=
  ssPotential Φ y k x.1 + kineticEnergy M x.2

lemma ss_phase_logWeight {N r s : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) (k θ : ℝ) (M : Matrix (Fin s) (Fin s) ℝ) (x : PhaseSpace r s) :
    -ssHamiltonian Φ y k M x / θ = -ssPotential Φ y k x.1 / θ + -kineticEnergy M x.2 / θ := by
  unfold ssHamiltonian
  ring

theorem ss_phase_gibbs_factorization {N r s : ℕ} (Φ : Matrix (Fin N) (Fin r) ℝ)
    (y : Fin N → ℝ) (k θ : ℝ) (M : Matrix (Fin s) (Fin s) ℝ) :
    physicalGibbs volume (ssHamiltonian Φ y k M) θ =
      (physicalGibbs volume (ssPotential Φ y k) θ).prod
        (physicalGibbs volume (kineticEnergy M) θ) := by
  unfold physicalGibbs
  simp_rw [ss_phase_logWeight]
  exact tilted_prod volume volume (fun x ↦ -ssPotential Φ y k x / θ)
    (fun v ↦ -kineticEnergy M v / θ)
    ((continuous_ssPotential Φ y k).measurable.neg.div_const θ)
    ((measurable_kineticEnergy M).neg.div_const θ)

/-- The full SS bound in its original coordinates, including kinetic energy,
arbitrary positive-definite masses, and arbitrary nonthermal initial velocities. -/
theorem ss_original_phase_tlb {N r s : ℕ} (hN : 0 < N) (hr : 0 < r)
    (Φ : Matrix (Fin N) (Fin r) ℝ) (hΦ : Function.Injective Φ.mulVec) (y : Fin N → ℝ)
    (M : Matrix (Fin s) (Fin s) ℝ) (hM : M.PosDef)
    {θ k ε : ℝ} (hθ : 0 < θ) (hk : 0 < k) (hε : 0 < ε)
    {p : Measure (PhaseSpace r s)} [IsProbabilityMeasure p]
    (hp : p ≪ volume) (hU : Integrable (ssHamiltonian Φ y k M) p)
    (hS : Integrable (llr p volume) p)
    (hTarget : (r : ℝ) * θ / (N * k) ≤ ε)
    (hImprove : ε < (∫ x, empiricalLoss Φ y x.1 ∂p) - empiricalLoss Φ y (leastSquaresCenter Φ y)) :
    (r * θ / 2) * f (((∫ x, empiricalLoss Φ y x.1 ∂p) -
      empiricalLoss Φ y (leastSquaresCenter Φ y)) / ε) ≤
      physicalFreeEnergy volume (ssHamiltonian Φ y k M) θ p -
        physicalEquilibriumFreeEnergy (volume : Measure (PhaseSpace r s)) (ssHamiltonian Φ y k M) θ := by
  obtain ⟨z, hPotential, hLoss, hZpos, hGpos⟩ := ss_gibbs_coordinates Φ hΦ y hθ hk
  have hZvel := mass_partition_integrable M hM hθ
  let : IsProbabilityMeasure (physicalGibbs volume (ssPotential Φ y k) θ) :=
    isProbabilityMeasure_tilted hZpos
  let : IsProbabilityMeasure (physicalGibbs volume (kineticEnergy M) θ) :=
    isProbabilityMeasure_tilted hZvel
  have hZ : Integrable (fun x ↦ exp (-ssHamiltonian Φ y k M x / θ)) volume := by
    simp_rw [ss_phase_logWeight, Real.exp_add]
    exact hZpos.mul_prod hZvel
  let : IsProbabilityMeasure (physicalGibbs volume (ssHamiltonian Φ y k M) θ) :=
    isProbabilityMeasure_tilted hZ
  let obs : PhaseSpace r s → Configuration r := fun x ↦ z x.1
  have hobs : Measurable obs := z.measurable.comp measurable_fst
  have hG : (physicalGibbs volume (ssHamiltonian Φ y k M) θ).map obs = gibbs r 1 := by
    change (physicalGibbs volume (ssHamiltonian Φ y k M) θ).map (z ∘ Prod.fst) = _
    rw [← Measure.map_map z.measurable measurable_fst,
      ss_phase_gibbs_factorization, Measure.map_fst_prod]
    simpa using hGpos
  have hac : p ≪ physicalGibbs volume (ssHamiltonian Φ y k M) θ :=
    hp.trans (absolutelyContinuous_tilted hZ)
  have hKL := integrable_llr_tilted_right hp (hU.neg.div_const θ) hS hZ
  have ham := hac.map hobs
  have hkm := InformationTheory.integrable_llr_map hac hobs hKL
  rw [hG] at ham hkm
  have hUp : Integrable (fun x : PhaseSpace r s ↦ ssPotential Φ y k x.1) p := by
    apply hU.mono' ((continuous_ssPotential Φ y k).comp continuous_fst).aestronglyMeasurable
    filter_upwards [] with x
    have hpos : 0 ≤ ssPotential Φ y k x.1 := by unfold ssPotential squaredRadius; positivity
    change ‖ssPotential Φ y k x.1‖ ≤ ssHamiltonian Φ y k M x
    rw [Real.norm_eq_abs, abs_of_nonneg hpos]
    exact le_add_of_nonneg_right (kineticEnergy_nonneg hM x.2)
  have hm : Integrable (squaredRadius ∘ obs) p := by
    have hid : (squaredRadius ∘ obs) = fun x ↦ (2 / θ) *
        (ssPotential Φ y k x.1 - ssPotential Φ y k (leastSquaresCenter Φ y)) := by
      funext x
      rw [hPotential x.1]
      change squaredRadius (z x.1) = _
      field_simp
      ring
    rw [hid]
    exact (hUp.sub (integrable_const _)).const_mul _
  have hqm : Integrable squaredRadius (p.map obs) :=
    (integrable_map_measure
      (show Continuous (@squaredRadius r) by unfold squaredRadius; fun_prop).aestronglyMeasurable
      hobs.aemeasurable).mpr hm
  have hq := regular_of_kl_moment ham hkm hqm
  have he : Integrable (fun x ↦ excessLoss θ N k (obs x)) p := hm.const_mul _
  have hmean : (∫ x, empiricalLoss Φ y x.1 ∂p) - empiricalLoss Φ y (leastSquaresCenter Φ y) =
      meanExcessLoss θ N k (p.map obs) := by
    have hec : Continuous (@excessLoss r θ N k) := by unfold excessLoss squaredRadius; fun_prop
    rw [meanExcessLoss, integral_map hobs.aemeasurable hec.aestronglyMeasurable]
    have hfun : (fun x : PhaseSpace r s ↦ empiricalLoss Φ y x.1) =
        fun x ↦ empiricalLoss Φ y (leastSquaresCenter Φ y) + excessLoss θ N k (obs x) := by
      funext x
      exact hLoss x.1
    rw [hfun]
    rw [integral_add (integrable_const _) he]
    simp
  rw [hmean] at hImprove ⊢
  exact physical_learning_tlb volume hθ (by exact_mod_cast hN) hk hε hp hU hS hZ
    hr obs hobs hG hq (by simpa [equilibrium_loss] using hTarget) hImprove

end TLB
