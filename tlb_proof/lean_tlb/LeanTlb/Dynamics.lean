import LeanTlb.Variational

/-!
# Loss bounds during general thermal dynamics

Finite-time release retains the remaining relative entropy. Gibbs invariance
implies nonnegative release, but does not by itself imply equilibration. The
complete-release limit is therefore stated under explicit KL convergence.
Time may be discrete or continuous; no mechanical equations are assumed.
-/

open MeasureTheory ProbabilityTheory Real Filter
open scoped ENNReal Topology

namespace TLB

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [SigmaFinite μ] [NeZero μ]

/-- Exact finite-time free-energy accounting for the same Hamiltonian. -/
theorem release_eq_kl_difference {p q : Measure Ω}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q] {U : Ω → ℝ} {θ : ℝ}
    (hθ : θ ≠ 0) (hp : p ≪ μ) (hq : q ≪ μ)
    (hUp : Integrable U p) (hUq : Integrable U q)
    (hSp : Integrable (llr p μ) p) (hSq : Integrable (llr q μ) q)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) :
    physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ q =
      θ * ((InformationTheory.klDiv p (physicalGibbs μ U θ)).toReal -
        (InformationTheory.klDiv q (physicalGibbs μ U θ)).toReal) := by
  have hpF := physical_freeEnergy_eq_kl μ hθ hp hUp hSp hZ
  have hqF := physical_freeEnergy_eq_kl μ hθ hq hUq hSq hZ
  nlinarith

/-- General finite-time loss barrier with its necessary residual KL term. -/
theorem finite_time_variational_tlb {p q : Measure Ω}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q] {U L : Ω → ℝ} {θ t : ℝ}
    (hθ : 0 < θ) (hp : p ≪ μ) (hq : q ≪ μ)
    (hUp : Integrable U p) (hUq : Integrable U q)
    (hSp : Integrable (llr p μ) p) (hSq : Integrable (llr q μ) q)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ) (hL : Integrable L p)
    (hExp : Integrable (fun x ↦ exp (t * L x)) (physicalGibbs μ U θ)) :
    θ * (t * (∫ x, L x ∂p) - logMoment (physicalGibbs μ U θ) L t -
      (InformationTheory.klDiv q (physicalGibbs μ U θ)).toReal) ≤
        physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ q := by
  have hpF := physical_variational_tlb μ hθ hp hUp hSp hZ hL hExp
  have hqF := physical_freeEnergy_eq_kl μ hθ.ne' hq hUq hSq hZ
  nlinarith

/-- At any time represented by a Gibbs-preserving Markov transition, release
is nonnegative. The kernel may come from discrete, continuous-time, reversible
or nonreversible dynamics. -/
theorem gibbs_dynamics_release_nonneg {p q : Measure Ω}
    [IsProbabilityMeasure p] [IsProbabilityMeasure q] {U : Ω → ℝ} {θ : ℝ}
    (hθ : 0 < θ) (hp : p ≪ μ) (hq : q ≪ μ)
    (hUp : Integrable U p) (hUq : Integrable U q)
    (hSp : Integrable (llr p μ) p) (hSq : Integrable (llr q μ) q)
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    (κ : Kernel Ω Ω) [IsMarkovKernel κ]
    (hGibbs : κ ∘ₘ physicalGibbs μ U θ = physicalGibbs μ U θ) (hStep : κ ∘ₘ p = q) :
    0 ≤ physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ q :=
  sub_nonneg.mpr (physical_thermal_freeEnergy_le μ hθ hp hq hUp hUq hSp hSq hZ κ hGibbs hStep)

/-- Complete free-energy release follows from KL convergence, for any time
index and filter. This does not assume that every Gibbs-preserving system mixes. -/
theorem complete_release_limit {T : Type*} (time : Filter T)
    (q : T → Measure Ω) [∀ t, IsProbabilityMeasure (q t)] (p : Measure Ω)
    {U : Ω → ℝ} {θ : ℝ} (hθ : θ ≠ 0)
    (hac : ∀ t, q t ≪ μ) (hU : ∀ t, Integrable U (q t))
    (hS : ∀ t, Integrable (llr (q t) μ) (q t))
    (hZ : Integrable (fun x ↦ exp (-U x / θ)) μ)
    (hConverges : Tendsto (fun t ↦ (InformationTheory.klDiv (q t)
      (physicalGibbs μ U θ)).toReal) time (𝓝 0)) :
    Tendsto (fun t ↦ physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ (q t))
      time (𝓝 (physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ)) := by
  have hid : (fun t ↦ physicalFreeEnergy μ U θ p - physicalFreeEnergy μ U θ (q t)) =
      fun t ↦ (physicalFreeEnergy μ U θ p - physicalEquilibriumFreeEnergy μ U θ) -
        θ * (InformationTheory.klDiv (q t) (physicalGibbs μ U θ)).toReal := by
    funext t
    have h := physical_freeEnergy_eq_kl μ hθ (hac t) (hU t) (hS t) hZ
    linarith
  rw [hid]
  simpa using (tendsto_const_nhds.sub (tendsto_const_nhds.mul hConverges))

end TLB
