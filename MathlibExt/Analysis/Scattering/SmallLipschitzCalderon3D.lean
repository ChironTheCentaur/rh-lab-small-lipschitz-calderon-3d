/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib.Analysis.Normed.Module.WeakDual
public import Mathlib.Analysis.InnerProductSpace.Dual
public import MathlibExt.Analysis.Scattering.LipschitzCalderon3DHabermanTataru
public import MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D

/-!
# Haberman–Tataru (2013) Theorem 1: Raw Small-Lipschitz 3D Calderón (AH71)

Formalizes **Haberman–Tataru (2013, *Duke Math. J.* 162(3), Theorem 1)** in the non-vacuous weak
Hilbert Sobolev space `H¹(Q_L)` for **raw Lipschitz conductivities `γ₁, γ₂ : ℝ³ → ℝ` that need NOT
be `C¹`** (genuine discontinuous gradient `∇γ`, strictly breaking the `ContDiff ℝ 1` barrier of
`AH60`!), under the explicit small-Lipschitz contraction threshold
`(144 * L / π) * (K / c_min) ≤ 1 / 4`.

## Architecture

1. **Section 1 — Weak `L²` Gradient of Raw Lipschitz Conductivities & Strong `L²` Mollification
   Convergence (Zero Rademacher Theorem!):**
   - `mollify3D_L2_le_L2` & `exists_mollify3D_L2_sub_le`: `L²` Young contraction and strong `L²`
     approximation for `mollify3D h`.
   - `abs_fderiv_mollify3D_le_lip`: sharp uniform derivative bound `|∂_k (mollify3D h γ)| ≤ K`
     directly from the `K`-Lipschitz difference quotient (zero extra factor).
   - `exists_weak_L2_grad_of_lipschitz`: Banach–Alaoglu weak-* compactness
     (`WeakDual.isCompact_closedBall` + `IsCompact.exists_clusterPt` + `InnerProductSpace.toDual`
     + `eq_of_nhds_neBot`) extracts a weak `L²` gradient `g k` with `|g k x| ≤ K`,
     `R < ‖x‖ → g k x = 0`, and **exact commutation** `∂_k (mollify3D h γ) = mollify3D h (g k)`
     for every `h > 0` and `x : ℝ³` — requiring NO Rademacher theorem and NO separability!
   - `exists_b3GradLog_mollify3D_L2_sub_le`: strong `L²` convergence
     `b3GradLog (mollify3D h γ) k → g k / (2 γ)` as `h → 0`.
2. **Section 2 — Raw Small-Lipschitz Haberman–Tataru Theorem 1 Global Uniqueness (`AH71`):**
   - Combines `AH60` (`ht_c1_cgo_quasimode_exists_3D`, `exists_good_ht_params_3D`) on the
     mollifications `γ_{j,ε} = mollify3D ε γ_j` with `AH64`
     (`abs_weakAnisoDtNPairingMeas_sub_le_Linf`)
     to prove equality of the weak distributional Liouville Fourier transforms
     `distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀ = distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀` for all
     `ζ₀ : ℝ³`, and closes `γ₁ = γ₂` via the mollified Plancherel energy identity + strong `L²`
     passage `ε → 0`.
3. **Section 3 — Sharp Non-`C¹` 3D Cone Witness & Capstone:**
   - Proves `LipschitzWith (1 / 1000) γ`, `¬ DifferentiableAt ℝ γ 0` (strictly outside `AH60`!),
     `HasEqualWeakH1MeasurableAnisoDtN`, unique weak `H¹(Q_3)` Dirichlet solvability on
     `cornerSqTrace 3`, and bundles the capstone `small_lipschitz_calderon_3D_capstone`.

## Attribution & Honest Scope

Formalizes Haberman–Tataru (2013), *Uniqueness in Calderón's problem with Lipschitz conductivities*,
Duke Math. J. 162(3), 496–516 (Theorem 1, small-Lipschitz case in `W^{1,∞} \ C¹` on `Q_L ⊂ ℝ³`).
Unrestricted large-Lipschitz (`Caro–Rogers 2016`), `W^{1,3}` (`Haberman 2015`), and `W^{1,p}`
(`p < 3`) / general `L^∞` 3D isotropic Calderón remain open beyond this theorem.
-/

set_option autoImplicit false

@[expose] public section

noncomputable section

namespace MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D

open MeasureTheory Filter Topology Real ContinuousLinearMap
open scoped BigOperators RealInnerProductSpace ENNReal ComplexConjugate FourierTransform

open MathlibExt.Analysis.Scattering.BeltramiCGOInversion
open MathlibExt.Analysis.Scattering.HelmholtzVolumeScattering
open MathlibExt.Analysis.Scattering.FaddeevCGOInversion3D
open MathlibExt.Analysis.Scattering.FaddeevCGOInversionND
open MathlibExt.Analysis.Scattering.BoxGreensAlessandriniDtN
open MathlibExt.Analysis.Scattering.CalderonLiouvilleEIT
open MathlibExt.Analysis.Scattering.AnisotropicCalderon3D
open MathlibExt.Analysis.Scattering.RealAnalyticAnisotropicCalderon3D
open MathlibExt.Analysis.Scattering.RoughAnisotropicCalderon3D
open MathlibExt.Analysis.Scattering.RoughCalderon3D
open MathlibExt.Analysis.Scattering.RoughCalderonUnrestricted3D hiding b3
open MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D
open MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D
open MathlibExt.Analysis.Scattering.RoughCalderonEndToEnd3D
open MathlibExt.Analysis.Scattering.LipschitzCalderon3DHabermanTataru
open MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D

/-! ## Section 1: Weak `L²` Gradient of Raw Lipschitz Functions & Strong `L²` Mollification -/

section WeakL2GradAndMollifyStrongL2

/-- **Young `L²` Contraction for `mollify3D h`:** for any `h > 0` and `f ∈ L²(ℝ³)`,
`mollify3D h f` is square-integrable with `∫ (mollify3D h f x)² ≤ ∫ (f x)²`. -/
theorem mollify3D_L2_le_L2 {h : ℝ} (hh : 0 < h) {f : R3 → ℝ} (hf : MemLp f 2 volume) :
    Integrable (fun x : R3 => (mollify3D h f x) ^ 2) volume ∧
      (∫ x : R3, (mollify3D h f x) ^ 2) ≤ ∫ x : R3, (f x) ^ 2 := by
  set ρ : R3 → ℝ := polyMollifier3D h
  have hρ_nn : ∀ y, 0 ≤ ρ y := polyMollifier3D_nonneg hh
  have hρ_int : Integrable ρ volume := integrable_polyMollifier3D hh
  have hρ_one : ∫ y : R3, ρ y = 1 := integral_polyMollifier3D_eq_one hh
  have hρ_cont : Continuous ρ := (contDiff_polyMollifier3D hh).continuous
  have hf_sq_int : Integrable (fun x : R3 => (f x) ^ 2) volume := by
    have h1 := (memLp_two_iff_integrable_sq_norm hf.aestronglyMeasurable).mp hf
    exact h1.congr (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hρ_sq_int : ∀ x : R3, Integrable (fun y : R3 => ρ y * (f (x - y)) ^ 2) volume := fun x => by
    have hmeas : AEStronglyMeasurable (fun y : R3 => ρ y * (f (x - y)) ^ 2) volume :=
      hρ_cont.aestronglyMeasurable.mul
        (hf_sq_int.aestronglyMeasurable.comp_quasiMeasurePreserving
          ((volume : Measure R3).measurePreserving_sub_left x).quasiMeasurePreserving)
    obtain ⟨B, hB⟩ := (isCompact_closedBall (0 : R3) (Real.sqrt 3 * h)).exists_bound_of_continuousOn
      hρ_cont.continuousOn
    set B_nn : ℝ := max B 0
    have hdom : Integrable (fun y : R3 => B_nn * (f (x - y)) ^ 2) volume := by
      have hshift : Integrable (fun y : R3 => (f (x - y)) ^ 2) volume :=
        ((volume : Measure R3).measurePreserving_sub_left x).integrable_comp_emb
          (MeasurableEquiv.subLeft x).measurableEmbedding |>.mpr hf_sq_int
      exact hshift.const_mul B_nn
    refine hdom.mono' hmeas (Eventually.of_forall fun y => ?_)
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y), abs_of_nonneg (sq_nonneg _)]
    by_cases hy : ‖y‖ ≤ Real.sqrt 3 * h
    · have hρle : ρ y ≤ B_nn := by
        have h1 := hB y (by rwa [Metric.mem_closedBall, dist_zero_right])
        rw [Real.norm_of_nonneg (hρ_nn y)] at h1
        exact h1.trans (le_max_left _ _)
      exact mul_le_mul_of_nonneg_right hρle (sq_nonneg _)
    · push Not at hy
      rw [show ρ y = 0 from polyMollifier3D_eq_zero_of_norm_gt hh hy, zero_mul]
      exact mul_nonneg (le_max_right _ _) (sq_nonneg _)
  have hpt : ∀ x : R3, (mollify3D h f x) ^ 2 ≤ ∫ y : R3, ρ y * (f (x - y)) ^ 2 := fun x => by
    have hprod_int : Integrable (fun y : R3 => ρ y * f (x - y)) volume := by
      have hmeas : AEStronglyMeasurable (fun y : R3 => ρ y * f (x - y)) volume :=
        hρ_cont.aestronglyMeasurable.mul
          (hf.aestronglyMeasurable.comp_quasiMeasurePreserving
            ((volume : Measure R3).measurePreserving_sub_left x).quasiMeasurePreserving)
      refine (hρ_int.add (hρ_sq_int x)).mono' hmeas (Eventually.of_forall fun y => ?_)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y)]
      have h1 : |f (x - y)| ≤ 1 + (f (x - y)) ^ 2 := by
        have h2 : 0 ≤ (|f (x - y)| - 1) ^ 2 := sq_nonneg _
        nlinarith [sq_abs (f (x - y))]
      have h3 := mul_le_mul_of_nonneg_left h1 (hρ_nn y)
      dsimp only [Pi.add_apply]
      linarith
    have hle1 : |mollify3D h f x| ≤ ∫ y : R3, ρ y * |f (x - y)| := by
      unfold mollify3D
      calc |∫ y : R3, ρ y * f (x - y)|
          ≤ ∫ y : R3, |ρ y * f (x - y)| := abs_integral_le_integral_abs
        _ = ∫ y : R3, ρ y * |f (x - y)| := integral_congr_ae (Eventually.of_forall fun y => by
            dsimp only; rw [abs_mul, abs_of_nonneg (hρ_nn y)])
    -- Cauchy-Schwarz: (∫ ρ |f(x-y)|)² ≤ (∫ ρ) * (∫ ρ f(x-y)²) = ∫ ρ f(x-y)²
    have hcs : (∫ y : R3, ρ y * |f (x - y)|) ^ 2 ≤ ∫ y : R3, ρ y * (f (x - y)) ^ 2 := by
      set A : ℝ := ∫ y : R3, ρ y * |f (x - y)|
      set B : ℝ := ∫ y : R3, ρ y * (f (x - y)) ^ 2
      have hquad : ∀ t : ℝ, 0 ≤ t ^ 2 * 1 - 2 * t * A + B := fun t => by
        have h0 : 0 ≤ ∫ y : R3, ρ y * (t - |f (x - y)|) ^ 2 :=
          integral_nonneg fun y => mul_nonneg (hρ_nn y) (sq_nonneg _)
        have hlin : (fun y : R3 => ρ y * (t - |f (x - y)|) ^ 2) =
            fun y => (t ^ 2 * ρ y - (2 * t) * (ρ y * |f (x - y)|)) + ρ y * (f (x - y)) ^ 2 :=
          funext fun y => by rw [sub_sq, sq_abs]; ring
        have hi_a : Integrable (fun y : R3 => t ^ 2 * ρ y) volume := hρ_int.const_mul _
        have hi_b : Integrable (fun y : R3 => (2 * t) * (ρ y * |f (x - y)|)) volume := by
          have habs : Integrable (fun y : R3 => ρ y * |f (x - y)|) volume :=
            hprod_int.norm.congr (Eventually.of_forall fun y => by
              dsimp only; rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y)])
          exact habs.const_mul _
        have hi_ab : Integrable (fun y : R3 => t ^ 2 * ρ y - (2 * t) * (ρ y * |f (x - y)|))
            volume := hi_a.sub hi_b
        have heval : ∫ y : R3, ρ y * (t - |f (x - y)|) ^ 2 = t ^ 2 * 1 - 2 * t * A + B := by
          rw [hlin, integral_add hi_ab (hρ_sq_int x), integral_sub hi_a hi_b,
            integral_const_mul, integral_const_mul, hρ_one]
        linarith only [h0, heval]
      have hA := hquad A
      nlinarith only [hA]
    calc (mollify3D h f x) ^ 2 = |mollify3D h f x| ^ 2 := (sq_abs _).symm
      _ ≤ (∫ y : R3, ρ y * |f (x - y)|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hle1 2
      _ ≤ ∫ y : R3, ρ y * (f (x - y)) ^ 2 := hcs
  -- Tonelli/Fubini on the product integral ∫_x ∫_y ρ(y) f(x - y)² = ∫_x f(x)²
  have hprod_meas : AEStronglyMeasurable
      (fun p : R3 × R3 => ρ p.2 * (f (p.1 - p.2)) ^ 2)
      ((volume : Measure R3).prod (volume : Measure R3)) := by
    have hsub_mp : QuasiMeasurePreserving (fun p : R3 × R3 => p.1 - p.2)
        ((volume : Measure R3).prod (volume : Measure R3)) (volume : Measure R3) :=
      (MeasureTheory.Measure.quasiMeasurePreserving_fst (μ := (volume : Measure R3))
        (ν := (volume : Measure R3))).comp
        (MeasurePreserving.quasiMeasurePreserving
          (measurePreserving_sub_prod (volume : Measure R3) (volume : Measure R3)))
    exact (hρ_cont.comp continuous_snd).aestronglyMeasurable.mul
      (hf_sq_int.aestronglyMeasurable.comp_quasiMeasurePreserving hsub_mp)
  have hprod_int_xy : Integrable (fun p : R3 × R3 => ρ p.2 * (f (p.1 - p.2)) ^ 2)
      ((volume : Measure R3).prod (volume : Measure R3)) := by
    rw [integrable_prod_iff' hprod_meas]
    refine ⟨Eventually.of_forall fun y => ?_, ?_⟩
    · have hsh : Integrable (fun x : R3 => (f (x - y)) ^ 2) volume := by
        have h1 : Integrable (fun x : R3 => (f (x + (-y))) ^ 2) volume :=
          (MeasureTheory.measurePreserving_add_right (volume : Measure R3) (-y)).integrable_comp_emb
            (MeasurableEquiv.addRight (-y)).measurableEmbedding |>.mpr hf_sq_int
        simpa [sub_eq_add_neg] using h1
      exact hsh.const_mul (ρ y)
    · have hfn : (fun y : R3 => ∫ x : R3, ‖ρ y * (f (x - y)) ^ 2‖) =
          fun y => ρ y * (∫ x : R3, (f x) ^ 2) := funext fun y => by
        have h1 : (fun x : R3 => ‖ρ y * (f (x - y)) ^ 2‖) = fun x => ρ y * (f (x - y)) ^ 2 :=
          funext fun x => Real.norm_of_nonneg (mul_nonneg (hρ_nn y) (sq_nonneg _))
        rw [h1, integral_const_mul, integral_sub_right_eq_self (fun z => (f z) ^ 2) y]
      rw [hfn]; exact hρ_int.mul_const _
  have hdom_int : Integrable (fun x : R3 => ∫ y : R3, ρ y * (f (x - y)) ^ 2) volume :=
    hprod_int_xy.integral_prod_left
  have hdom_eq : ∫ x : R3, (∫ y : R3, ρ y * (f (x - y)) ^ 2) = ∫ x : R3, (f x) ^ 2 := by
    rw [integral_integral_swap hprod_int_xy]
    have h1 : (fun y : R3 => ∫ x : R3, ρ y * (f (x - y)) ^ 2) =
        fun y => ρ y * ∫ x : R3, (f x) ^ 2 := funext fun y => by
      rw [integral_const_mul, integral_sub_right_eq_self (fun z => (f z) ^ 2) y]
    rw [h1, integral_mul_const, hρ_one, one_mul]
  have hm_meas : AEStronglyMeasurable (mollify3D h f) volume := by
    have hmp : AEStronglyMeasurable (fun p : R3 × R3 => ρ p.2 * f (p.1 - p.2))
        ((volume : Measure R3).prod (volume : Measure R3)) := by
      have hsub_mp : QuasiMeasurePreserving (fun p : R3 × R3 => p.1 - p.2)
          ((volume : Measure R3).prod (volume : Measure R3)) (volume : Measure R3) :=
        (MeasureTheory.Measure.quasiMeasurePreserving_fst (μ := (volume : Measure R3))
          (ν := (volume : Measure R3))).comp
          (MeasurePreserving.quasiMeasurePreserving
            (measurePreserving_sub_prod (volume : Measure R3) (volume : Measure R3)))
      exact (hρ_cont.comp continuous_snd).aestronglyMeasurable.mul
        (hf.aestronglyMeasurable.comp_quasiMeasurePreserving hsub_mp)
    exact hmp.integral_prod_right'
  have hm_sq_int : Integrable (fun x : R3 => (mollify3D h f x) ^ 2) volume :=
    hdom_int.mono' (hm_meas.pow 2) (Eventually.of_forall fun x => by
      rw [Real.norm_of_nonneg (sq_nonneg _)]; exact hpt x)
  exact ⟨hm_sq_int, (integral_mono hm_sq_int hdom_int hpt).trans_eq hdom_eq⟩

/-- **Strong `L²` Mollification Convergence for `mollify3D h`:**
for any `f ∈ L²(ℝ³)` and `ε > 0`, there exists `h₀ > 0` such that `∫ (mollify3D h f - f)² ≤ ε`
for all `0 < h ≤ h₀`. -/
theorem exists_mollify3D_L2_sub_le {f : R3 → ℝ} (hf : MemLp f 2 volume) {ε : ℝ} (hε : 0 < ε) :
    ∃ h₀ > 0, ∀ h : ℝ, 0 < h → h ≤ h₀ → ∫ x : R3, (mollify3D h f x - f x) ^ 2 ≤ ε := by
  have hf2 : MemLp f (ENNReal.ofReal 2) volume := by simpa using hf
  obtain ⟨g, hg_cs, hg_int, hg_cont, hg_mem'⟩ :=
    hf2.exists_hasCompactSupport_integral_rpow_sub_le (p := 2) (by norm_num)
      (show 0 < ε / 9 by positivity)
  have hg_mem : MemLp g 2 volume := hg_cont.memLp_of_hasCompactSupport hg_cs
  have hfg_mem : MemLp (fun x => f x - g x) 2 volume := hf.sub hg_mem
  have hfg_sq_le : ∫ x : R3, (f x - g x) ^ 2 ≤ ε / 9 := by
    have heq : (fun x : R3 => (f x - g x) ^ 2) = fun x => ‖f x - g x‖ ^ (2 : ℝ) :=
      funext fun x => by rw [Real.rpow_two, Real.norm_eq_abs, sq_abs]
    rw [heq]; exact hg_int
  -- Compact support ball radius R_g for g
  obtain ⟨R_g, hRg_sub⟩ := hg_cs.isBounded.subset_closedBall (0 : R3)
  set R₀ : ℝ := max R_g 0 + 1
  have hR₀_pos : 0 < R₀ := by positivity
  have hg_zero : ∀ x : R3, R₀ < ‖x‖ → g x = 0 := fun x hx => by
    by_contra hne
    have hm := hRg_sub (subset_tsupport g (Function.mem_support.mpr hne))
    rw [Metric.mem_closedBall, dist_zero_right] at hm
    dsimp only [R₀] at hx; linarith [le_max_left R_g 0]
  set V₀ : ℝ := (volume (Metric.closedBall (0 : R3) (R₀ + Real.sqrt 3))).toReal + 1
  have hV₀_pos : 0 < V₀ := by positivity
  set δ_g : ℝ := Real.sqrt (ε / (9 * V₀))
  have hδg_pos : 0 < δ_g := Real.sqrt_pos.mpr (by positivity)
  have huc : UniformContinuous g := hg_cs.uniformContinuous_of_continuous hg_cont
  obtain ⟨r_uc, hr_uc_pos, hr_uc⟩ := Metric.uniformContinuous_iff.mp huc δ_g hδg_pos
  set h₀ : ℝ := min 1 (r_uc / (2 * Real.sqrt 3))
  have hh₀_pos : 0 < h₀ := lt_min zero_lt_one (by positivity)
  refine ⟨h₀, hh₀_pos, fun h hh hh_le => ?_⟩
  have hh_le1 : h ≤ 1 := hh_le.trans (min_le_left _ _)
  have hsr3h_lt : Real.sqrt 3 * h < r_uc := by
    have h1 : h ≤ r_uc / (2 * Real.sqrt 3) := hh_le.trans (min_le_right _ _)
    have hsr3 : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
    have h2 : Real.sqrt 3 * h ≤ r_uc / 2 := by
      calc Real.sqrt 3 * h ≤ Real.sqrt 3 * (r_uc / (2 * Real.sqrt 3)) :=
            mul_le_mul_of_nonneg_left h1 hsr3.le
        _ = r_uc / 2 := by field_simp [hsr3.ne']
    linarith only [h2, hr_uc_pos]
  -- Pointwise bound |mollify3D h g x - g x| ≤ δ_g and support in closedBall 0 (R₀ + √3)
  have hg_unif : ∀ x : R3, |mollify3D h g x - g x| ≤ δ_g := fun x => by
    have hρ_int := integrable_polyMollifier3D hh
    have hρ_one := integral_polyMollifier3D_eq_one hh
    have hρ_nn := polyMollifier3D_nonneg hh
    obtain ⟨Bg, hBg⟩ := (isCompact_closedBall (0 : R3) R₀).exists_bound_of_continuousOn
      hg_cont.continuousOn
    set Bg_nn : ℝ := max Bg 0
    have hg_bd : ∀ z : R3, |g z| ≤ Bg_nn := fun z => by
      rcases le_or_gt ‖z‖ R₀ with hz | hz
      · have h1 := hBg z (by rwa [Metric.mem_closedBall, dist_zero_right])
        rw [Real.norm_eq_abs] at h1; exact h1.trans (le_max_left _ _)
      · rw [hg_zero z hz, abs_zero]; exact le_max_right _ _
    have hpg : Integrable (fun y : R3 => polyMollifier3D h y * g (x - y)) volume := by
      refine (hρ_int.mul_const Bg_nn).mono'
        ((contDiff_polyMollifier3D hh).continuous.aestronglyMeasurable.mul
          (hg_cont.comp (continuous_const.sub continuous_id)).aestronglyMeasurable)
        (Eventually.of_forall fun y => ?_)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y)]
      exact mul_le_mul_of_nonneg_left (hg_bd (x - y)) (hρ_nn y)
    have hsub : mollify3D h g x - g x = ∫ y : R3, polyMollifier3D h y * (g (x - y) - g x) := by
      have hgx : g x = ∫ y : R3, polyMollifier3D h y * g x := by
        rw [integral_mul_const, hρ_one, one_mul]
      conv_lhs => rw [mollify3D, hgx]
      rw [← integral_sub hpg (hρ_int.mul_const (g x))]
      exact integral_congr_ae (Eventually.of_forall fun y => by ring)
    rw [hsub]
    calc |∫ y : R3, polyMollifier3D h y * (g (x - y) - g x)|
        ≤ ∫ y : R3, |polyMollifier3D h y * (g (x - y) - g x)| := abs_integral_le_integral_abs
      _ ≤ ∫ y : R3, polyMollifier3D h y * δ_g := by
          refine integral_mono (hpg.sub (hρ_int.mul_const (g x)) |>.congr
            (Eventually.of_forall fun y => by dsimp only [Pi.sub_apply]; ring) |>.abs)
            (hρ_int.mul_const δ_g) fun y => ?_
          rw [abs_mul, abs_of_nonneg (hρ_nn y)]
          rcases le_or_gt ‖y‖ (Real.sqrt 3 * h) with hy | hy
          · have hd : dist (x - y) x < r_uc := by
              rw [dist_eq_norm, sub_sub_cancel_left, norm_neg]; exact hy.trans_lt hsr3h_lt
            have hlt := hr_uc hd
            rw [Real.dist_eq] at hlt
            exact mul_le_mul_of_nonneg_left hlt.le (hρ_nn y)
          · rw [polyMollifier3D_eq_zero_of_norm_gt hh hy, zero_mul, zero_mul]
      _ = δ_g := by rw [integral_mul_const, hρ_one, one_mul]
  have hg_diff_out : ∀ x : R3, R₀ + Real.sqrt 3 < ‖x‖ → mollify3D h g x - g x = 0 := fun x hx => by
    have hx1 : R₀ < ‖x‖ := by linarith [Real.sqrt_nonneg 3]
    have hm0 : mollify3D h g x = 0 := by
      unfold mollify3D
      refine integral_eq_zero_of_ae (Eventually.of_forall fun y => ?_)
      dsimp only [Pi.zero_apply]
      rcases le_or_gt ‖y‖ (Real.sqrt 3 * h) with hy | hy
      · have hxy : R₀ < ‖x - y‖ := by
          have htri := norm_sub_norm_le x y
          have hy1 : ‖y‖ ≤ Real.sqrt 3 := hy.trans (by nlinarith [Real.sqrt_nonneg 3, hh_le1])
          linarith only [htri, hx, hy1]
        rw [hg_zero (x - y) hxy, mul_zero]
      · rw [polyMollifier3D_eq_zero_of_norm_gt hh hy, zero_mul]
    rw [hm0, hg_zero x hx1, sub_zero]
  have hmg_sq_le : ∫ x : R3, (mollify3D h g x - g x) ^ 2 ≤ ε / 9 := by
    set B := Metric.closedBall (0 : R3) (R₀ + Real.sqrt 3)
    have hmg_c : Continuous (mollify3D h g) := by
      obtain ⟨Bg, hBg⟩ := (isCompact_closedBall (0 : R3) R₀).exists_bound_of_continuousOn
        hg_cont.continuousOn
      have hbd : ∀ z, |g z| ≤ max Bg 0 := fun z => by
        rcases le_or_gt ‖z‖ R₀ with hz | hz
        · have h1 := hBg z (by rwa [Metric.mem_closedBall, dist_zero_right])
          rw [Real.norm_eq_abs] at h1; exact h1.trans (le_max_left _ _)
        · rw [hg_zero z hz, abs_zero]; exact le_max_right _ _
      exact (contDiff_mollify3D_two hh (le_max_right Bg 0)
        hg_cont.aestronglyMeasurable hbd).1.continuous
    have heq_ind : (fun x : R3 => (mollify3D h g x - g x) ^ 2) =
        B.indicator (fun x => (mollify3D h g x - g x) ^ 2) := funext fun x => by
      by_cases hx : x ∈ B
      · simp [hx]
      · simp only [hx, not_false_eq_true, Set.indicator_of_notMem]
        rw [Metric.mem_closedBall, dist_zero_right, not_le] at hx
        rw [hg_diff_out x hx, zero_pow two_ne_zero]
    rw [heq_ind, integral_indicator Metric.isClosed_closedBall.measurableSet]
    have hi_l : IntegrableOn (fun x => (mollify3D h g x - g x) ^ 2) B volume :=
      ((hmg_c.sub hg_cont).pow 2).continuousOn.integrableOn_compact (isCompact_closedBall _ _)
    have hi_r : IntegrableOn (fun _ : R3 => δ_g ^ 2) B volume :=
      continuous_const.continuousOn.integrableOn_compact (isCompact_closedBall _ _)
    calc ∫ x in B, (mollify3D h g x - g x) ^ 2
        ≤ ∫ _x in B, δ_g ^ 2 :=
          setIntegral_mono_on hi_l hi_r Metric.isClosed_closedBall.measurableSet fun x _ => by
            rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hg_unif x) 2
      _ = (volume B).toReal * δ_g ^ 2 := by rw [setIntegral_const, smul_eq_mul, Measure.real_def]
      _ ≤ V₀ * δ_g ^ 2 := mul_le_mul_of_nonneg_right (by dsimp only [V₀, B]; linarith) (sq_nonneg _)
      _ = V₀ * (ε / (9 * V₀)) := by dsimp only [δ_g]; rw [Real.sq_sqrt (by positivity)]
      _ = ε / 9 := by field_simp [hV₀_pos.ne']
  -- Triangle split: mollify3D h f - f = mollify3D h (f - g) + (mollify3D h g - g) - (f - g)
  obtain ⟨hmfg_int, hmfg_le⟩ := mollify3D_L2_le_L2 hh hfg_mem
  have hm_sub : ∀ x : R3, mollify3D h (fun y => f y - g y) x = mollify3D h f x - mollify3D h g x :=
    fun x => by
    have hρ_int := integrable_polyMollifier3D hh
    have hρ_nn := polyMollifier3D_nonneg hh
    have hρ_cont := (contDiff_polyMollifier3D hh).continuous
    have hint_prod : ∀ {u : R3 → ℝ}, MemLp u 2 volume →
        Integrable (fun y : R3 => polyMollifier3D h y * u (x - y)) volume := fun {u} hu => by
      have hu_sq : Integrable (fun z : R3 => (u z) ^ 2) volume :=
        ((memLp_two_iff_integrable_sq_norm hu.aestronglyMeasurable).mp hu).congr
          (Eventually.of_forall fun z => by simp [Real.norm_eq_abs, sq_abs])
      obtain ⟨B, hB⟩ :=
        (isCompact_closedBall (0 : R3) (Real.sqrt 3 * h)).exists_bound_of_continuousOn
        hρ_cont.continuousOn
      have hsh : Integrable (fun y : R3 => (u (x - y)) ^ 2) volume :=
        ((volume : Measure R3).measurePreserving_sub_left x).integrable_comp_emb
          (MeasurableEquiv.subLeft x).measurableEmbedding |>.mpr hu_sq
      refine (hρ_int.add (hsh.const_mul (max B 0))).mono'
        (hρ_cont.aestronglyMeasurable.mul
          (hu.aestronglyMeasurable.comp_quasiMeasurePreserving
            ((volume : Measure R3).measurePreserving_sub_left x).quasiMeasurePreserving))
        (Eventually.of_forall fun y => ?_)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y)]
      have h1 : |u (x - y)| ≤ 1 + (u (x - y)) ^ 2 := by
        have h2 : 0 ≤ (|u (x - y)| - 1) ^ 2 := sq_nonneg _
        nlinarith [sq_abs (u (x - y))]
      have h3 := mul_le_mul_of_nonneg_left h1 (hρ_nn y)
      dsimp only [Pi.add_apply]
      rcases le_or_gt ‖y‖ (Real.sqrt 3 * h) with hy | hy
      · have hρle : polyMollifier3D h y ≤ max B 0 := by
          have hb := hB y (by rwa [Metric.mem_closedBall, dist_zero_right])
          rw [Real.norm_of_nonneg (hρ_nn y)] at hb; exact hb.trans (le_max_left _ _)
        nlinarith [mul_le_mul_of_nonneg_right hρle (sq_nonneg (u (x - y)))]
      · rw [polyMollifier3D_eq_zero_of_norm_gt hh hy, zero_mul, zero_add]
        exact mul_nonneg (le_max_right _ _) (sq_nonneg _)
    unfold mollify3D
    rw [← integral_sub (hint_prod hf) (hint_prod hg_mem)]
    exact integral_congr_ae (Eventually.of_forall fun y => by ring)
  have hfg_int_sq : Integrable (fun x : R3 => (f x - g x) ^ 2) volume :=
    ((memLp_two_iff_integrable_sq_norm hfg_mem.aestronglyMeasurable).mp hfg_mem).congr
      (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hmg_int_sq : Integrable (fun x : R3 => (mollify3D h g x - g x) ^ 2) volume := by
    obtain ⟨h1, _⟩ := mollify3D_L2_le_L2 hh hg_mem
    have h2 : Integrable (fun x : R3 => (g x) ^ 2) volume :=
      ((memLp_two_iff_integrable_sq_norm hg_mem.aestronglyMeasurable).mp hg_mem).congr
        (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
    have hmg_m : MemLp (mollify3D h g) 2 volume := by
      obtain ⟨Bg, hBg⟩ := (isCompact_closedBall (0 : R3) R₀).exists_bound_of_continuousOn
        hg_cont.continuousOn
      have hbd : ∀ z, |g z| ≤ max Bg 0 := fun z => by
        rcases le_or_gt ‖z‖ R₀ with hz | hz
        · have hb := hBg z (by rwa [Metric.mem_closedBall, dist_zero_right])
          rw [Real.norm_eq_abs] at hb; exact hb.trans (le_max_left _ _)
        · rw [hg_zero z hz, abs_zero]; exact le_max_right _ _
      have hc := (contDiff_mollify3D_two hh (le_max_right Bg 0)
        hg_cont.aestronglyMeasurable hbd).1.continuous
      exact (memLp_two_iff_integrable_sq_norm hc.aestronglyMeasurable).mpr
        (h1.congr (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs]))
    exact ((memLp_two_iff_integrable_sq_norm (hmg_m.sub hg_mem).aestronglyMeasurable).mp
      (hmg_m.sub hg_mem)).congr (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hdom : Integrable (fun x : R3 => 3 * (mollify3D h (fun y => f y - g y) x) ^ 2 +
      3 * (mollify3D h g x - g x) ^ 2 + 3 * (f x - g x) ^ 2) volume :=
    ((hmfg_int.const_mul 3).add (hmg_int_sq.const_mul 3)).add (hfg_int_sq.const_mul 3)
  have hpt_3 : ∀ x : R3, (mollify3D h f x - f x) ^ 2 ≤
      3 * (mollify3D h (fun y => f y - g y) x) ^ 2 +
      3 * (mollify3D h g x - g x) ^ 2 + 3 * (f x - g x) ^ 2 := fun x => by
    set a := mollify3D h (fun y => f y - g y) x
    set b := mollify3D h g x - g x
    set c := -(f x - g x)
    have hsum : mollify3D h f x - f x = a + b + c := by
      dsimp only [a, b, c]; rw [hm_sub x]; ring
    rw [hsum]
    have hcs : (a + b + c) ^ 2 ≤ 3 * a ^ 2 + 3 * b ^ 2 + 3 * c ^ 2 := by
      nlinarith only [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (c - a)]
    have hc2 : c ^ 2 = (f x - g x) ^ 2 := by dsimp only [c]; ring
    linarith only [hcs, hc2]
  have hlhs_int : Integrable (fun x : R3 => (mollify3D h f x - f x) ^ 2) volume := by
    have hmf_m : MemLp (mollify3D h f) 2 volume := by
      obtain ⟨h1, _⟩ := mollify3D_L2_le_L2 hh hf
      have hmf_sm : AEStronglyMeasurable (mollify3D h f) volume := by
        have hsub_mp : QuasiMeasurePreserving (fun p : R3 × R3 => p.1 - p.2)
            ((volume : Measure R3).prod (volume : Measure R3)) (volume : Measure R3) :=
          (MeasureTheory.Measure.quasiMeasurePreserving_fst (μ := (volume : Measure R3))
            (ν := (volume : Measure R3))).comp
            (MeasurePreserving.quasiMeasurePreserving
              (measurePreserving_sub_prod (volume : Measure R3) (volume : Measure R3)))
        exact (((contDiff_polyMollifier3D hh).continuous.comp
          continuous_snd).aestronglyMeasurable.mul
          (hf.aestronglyMeasurable.comp_quasiMeasurePreserving hsub_mp)).integral_prod_right'
      exact (memLp_two_iff_integrable_sq_norm hmf_sm).mpr
        (h1.congr (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs]))
    exact ((memLp_two_iff_integrable_sq_norm (hmf_m.sub hf).aestronglyMeasurable).mp
      (hmf_m.sub hf)).congr (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have h12 : Integrable (fun x : R3 =>
      3 * (mollify3D h (fun y => f y - g y) x) ^ 2 + 3 * (mollify3D h g x - g x) ^ 2) volume :=
    (hmfg_int.const_mul 3).add (hmg_int_sq.const_mul 3)
  calc ∫ x : R3, (mollify3D h f x - f x) ^ 2
      ≤ ∫ x : R3, (3 * (mollify3D h (fun y => f y - g y) x) ^ 2 +
          3 * (mollify3D h g x - g x) ^ 2 + 3 * (f x - g x) ^ 2) :=
        integral_mono hlhs_int hdom hpt_3
    _ = 3 * (∫ x : R3, (mollify3D h (fun y => f y - g y) x) ^ 2) +
        3 * (∫ x : R3, (mollify3D h g x - g x) ^ 2) +
        3 * (∫ x : R3, (f x - g x) ^ 2) := by
        rw [integral_add h12 (hfg_int_sq.const_mul 3),
          integral_add (hmfg_int.const_mul 3) (hmg_int_sq.const_mul 3),
          integral_const_mul, integral_const_mul, integral_const_mul]
    _ ≤ 3 * (ε / 9) + 3 * (ε / 9) + 3 * (ε / 9) := by
        linarith only [hmfg_le, hfg_sq_le, hmg_sq_le]
    _ = ε := by ring

/-- **Sharp Uniform Derivative Bound for Mollifications of Raw Lipschitz Functions:**
if `|γ x - γ y| ≤ K ‖x - y‖` globally, then `|∂_k (mollify3D h γ) x| ≤ K` for ALL `h > 0`
(with exact constant `1`, NO `(35/16) √3` loss!). -/
theorem abs_fderiv_mollify3D_le_lip {h K C_γ : ℝ} (hh : 0 < h) (_hK : 0 ≤ K) (hCγ : 0 ≤ C_γ)
    {γ : R3 → ℝ} (hγ_meas : AEStronglyMeasurable γ volume) (hγ_bd : ∀ z : R3, |γ z| ≤ C_γ)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖) (k : Fin 3) (x : R3) :
    |fderiv ℝ (mollify3D h γ) x (b3 k)| ≤ K := by
  have hcd := (contDiff_mollify3D_two hh hCγ hγ_meas hγ_bd).1
  have hderiv : HasDerivAt (fun t : ℝ => mollify3D h γ (x + t • b3 k))
      (fderiv ℝ (mollify3D h γ) x (b3 k)) 0 := by
    have hf : HasFDerivAt (mollify3D h γ) (fderiv ℝ (mollify3D h γ) x) (x + (0 : ℝ) • b3 k) := by
      simpa using (hcd.differentiable (by norm_num) x).hasFDerivAt
    have hg : HasDerivAt (fun t : ℝ => x + t • b3 k) (b3 k) (0 : ℝ) := by
      have h1 := ((hasDerivAt_id (0 : ℝ)).smul_const (b3 k)).const_add x
      simpa using h1
    exact hf.comp_hasDerivAt (0 : ℝ) hg
  have hslope := hderiv.tendsto_slope_zero_right
  have hnorm_tend : Tendsto (fun t : ℝ => |t⁻¹ * (mollify3D h γ (x + t • b3 k) - mollify3D h γ x)|)
      (𝓝[>] 0) (𝓝 |fderiv ℝ (mollify3D h γ) x (b3 k)|) := by
    have h1 := continuous_abs.continuousAt.tendsto.comp hslope
    exact h1.congr fun t => by simp [smul_eq_mul]
  have hle_ev : ∀ᶠ t : ℝ in 𝓝[>] 0,
      |t⁻¹ * (mollify3D h γ (x + t • b3 k) - mollify3D h γ x)| ≤ K := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht_pos : 0 < t := ht
    have hρ_int := integrable_polyMollifier3D hh
    have hρ_nn := polyMollifier3D_nonneg hh
    have hρ_one := integral_polyMollifier3D_eq_one hh
    have hpg : ∀ z : R3, Integrable (fun y : R3 => polyMollifier3D h y * γ (z - y)) volume :=
      fun z => (hρ_int.mul_const C_γ).mono'
        ((contDiff_polyMollifier3D hh).continuous.aestronglyMeasurable.mul
          (hγ_meas.comp_quasiMeasurePreserving
            ((volume : Measure R3).measurePreserving_sub_left z).quasiMeasurePreserving))
        (Eventually.of_forall fun y => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hρ_nn y)]
          exact mul_le_mul_of_nonneg_left (hγ_bd (z - y)) (hρ_nn y))
    have hdiff : mollify3D h γ (x + t • b3 k) - mollify3D h γ x =
        ∫ y : R3, polyMollifier3D h y * (γ (x + t • b3 k - y) - γ (x - y)) := by
      unfold mollify3D
      rw [← integral_sub (hpg (x + t • b3 k)) (hpg x)]
      exact integral_congr_ae (Eventually.of_forall fun y => by ring)
    have hbd : |mollify3D h γ (x + t • b3 k) - mollify3D h γ x| ≤ K * t := by
      rw [hdiff]
      calc |∫ y : R3, polyMollifier3D h y * (γ (x + t • b3 k - y) - γ (x - y))|
          ≤ ∫ y : R3, |polyMollifier3D h y * (γ (x + t • b3 k - y) - γ (x - y))| :=
            abs_integral_le_integral_abs
        _ ≤ ∫ y : R3, polyMollifier3D h y * (K * t) := by
            refine integral_mono (((hpg (x + t • b3 k)).sub (hpg x)).congr
              (Eventually.of_forall fun y => by dsimp only [Pi.sub_apply]; ring) |>.abs)
              (hρ_int.mul_const (K * t)) fun y => ?_
            rw [abs_mul, abs_of_nonneg (hρ_nn y)]
            have hnorm : ‖(x + t • b3 k - y) - (x - y)‖ = t := by
              have heq : (x + t • b3 k - y) - (x - y) = t • b3 k := by abel
              rw [heq, norm_smul, Real.norm_of_nonneg ht_pos.le, b3.orthonormal.1 k, mul_one]
            exact mul_le_mul_of_nonneg_left ((hlip _ _).trans_eq (by rw [hnorm])) (hρ_nn y)
        _ = K * t := by rw [integral_mul_const, hρ_one, one_mul]
    rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr ht_pos.le)]
    calc t⁻¹ * |mollify3D h γ (x + t • b3 k) - mollify3D h γ x|
        ≤ t⁻¹ * (K * t) := mul_le_mul_of_nonneg_left hbd (inv_nonneg.mpr ht_pos.le)
      _ = K := by field_simp [ht_pos.ne']
  exact le_of_tendsto hnorm_tend hle_ev

/-- Real compact-support integration by parts on `ℝ³` along basis vector `b3 k`. -/
private lemma ibp_R3_real_compact {M : ℝ} {f φ : R3 → ℝ} (hf : ContDiff ℝ 1 f)
    (hφ : ContDiff ℝ 1 φ) (hφ_supp : ∀ x : R3, M < ‖x‖ → φ x = 0) (k : Fin 3) :
    ∫ x : R3, fderiv ℝ f x (b3 k) * φ x = -(∫ x : R3, f x * fderiv ℝ φ x (b3 k)) := by
  set R_m : ℝ := max M 0 + 1
  set L_b : ℝ := 2 * R_m + 2
  have hLb : 0 < L_b := by positivity
  have hRL : 2 * R_m < L_b := by dsimp only [L_b]; linarith
  have hφ_out : ∀ x : R3, R_m < ‖x‖ → φ x = 0 ∧ fderiv ℝ φ x (b3 k) = 0 := fun x hx => by
    have hM_lt : M < ‖x‖ := by dsimp only [R_m] at hx; linarith [le_max_left M 0]
    have hev : φ =ᶠ[𝓝 x] 0 := by
      filter_upwards [(isOpen_lt continuous_const continuous_norm).mem_nhds hM_lt] with z hz
      exact hφ_supp z hz
    exact ⟨hev.self_of_nhds, by rw [hev.fderiv_eq]; simp⟩
  have hφ_out_box : ∀ x : R3, x ∉ boxSetND b3 L_b → φ x = 0 ∧ fderiv ℝ φ x (b3 k) = 0 :=
    fun x hx => hφ_out x (by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND hRL b3
        (by rwa [Metric.mem_closedBall, dist_zero_right])))
  have hbdry : ∀ (j : Fin 3) (y : Fin 2 → ℝ), y ∈ boxCube 2 L_b →
      ((φ (boxPoint b3 j (L_b / 2) y) : ℝ) : ℂ) = 0 ∧
      ((φ (boxPoint b3 j (-L_b / 2) y) : ℝ) : ℂ) = 0 := fun j y _ => by
    have hloc : ∀ t : ℝ, |t| = L_b / 2 → φ (boxPoint b3 j t y) = 0 := fun t ht => by
      have hgt : R_m < ‖boxPoint b3 j t y‖ := by
        have hcs := abs_real_inner_le_norm (b3 j) (boxPoint b3 j t y)
        rw [boxPoint_inner_same, ht, b3.orthonormal.1 j, one_mul] at hcs; linarith
      exact (hφ_out _ hgt).1
    exact ⟨by rw [hloc (L_b / 2) (abs_of_pos (half_pos hLb)), Complex.ofReal_zero],
      by rw [hloc (-L_b / 2) (by rw [neg_div, abs_neg, abs_of_pos (half_pos hLb)]),
        Complex.ofReal_zero]⟩
  have hibp := box_ibp_C1_3D hLb k (Complex.ofRealCLM.contDiff.comp hf)
    (Complex.ofRealCLM.contDiff.comp hφ) hbdry
  have hd_ofReal : ∀ {u : R3 → ℝ}, ContDiff ℝ 1 u → ∀ x : R3,
      dirDeriv b3 k (fun z => (u z : ℂ)) x = ((fderiv ℝ u x (b3 k) : ℝ) : ℂ) := fun {u} hu x => by
    unfold dirDeriv
    have h1 := Complex.ofRealCLM.hasFDerivAt.comp x (hu.differentiable one_ne_zero x).hasFDerivAt
    change fderiv ℝ (Complex.ofRealCLM ∘ u) x (b3 k) = _
    rw [h1.fderiv]; rfl
  have hre := congrArg Complex.re hibp
  have hl_eq : (∫ x in boxSetND b3 L_b,
      ((f x : ℝ) : ℂ) * dirDeriv b3 k (fun z => (φ z : ℂ)) x).re =
      ∫ x in boxSetND b3 L_b, f x * fderiv ℝ φ x (b3 k) := by
    have hcongr : ∫ x in boxSetND b3 L_b,
        ((f x : ℝ) : ℂ) * dirDeriv b3 k (fun z => (φ z : ℂ)) x =
        ∫ x in boxSetND b3 L_b, ((f x * fderiv ℝ φ x (b3 k) : ℝ) : ℂ) :=
      setIntegral_congr_fun (measurableSet_boxSetND b3 L_b) fun x _ => by
        rw [hd_ofReal hφ x, Complex.ofReal_mul]
    rw [hcongr, integral_complex_ofReal, Complex.ofReal_re]
  have hr_eq : (-(∫ x in boxSetND b3 L_b,
      dirDeriv b3 k (fun z => (f z : ℂ)) x * ((φ x : ℝ) : ℂ))).re =
      -(∫ x in boxSetND b3 L_b, fderiv ℝ f x (b3 k) * φ x) := by
    have hcongr : ∫ x in boxSetND b3 L_b,
        dirDeriv b3 k (fun z => (f z : ℂ)) x * ((φ x : ℝ) : ℂ) =
        ∫ x in boxSetND b3 L_b, ((fderiv ℝ f x (b3 k) * φ x : ℝ) : ℂ) :=
      setIntegral_congr_fun (measurableSet_boxSetND b3 L_b) fun x _ => by
        rw [hd_ofReal hf x, Complex.ofReal_mul]
    rw [hcongr, integral_complex_ofReal, Complex.neg_re, Complex.ofReal_re]
  change (∫ x in boxSetND b3 L_b,
      ((f x : ℝ) : ℂ) * dirDeriv b3 k (fun z => (φ z : ℂ)) x).re =
    (-(∫ x in boxSetND b3 L_b,
      dirDeriv b3 k (fun z => (f z : ℂ)) x * ((φ x : ℝ) : ℂ))).re at hre
  rw [hl_eq, hr_eq] at hre
  have hfull1 : ∫ x : R3, fderiv ℝ f x (b3 k) * φ x =
      ∫ x in boxSetND b3 L_b, fderiv ℝ f x (b3 k) * φ x :=
    (setIntegral_eq_integral_of_forall_compl_eq_zero (s := boxSetND b3 L_b)
      (f := fun x => fderiv ℝ f x (b3 k) * φ x) fun x hx => by
      rw [(hφ_out_box x hx).1, mul_zero]).symm
  have hfull2 : ∫ x : R3, f x * fderiv ℝ φ x (b3 k) =
      ∫ x in boxSetND b3 L_b, f x * fderiv ℝ φ x (b3 k) :=
    (setIntegral_eq_integral_of_forall_compl_eq_zero (s := boxSetND b3 L_b)
      (f := fun x => f x * fderiv ℝ φ x (b3 k)) fun x hx => by
      rw [(hφ_out_box x hx).2, mul_zero]).symm
  rw [hfull1, hfull2]; linarith only [hre]

/-- Private Banach–Alaoglu extraction of the raw `L²` weak partial derivative `g₀` with exact
mollification commutation `∂_k (mollify3D h γ) = mollify3D h g₀`. -/
private lemma exists_weak_L2_grad_raw_comm {R K C_γ : ℝ} (_hR : 0 < R) (hK : 0 ≤ K)
    (hCγ : 0 ≤ C_γ) {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hγ_bd : ∀ z : R3, |γ z| ≤ C_γ)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R) (k : Fin 3) :
    ∃ g₀ : R3 → ℝ, MemLp g₀ 2 volume ∧
      ∀ h : ℝ, 0 < h → ∀ x : R3, fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h g₀ x := by
  let ε : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hε_pos : ∀ n : ℕ, 0 < ε n := fun n => by dsimp only [ε]; positivity
  have hε_le1 : ∀ n : ℕ, ε n ≤ 1 := fun n => by
    dsimp only [ε]; rw [div_le_one (by positivity)]; linarith
  have hε_tend : Tendsto ε atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  let u_fn : ℕ → R3 → ℝ := fun n x => fderiv ℝ (mollify3D (ε n) γ) x (b3 k)
  have hu_cd : ∀ n : ℕ, ContDiff ℝ 2 (mollify3D (ε n) γ) := fun n =>
    (contDiff_mollify3D_two (hε_pos n) hCγ hγ_cont.aestronglyMeasurable hγ_bd).1
  have hu_cont : ∀ n : ℕ, Continuous (u_fn n) := fun n =>
    (ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp
      ((hu_cd n).continuous_fderiv (by norm_num))
  have hu_bd : ∀ (n : ℕ) (x : R3), |u_fn n x| ≤ K := fun n x =>
    abs_fderiv_mollify3D_le_lip (hε_pos n) hK hCγ hγ_cont.aestronglyMeasurable hγ_bd hlip k x
  have hu_supp : ∀ (n : ℕ) (x : R3), R + Real.sqrt 3 < ‖x‖ → u_fn n x = 0 := fun n x hx => by
    have hsub : tsupport (fun z => mollify3D (ε n) γ z - 1) ⊆
        Metric.closedBall (0 : R3) (R + Real.sqrt 3 * ε n) :=
      tsupport_mollify3D_sub_one_subset (hε_pos n) Set.Subset.rfl hsupp
    have hgt : R + Real.sqrt 3 * ε n < ‖x‖ := by
      have h1 : Real.sqrt 3 * ε n ≤ Real.sqrt 3 := by
        nlinarith [Real.sqrt_nonneg 3, hε_le1 n]
      linarith only [h1, hx]
    dsimp only [u_fn]
    rw [fderiv_eq_zero_of_notMem_closedBall_sub_one hsub hgt]; rfl
  set B_ball := Metric.closedBall (0 : R3) (R + Real.sqrt 3)
  have hu_mem : ∀ n : ℕ, MemLp (u_fn n) 2 volume := fun n =>
    (hu_cont n).memLp_of_hasCompactSupport (HasCompactSupport.of_support_subset_isCompact
      (isCompact_closedBall (0 : R3) (R + Real.sqrt 3)) fun x hx => by
        rw [Metric.mem_closedBall, dist_zero_right]
        by_contra hgt; push Not at hgt; exact hx (hu_supp n x hgt))
  let u_L2 : ℕ → Lp ℝ 2 (volume : Measure R3) := fun n => (hu_mem n).toLp (u_fn n)
  set B : ℝ := K * Real.sqrt (volume B_ball).toReal + 1
  have hu_norm_le : ∀ n : ℕ, ‖u_L2 n‖ ≤ B := fun n => by
    have hsq : ‖u_L2 n‖ ^ 2 ≤ K ^ 2 * (volume B_ball).toReal := by
      rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
      have heq : ∫ x : R3, ⟪(u_L2 n : R3 → ℝ) x, (u_L2 n : R3 → ℝ) x⟫ =
          ∫ x in B_ball, (u_fn n x) ^ 2 := by
        have h1 : ∫ x : R3, ⟪(u_L2 n : R3 → ℝ) x, (u_L2 n : R3 → ℝ) x⟫ =
            ∫ x : R3, (u_fn n x) ^ 2 := by
          refine integral_congr_ae ?_
          filter_upwards [(hu_mem n).coeFn_toLp] with x hx
          rw [hx, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]
        rw [h1]
        refine (setIntegral_eq_integral_of_forall_compl_eq_zero (s := B_ball)
          (f := fun x => (u_fn n x) ^ 2) fun x hx => ?_).symm
        rw [Metric.mem_closedBall, dist_zero_right, not_le] at hx
        rw [hu_supp n x hx, zero_pow two_ne_zero]
      rw [heq]
      have hi_l : IntegrableOn (fun x => (u_fn n x) ^ 2) B_ball volume :=
        ((hu_cont n).pow 2).continuousOn.integrableOn_compact (isCompact_closedBall _ _)
      have hi_r : IntegrableOn (fun _ : R3 => K ^ 2) B_ball volume :=
        continuous_const.continuousOn.integrableOn_compact (isCompact_closedBall _ _)
      calc ∫ x in B_ball, (u_fn n x) ^ 2
          ≤ ∫ _x in B_ball, K ^ 2 :=
            setIntegral_mono_on hi_l hi_r Metric.isClosed_closedBall.measurableSet fun x _ => by
              rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hu_bd n x) 2
        _ = K ^ 2 * (volume B_ball).toReal := by
            rw [setIntegral_const, smul_eq_mul, Measure.real_def, mul_comm]
    have hle1 : ‖u_L2 n‖ ≤ K * Real.sqrt (volume B_ball).toReal := by
      have h1 := Real.sqrt_le_sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hK] at h1
      exact h1
    dsimp only [B]; linarith only [hle1]
  -- Banach-Alaoglu weak-* cluster point in WeakDual ℝ (Lp ℝ 2 volume)
  let F : ℕ → WeakDual ℝ (Lp ℝ 2 (volume : Measure R3)) :=
    fun n => StrongDual.toWeakDual
      (InnerProductSpace.toDual ℝ (Lp ℝ 2 (volume : Measure R3)) (u_L2 n))
  have hcomp : IsCompact (WeakDual.toStrongDual ⁻¹'
      Metric.closedBall (0 : StrongDual ℝ (Lp ℝ 2 (volume : Measure R3))) B) :=
    WeakDual.isCompact_closedBall 0 B
  have hle_P : Filter.map F atTop ≤ Filter.principal (WeakDual.toStrongDual ⁻¹'
      Metric.closedBall (0 : StrongDual ℝ (Lp ℝ 2 (volume : Measure R3))) B) := by
    rw [Filter.le_principal_iff, Filter.mem_map]
    refine Filter.mem_of_superset Filter.univ_mem fun n _ => ?_
    simp only [Set.mem_preimage, Metric.mem_closedBall, dist_zero_right, F]
    change ‖InnerProductSpace.toDual ℝ (Lp ℝ 2 (volume : Measure R3)) (u_L2 n)‖ ≤ B
    rw [LinearIsometryEquiv.norm_map]; exact hu_norm_le n
  obtain ⟨ℓ, _, hcl⟩ := hcomp.exists_clusterPt hle_P
  let g_L2 : Lp ℝ 2 (volume : Measure R3) :=
    (InnerProductSpace.toDual ℝ (Lp ℝ 2 (volume : Measure R3))).symm (WeakDual.toStrongDual ℓ)
  let g₀ : R3 → ℝ := (g_L2 : R3 → ℝ)
  have hg₀_mem : MemLp g₀ 2 volume := Lp.memLp g_L2
  -- Weak derivative identity: ∫ g₀ φ = -∫ γ ∂_k φ for all φ ∈ C¹_c(ℝ³)
  have hweak : ∀ (φ : R3 → ℝ) (M : ℝ), ContDiff ℝ 1 φ → (∀ x : R3, M < ‖x‖ → φ x = 0) →
      ∫ x : R3, g₀ x * φ x = -(∫ x : R3, γ x * fderiv ℝ φ x (b3 k)) := by
    intro φ M hφ hφ_supp
    have hφ_cs : HasCompactSupport φ :=
      HasCompactSupport.of_support_subset_isCompact (isCompact_closedBall (0 : R3) (max M 0))
        fun x hx => by
          rw [Metric.mem_closedBall, dist_zero_right]
          by_contra hgt; push Not at hgt
          exact hx (hφ_supp x (lt_of_le_of_lt (le_max_left M 0) hgt))
    have hφ_mem : MemLp φ 2 volume := hφ.continuous.memLp_of_hasCompactSupport hφ_cs
    let φ_L2 : Lp ℝ 2 (volume : Measure R3) := hφ_mem.toLp φ
    have hev_cont : Continuous (fun f : WeakDual ℝ (Lp ℝ 2 (volume : Measure R3)) => f φ_L2) :=
      WeakDual.eval_continuous φ_L2
    have hcl_eval : ClusterPt (ℓ φ_L2)
        (Filter.map (fun n => (F n) φ_L2) atTop) := by
      have h1 := hcl.map hev_cont.continuousAt Filter.tendsto_map
      simpa [Filter.map_map, Function.comp_def] using h1
    have hFn_eq : ∀ n : ℕ, (F n) φ_L2 = -(∫ x : R3, mollify3D (ε n) γ x * fderiv ℝ φ x (b3 k)) :=
      fun n => by
        have h1 : (F n) φ_L2 = ⟪u_L2 n, φ_L2⟫ := rfl
        rw [h1, MeasureTheory.L2.inner_def]
        have h2 : ∫ x : R3, ⟪(u_L2 n : R3 → ℝ) x, (φ_L2 : R3 → ℝ) x⟫ =
            ∫ x : R3, u_fn n x * φ x := by
          refine integral_congr_ae ?_
          filter_upwards [(hu_mem n).coeFn_toLp, hφ_mem.coeFn_toLp] with x hx1 hx2
          rw [hx1, hx2, real_inner_eq_re_inner, mul_comm]; rfl
        rw [h2]; exact ibp_R3_real_compact ((hu_cd n).of_le (by norm_num)) hφ hφ_supp k
    have htend : Tendsto (fun n => (F n) φ_L2) atTop
        (𝓝 (-(∫ x : R3, γ x * fderiv ℝ φ x (b3 k)))) := by
      simp_rw [hFn_eq]
      apply Tendsto.neg
      set R_φ : ℝ := max M 0 + 1
      have hdφ_c : Continuous (fun x => fderiv ℝ φ x (b3 k)) :=
        (ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp (hφ.continuous_fderiv one_ne_zero)
      have hdφ_out : ∀ x : R3, R_φ < ‖x‖ → fderiv ℝ φ x (b3 k) = 0 := fun x hx => by
        have hM_lt : M < ‖x‖ := by dsimp only [R_φ] at hx; linarith [le_max_left M 0]
        have hev : φ =ᶠ[𝓝 x] 0 := by
          filter_upwards [(isOpen_lt continuous_const continuous_norm).mem_nhds hM_lt] with z hz
          exact hφ_supp z hz
        rw [hev.fderiv_eq]; simp
      have hdφ_int : Integrable (fun x : R3 => |fderiv ℝ φ x (b3 k)|) volume :=
        hdφ_c.abs.integrable_of_hasCompactSupport
          (HasCompactSupport.of_support_subset_isCompact (isCompact_closedBall (0 : R3) R_φ)
            fun x hx => by
              rw [Metric.mem_closedBall, dist_zero_right]
              by_contra hgt; push Not at hgt
              exact hx (by dsimp only; rw [hdφ_out x hgt, abs_zero]))
      have hdom : ∀ n : ℕ, |(∫ x : R3, mollify3D (ε n) γ x * fderiv ℝ φ x (b3 k)) -
          (∫ x : R3, γ x * fderiv ℝ φ x (b3 k))| ≤
          K * (Real.sqrt 3 * ε n) * (∫ x : R3, |fderiv ℝ φ x (b3 k)|) := fun n => by
        have hi1 : Integrable (fun x => mollify3D (ε n) γ x * fderiv ℝ φ x (b3 k)) volume :=
          (hdφ_int.const_mul C_γ).mono'
            ((hu_cd n).continuous.aestronglyMeasurable.mul hdφ_c.aestronglyMeasurable)
            (Eventually.of_forall fun x => by
              rw [Real.norm_eq_abs, abs_mul]
              have hmb := mollify3D_bounds (hε_pos n) hγ_cont.aestronglyMeasurable
                (fun z => abs_le.mp (hγ_bd z)) x
              exact mul_le_mul_of_nonneg_right (abs_le.mpr hmb) (abs_nonneg _))
        have hi2 : Integrable (fun x => γ x * fderiv ℝ φ x (b3 k)) volume :=
          (hdφ_int.const_mul C_γ).mono'
            (hγ_cont.aestronglyMeasurable.mul hdφ_c.aestronglyMeasurable)
            (Eventually.of_forall fun x => by
              rw [Real.norm_eq_abs, abs_mul]
              exact mul_le_mul_of_nonneg_right (hγ_bd x) (abs_nonneg _))
        rw [← integral_sub hi1 hi2]
        have heq : (fun x => mollify3D (ε n) γ x * fderiv ℝ φ x (b3 k) -
            γ x * fderiv ℝ φ x (b3 k)) =
            fun x => (mollify3D (ε n) γ x - γ x) * fderiv ℝ φ x (b3 k) :=
          funext fun x => by ring
        rw [heq]
        calc |∫ x : R3, (mollify3D (ε n) γ x - γ x) * fderiv ℝ φ x (b3 k)|
            ≤ ∫ x : R3, |(mollify3D (ε n) γ x - γ x) * fderiv ℝ φ x (b3 k)| :=
              abs_integral_le_integral_abs
          _ ≤ ∫ x : R3, (K * (Real.sqrt 3 * ε n)) * |fderiv ℝ φ x (b3 k)| := by
              refine integral_mono ((hi1.sub hi2).congr
                (Eventually.of_forall fun x => by dsimp only [Pi.sub_apply]; ring) |>.abs)
                (hdφ_int.const_mul _) fun x => ?_
              rw [abs_mul]
              have hhol : ∀ a b : R3, |γ a - γ b| ≤ K * ‖a - b‖ ^ (1 : ℝ) := fun a b => by
                simpa using hlip a b
              have hm := abs_mollify3D_sub_le_holder (hε_pos n) zero_lt_one hK
                hγ_cont.aestronglyMeasurable hhol x
              rw [Real.rpow_one] at hm
              exact mul_le_mul_of_nonneg_right hm (abs_nonneg _)
          _ = K * (Real.sqrt 3 * ε n) * ∫ x : R3, |fderiv ℝ φ x (b3 k)| := integral_const_mul _ _
      rw [Metric.tendsto_atTop]
      intro δ hδ
      have h0 : Tendsto (fun n => K * (Real.sqrt 3 * ε n) * (∫ x : R3, |fderiv ℝ φ x (b3 k)|))
          atTop (𝓝 0) := by
        have h := ((hε_tend.const_mul (Real.sqrt 3)).const_mul K).mul_const
          (∫ x : R3, |fderiv ℝ φ x (b3 k)|)
        simpa using h
      obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp h0 δ hδ
      refine ⟨N, fun n hn => ?_⟩
      rw [Real.dist_eq]
      have h1 := hN n hn
      rw [Real.dist_eq, sub_zero, abs_of_nonneg (mul_nonneg (mul_nonneg hK
        (mul_nonneg (Real.sqrt_nonneg 3) (hε_pos n).le))
        (integral_nonneg fun x => abs_nonneg _))] at h1
      exact (hdom n).trans_lt h1
    have heq_val : ℓ φ_L2 = -(∫ x : R3, γ x * fderiv ℝ φ x (b3 k)) :=
      eq_of_nhds_neBot (hcl_eval.mono htend)
    have hL_eq : ℓ φ_L2 = ∫ x : R3, g₀ x * φ x := by
      have h1 : ℓ φ_L2 = ⟪g_L2, φ_L2⟫ := by
        change (WeakDual.toStrongDual ℓ) φ_L2 = _
        have h2 : InnerProductSpace.toDual ℝ (Lp ℝ 2 (volume : Measure R3)) g_L2 =
            WeakDual.toStrongDual ℓ := LinearIsometryEquiv.apply_symm_apply _ _
        rw [← h2]; rfl
      rw [h1, MeasureTheory.L2.inner_def]
      refine integral_congr_ae ?_
      filter_upwards [hφ_mem.coeFn_toLp] with x hx
      rw [hx]; change φ x * g₀ x = g₀ x * φ x; ring
    rw [← hL_eq, heq_val]
  refine ⟨g₀, hg₀_mem, fun h hh x => ?_⟩
  let φ_x : R3 → ℝ := fun z => polyMollifier3D h (x - z)
  have hφ_cd : ContDiff ℝ 1 φ_x :=
    ((contDiff_polyMollifier3D hh).of_le (by norm_num)).comp (contDiff_const.sub contDiff_id)
  have hφ_supp : ∀ z : R3, ‖x‖ + Real.sqrt 3 * h < ‖z‖ → φ_x z = 0 := fun z hz => by
    have hgt : Real.sqrt 3 * h < ‖x - z‖ := by
      have htri := norm_sub_norm_le z x; rw [norm_sub_rev] at htri; linarith only [htri, hz]
    exact polyMollifier3D_eq_zero_of_norm_gt hh hgt
  have hdφ : ∀ z : R3, fderiv ℝ φ_x z (b3 k) = -polyMollifier3D_d1 h k (x - z) := fun z => by
    have hsub : HasFDerivAt (fun w : R3 => x - w) (-ContinuousLinearMap.id ℝ R3) z :=
      (hasFDerivAt_id z).const_sub x
    have hcomp :=
      (((contDiff_polyMollifier3D hh).differentiable (by norm_num) (x - z)).hasFDerivAt).comp
      z hsub
    change fderiv ℝ (polyMollifier3D h ∘ fun w : R3 => x - w) z (b3 k) = _
    rw [hcomp.fderiv]
    simp only [ContinuousLinearMap.comp_apply, neg_apply,
      ContinuousLinearMap.id_apply, map_neg]
    rw [fderiv_polyMollifier3D_basis hh k (x - z)]
  have hw := hweak φ_x (‖x‖ + Real.sqrt 3 * h) hφ_cd hφ_supp
  have hlhs : ∫ z : R3, g₀ z * φ_x z = mollify3D h g₀ x := by
    rw [mollify3D_eq_conv_right]
    exact integral_congr_ae (Eventually.of_forall fun z => mul_comm _ _)
  have hrhs : -(∫ z : R3, γ z * fderiv ℝ φ_x z (b3 k)) =
      fderiv ℝ (mollify3D h γ) x (b3 k) := by
    rw [(contDiff_mollify3D_two hh hCγ hγ_cont.aestronglyMeasurable hγ_bd).2.1 k x]
    have h1 : -(∫ z : R3, γ z * fderiv ℝ φ_x z (b3 k)) =
        ∫ z : R3, polyMollifier3D_d1 h k (x - z) * γ z := by
      rw [← integral_neg]
      refine integral_congr_ae (Eventually.of_forall fun z => ?_)
      dsimp only; rw [hdφ z]; ring
    rw [h1]
    have hsub := integral_sub_left_eq_self
      (fun z : R3 => polyMollifier3D_d1 h k (x - z) * γ z) (volume : Measure R3) x
    rw [← hsub]
    refine integral_congr_ae (Eventually.of_forall fun y => ?_)
    dsimp only; rw [sub_sub_cancel]
  rw [← hrhs, ← hw, hlhs]

/-- **Banach–Alaoglu Weak `L²` Gradient of Raw Lipschitz Functions (Zero Rademacher Theorem!):**
for ANY raw `K`-Lipschitz conductivity `γ : ℝ³ → ℝ` bounded by `|γ| ≤ C_γ` with
`tsupport (γ - 1) ⊆ closedBall 0 R`, and each `k : Fin 3`, there exists a weak `L²` partial
derivative `g : ℝ³ → ℝ` satisfying:
1. `MemLp g 2 volume`,
2. Pointwise `L^∞` bound `∀ x, |g x| ≤ K`,
3. Compact support `∀ x, R < ‖x‖ → g x = 0`,
4. **Exact mollification commutation:**
   `∀ h > 0, ∀ x, fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h g x`! -/
theorem exists_weak_L2_grad_of_lipschitz {R K C_γ : ℝ} (hR : 0 < R) (hK : 0 ≤ K) (hCγ : 0 ≤ C_γ)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hγ_bd : ∀ z : R3, |γ z| ≤ C_γ)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R) (k : Fin 3) :
    ∃ g : R3 → ℝ, MemLp g 2 volume ∧ (∀ x : R3, |g x| ≤ K) ∧
      (∀ x : R3, R < ‖x‖ → g x = 0) ∧
      (∀ h : ℝ, 0 < h → ∀ x : R3, fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h g x) := by
  obtain ⟨g₀, hg₀_mem, hcomm₀⟩ :=
    exists_weak_L2_grad_raw_comm hR hK hCγ hγ_cont hγ_bd hlip hsupp k
  have hdiff_int_of : ∀ (h : ℝ), 0 < h →
      Integrable (fun x : R3 => (mollify3D h g₀ x - g₀ x) ^ 2) volume := fun h hh => by
    obtain ⟨h1, _⟩ := mollify3D_L2_le_L2 hh hg₀_mem
    have hg0_sq : Integrable (fun x : R3 => (g₀ x) ^ 2) volume :=
      ((memLp_two_iff_integrable_sq_norm hg₀_mem.aestronglyMeasurable).mp hg₀_mem).congr
        (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
    have hcd := (contDiff_mollify3D_two hh hCγ hγ_cont.aestronglyMeasurable hγ_bd).1
    have hm_c : Continuous (mollify3D h g₀) := by
      rw [show mollify3D h g₀ = fun x => fderiv ℝ (mollify3D h γ) x (b3 k) from
        funext fun x => (hcomm₀ h hh x).symm]
      exact (ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp
        (hcd.continuous_fderiv (by norm_num))
    refine ((h1.const_mul 2).add (hg0_sq.const_mul 2)).mono'
      ((hm_c.aestronglyMeasurable.sub hg₀_mem.aestronglyMeasurable).pow 2)
      (Eventually.of_forall fun x => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    dsimp only [Pi.add_apply]
    nlinarith [sq_nonneg (mollify3D h g₀ x + g₀ x)]
  -- Pointwise a.e. bound |g₀ x| ≤ K via strong L² mollification convergence!
  have hg₀_ae_bd : ∀ᵐ x ∂(volume : Measure R3), |g₀ x| ≤ K := by
    have hpos_int : Integrable (fun x : R3 => (max 0 (|g₀ x| - K)) ^ 2) volume := by
      have hg0_sq : Integrable (fun x : R3 => (g₀ x) ^ 2) volume :=
        ((memLp_two_iff_integrable_sq_norm hg₀_mem.aestronglyMeasurable).mp hg₀_mem).congr
          (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
      refine hg0_sq.mono'
        (((aestronglyMeasurable_const.sup (hg₀_mem.aestronglyMeasurable.norm.sub
          aestronglyMeasurable_const)).pow 2))
        (Eventually.of_forall fun x => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _)]
      have hle : max 0 (|g₀ x| - K) ≤ |g₀ x| := max_le (abs_nonneg _) (by linarith only [hK])
      rw [← sq_abs (g₀ x)]
      exact pow_le_pow_left₀ (le_max_left _ _) hle 2
    have hzero : ∫ x : R3, (max 0 (|g₀ x| - K)) ^ 2 = 0 := by
      apply le_antisymm _ (integral_nonneg fun _ => sq_nonneg _)
      apply le_of_forall_pos_le_add; intro δ hδ; rw [zero_add]
      obtain ⟨h₀, hh₀_pos, hh₀⟩ := exists_mollify3D_L2_sub_le hg₀_mem hδ
      calc ∫ x : R3, (max 0 (|g₀ x| - K)) ^ 2
          ≤ ∫ x : R3, (mollify3D h₀ g₀ x - g₀ x) ^ 2 :=
            integral_mono hpos_int (hdiff_int_of h₀ hh₀_pos) fun x => by
              have hm_le : |mollify3D h₀ g₀ x| ≤ K := by
                rw [← hcomm₀ h₀ hh₀_pos x]
                exact abs_fderiv_mollify3D_le_lip hh₀_pos hK hCγ hγ_cont.aestronglyMeasurable
                  hγ_bd hlip k x
              have hle : max 0 (|g₀ x| - K) ≤ |mollify3D h₀ g₀ x - g₀ x| := by
                refine max_le (abs_nonneg _) ?_
                have htri := abs_sub_abs_le_abs_sub (g₀ x) (mollify3D h₀ g₀ x)
                rw [abs_sub_comm] at htri; linarith only [htri, hm_le]
              rw [← sq_abs (mollify3D h₀ g₀ x - g₀ x)]
              exact pow_le_pow_left₀ (le_max_left _ _) hle 2
        _ ≤ δ := hh₀ h₀ hh₀_pos le_rfl
    have hae := (integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hpos_int).mp hzero
    filter_upwards [hae] with x hx
    have h0 : max 0 (|g₀ x| - K) = 0 := sq_eq_zero_iff.mp hx
    have h1 : |g₀ x| - K ≤ 0 := le_trans (le_max_right _ _) h0.le
    linarith only [h1]
  -- Pointwise a.e. support R < ‖x‖ → g₀ x = 0 via countable union over m : ℕ
  have hg₀_ae_supp : ∀ᵐ x ∂(volume : Measure R3), R < ‖x‖ → g₀ x = 0 := by
    have hstep : ∀ m : ℕ, ∀ᵐ x ∂(volume : Measure R3), R + 1 / ((m : ℝ) + 1) < ‖x‖ → g₀ x = 0 := by
      intro m
      set δ_m : ℝ := 1 / ((m : ℝ) + 1)
      have hδm_pos : 0 < δ_m := by dsimp only [δ_m]; positivity
      set S_m : Set R3 := {x : R3 | R + δ_m < ‖x‖}
      have hSm_meas : MeasurableSet S_m :=
        (isOpen_lt continuous_const continuous_norm).measurableSet
      have hsq_int : Integrable (S_m.indicator fun x => (g₀ x) ^ 2) volume := by
        have hg0_sq : Integrable (fun x : R3 => (g₀ x) ^ 2) volume :=
          ((memLp_two_iff_integrable_sq_norm hg₀_mem.aestronglyMeasurable).mp hg₀_mem).congr
            (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
        exact hg0_sq.indicator hSm_meas
      have hzero : ∫ x : R3, S_m.indicator (fun x => (g₀ x) ^ 2) x = 0 := by
        apply le_antisymm _
          (integral_nonneg fun x => Set.indicator_nonneg (fun _ _ => sq_nonneg _) x)
        apply le_of_forall_pos_le_add; intro δ hδ; rw [zero_add]
        obtain ⟨h₀, hh₀_pos, hh₀⟩ := exists_mollify3D_L2_sub_le hg₀_mem hδ
        set h₁ : ℝ := min h₀ (δ_m / (2 * Real.sqrt 3))
        have hh₁_pos : 0 < h₁ := lt_min hh₀_pos (by positivity)
        calc ∫ x : R3, S_m.indicator (fun x => (g₀ x) ^ 2) x
            ≤ ∫ x : R3, (mollify3D h₁ g₀ x - g₀ x) ^ 2 :=
              integral_mono hsq_int (hdiff_int_of h₁ hh₁_pos) fun x => by
                by_cases hx : x ∈ S_m
                · simp only [hx, Set.indicator_of_mem]
                  have hsub := tsupport_mollify3D_sub_one_subset hh₁_pos Set.Subset.rfl hsupp
                  have hgt : R + Real.sqrt 3 * h₁ < ‖x‖ := by
                    have hsr3 : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
                    have h1 : Real.sqrt 3 * h₁ ≤ δ_m / 2 := by
                      calc Real.sqrt 3 * h₁ ≤ Real.sqrt 3 * (δ_m / (2 * Real.sqrt 3)) :=
                            mul_le_mul_of_nonneg_left (min_le_right _ _) hsr3.le
                        _ = δ_m / 2 := by field_simp [hsr3.ne']
                    have hx' : R + δ_m < ‖x‖ := hx
                    linarith only [h1, hx', hδm_pos]
                  have hm0 : mollify3D h₁ g₀ x = 0 := by
                    rw [← hcomm₀ h₁ hh₁_pos x,
                      fderiv_eq_zero_of_notMem_closedBall_sub_one hsub hgt]; rfl
                  rw [hm0, zero_sub, neg_sq]
                · simp only [hx, not_false_eq_true, Set.indicator_of_notMem]; exact sq_nonneg _
          _ ≤ δ := hh₀ h₁ hh₁_pos (min_le_left _ _)
      have hae := (integral_eq_zero_iff_of_nonneg
        (fun x => Set.indicator_nonneg (fun _ _ => sq_nonneg _) x) hsq_int).mp hzero
      filter_upwards [hae] with x hx hxS
      have h1 : (g₀ x) ^ 2 = 0 := by simpa [S_m, hxS] using hx
      exact sq_eq_zero_iff.mp h1
    filter_upwards [ae_all_iff.mpr hstep] with x hx hgt
    obtain ⟨m, hm⟩ := exists_nat_one_div_lt (sub_pos.mpr hgt)
    exact hx m (by linarith only [hm])
  -- Clean pointwise representative g agreeing a.e. with g₀
  let g : R3 → ℝ := fun x => if ‖x‖ ≤ R then max (-K) (min K (g₀ x)) else 0
  have hg_ae_eq : g =ᵐ[volume] g₀ := by
    filter_upwards [hg₀_ae_bd, hg₀_ae_supp] with x hbd hsp
    dsimp only [g]
    by_cases hx : ‖x‖ ≤ R
    · simp only [hx, ↓reduceIte]
      have h1 := abs_le.mp hbd
      rw [min_eq_right h1.2, max_eq_right h1.1]
    · push Not at hx; simp only [not_le.mpr hx, ↓reduceIte]; exact (hsp hx).symm
  refine ⟨g, hg₀_mem.ae_eq hg_ae_eq.symm, fun x => ?_, fun x hx => ?_, fun h hh x => ?_⟩
  · dsimp only [g]
    by_cases hx : ‖x‖ ≤ R
    · simp only [hx, ↓reduceIte, abs_le]
      exact ⟨le_max_left _ _, max_le (by linarith only [hK]) (min_le_left _ _)⟩
    · simp only [hx, ↓reduceIte, abs_zero]; exact hK
  · dsimp only [g]; simp [not_le.mpr hx]
  · rw [hcomm₀ h hh x]; unfold mollify3D
    refine integral_congr_ae ?_
    have hae_shift : (fun y : R3 => g₀ (x - y)) =ᵐ[volume] fun y => g (x - y) :=
      ((volume : Measure R3).measurePreserving_sub_left x).quasiMeasurePreserving.ae_eq_comp
        hg_ae_eq.symm
    filter_upwards [hae_shift] with y hy; rw [hy]

/-- **Strong `L²` Convergence of `b3GradLog (mollify3D h γ) k` to the Weak Log-Gradient:**
for any raw `K`-Lipschitz conductivity `γ` (`0 < c_min ≤ γ ≤ C_max`,
`tsupport (γ - 1) ⊆ closedBall 0 R`)
with weak `L²` gradients `g : Fin 3 → R3 → ℝ`, letting `a k x := g k x / (2 * γ x)`, we have
`∫ (b3GradLog (mollify3D h γ) k x - a k x)² → 0` as `h → 0`! -/
theorem exists_b3GradLog_mollify3D_L2_sub_le {R K c_min C_max : ℝ}
    (_hR : 0 < R) (hK : 0 ≤ K) (hc_min : 0 < c_min)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ)
    (hbnd : ∀ x : R3, c_min ≤ γ x ∧ γ x ≤ C_max)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (_hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    {g : Fin 3 → R3 → ℝ} (hg_mem : ∀ k, MemLp (g k) 2 volume)
    (hg_bd : ∀ k x, |g k x| ≤ K) (hg_supp : ∀ k x, R < ‖x‖ → g k x = 0)
    (hg_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h (g k) x)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ h₀ > 0, ∀ h : ℝ, 0 < h → h ≤ h₀ → ∀ k : Fin 3,
      ∫ x : R3, (b3GradLog (mollify3D h γ) k x - g k x / (2 * γ x)) ^ 2 ≤ ε := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd 0).1.trans (hbnd 0).2)
  have hγ_bd : ∀ z, |γ z| ≤ C_max := fun z =>
    abs_le.mpr ⟨by linarith [(hbnd z).1], (hbnd z).2⟩
  set δ₁ : ℝ := c_min ^ 2 * ε / 2
  have hδ₁_pos : 0 < δ₁ := by positivity
  have h_ex : ∀ k : Fin 3, ∃ h₀ > 0, ∀ h : ℝ, 0 < h → h ≤ h₀ →
      ∫ x : R3, (mollify3D h (g k) x - g k x) ^ 2 ≤ δ₁ :=
    fun k => exists_mollify3D_L2_sub_le (hg_mem k) hδ₁_pos
  choose h_k hh_k_pos hh_k using h_ex
  set V_R : ℝ := (volume (Metric.closedBall (0 : R3) R)).toReal + 1
  have hVR_pos : 0 < V_R := by positivity
  set h_lip : ℝ := c_min ^ 2 * Real.sqrt (ε / (2 * V_R)) / (Real.sqrt 3 * (K ^ 2 + 1))
  have hhlip_pos : 0 < h_lip := by positivity
  set h₀ : ℝ := min (min (h_k 0) (min (h_k 1) (h_k 2))) h_lip
  have hh₀_pos : 0 < h₀ := lt_min (lt_min (hh_k_pos 0) (lt_min (hh_k_pos 1) (hh_k_pos 2))) hhlip_pos
  refine ⟨h₀, hh₀_pos, fun h hh hh_le k => ?_⟩
  have hhk_le : h ≤ h_k k := by
    have h1 : h ≤ min (h_k 0) (min (h_k 1) (h_k 2)) := hh_le.trans (min_le_left _ _)
    fin_cases k
    · exact h1.trans (min_le_left _ _)
    · exact h1.trans ((min_le_right _ _).trans (min_le_left _ _))
    · exact h1.trans ((min_le_right _ _).trans (min_le_right _ _))
  have hhl_le : h ≤ h_lip := hh_le.trans (min_le_right _ _)
  have hγ_pos : ∀ x, 0 < γ x := fun x => lt_of_lt_of_le hc_min (hbnd x).1
  have hm_bnd : ∀ x, c_min ≤ mollify3D h γ x ∧ mollify3D h γ x ≤ C_max :=
    mollify3D_bounds hh hγ_cont.aestronglyMeasurable hbnd
  have hm_pos : ∀ x, 0 < mollify3D h γ x := fun x => lt_of_lt_of_le hc_min (hm_bnd x).1
  have hm_cd := (contDiff_mollify3D_two hh hCmax.le hγ_cont.aestronglyMeasurable hγ_bd).1
  -- Pointwise algebraic splitting:
  -- b3GradLog γ_h k - g k / (2 γ) = (mollify3D h (g k) - g k)/(2 γ_h) + g k (γ - γ_h)/(2 γ_h γ)
  have hpt : ∀ x : R3,
      (b3GradLog (mollify3D h γ) k x - g k x / (2 * γ x)) ^ 2 ≤
        (1 / (2 * c_min ^ 2)) * (mollify3D h (g k) x - g k x) ^ 2 +
        (Metric.closedBall (0 : R3) R).indicator
          (fun _ => (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) x := fun x => by
    have hsplit : b3GradLog (mollify3D h γ) k x - g k x / (2 * γ x) =
        (mollify3D h (g k) x - g k x) / (2 * mollify3D h γ x) +
        g k x * (γ x - mollify3D h γ x) / (2 * mollify3D h γ x * γ x) := by
      unfold b3GradLog
      rw [hg_comm k h hh x]
      field_simp [(hm_pos x).ne', (hγ_pos x).ne']; ring
    rw [hsplit]
    have h2sq : ∀ a b : ℝ, (a + b) ^ 2 ≤ 2 * a ^ 2 + 2 * b ^ 2 := fun a b => by
      nlinarith only [sq_nonneg (a - b)]
    have ht1 : 2 * ((mollify3D h (g k) x - g k x) / (2 * mollify3D h γ x)) ^ 2 ≤
        (1 / (2 * c_min ^ 2)) * (mollify3D h (g k) x - g k x) ^ 2 := by
      rw [div_pow, mul_pow]
      have hden : 2 ^ 2 * c_min ^ 2 ≤ 2 ^ 2 * mollify3D h γ x ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hc_min.le (hm_bnd x).1 2) (by norm_num)
      have hdiv := div_le_div_of_nonneg_left (sq_nonneg (mollify3D h (g k) x - g k x))
        (by positivity : 0 < 2 ^ 2 * c_min ^ 2) hden
      have hmul := mul_le_mul_of_nonneg_left hdiv zero_le_two
      calc 2 * ((mollify3D h (g k) x - g k x) ^ 2 / (2 ^ 2 * mollify3D h γ x ^ 2))
          ≤ 2 * ((mollify3D h (g k) x - g k x) ^ 2 / (2 ^ 2 * c_min ^ 2)) := hmul
        _ = (1 / (2 * c_min ^ 2)) * (mollify3D h (g k) x - g k x) ^ 2 := by ring
    have ht2 : 2 * (g k x * (γ x - mollify3D h γ x) / (2 * mollify3D h γ x * γ x)) ^ 2 ≤
        (Metric.closedBall (0 : R3) R).indicator
          (fun _ => (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) x := by
      by_cases hx : x ∈ Metric.closedBall (0 : R3) R
      · simp only [hx, Set.indicator_of_mem]
        have hhol : ∀ a b : R3, |γ a - γ b| ≤ K * ‖a - b‖ ^ (1 : ℝ) := fun a b => by
          simpa using hlip a b
        have hmd : |γ x - mollify3D h γ x| ≤ K * (Real.sqrt 3 * h) := by
          rw [abs_sub_comm]
          simpa [Real.rpow_one] using
            abs_mollify3D_sub_le_holder hh zero_lt_one hK hγ_cont.aestronglyMeasurable hhol x
        have hnum : (g k x * (γ x - mollify3D h γ x)) ^ 2 ≤
            K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2 := by
          rw [mul_pow, ← sq_abs (g k x), ← sq_abs (γ x - mollify3D h γ x)]
          exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) (hg_bd k x) 2)
            (pow_le_pow_left₀ (abs_nonneg _) hmd 2) (sq_nonneg _) (sq_nonneg _)
        have hden : (2 * c_min * c_min) ^ 2 ≤ (2 * mollify3D h γ x * γ x) ^ 2 :=
          pow_le_pow_left₀ (by positivity)
            (mul_le_mul (mul_le_mul_of_nonneg_left (hm_bnd x).1 zero_le_two) (hbnd x).1
              hc_min.le (mul_nonneg zero_le_two (hm_pos x).le)) 2
        have hdiv : (g k x * (γ x - mollify3D h γ x)) ^ 2 / (2 * mollify3D h γ x * γ x) ^ 2 ≤
            (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min * c_min) ^ 2 :=
          div_le_div₀ (by positivity) hnum (by positivity) hden
        rw [div_pow]
        calc 2 * ((g k x * (γ x - mollify3D h γ x)) ^ 2 / (2 * mollify3D h γ x * γ x) ^ 2)
            ≤ 2 * ((K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min * c_min) ^ 2) :=
              mul_le_mul_of_nonneg_left hdiv zero_le_two
          _ = (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4) := by ring
      · simp only [hx, not_false_eq_true, Set.indicator_of_notMem]
        rw [Metric.mem_closedBall, dist_zero_right, not_le] at hx
        rw [hg_supp k x hx, zero_mul, zero_div, zero_pow two_ne_zero, mul_zero]
    have h2 := h2sq ((mollify3D h (g k) x - g k x) / (2 * mollify3D h γ x))
      (g k x * (γ x - mollify3D h γ x) / (2 * mollify3D h γ x * γ x))
    linarith only [h2, ht1, ht2]
  have hi_diff : Integrable (fun x : R3 => (mollify3D h (g k) x - g k x) ^ 2) volume := by
    obtain ⟨h1, _⟩ := mollify3D_L2_le_L2 hh (hg_mem k)
    have hgk_sq : Integrable (fun x : R3 => (g k x) ^ 2) volume :=
      ((memLp_two_iff_integrable_sq_norm (hg_mem k).aestronglyMeasurable).mp (hg_mem k)).congr
        (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
    have hm_c : Continuous (mollify3D h (g k)) := by
      rw [show mollify3D h (g k) = fun x => fderiv ℝ (mollify3D h γ) x (b3 k) from
        funext fun x => (hg_comm k h hh x).symm]
      exact (ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp
        (hm_cd.continuous_fderiv (by norm_num))
    refine ((h1.const_mul 2).add (hgk_sq.const_mul 2)).mono'
      ((hm_c.aestronglyMeasurable.sub (hg_mem k).aestronglyMeasurable).pow 2)
      (Eventually.of_forall fun x => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    dsimp only [Pi.add_apply]
    nlinarith [sq_nonneg (mollify3D h (g k) x + g k x)]
  have hi_ind : Integrable ((Metric.closedBall (0 : R3) R).indicator
      (fun _ : R3 => (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4))) volume :=
    (continuous_const.continuousOn.integrableOn_compact
      (isCompact_closedBall (0 : R3) R)).integrable_indicator
      Metric.isClosed_closedBall.measurableSet
  have hi_rhs : Integrable (fun x : R3 =>
      (1 / (2 * c_min ^ 2)) * (mollify3D h (g k) x - g k x) ^ 2 +
      (Metric.closedBall (0 : R3) R).indicator
        (fun _ => (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) x) volume :=
    (hi_diff.const_mul _).add hi_ind
  have hi_lhs : Integrable (fun x : R3 =>
      (b3GradLog (mollify3D h γ) k x - g k x / (2 * γ x)) ^ 2) volume := by
    have hm_b3 : Continuous (b3GradLog (mollify3D h γ) k) :=
      continuous_b3GradLog (hm_cd.of_le (by norm_num)) hm_pos k
    have ha_sm : AEStronglyMeasurable (fun x : R3 => g k x / (2 * γ x)) volume := by
      have heq : (fun x : R3 => g k x / (2 * γ x)) = fun x => g k x * (2 * γ x)⁻¹ :=
        funext fun x => div_eq_mul_inv _ _
      rw [heq]
      exact (hg_mem k).aestronglyMeasurable.mul
        ((continuous_const.mul hγ_cont).inv₀ fun x =>
          (mul_pos two_pos (hγ_pos x)).ne').aestronglyMeasurable
    exact hi_rhs.mono' ((hm_b3.aestronglyMeasurable.sub ha_sm).pow 2)
      (Eventually.of_forall fun x => by rw [Real.norm_of_nonneg (sq_nonneg _)]; exact hpt x)
  have ht2_le : (volume (Metric.closedBall (0 : R3) R)).toReal *
      ((K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) ≤ ε / 2 := by
    have hK_le : K ^ 2 ≤ K ^ 2 + 1 := by linarith
    have hsr3 : (0 : ℝ) < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
    have hprod_le : K ^ 2 * (Real.sqrt 3 * h) ≤ c_min ^ 2 * Real.sqrt (ε / (2 * V_R)) := by
      have h1 : Real.sqrt 3 * (K ^ 2 + 1) * h ≤ c_min ^ 2 * Real.sqrt (ε / (2 * V_R)) := by
        calc Real.sqrt 3 * (K ^ 2 + 1) * h
            ≤ Real.sqrt 3 * (K ^ 2 + 1) * h_lip := by gcongr
          _ = c_min ^ 2 * Real.sqrt (ε / (2 * V_R)) := by
              dsimp only [h_lip]; field_simp [hsr3.ne', (show K ^ 2 + 1 ≠ 0 by positivity)]
      have h2 : K ^ 2 * (Real.sqrt 3 * h) ≤ Real.sqrt 3 * (K ^ 2 + 1) * h := by
        nlinarith [mul_pos hsr3 hh]
      linarith only [h1, h2]
    have hsq_le : K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2 ≤ c_min ^ 4 * (ε / (2 * V_R)) := by
      have h1 : (K ^ 2 * (Real.sqrt 3 * h)) ^ 2 ≤
          (c_min ^ 2 * Real.sqrt (ε / (2 * V_R))) ^ 2 :=
        pow_le_pow_left₀ (by positivity) hprod_le 2
      have h2 : (K ^ 2 * (Real.sqrt 3 * h)) ^ 2 = K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2 := by ring
      have h3 : (c_min ^ 2 * Real.sqrt (ε / (2 * V_R))) ^ 2 = c_min ^ 4 * (ε / (2 * V_R)) := by
        rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
      linarith only [h1, h2, h3]
    calc (volume (Metric.closedBall (0 : R3) R)).toReal *
          ((K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4))
        ≤ V_R * ((c_min ^ 4 * (ε / (2 * V_R))) / (2 * c_min ^ 4)) := by
          gcongr; dsimp only [V_R]; linarith
      _ = ε / 4 := by field_simp [hVR_pos.ne', hc_min.ne']; ring
      _ ≤ ε / 2 := by linarith only [hε]
  calc ∫ x : R3, (b3GradLog (mollify3D h γ) k x - g k x / (2 * γ x)) ^ 2
      ≤ ∫ x : R3, ((1 / (2 * c_min ^ 2)) * (mollify3D h (g k) x - g k x) ^ 2 +
          (Metric.closedBall (0 : R3) R).indicator
            (fun _ => (K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) x) :=
        integral_mono hi_lhs hi_rhs hpt
    _ = (1 / (2 * c_min ^ 2)) * (∫ x : R3, (mollify3D h (g k) x - g k x) ^ 2) +
        (volume (Metric.closedBall (0 : R3) R)).toReal *
          ((K ^ 2 * (K * (Real.sqrt 3 * h)) ^ 2) / (2 * c_min ^ 4)) := by
        rw [integral_add (hi_diff.const_mul _) hi_ind, integral_const_mul,
          integral_indicator Metric.isClosed_closedBall.measurableSet,
          setIntegral_const, smul_eq_mul, Measure.real_def]
    _ ≤ (1 / (2 * c_min ^ 2)) * δ₁ + ε / 2 := by
        gcongr; exact hh_k k h hh hhk_le
    _ = ε / 4 + ε / 2 := by dsimp only [δ₁]; field_simp [hc_min.ne']; ring
    _ ≤ ε := by linarith only [hε]

end WeakL2GradAndMollifyStrongL2

/-! ## Section 2: Raw Small-Lipschitz Haberman–Tataru Theorem 1 Global Uniqueness (AH71) -/

section SmallLipschitzUniqueness3D

/-- **Weak Distributional Liouville Fourier Transform:**
generalizes `distLiouvilleFourier3D L γ ζ` to any bounded elliptic raw-Lipschitz conductivity `γ`
with weak `L²` gradient `g : Fin 3 → ℝ³ → ℝ` (requiring ZERO differentiability on `γ`!). -/
noncomputable def distLiouvilleFourier3D_weak (L : ℝ) (γ : R3 → ℝ) (g : Fin 3 → R3 → ℝ)
    (ζ : R3) : ℂ :=
  (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
      ∫ x in boxSetND b3 L, ((g k x / (2 * γ x) : ℝ) : ℂ) *
        Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ⟫ : ℂ))) +
    ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (g k x / (2 * γ x)) ^ 2 : ℝ) : ℂ) *
      Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ⟫ : ℂ))

/-- Any continuous real function is integrable on the closed box `boxSetND b L`. -/
private lemma integrableOn_boxSetND_real_of_continuous (b : OrthonormalBasis (Fin 3) ℝ R3)
    (L : ℝ) {f : R3 → ℝ} (hf : Continuous f) :
    IntegrableOn f (boxSetND b L) volume :=
  (integrableOn_boxSetND_of_continuous b L (Complex.continuous_ofReal.comp hf)).re

/-- Plancherel inner product identity on `ℝ³` for arbitrary `L¹ ∩ L²` complex functions. -/
private lemma plancherel_inner_fourier_3D_sl {f g : R3 → ℂ}
    (hf1 : Integrable f volume) (hf2 : MemLp f 2 volume)
    (hg1 : Integrable g volume) (hg2 : MemLp g 2 volume) :
    Integrable (fun ζ : R3 => conj (𝓕 f ζ) * 𝓕 g ζ) volume ∧
      ∫ ζ : R3, conj (𝓕 f ζ) * 𝓕 g ζ = ∫ x : R3, conj (f x) * g x := by
  let fL : Lp ℂ 2 (volume : Measure R3) := hf2.toLp f
  let gL : Lp ℂ 2 (volume : Measure R3) := hg2.toLp g
  have hFf := fourier_ae_eq_L2_Rd hf1 hf2
  have hFg := fourier_ae_eq_L2_Rd hg1 hg2
  have hint : Integrable (fun ζ : R3 => conj (𝓕 f ζ) * 𝓕 g ζ) volume := by
    refine (L2.integrable_inner (𝕜 := ℂ)
      (𝓕 fL : Lp ℂ 2 (volume : Measure R3)) (𝓕 gL : Lp ℂ 2 (volume : Measure R3))).congr ?_
    filter_upwards [hFf, hFg] with ζ h1 h2
    rw [RCLike.inner_apply, mul_comm, ← h1, ← h2]
  refine ⟨hint, ?_⟩
  have h1 : inner ℂ (𝓕 fL : Lp ℂ 2 (volume : Measure R3))
      (𝓕 gL : Lp ℂ 2 (volume : Measure R3)) = inner ℂ fL gL :=
    (Lp.fourierTransformₗᵢ R3 ℂ).inner_map_map fL gL
  have eL : ∫ ζ : R3, conj (𝓕 f ζ) * 𝓕 g ζ =
      inner ℂ (𝓕 fL : Lp ℂ 2 (volume : Measure R3)) (𝓕 gL : Lp ℂ 2 (volume : Measure R3)) := by
    rw [L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [hFf, hFg] with ζ h1 h2
    rw [RCLike.inner_apply, mul_comm, ← h1, ← h2]
  have eR : ∫ x : R3, conj (f x) * g x = inner ℂ fL gL := by
    rw [L2.inner_def]
    refine integral_congr_ae ?_
    filter_upwards [hf2.coeFn_toLp, hg2.coeFn_toLp] with x h1 h2
    rw [RCLike.inner_apply, mul_comm, h1, h2]
  rw [eL, eR, h1]

/-- Elementary Cauchy–Schwarz inequality on `boxSetND b3 L` for arbitrary `IntegrableOn`
nonnegative measurable functions (works for both continuous and raw `L²` weak gradients!). -/
private lemma setIntegral_mul_le_sqrt_mul_sqrt_box_sl {L : ℝ} {f g : R3 → ℝ}
    (hi_fg : IntegrableOn (fun x => f x * g x) (boxSetND b3 L) volume)
    (hi_f : IntegrableOn (fun x => (f x) ^ 2) (boxSetND b3 L) volume)
    (hi_g : IntegrableOn (fun x => (g x) ^ 2) (boxSetND b3 L) volume) :
    ∫ x in boxSetND b3 L, f x * g x ≤
      Real.sqrt (∫ x in boxSetND b3 L, (f x) ^ 2) *
        Real.sqrt (∫ x in boxSetND b3 L, (g x) ^ 2) := by
  set I_fg := ∫ x in boxSetND b3 L, f x * g x
  set I_f := ∫ x in boxSetND b3 L, (f x) ^ 2
  set I_g := ∫ x in boxSetND b3 L, (g x) ^ 2
  have hIf_nn : 0 ≤ I_f := setIntegral_nonneg (measurableSet_boxSetND b3 L) fun _ _ => sq_nonneg _
  have hIg_nn : 0 ≤ I_g := setIntegral_nonneg (measurableSet_boxSetND b3 L) fun _ _ => sq_nonneg _
  have hquad : ∀ t : ℝ, 0 < t → 2 * t * I_fg ≤ t ^ 2 * I_f + I_g := fun t _ => by
    have hpt : ∀ x ∈ boxSetND b3 L, 2 * t * (f x * g x) ≤ t ^ 2 * (f x) ^ 2 + (g x) ^ 2 :=
      fun x _ => by nlinarith [sq_nonneg (t * f x - g x)]
    have hi_ft : IntegrableOn (fun x => t ^ 2 * (f x) ^ 2) (boxSetND b3 L) volume :=
      hi_f.const_mul (t ^ 2)
    have hi_ftg : IntegrableOn (fun x => t ^ 2 * (f x) ^ 2 + (g x) ^ 2) (boxSetND b3 L) volume :=
      hi_ft.add hi_g
    have hmono := setIntegral_mono_on (hi_fg.const_mul (2 * t))
      hi_ftg (measurableSet_boxSetND b3 L) hpt
    rw [integral_const_mul, integral_add hi_ft hi_g, integral_const_mul] at hmono
    exact hmono
  rcases hIf_nn.eq_or_lt with hIf0 | hIf_pos
  · rw [← hIf0, Real.sqrt_zero, zero_mul]
    by_contra hlt; push Not at hlt
    have h1 := hquad ((I_g + 1) / (2 * I_fg)) (by positivity)
    rw [← hIf0, mul_zero, zero_add] at h1
    have h2 : 2 * ((I_g + 1) / (2 * I_fg)) * I_fg = I_g + 1 := by field_simp [hlt.ne']
    linarith
  · rcases hIg_nn.eq_or_lt with hIg0 | hIg_pos
    · rw [← hIg0, Real.sqrt_zero, mul_zero]
      by_contra hlt; push Not at hlt
      have ht_pos : 0 < I_fg / (I_f + 1) := by positivity
      have h1 := hquad (I_fg / (I_f + 1)) ht_pos
      rw [← hIg0, add_zero] at h1
      have h2 : 2 * I_fg ≤ (I_fg / (I_f + 1)) * I_f := by
        have hmul : (I_fg / (I_f + 1)) * (2 * I_fg) ≤
            (I_fg / (I_f + 1)) * ((I_fg / (I_f + 1)) * I_f) := by linarith
        exact le_of_mul_le_mul_left hmul ht_pos
      have h3 : (I_fg / (I_f + 1)) * I_f < I_fg := by
        rw [div_mul_eq_mul_div, div_lt_iff₀ (by linarith : 0 < I_f + 1)]
        nlinarith
      linarith
    · have ht_pos : 0 < Real.sqrt I_g / Real.sqrt I_f :=
        div_pos (Real.sqrt_pos.mpr hIg_pos) (Real.sqrt_pos.mpr hIf_pos)
      have h1 := hquad (Real.sqrt I_g / Real.sqrt I_f) ht_pos
      have hsq : (Real.sqrt I_g / Real.sqrt I_f) ^ 2 * I_f = I_g := by
        rw [div_pow, Real.sq_sqrt hIg_nn, Real.sq_sqrt hIf_nn]
        field_simp [hIf_pos.ne']
      rw [hsq] at h1
      have h2 : (Real.sqrt I_g / Real.sqrt I_f) * I_fg ≤ I_g := by linarith
      have h3 := mul_le_mul_of_nonneg_left h2 (Real.sqrt_pos.mpr hIf_pos).le
      have hl : Real.sqrt I_f * ((Real.sqrt I_g / Real.sqrt I_f) * I_fg) =
          Real.sqrt I_g * I_fg := by
        field_simp [(Real.sqrt_pos.mpr hIf_pos).ne']
      have hr : Real.sqrt I_f * I_g = Real.sqrt I_g * (Real.sqrt I_f * Real.sqrt I_g) := by
        calc Real.sqrt I_f * I_g = Real.sqrt I_f * (Real.sqrt I_g * Real.sqrt I_g) := by
              rw [Real.mul_self_sqrt hIg_nn]
          _ = Real.sqrt I_g * (Real.sqrt I_f * Real.sqrt I_g) := by ring
      rw [hl, hr] at h3
      exact le_of_mul_le_mul_left h3 (Real.sqrt_pos.mpr hIg_pos)

/-- Direct finite-sum proof of the Haberman–Tataru `X_{ζ,τ}^{1/2}` linear gradient pairing bound
using `dirDeriv_tauFinRem3D` and `tauMode3D_eq_exp_inner` (no torus `L²` wrapper needed). -/
private lemma ht_linear_grad_pairing_bound_3D_sl (ξ : R3) {L s M_g B_w : ℝ}
    (hL : 0 < L) (hs : 0 < s) (hMg : 0 ≤ M_g) (hBw : 0 ≤ B_w)
    (θ : ℝ) {σ : ℝ} (hσ : σ ^ 2 = 1) {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {g : R3 → ℂ} (hg_c : Continuous g) (hg_z : ∀ x, x ∉ boxSetND b3 L → g x = 0)
    (hg_E : htEnergy3D ξ s θ σ L τ g ≤ ENNReal.ofReal (M_g ^ 2))
    {F : Finset (Fin 3 → ℤ)} {c : (Fin 3 → ℤ) → ℂ}
    (hc_w : ∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 ≤ B_w ^ 2)
    (j : Fin 3) :
    ‖∫ x in boxSetND b3 L, conj (g x) *
        dirDeriv (rotFrame3D ξ θ) j (tauFinRem3D (rotFrame3D ξ θ) L τ F c) x‖ ≤
      (2 * L) ^ 3 * M_g * B_w := by
  set b := rotFrame3D ξ θ
  set ω := htWeight3D ξ s θ σ L τ
  set ψ := tauFinRem3D b L τ F c
  have hmode_c : ∀ n : Fin 3 → ℤ, Continuous (tauMode3D b L τ n) := fun n => by
    have heq : tauMode3D b L τ n = fun x =>
        Complex.exp (Complex.I * (⟪tauFreqVec3D b L τ n, x⟫ : ℂ)) :=
      funext fun x => tauMode3D_eq_exp_inner b L τ n x
    rw [heq]
    exact Complex.continuous_exp.comp
      (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_const.inner continuous_id)))
  have hmode_int : ∀ n : Fin 3 → ℤ,
      ∫ x in boxSetND b3 L, conj (g x) * tauMode3D b L τ n x =
        conj (𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)) := fun n => by
    have hpt : ∀ x : R3, conj (g x) * tauMode3D b L τ n x =
        conj (Complex.exp (-2 * Real.pi * Complex.I *
          (⟪x, (2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n⟫ : ℂ)) * g x) := fun x => by
      rw [tauMode3D_eq_exp_inner, map_mul, ← Complex.exp_conj]
      rw [mul_comm]
      congr 1; congr 1
      rw [real_inner_smul_right, real_inner_comm x (tauFreqVec3D b L τ n)]
      have hpi : (2 * Real.pi : ℂ) ≠ 0 := by
        exact_mod_cast (mul_pos two_pos Real.pi_pos).ne'
      simp only [map_mul, map_neg, map_inv₀, map_ofNat, Complex.conj_ofReal, Complex.conj_I,
        Complex.ofReal_mul, Complex.ofReal_inv, Complex.ofReal_ofNat]
      field_simp [hpi]
    rw [setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => hpt x]
    rw [setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
      rw [hg_z x hx, mul_zero, map_zero]]
    rw [integral_conj]
    congr 1
    rw [Real.fourier_eq']
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [smul_eq_mul]
    congr 2; push_cast; ring
  have hsum_eq : ∫ x in boxSetND b3 L, conj (g x) * dirDeriv b j ψ x =
      ∑ n ∈ F, (Complex.I * (tauFreq3D L τ n j : ℂ) * c n) *
        conj (𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)) := by
    have hrew : ∫ x in boxSetND b3 L, conj (g x) * dirDeriv b j ψ x =
        ∫ x in boxSetND b3 L, ∑ n ∈ F,
          (Complex.I * (tauFreq3D L τ n j : ℂ) * c n) * (conj (g x) * tauMode3D b L τ n x) := by
      refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
      rw [dirDeriv_tauFinRem3D, Finset.mul_sum]
      exact Finset.sum_congr rfl fun n _ => by ring
    rw [hrew, integral_finsetSum]
    · exact Finset.sum_congr rfl fun n _ => by rw [integral_const_mul, hmode_int n]
    · intro n _
      exact integrableOn_boxSetND_of_continuous b3 L
        (continuous_const.mul ((Complex.continuous_conj.comp hg_c).mul (hmode_c n)))
  rw [hsum_eq]
  have hV_pos : (0 : ℝ) < (2 * L) ^ 3 := by positivity
  have hsum_tri : ‖∑ n ∈ F, (Complex.I * (tauFreq3D L τ n j : ℂ) * c n) *
        conj (𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n))‖ ≤
      (2 * L) ^ 3 * ∑ n ∈ F, ((|tauFreq3D L τ n j| / ω n) *
          ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
            𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) * (ω n * ‖c n‖) := by
    rw [Finset.mul_sum]
    calc _ ≤ ∑ n ∈ F, ‖(Complex.I * (tauFreq3D L τ n j : ℂ) * c n) *
            conj (𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n))‖ := norm_sum_le _ _
      _ = _ := Finset.sum_congr rfl fun n _ => by
          rw [norm_mul, norm_mul, norm_mul, Complex.norm_I, one_mul,
            Complex.norm_real, Real.norm_eq_abs, RCLike.norm_conj,
            norm_mul, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hV_pos]
          have hω : ω n ≠ 0 := (htWeight3D_pos ξ hs hL θ hσ hτ n).ne'
          field_simp [hω, hV_pos.ne']
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq F
    (fun n => (|tauFreq3D L τ n j| / ω n) *
      ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) * 𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖)
    (fun n => ω n * ‖c n‖)
  have h1_le : ∑ n ∈ F, ((|tauFreq3D L τ n j| / ω n) *
        ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
          𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) ^ 2 ≤ M_g ^ 2 := by
    have hterm_le : ∀ n : Fin 3 → ℤ,
        ENNReal.ofReal (((|tauFreq3D L τ n j| / ω n) *
            ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
              𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) ^ 2) ≤
          ENNReal.ofReal ((‖tauFreqVec3D b L τ n‖ ^ 2 / ‖htEig3D ξ s θ σ L τ n‖) *
            ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
              𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖ ^ 2) := fun n => by
      refine ENNReal.ofReal_le_ofReal ?_
      rw [mul_pow, div_pow, sq_abs]
      have hω2 : (ω n) ^ 2 = ‖htEig3D ξ s θ σ L τ n‖ := Real.sq_sqrt (norm_nonneg _)
      rw [hω2]
      refine mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_right ?_ (norm_nonneg _)) (sq_nonneg _)
      rw [norm_sq_tauFreqVec3D]
      exact Finset.single_le_sum (f := fun i => (tauFreq3D L τ n i) ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
    have henn : ENNReal.ofReal (∑ n ∈ F, ((|tauFreq3D L τ n j| / ω n) *
          ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
            𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) ^ 2) ≤
        ENNReal.ofReal (M_g ^ 2) := by
      rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => sq_nonneg _]
      calc ∑ n ∈ F, _ ≤ ∑ n ∈ F, ENNReal.ofReal
            ((‖tauFreqVec3D b L τ n‖ ^ 2 / ‖htEig3D ξ s θ σ L τ n‖) *
              ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
                𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖ ^ 2) :=
            Finset.sum_le_sum fun n _ => hterm_le n
        _ ≤ htEnergy3D ξ s θ σ L τ g := sum_le_tsum F
        _ ≤ ENNReal.ofReal (M_g ^ 2) := hg_E
    exact (ENNReal.ofReal_le_ofReal_iff (sq_nonneg M_g)).mp henn
  have h2_le : ∑ n ∈ F, (ω n * ‖c n‖) ^ 2 ≤ B_w ^ 2 := by simpa only [mul_pow] using hc_w
  have hinner_le : ∑ n ∈ F, ((|tauFreq3D L τ n j| / ω n) *
        ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
          𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) * (ω n * ‖c n‖) ≤ M_g * B_w := by
    have hnn : 0 ≤ ∑ n ∈ F, ((|tauFreq3D L τ n j| / ω n) *
        ‖(((2 * L) ^ 3 : ℝ)⁻¹ : ℂ) *
          𝓕 g ((2 * Real.pi)⁻¹ • tauFreqVec3D b L τ n)‖) * (ω n * ‖c n‖) :=
      Finset.sum_nonneg fun n _ => by
        have hω : 0 < ω n := htWeight3D_pos ξ hs hL θ hσ hτ n
        positivity
    have hsq := hcs.trans ((mul_le_mul h1_le h2_le
      (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)).trans_eq
      (by ring : _ = (M_g * B_w) ^ 2))
    have hrt := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq hnn, Real.sqrt_sq (mul_nonneg hMg hBw)] at hrt
  calc _ ≤ (2 * L) ^ 3 * (M_g * B_w) :=
        hsum_tri.trans (mul_le_mul_of_nonneg_left hinner_le hV_pos.le)
    _ = (2 * L) ^ 3 * M_g * B_w := by ring

/-- `L²` and `H¹`-seminorm bounds on a finite-Fourier `τ`-shifted CGO remainder `ψ_F`. -/
private lemma ht_rem_l2_and_grad_bounds_3D_sl (ξ : R3) {L s B_w : ℝ} (hL : 0 < L) (hs : 0 < s)
    (hs_xi : ‖ξ‖ ≤ s) (hs_L : Real.pi / (8 * L) ≤ s) (θ : ℝ) {σ : ℝ} (hσ : σ ^ 2 = 1)
    {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {F : Finset (Fin 3 → ℤ)} {c : (Fin 3 → ℤ) → ℂ}
    (hcw : ∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 ≤ B_w ^ 2) :
    let b := rotFrame3D ξ θ
    let β := cgoBetaND ξ s
    (∫ x in boxSetND b3 L, ‖tauFinRem3D b L τ F c x‖ ^ 2 ≤
      (2 * L) ^ 3 * ((2 * L / (Real.pi * β)) * B_w ^ 2)) ∧
    (∫ x in boxSetND b3 L, ∑ k : Fin 3, ‖dirDeriv b3 k (tauFinRem3D b L τ F c) x‖ ^ 2 ≤
      (2 * L) ^ 3 * ((32 * L * β / Real.pi) * B_w ^ 2)) := by
  intro b β
  have hβ : 0 < β := cgoBetaND_pos ξ hs
  have hc_sum : ∑ n ∈ F, ‖c n‖ ^ 2 ≤ (2 * L / (Real.pi * β)) * B_w ^ 2 := by
    calc ∑ n ∈ F, ‖c n‖ ^ 2
        = ∑ n ∈ F, ((htWeight3D ξ s θ σ L τ n)⁻¹) ^ 2 *
            ((htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2) :=
          Finset.sum_congr rfl fun n _ => by
            have hne := (htWeight3D_pos ξ hs hL θ hσ hτ n).ne'
            field_simp [hne]
      _ ≤ ∑ n ∈ F, (2 * L / (Real.pi * β)) * ((htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2) := by
          refine Finset.sum_le_sum fun n _ =>
            mul_le_mul_of_nonneg_right ?_ (mul_nonneg (sq_nonneg _) (sq_nonneg _))
          have h1 := inv_htWeight3D_le ξ hs hL θ hσ hτ n
          calc ((htWeight3D ξ s θ σ L τ n)⁻¹) ^ 2
              ≤ (Real.sqrt (2 * L / (Real.pi * β))) ^ 2 :=
                pow_le_pow_left₀ (inv_nonneg.mpr (htWeight3D_pos ξ hs hL θ hσ hτ n).le) h1 2
            _ = 2 * L / (Real.pi * β) := Real.sq_sqrt (by positivity)
      _ = (2 * L / (Real.pi * β)) * ∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 := by
          rw [← Finset.mul_sum]
      _ ≤ (2 * L / (Real.pi * β)) * B_w ^ 2 := mul_le_mul_of_nonneg_left hcw (by positivity)
  have hgrad_sum : ∑ n ∈ F, ‖tauFreqVec3D b L τ n‖ ^ 2 * ‖c n‖ ^ 2 ≤
      (32 * L * β / Real.pi) * B_w ^ 2 := by
    calc ∑ n ∈ F, ‖tauFreqVec3D b L τ n‖ ^ 2 * ‖c n‖ ^ 2
        = ∑ n ∈ F, (‖tauFreqVec3D b L τ n‖ / htWeight3D ξ s θ σ L τ n) ^ 2 *
            ((htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2) :=
          Finset.sum_congr rfl fun n _ => by
            have hne := (htWeight3D_pos ξ hs hL θ hσ hτ n).ne'
            field_simp [hne]
      _ ≤ ∑ n ∈ F, (32 * L * β / Real.pi) * ((htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2) := by
          refine Finset.sum_le_sum fun n _ =>
            mul_le_mul_of_nonneg_right ?_ (mul_nonneg (sq_nonneg _) (sq_nonneg _))
          have h1 := norm_tauFreq_div_htWeight3D_le ξ hs hL hs_xi hs_L θ hσ hτ n
          calc _ ≤ (Real.sqrt (32 * L * β / Real.pi)) ^ 2 :=
                pow_le_pow_left₀
                  (div_nonneg (norm_nonneg _) (htWeight3D_pos ξ hs hL θ hσ hτ n).le) h1 2
            _ = 32 * L * β / Real.pi := Real.sq_sqrt (by positivity)
      _ = (32 * L * β / Real.pi) * ∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 := by
          rw [← Finset.mul_sum]
      _ ≤ (32 * L * β / Real.pi) * B_w ^ 2 := mul_le_mul_of_nonneg_left hcw (by positivity)
  constructor
  · exact (integral_norm_sq_tauFinRem3D_box_le b hL τ F c).trans
      (mul_le_mul_of_nonneg_left hc_sum (by positivity))
  · have hrot : (fun x => ∑ k : Fin 3, ‖dirDeriv b3 k (tauFinRem3D b L τ F c) x‖ ^ 2) =
        fun x => ∑ j : Fin 3, ‖dirDeriv b j (tauFinRem3D b L τ F c) x‖ ^ 2 :=
      funext fun x => sum_sq_norm_clm_orthonormal b3 b (fderiv ℝ (tauFinRem3D b L τ F c) x)
    rw [hrot]
    exact (integral_norm_sq_dirDeriv_tauFinRem3D_box_le b hL τ F c).trans
      (mul_le_mul_of_nonneg_left hgrad_sum (by positivity))

/-- **Exact `C¹` Weak Alessandrini Identity with Explicit DtN Mismatch Term:**
identical to `c1_exact_weak_alessandrini_3D` WITHOUT assuming `HasEqualWeakH1AnisoDtN`, keeping
the explicit boundary DtN difference
`weakIsoDtNPairingC γ₁ V₁ V₂ - weakIsoDtNPairingC γ₂ V₁ V₂` on the RHS! -/
theorem c1_weak_alessandrini_with_dtn_gap_3D {R L c_min C_max : ℝ} (hL : 0 < L) (hR : 0 ≤ R)
    (hRL : 2 * R < L) (hc_min : 0 < c_min)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁ : ContDiff ℝ 1 γ₁) (hγ₂ : ContDiff ℝ 1 γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    {v₁ v₂ : R3 → ℂ} (hv₁ : ContDiff ℝ 2 v₁) (hv₂ : ContDiff ℝ 2 v₂) :
    have hγ₁_pos : ∀ x, 0 < γ₁ x := fun x => lt_of_lt_of_le hc_min (hbnd₁ x).1
    have hγ₂_pos : ∀ x, 0 < γ₂ x := fun x => lt_of_lt_of_le hc_min (hbnd₂ x).1
    let u₁ := fun x => (realCondSqrt γ₁ x)⁻¹ * v₁ x
    let w₂ := fun x => (realCondSqrt γ₁ x)⁻¹ * v₂ x
    let w₁ := fun x => (realCondSqrt γ₂ x)⁻¹ * v₁ x
    let u₂ := fun x => (realCondSqrt γ₂ x)⁻¹ * v₂ x
    have hu₁ : ContDiff ℝ 1 u₁ :=
      (contDiff_inv_realCondSqrt_C1 hγ₁ hγ₁_pos).mul (hv₁.of_le (by norm_num))
    have hw₂ : ContDiff ℝ 1 w₂ :=
      (contDiff_inv_realCondSqrt_C1 hγ₁ hγ₁_pos).mul (hv₂.of_le (by norm_num))
    have hw₁ : ContDiff ℝ 1 w₁ :=
      (contDiff_inv_realCondSqrt_C1 hγ₂ hγ₂_pos).mul (hv₁.of_le (by norm_num))
    have hu₂ : ContDiff ℝ 1 u₂ :=
      (contDiff_inv_realCondSqrt_C1 hγ₂ hγ₂_pos).mul (hv₂.of_le (by norm_num))
    let V₁ := embH1C L hL v₁ (hv₁.of_le (by norm_num))
    let V₂ := embH1C L hL v₂ (hv₂.of_le (by norm_num))
    let U₁ := embH1C L hL u₁ hu₁
    let W₂ := embH1C L hL w₂ hw₂
    let W₁ := embH1C L hL w₁ hw₁
    let U₂ := embH1C L hL u₂ hu₂
    let H₁ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) U₁
    let H₂ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) U₂
    ∫ x in boxSetND b3 L,
        (-(∑ k : Fin 3, ((b3GradLog γ₁ k x - b3GradLog γ₂ k x : ℝ) : ℂ) *
            dirDeriv b3 k (fun z => v₁ z * v₂ z) x) +
          ((∑ k : Fin 3, ((b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2) : ℝ) : ℂ) *
            (v₁ x * v₂ x)) =
      h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂ -
        h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2) +
        (weakIsoDtNPairingC hL hc_min hγ₁.continuous hbnd₁ V₁ V₂ -
          weakIsoDtNPairingC hL hc_min hγ₂.continuous hbnd₂ V₁ V₂) := by
  intro hγ₁_pos hγ₂_pos u₁ w₂ w₁ u₂ hu₁ hw₂ hw₁ hu₂ V₁ V₂ U₁ W₂ W₁ U₂ H₁ H₂
  have htrace_diff : ∀ {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ) (hγ_pos : ∀ x, 0 < γ x)
      (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R)
      {v : R3 → ℂ} (hv : ContDiff ℝ 1 v)
      (hu : ContDiff ℝ 1 (fun x => (realCondSqrt γ x)⁻¹ * v x)),
      (embH1C L hL (fun x => (realCondSqrt γ x)⁻¹ * v x) hu).1 - (embH1C L hL v hv).1 ∈
        H10Box3 L hL ∧
      (embH1C L hL (fun x => (realCondSqrt γ x)⁻¹ * v x) hu).2 - (embH1C L hL v hv).2 ∈
        H10Box3 L hL := by
    intro γ hγ hγ_pos hsupp v hv hu
    have hzero : ∀ x : R3, R < ‖x‖ → (realCondSqrt γ x)⁻¹ * v x - v x = 0 := fun x hx => by
      have hnot : x ∉ tsupport (fun z => γ z - 1) := fun h => by
        have hm := hsupp h; rw [Metric.mem_closedBall, dist_zero_right] at hm; linarith
      have h1 : γ x = 1 := by
        have h0 : γ x - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun z => γ z - 1) hnot
        linarith
      simp [realCondSqrt, h1]
    have hre_c1 : ContDiff ℝ 1 (fun x => ((realCondSqrt γ x)⁻¹ * v x).re) :=
      Complex.reCLM.contDiff.comp hu
    have him_c1 : ContDiff ℝ 1 (fun x => ((realCondSqrt γ x)⁻¹ * v x).im) :=
      Complex.imCLM.contDiff.comp hu
    have hvr_c1 : ContDiff ℝ 1 (fun x => (v x).re) := Complex.reCLM.contDiff.comp hv
    have hvi_c1 : ContDiff ℝ 1 (fun x => (v x).im) := Complex.imCLM.contDiff.comp hv
    constructor
    · change embH1 L hL _ hre_c1 - embH1 L hL _ hvr_c1 ∈ H10Box3 L hL
      rw [← embH1_sub hL hre_c1 hvr_c1]
      exact embH1_mem_H10Box3_of_C1_compact_support hL hR hRL (hre_c1.sub hvr_c1) fun x hx => by
        have h := congrArg Complex.re (hzero x hx)
        simpa [Pi.sub_apply] using h
    · change embH1 L hL _ him_c1 - embH1 L hL _ hvi_c1 ∈ H10Box3 L hL
      rw [← embH1_sub hL him_c1 hvi_c1]
      exact embH1_mem_H10Box3_of_C1_compact_support hL hR hRL (him_c1.sub hvi_c1) fun x hx => by
        have h := congrArg Complex.im (hzero x hx)
        simpa [Pi.sub_apply] using h
  obtain ⟨hU1V1_r, hU1V1_i⟩ := htrace_diff hγ₁ hγ₁_pos hsupp₁ (hv₁.of_le (by norm_num)) hu₁
  obtain ⟨hW2V2_r, hW2V2_i⟩ := htrace_diff hγ₁ hγ₁_pos hsupp₁ (hv₂.of_le (by norm_num)) hw₂
  obtain ⟨hW1V1_r, hW1V1_i⟩ := htrace_diff hγ₂ hγ₂_pos hsupp₂ (hv₁.of_le (by norm_num)) hw₁
  obtain ⟨hU2V2_r, hU2V2_i⟩ := htrace_diff hγ₂ hγ₂_pos hsupp₂ (hv₂.of_le (by norm_num)) hu₂
  have hH1_eq : H₁ = weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) V₁ :=
    Prod.ext
      (weakAnisoDirichletLift_congr_trace hL hc_min (continuous_isoMat3 hγ₁.continuous)
        (isAnisoElliptic_isoMat3 hbnd₁) hU1V1_r)
      (weakAnisoDirichletLift_congr_trace hL hc_min (continuous_isoMat3 hγ₁.continuous)
        (isAnisoElliptic_isoMat3 hbnd₁) hU1V1_i)
  have hH2_eq : H₂ = weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) V₂ :=
    Prod.ext
      (weakAnisoDirichletLift_congr_trace hL hc_min (continuous_isoMat3 hγ₂.continuous)
        (isAnisoElliptic_isoMat3 hbnd₂) hU2V2_r)
      (weakAnisoDirichletLift_congr_trace hL hc_min (continuous_isoMat3 hγ₂.continuous)
        (isAnisoElliptic_isoMat3 hbnd₂) hU2V2_i)
  have hsub_zero_1 : ∀ (a : H1Box3 L),
      (∀ φ ∈ H10Box3 L hL, h1AnisoBilin L (isoMat3 γ₁) a φ = 0) →
      ∀ b₁ b₂ : H1Box3 L, b₁ - b₂ ∈ H10Box3 L hL →
        h1AnisoBilin L (isoMat3 γ₁) a b₁ = h1AnisoBilin L (isoMat3 γ₁) a b₂ := by
    intro a ha b₁ b₂ hbm
    have h0 := ha (b₁ - b₂) hbm
    rw [h1AnisoBilin_sub_right hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁)] at h0
    linarith
  have hsub_zero_2 : ∀ (a : H1Box3 L),
      (∀ φ ∈ H10Box3 L hL, h1AnisoBilin L (isoMat3 γ₂) a φ = 0) →
      ∀ b₁ b₂ : H1Box3 L, b₁ - b₂ ∈ H10Box3 L hL →
        h1AnisoBilin L (isoMat3 γ₂) a b₁ = h1AnisoBilin L (isoMat3 γ₂) a b₂ := by
    intro a ha b₁ b₂ hbm
    have h0 := ha (b₁ - b₂) hbm
    rw [h1AnisoBilin_sub_right hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂)] at h0
    linarith
  have hpair1 : weakIsoDtNPairingC hL hc_min hγ₁.continuous hbnd₁ V₁ V₂ =
      h1AnisoBilinC L (isoMat3 γ₁) H₁ W₂ := by
    have hhar1 := weakAnisoDirichletLift_harmonic hL hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) U₁.1
    have hhar2 := weakAnisoDirichletLift_harmonic hL hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) U₁.2
    unfold weakIsoDtNPairingC
    rw [← hH1_eq]
    unfold h1AnisoBilinC
    rw [← hsub_zero_1 H₁.1 hhar1 W₂.1 V₂.1 hW2V2_r,
      ← hsub_zero_1 H₁.2 hhar2 W₂.2 V₂.2 hW2V2_i,
      ← hsub_zero_1 H₁.1 hhar1 W₂.2 V₂.2 hW2V2_i,
      ← hsub_zero_1 H₁.2 hhar2 W₂.1 V₂.1 hW2V2_r]
  have hpair2 : weakIsoDtNPairingC hL hc_min hγ₂.continuous hbnd₂ V₁ V₂ =
      h1AnisoBilinC L (isoMat3 γ₂) W₁ H₂ := by
    rw [weakIsoDtNPairingC_symm hL hc_min hγ₂.continuous hbnd₂ V₁ V₂]
    have hhar1 := weakAnisoDirichletLift_harmonic hL hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) U₂.1
    have hhar2 := weakAnisoDirichletLift_harmonic hL hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) U₂.2
    have hsym := fun a b => h1AnisoBilin_symm (L := L) (A := isoMat3 γ₂)
      (fun x => (isAnisoElliptic_isoMat3 hbnd₂ x).1) a b
    unfold weakIsoDtNPairingC
    rw [← hH2_eq]
    unfold h1AnisoBilinC
    rw [← hsub_zero_2 H₂.1 hhar1 W₁.1 V₁.1 hW1V1_r,
      ← hsub_zero_2 H₂.2 hhar2 W₁.2 V₁.2 hW1V1_i,
      ← hsub_zero_2 H₂.1 hhar1 W₁.2 V₁.2 hW1V1_i,
      ← hsub_zero_2 H₂.2 hhar2 W₁.1 V₁.1 hW1V1_r,
      hsym H₂.1 W₁.1, hsym H₂.2 W₁.2, hsym H₂.1 W₁.2, hsym H₂.2 W₁.1]
    exact congrArg₂ (fun a b : ℝ => (a : ℂ) + Complex.I * (b : ℂ)) rfl (add_comm _ _)
  have hbilin_diff : h1AnisoBilinC L (isoMat3 γ₁) U₁ W₂ - h1AnisoBilinC L (isoMat3 γ₂) W₁ U₂ =
      h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂ -
        h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2) +
        (weakIsoDtNPairingC hL hc_min hγ₁.continuous hbnd₁ V₁ V₂ -
          weakIsoDtNPairingC hL hc_min hγ₂.continuous hbnd₂ V₁ V₂) := by
    have h1 : h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂ =
        h1AnisoBilinC L (isoMat3 γ₁) U₁ W₂ - h1AnisoBilinC L (isoMat3 γ₁) H₁ W₂ := by
      unfold h1AnisoBilinC
      simp only [h1AnisoBilin_sub_left hc_min (continuous_isoMat3 hγ₁.continuous)
        (isAnisoElliptic_isoMat3 hbnd₁)]
      push_cast; ring
    have h2 : h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2) =
        h1AnisoBilinC L (isoMat3 γ₂) W₁ U₂ - h1AnisoBilinC L (isoMat3 γ₂) W₁ H₂ := by
      unfold h1AnisoBilinC
      simp only [h1AnisoBilin_sub_right hc_min (continuous_isoMat3 hγ₂.continuous)
        (isAnisoElliptic_isoMat3 hbnd₂)]
      push_cast; ring
    rw [h1, h2, hpair1, hpair2]; ring
  rw [← hbilin_diff,
    h1AnisoBilinC_embH1C hL (continuous_isoMat3 hγ₁.continuous) hu₁ hw₂,
    h1AnisoBilinC_embH1C hL (continuous_isoMat3 hγ₂.continuous) hw₁ hu₂]
  have hsingle : ∀ {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ) (hγ_pos : ∀ x, 0 < γ x) (x : R3),
      (∑ i : Fin 3, ∑ j : Fin 3,
          anisoRealToC (isoMat3 γ) x i j *
            dirDeriv b3 i (fun z => (realCondSqrt γ z)⁻¹ * v₁ z) x *
            dirDeriv b3 j (fun z => (realCondSqrt γ z)⁻¹ * v₂ z) x) =
        (∑ k : Fin 3, dirDeriv b3 k v₁ x * dirDeriv b3 k v₂ x) -
          (∑ k : Fin 3, (b3GradLog γ k x : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x) +
          ((∑ k : Fin 3, (b3GradLog γ k x) ^ 2 : ℝ) : ℂ) * (v₁ x * v₂ x) := by
    intro γ hγ hγ_pos x
    have hdiag : (∑ i : Fin 3, ∑ j : Fin 3,
        anisoRealToC (isoMat3 γ) x i j *
          dirDeriv b3 i (fun z => (realCondSqrt γ z)⁻¹ * v₁ z) x *
          dirDeriv b3 j (fun z => (realCondSqrt γ z)⁻¹ * v₂ z) x) =
        ∑ k : Fin 3, (γ x : ℂ) *
          dirDeriv b3 k (fun z => (realCondSqrt γ z)⁻¹ * v₁ z) x *
          dirDeriv b3 k (fun z => (realCondSqrt γ z)⁻¹ * v₂ z) x := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single i]
      · simp [anisoRealToC, isoMat3]
      · intro j _ hji; simp [anisoRealToC, isoMat3, hji.symm]
      · intro hi; exact absurd (Finset.mem_univ i) hi
    rw [hdiag]
    have hterm : ∀ k : Fin 3,
        (γ x : ℂ) *
          dirDeriv b3 k (fun z => (realCondSqrt γ z)⁻¹ * v₁ z) x *
          dirDeriv b3 k (fun z => (realCondSqrt γ z)⁻¹ * v₂ z) x =
        dirDeriv b3 k v₁ x * dirDeriv b3 k v₂ x -
          (b3GradLog γ k x : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x +
          ((b3GradLog γ k x) ^ 2 : ℝ) * (v₁ x * v₂ x) := fun k => by
      have hd1 := dirDeriv_mul b3 k
        ((contDiff_inv_realCondSqrt_C1 hγ hγ_pos).differentiable one_ne_zero x)
        ((hv₁.of_le (by norm_num)).differentiable one_ne_zero x)
      have hd2 := dirDeriv_mul b3 k
        ((contDiff_inv_realCondSqrt_C1 hγ hγ_pos).differentiable one_ne_zero x)
        ((hv₂.of_le (by norm_num)).differentiable one_ne_zero x)
      have hdv12 := dirDeriv_mul b3 k
        ((hv₁.of_le (by norm_num)).differentiable one_ne_zero x)
        ((hv₂.of_le (by norm_num)).differentiable one_ne_zero x)
      have hsinv := dirDeriv_inv_realCondSqrt_C1 b3 k hγ hγ_pos x
      have hsq : (γ x : ℂ) * ((realCondSqrt γ x)⁻¹ * (realCondSqrt γ x)⁻¹) = 1 := by
        have hs2 : realCondSqrt γ x * realCondSqrt γ x = (γ x : ℂ) := by
          unfold realCondSqrt
          rw [← Complex.ofReal_mul, Real.mul_self_sqrt (hγ_pos x).le]
        have hne := realCondSqrt_ne_zero hγ_pos x
        rw [← hs2]; field_simp [hne]
      rw [hd1, hd2, hsinv, hdv12]
      dsimp only [b3GradLog]
      rw [Complex.ofReal_pow]
      linear_combination (dirDeriv b3 k v₁ x * dirDeriv b3 k v₂ x -
        ((fderiv ℝ γ x (b3 k) / (2 * γ x) : ℝ) : ℂ) *
          (dirDeriv b3 k v₁ x * v₂ x + v₁ x * dirDeriv b3 k v₂ x) +
        ((fderiv ℝ γ x (b3 k) / (2 * γ x) : ℝ) : ℂ) ^ 2 * (v₁ x * v₂ x)) * hsq
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Complex.ofReal_sum, Finset.sum_mul]
  have hi_1 : IntegrableOn (fun x => ∑ i : Fin 3, ∑ j : Fin 3,
      anisoRealToC (isoMat3 γ₁) x i j * dirDeriv b3 i u₁ x * dirDeriv b3 j w₂ x)
      (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L (continuous_finsetSum _ fun i _ =>
      continuous_finsetSum _ fun j _ =>
        ((Complex.continuous_ofReal.comp (continuous_isoMat3 hγ₁.continuous i j)).mul
          ((ContinuousLinearMap.apply ℝ ℂ (b3 i)).continuous.comp
            (hu₁.continuous_fderiv one_ne_zero))).mul
          ((ContinuousLinearMap.apply ℝ ℂ (b3 j)).continuous.comp
            (hw₂.continuous_fderiv one_ne_zero)))
  have hi_2 : IntegrableOn (fun x => ∑ i : Fin 3, ∑ j : Fin 3,
      anisoRealToC (isoMat3 γ₂) x i j * dirDeriv b3 i w₁ x * dirDeriv b3 j u₂ x)
      (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L (continuous_finsetSum _ fun i _ =>
      continuous_finsetSum _ fun j _ =>
        ((Complex.continuous_ofReal.comp (continuous_isoMat3 hγ₂.continuous i j)).mul
          ((ContinuousLinearMap.apply ℝ ℂ (b3 i)).continuous.comp
            (hw₁.continuous_fderiv one_ne_zero))).mul
          ((ContinuousLinearMap.apply ℝ ℂ (b3 j)).continuous.comp
            (hu₂.continuous_fderiv one_ne_zero)))
  rw [← integral_sub hi_1 hi_2]
  refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
  rw [hsingle hγ₁ hγ₁_pos x, hsingle hγ₂ hγ₂_pos x]
  simp only [Complex.ofReal_sum, Complex.ofReal_sub, Finset.sum_sub_distrib]
  have hda : (∑ k : Fin 3, ((b3GradLog γ₁ k x : ℂ) - (b3GradLog γ₂ k x : ℂ)) *
        dirDeriv b3 k (fun z => v₁ z * v₂ z) x) =
      (∑ k : Fin 3, (b3GradLog γ₁ k x : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x) -
        ∑ k : Fin 3, (b3GradLog γ₂ k x : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [hda]; ring

/-- **Explicit DtN Mismatch Bound for Mollifications of Equal-DtN Lipschitz Conductivities:**
from `HasEqualWeakH1MeasurableAnisoDtN` on two raw `K`-Lipschitz conductivities `(γ₁, γ₂)`,
combines `AH64` (`abs_weakAnisoDtNPairingMeas_sub_le_Linf` and
`weakAnisoDtNPairingMeas_eq_continuous`)
to bound `‖weakIsoDtNPairingC γ_{1,ε} V₁ V₂ - weakIsoDtNPairingC γ_{2,ε} V₁ V₂‖` linearly in `ε`! -/
theorem norm_weakIsoDtNPairingC_mollify_sub_le {L c_min C_max K ε : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) (hK : 0 ≤ K) (hε : 0 < ε)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hdtn : HasEqualWeakH1MeasurableAnisoDtN hL hc_min
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)))
    {v₁ v₂ : R3 → ℂ} (hv₁ : ContDiff ℝ 2 v₁) (hv₂ : ContDiff ℝ 2 v₂) :
    have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
    have hm₁_c : Continuous (mollify3D ε γ₁) :=
      (contDiff_mollify3D_two hε hCmax.le hγ₁_cont.aestronglyMeasurable
        (fun z => abs_le.mpr ⟨by linarith [(hbnd₁ z).1], (hbnd₁ z).2⟩)).1.continuous
    have hm₂_c : Continuous (mollify3D ε γ₂) :=
      (contDiff_mollify3D_two hε hCmax.le hγ₂_cont.aestronglyMeasurable
        (fun z => abs_le.mpr ⟨by linarith [(hbnd₂ z).1], (hbnd₂ z).2⟩)).1.continuous
    have hm₁_b : ∀ x, c_min ≤ mollify3D ε γ₁ x ∧ mollify3D ε γ₁ x ≤ C_max :=
      mollify3D_bounds hε hγ₁_cont.aestronglyMeasurable hbnd₁
    have hm₂_b : ∀ x, c_min ≤ mollify3D ε γ₂ x ∧ mollify3D ε γ₂ x ≤ C_max :=
      mollify3D_bounds hε hγ₂_cont.aestronglyMeasurable hbnd₂
    let V₁ := embH1C L hL v₁ (hv₁.of_le (by norm_num))
    let V₂ := embH1C L hL v₂ (hv₂.of_le (by norm_num))
    ‖weakIsoDtNPairingC hL hc_min hm₁_c hm₁_b V₁ V₂ -
        weakIsoDtNPairingC hL hc_min hm₂_c hm₂_b V₁ V₂‖ ≤
      24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) *
        Real.sqrt (h1GradNormSqC L V₁) * Real.sqrt (h1GradNormSqC L V₂) := by
  intro hCmax hm₁_c hm₂_c hm₁_b hm₂_b V₁ V₂
  set δ : ℝ := K * Real.sqrt 3 * ε
  have hδ_nn : 0 ≤ δ := by dsimp only [δ]; positivity
  -- Real pairing perturbation bound for a single mollification γ_ε vs γ
  have hsingle : ∀ {γ : R3 → ℝ} (hγ_c : Continuous γ) (hb : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
      (hlip : ∀ x y, |γ x - γ y| ≤ K * ‖x - y‖)
      (hm_c : Continuous (mollify3D ε γ))
      (hm_b : ∀ x, c_min ≤ mollify3D ε γ x ∧ mollify3D ε γ x ≤ C_max)
      (a b : H1Box3 L),
      |weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm_c) (isAnisoElliptic_isoMat3 hm_b) a b -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ_c) (isAnisoElliptic_isoMat3 hb) a b| ≤
        3 * δ * (C_max / c_min) * ‖h1GradLp L a‖ * ‖h1GradLp L b‖ := by
    intro γ hγ_c hb hlip hm_c hm_b a b
    rw [← weakAnisoDtNPairingMeas_eq_continuous hL hc_min (continuous_isoMat3 hm_c)
        (isAnisoElliptic_isoMat3 hm_b) a b,
      ← weakAnisoDtNPairingMeas_eq_continuous hL hc_min (continuous_isoMat3 hγ_c)
        (isAnisoElliptic_isoMat3 hb) a b]
    refine abs_weakAnisoDtNPairingMeas_sub_le_Linf hL hc_min hδ_nn
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hm_c)
        (isAnisoElliptic_isoMat3 hm_b))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ_c)
        (isAnisoElliptic_isoMat3 hb))
      (Eventually.of_forall fun x i j => ?_) a b
    by_cases hij : i = j
    · subst hij
      simp only [isoMat3, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one]
      have hhol : ∀ u v : R3, |γ u - γ v| ≤ K * ‖u - v‖ ^ (1 : ℝ) := fun u v => by
        simpa using hlip u v
      have hm := abs_mollify3D_sub_le_holder hε zero_lt_one hK hγ_c.aestronglyMeasurable hhol x
      rw [Real.rpow_one] at hm
      exact hm.trans_eq (by dsimp only [δ]; ring)
    · simp only [isoMat3, Matrix.smul_apply, Matrix.one_apply_ne hij, smul_eq_mul, mul_zero,
        sub_self, abs_zero]
      exact hδ_nn
  -- Equality of real pairings of γ₁ and γ₂ on the four C² real/imag parts of (v₁, v₂)
  have hreal_eq : ∀ {f g : R3 → ℝ} (hf : ContDiff ℝ 2 f) (hg : ContDiff ℝ 2 g),
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁)
        (embH1 L hL f (hf.of_le (by norm_num))) (embH1 L hL g (hg.of_le (by norm_num))) =
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)
        (embH1 L hL f (hf.of_le (by norm_num))) (embH1 L hL g (hg.of_le (by norm_num))) := by
    intro f g hf hg
    rw [← weakAnisoDtNPairingMeas_eq_continuous hL hc_min (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁),
      ← weakAnisoDtNPairingMeas_eq_continuous hL hc_min (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)]
    exact hdtn f g hf hg
  have hgap : ∀ {f g : R3 → ℝ} (hf : ContDiff ℝ 2 f) (hg : ContDiff ℝ 2 g),
      let a := embH1 L hL f (hf.of_le (by norm_num))
      let b := embH1 L hL g (hg.of_le (by norm_num))
      |weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
          (isAnisoElliptic_isoMat3 hm₁_b) a b -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) a b| ≤
        6 * δ * (C_max / c_min) * ‖h1GradLp L a‖ * ‖h1GradLp L b‖ := by
    intro f g hf hg a b
    have h1 := hsingle hγ₁_cont hbnd₁ hlip₁ hm₁_c hm₁_b a b
    have h2 := hsingle hγ₂_cont hbnd₂ hlip₂ hm₂_c hm₂_b a b
    have heq := hreal_eq hf hg
    have hsplit : weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
        (isAnisoElliptic_isoMat3 hm₁_b) a b -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) a b =
      (weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
          (isAnisoElliptic_isoMat3 hm₁_b) a b -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₁_cont)
          (isAnisoElliptic_isoMat3 hbnd₁) a b) -
      (weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) a b -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₂_cont)
          (isAnisoElliptic_isoMat3 hbnd₂) a b) := by
      dsimp only [a, b] at heq ⊢; linarith only [heq]
    rw [hsplit]
    calc _ ≤ |weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
              (isAnisoElliptic_isoMat3 hm₁_b) a b -
            weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₁_cont)
              (isAnisoElliptic_isoMat3 hbnd₁) a b| +
          |weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
              (isAnisoElliptic_isoMat3 hm₂_b) a b -
            weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hγ₂_cont)
              (isAnisoElliptic_isoMat3 hbnd₂) a b| := abs_sub _ _
      _ ≤ 3 * δ * (C_max / c_min) * ‖h1GradLp L a‖ * ‖h1GradLp L b‖ +
          3 * δ * (C_max / c_min) * ‖h1GradLp L a‖ * ‖h1GradLp L b‖ := add_le_add h1 h2
      _ = 6 * δ * (C_max / c_min) * ‖h1GradLp L a‖ * ‖h1GradLp L b‖ := by ring
  have hv1r : ContDiff ℝ 2 (fun x => (v₁ x).re) := Complex.reCLM.contDiff.comp hv₁
  have hv1i : ContDiff ℝ 2 (fun x => (v₁ x).im) := Complex.imCLM.contDiff.comp hv₁
  have hv2r : ContDiff ℝ 2 (fun x => (v₂ x).re) := Complex.reCLM.contDiff.comp hv₂
  have hv2i : ContDiff ℝ 2 (fun x => (v₂ x).im) := Complex.imCLM.contDiff.comp hv₂
  have hnorm_le : ∀ (V : H1Box3C L),
      ‖h1GradLp L V.1‖ ≤ Real.sqrt (h1GradNormSqC L V) ∧
      ‖h1GradLp L V.2‖ ≤ Real.sqrt (h1GradNormSqC L V) := fun V => by
    constructor
    · calc ‖h1GradLp L V.1‖ = Real.sqrt (‖h1GradLp L V.1‖ ^ 2) :=
            (Real.sqrt_sq (norm_nonneg _)).symm
        _ ≤ Real.sqrt (h1GradNormSqC L V) := Real.sqrt_le_sqrt (by
            unfold h1GradNormSqC h1GradNormSq; linarith [sq_nonneg ‖h1GradLp L V.2‖])
    · calc ‖h1GradLp L V.2‖ = Real.sqrt (‖h1GradLp L V.2‖ ^ 2) :=
            (Real.sqrt_sq (norm_nonneg _)).symm
        _ ≤ Real.sqrt (h1GradNormSqC L V) := Real.sqrt_le_sqrt (by
            unfold h1GradNormSqC h1GradNormSq; linarith [sq_nonneg ‖h1GradLp L V.1‖])
  have h1r := (hnorm_le V₁).1
  have h1i := (hnorm_le V₁).2
  have h2r := (hnorm_le V₂).1
  have h2i := (hnorm_le V₂).2
  have hterm : ∀ {f g : R3 → ℝ} (hf : ContDiff ℝ 2 f) (hg : ContDiff ℝ 2 g),
      ‖h1GradLp L (embH1 L hL f (hf.of_le (by norm_num)))‖ ≤ Real.sqrt (h1GradNormSqC L V₁) →
      ‖h1GradLp L (embH1 L hL g (hg.of_le (by norm_num)))‖ ≤ Real.sqrt (h1GradNormSqC L V₂) →
      |weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c) (isAnisoElliptic_isoMat3 hm₁_b)
          (embH1 L hL f (hf.of_le (by norm_num))) (embH1 L hL g (hg.of_le (by norm_num))) -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c) (isAnisoElliptic_isoMat3 hm₂_b)
          (embH1 L hL f (hf.of_le (by norm_num))) (embH1 L hL g (hg.of_le (by norm_num)))| ≤
        6 * δ * (C_max / c_min) *
          Real.sqrt (h1GradNormSqC L V₁) * Real.sqrt (h1GradNormSqC L V₂) := by
    intro f g hf hg ha hb
    refine (hgap hf hg).trans ?_
    have hcoeff : 0 ≤ 6 * δ * (C_max / c_min) := by positivity
    exact mul_le_mul (mul_le_mul_of_nonneg_left ha hcoeff) hb (norm_nonneg _) (by positivity)
  have hrr := hterm hv1r hv2r h1r h2r
  have hii := hterm hv1i hv2i h1i h2i
  have hri := hterm hv1r hv2i h1r h2i
  have hir := hterm hv1i hv2r h1i h2r
  -- Expand complex DtN pairing difference into 4 real pairing differences
  unfold weakIsoDtNPairingC h1AnisoBilinC weakAnisoDirichletLiftC
  change ‖((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
      (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.1 -
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
        (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.2 : ℝ) : ℂ) +
      Complex.I * ((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
        (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.2 +
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
        (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.1 : ℝ) : ℂ) -
    (((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
      (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.1 -
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
        (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.2 : ℝ) : ℂ) +
      Complex.I * ((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
        (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.2 +
      weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
        (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.1 : ℝ) : ℂ))‖ ≤ _
  set a11 := weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
    (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.1 -
    weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
      (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.1
  set a22 := weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
    (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.2 -
    weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
      (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.2
  set a12 := weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
    (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.2 -
    weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
      (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.2
  set a21 := weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
    (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.1 -
    weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
      (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.1
  have hrearr :
      ((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
        (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.1 -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
          (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.2 : ℝ) : ℂ) +
        Complex.I * ((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
          (isAnisoElliptic_isoMat3 hm₁_b) V₁.1 V₂.2 +
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₁_c)
          (isAnisoElliptic_isoMat3 hm₁_b) V₁.2 V₂.1 : ℝ) : ℂ) -
      (((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
        (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.1 -
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.2 : ℝ) : ℂ) +
        Complex.I * ((weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) V₁.1 V₂.2 +
        weakAnisoDtNPairing hL hc_min (continuous_isoMat3 hm₂_c)
          (isAnisoElliptic_isoMat3 hm₂_b) V₁.2 V₂.1 : ℝ) : ℂ)) =
      ((a11 : ℂ) - (a22 : ℂ)) + Complex.I * ((a12 : ℂ) + (a21 : ℂ)) := by
    dsimp only [a11, a22, a12, a21]; push_cast; ring
  rw [hrearr]
  have htri : ‖((a11 : ℂ) - (a22 : ℂ)) + Complex.I * ((a12 : ℂ) + (a21 : ℂ))‖ ≤
      |a11| + |a22| + |a12| + |a21| := by
    calc _ ≤ ‖(a11 : ℂ) - (a22 : ℂ)‖ + ‖Complex.I * ((a12 : ℂ) + (a21 : ℂ))‖ := norm_add_le _ _
      _ ≤ (‖(a11 : ℂ)‖ + ‖(a22 : ℂ)‖) + (‖(a12 : ℂ)‖ + ‖(a21 : ℂ)‖) := by
          refine add_le_add (norm_sub_le _ _) ?_
          rw [norm_mul, Complex.norm_I, one_mul]; exact norm_add_le _ _
      _ = |a11| + |a22| + |a12| + |a21| := by
          simp only [Complex.norm_real, Real.norm_eq_abs]; ring
  change |a11| ≤ _ at hrr
  change |a22| ≤ _ at hii
  change |a12| ≤ _ at hri
  change |a21| ≤ _ at hir
  linarith only [htri, hrr, hii, hri, hir]

/-- `H¹`-seminorm bound for the bare `τ`-shifted CGO wave `v = tauFinWave3D` (applying
`tau_fin_wave_h1_grad_bound_3D` to `γ ≡ 1`). -/
private lemma tau_fin_wave_h1_grad_bound_unit_3D (ξ : R3) {L s B_w : ℝ} (hL : 0 < L)
    (hs : 0 < s) (hBw : 0 ≤ B_w) (hs_xi : ‖ξ‖ ≤ s) (hs_L : Real.pi / (8 * L) ≤ s)
    (θ : ℝ) {σ : ℝ} (hσ : σ ^ 2 = 1) {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {F : Finset (Fin 3 → ℤ)} {c : (Fin 3 → ℤ) → ℂ}
    (hc_w : ∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 ≤ B_w ^ 2) :
    let v := tauFinWave3D ξ s θ σ L τ F c
    let β := cgoBetaND ξ s
    let ρ_sq := (2 * L / (Real.pi * β)) * B_w ^ 2
    let G_sq := (32 * L * β / Real.pi) * B_w ^ 2
    h1GradNormSqC L (embH1C L hL v ((contDiff_tauFinWave3D ξ s θ σ L τ F c).of_le (by norm_num))) ≤
      (2 * (2 * (2 * L) ^ 3 * (12 * β ^ 2 * (1 + ρ_sq) + G_sq))) *
        Real.exp (Real.sqrt 3 * L * β) := by
  intro v β ρ_sq G_sq
  have h1 := tau_fin_wave_h1_grad_bound_3D ξ hL hs zero_lt_one le_rfl hBw hs_xi hs_L θ hσ hτ
    (γ := fun _ => (1 : ℝ)) (C_max := 1) contDiff_const (fun _ => ⟨le_rfl, le_rfl⟩)
    (fun x _ j => by simp) hc_w
  dsimp only at h1
  have hu_eq : (fun x => (realCondSqrt (fun _ => (1 : ℝ)) x)⁻¹ * v x) = v := funext fun x => by
    simp [realCondSqrt]
  have hemb_congr : ∀ {f g : R3 → ℂ} (hf : ContDiff ℝ 1 f) (hg : ContDiff ℝ 1 g),
      f = g → embH1C L hL f hf = embH1C L hL g hg := by
    rintro f _ hf hg rfl; rfl
  rw [hemb_congr _ ((contDiff_tauFinWave3D ξ s θ σ L τ F c).of_le (by norm_num)) hu_eq] at h1
  exact h1.trans_eq (by dsimp only [β, ρ_sq, G_sq]; ring)

/-- Algebraic decomposition of the `C¹` Alessandrini integral into
`distLiouvilleFourier3D L γ₁ ζ₀ - distLiouvilleFourier3D L γ₂ ζ₀` plus `I_A, I_B1, I_B2, I_C`. -/
private lemma distLiouvilleFourier3D_sub_decomp_3D_sl {L s : ℝ} (ζ₀ : R3) (θ : ℝ) (τ : Fin 3 → ℝ)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁ : ContDiff ℝ 1 γ₁) (hγ₂ : ContDiff ℝ 1 γ₂)
    (hγ₁_pos : ∀ x, 0 < γ₁ x) (hγ₂_pos : ∀ x, 0 < γ₂ x)
    (F₁ F₂ : Finset (Fin 3 → ℤ)) (c₁ c₂ : (Fin 3 → ℤ) → ℂ) :
    let ξ := (2 * Real.pi) • ζ₀
    let b := rotFrame3D ξ θ
    let ψ₁ := tauFinRem3D b L τ F₁ c₁
    let ψ₂ := tauFinRem3D b L τ F₂ c₂
    let v₁ := tauFinWave3D ξ s θ 1 L τ F₁ c₁
    let v₂ := tauFinWave3D ξ s θ (-1) L τ F₂ c₂
    let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
    let da : Fin 3 → R3 → ℝ := fun k x => b3GradLog γ₁ k x - b3GradLog γ₂ k x
    let dq : R3 → ℝ := fun x => ∑ k : Fin 3, ((b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2)
    (∫ x in boxSetND b3 L,
        (-(∑ k : Fin 3, ((da k x : ℝ) : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x) +
          (dq x : ℂ) * (v₁ x * v₂ x))) =
      (distLiouvilleFourier3D L γ₁ ζ₀ - distLiouvilleFourier3D L γ₂ ζ₀) +
      (∫ x in boxSetND b3 L,
        ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
          E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)) -
      (∑ k : Fin 3, ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x) -
      (∑ k : Fin 3, ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x) -
      (∫ x in boxSetND b3 L,
        ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)) := by
  intro ξ b ψ₁ ψ₂ v₁ v₂ E da dq
  let M_E : R3 →L[ℝ] ℂ := (-2 * Real.pi * Complex.I) • (Complex.ofRealCLM.comp (innerSL ℝ ζ₀))
  have hE_M : E = fun x => Complex.exp (M_E x) := funext fun x => by
    dsimp only [E, M_E]
    simp only [smul_apply, ContinuousLinearMap.comp_apply, Complex.ofRealCLM_apply,
      innerSL_apply_apply, smul_eq_mul, real_inner_comm ζ₀ x]
  have hE_c1 : ContDiff ℝ 1 E := by rw [hE_M]; exact Complex.contDiff_exp.comp M_E.contDiff
  have hdE : ∀ (k : Fin 3) (x : R3),
      dirDeriv b3 k E x = (-2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * E x := fun k x => by
    have hfd : HasFDerivAt (fun y => Complex.exp (M_E y)) (Complex.exp (M_E x) • M_E) x := by
      have h1 := (Complex.hasDerivAt_exp (M_E x)).hasFDerivAt.restrictScalars ℝ
      exact (h1.comp x M_E.hasFDerivAt).congr_fderiv
        (ContinuousLinearMap.ext fun v => by simp [mul_comm])
    unfold dirDeriv
    rw [hE_M, hfd.fderiv, smul_apply, smul_eq_mul]
    dsimp only [M_E]
    simp only [smul_apply, ContinuousLinearMap.comp_apply, Complex.ofRealCLM_apply,
      innerSL_apply_apply, smul_eq_mul, real_inner_comm ζ₀ (b3 k)]
    ring
  have hv12_eq : (fun x => v₁ x * v₂ x) =
      fun x => E x * (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) := funext fun x => by
    dsimp only [v₁, v₂, tauFinWave3D]
    have hph : cgoPlaneWaveND (rotCgoVec3D ξ s θ 1) x *
        cgoPlaneWaveND (rotCgoVec3D ξ s θ (-1)) x = E x := by
      rw [cgoPlaneWaveND_rotCgoVec3D_mul]
      dsimp only [E, ξ]; congr 1
      rw [real_inner_smul_left, real_inner_comm ζ₀ x]; push_cast; ring
    calc cgoPlaneWaveND (rotCgoVec3D ξ s θ 1) x * (1 + ψ₁ x) *
          (cgoPlaneWaveND (rotCgoVec3D ξ s θ (-1)) x * (1 + ψ₂ x))
        = (cgoPlaneWaveND (rotCgoVec3D ξ s θ 1) x *
            cgoPlaneWaveND (rotCgoVec3D ξ s θ (-1)) x) * ((1 + ψ₁ x) * (1 + ψ₂ x)) := by ring
      _ = E x * (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) := by rw [hph]; ring
  have hda_c : ∀ k, Continuous (da k) := fun k =>
    (continuous_b3GradLog hγ₁ hγ₁_pos k).sub (continuous_b3GradLog hγ₂ hγ₂_pos k)
  have hdq_c : Continuous dq := continuous_finsetSum _ fun k _ =>
    ((continuous_b3GradLog hγ₁ hγ₁_pos k).pow 2).sub ((continuous_b3GradLog hγ₂ hγ₂_pos k).pow 2)
  have hψ₁_c : Continuous ψ₁ := (contDiff_tauFinRem3D b L τ F₁ c₁).continuous
  have hψ₂_c : Continuous ψ₂ := (contDiff_tauFinRem3D b L τ F₂ c₂).continuous
  have hdψ₁_c : ∀ k, Continuous (dirDeriv b3 k ψ₁) := fun k =>
    (ContinuousLinearMap.apply ℝ ℂ (b3 k)).continuous.comp
      (((contDiff_tauFinRem3D b L τ F₁ c₁).of_le (by simp)).continuous_fderiv one_ne_zero)
  have hdψ₂_c : ∀ k, Continuous (dirDeriv b3 k ψ₂) := fun k =>
    (ContinuousLinearMap.apply ℝ ℂ (b3 k)).continuous.comp
      (((contDiff_tauFinRem3D b L τ F₂ c₂).of_le (by simp)).continuous_fderiv one_ne_zero)
  have hI_dist_eq : distLiouvilleFourier3D L γ₁ ζ₀ - distLiouvilleFourier3D L γ₂ ζ₀ =
      ∫ x in boxSetND b3 L,
        ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
          E x := by
    have h1 : ∀ {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ) (hγ_pos : ∀ x, 0 < γ x),
        distLiouvilleFourier3D L γ ζ₀ =
          ∫ x in boxSetND b3 L,
            ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
                (b3GradLog γ k x : ℂ)) +
              ((∑ k : Fin 3, (b3GradLog γ k x) ^ 2 : ℝ) : ℂ)) * E x := fun {γ} hγ hγ_pos => by
      unfold distLiouvilleFourier3D
      have hterm : ∀ k : Fin 3,
          (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
            ∫ x in boxSetND b3 L, ((fderiv ℝ γ x (b3 k) / (2 * γ x) : ℝ) : ℂ) * E x =
          ∫ x in boxSetND b3 L,
            ((2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ k x : ℂ)) * E x :=
          fun k => by
        rw [← integral_const_mul]
        refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
        unfold b3GradLog; ring
      have hi_k : ∀ k : Fin 3, IntegrableOn (fun x =>
          ((2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ k x : ℂ)) * E x)
          (boxSetND b3 L) volume := fun k =>
        integrableOn_boxSetND_of_continuous b3 L
          ((continuous_const.mul (Complex.continuous_ofReal.comp
            (continuous_b3GradLog hγ hγ_pos k))).mul hE_c1.continuous)
      have hi_q : IntegrableOn (fun x =>
          ((∑ k : Fin 3, (b3GradLog γ k x) ^ 2 : ℝ) : ℂ) * E x) (boxSetND b3 L) volume :=
        integrableOn_boxSetND_of_continuous b3 L
          ((Complex.continuous_ofReal.comp (continuous_finsetSum _ fun k _ =>
            (continuous_b3GradLog hγ hγ_pos k).pow 2)).mul hE_c1.continuous)
      have hsum : (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((fderiv ℝ γ x (b3 k) / (2 * γ x) : ℝ) : ℂ) * E x) =
          ∫ x in boxSetND b3 L, ∑ k : Fin 3,
            ((2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ k x : ℂ)) * E x := by
        rw [Finset.sum_congr rfl fun k _ => hterm k, ← integral_finsetSum _ fun k _ => hi_k k]
      change (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((fderiv ℝ γ x (b3 k) / (2 * γ x) : ℝ) : ℂ) * E x) +
          ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (b3GradLog γ k x) ^ 2 : ℝ) : ℂ) * E x = _
      rw [hsum, ← integral_add (integrable_finsetSum _ fun k _ => hi_k k) hi_q]
      refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
      rw [← Finset.sum_mul, add_mul]
    have hi1 : IntegrableOn (fun x =>
        ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ₁ k x : ℂ)) +
          ((∑ k : Fin 3, (b3GradLog γ₁ k x) ^ 2 : ℝ) : ℂ)) * E x) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_of_continuous b3 L
        (((continuous_finsetSum _ fun k _ => continuous_const.mul
          (Complex.continuous_ofReal.comp (continuous_b3GradLog hγ₁ hγ₁_pos k))).add
          (Complex.continuous_ofReal.comp (continuous_finsetSum _ fun k _ =>
            (continuous_b3GradLog hγ₁ hγ₁_pos k).pow 2))).mul hE_c1.continuous)
    have hi2 : IntegrableOn (fun x =>
        ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ₂ k x : ℂ)) +
          ((∑ k : Fin 3, (b3GradLog γ₂ k x) ^ 2 : ℝ) : ℂ)) * E x) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_of_continuous b3 L
        (((continuous_finsetSum _ fun k _ => continuous_const.mul
          (Complex.continuous_ofReal.comp (continuous_b3GradLog hγ₂ hγ₂_pos k))).add
          (Complex.continuous_ofReal.comp (continuous_finsetSum _ fun k _ =>
            (continuous_b3GradLog hγ₂ hγ₂_pos k).pow 2))).mul hE_c1.continuous)
    rw [h1 hγ₁ hγ₁_pos, h1 hγ₂ hγ₂_pos, ← integral_sub hi1 hi2]
    refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
    dsimp only [da, dq]
    simp only [Complex.ofReal_sum, Complex.ofReal_sub, Finset.sum_sub_distrib]
    have hs : (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
          ((b3GradLog γ₁ k x : ℂ) - (b3GradLog γ₂ k x : ℂ))) =
        (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ₁ k x : ℂ)) -
        (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (b3GradLog γ₂ k x : ℂ)) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    rw [hs]; ring
  have hpt : ∀ x : R3,
      (-(∑ k : Fin 3, ((da k x : ℝ) : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x) +
        (dq x : ℂ) * (v₁ x * v₂ x)) =
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x +
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) -
      (∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x) -
      (∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x) -
      (∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
        (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)) := fun x => by
    have hdv : ∀ k : Fin 3, dirDeriv b3 k (fun z => v₁ z * v₂ z) x =
        (-2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * E x *
          (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) +
        E x * (dirDeriv b3 k ψ₁ x + dirDeriv b3 k ψ₂ x +
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)) := fun k => by
      rw [hv12_eq]
      have h1 : DifferentiableAt ℝ E x := hE_c1.differentiable one_ne_zero x
      have h2 : DifferentiableAt ℝ ψ₁ x := (contDiff_tauFinRem3D b L τ F₁ c₁).differentiable
        (by simp) x
      have h3 : DifferentiableAt ℝ ψ₂ x := (contDiff_tauFinRem3D b L τ F₂ c₂).differentiable
        (by simp) x
      have hd1 : DifferentiableAt ℝ (fun z => 1 + ψ₁ z) x :=
        (differentiableAt_const (1 : ℂ)).add h2
      have hd2 : DifferentiableAt ℝ (fun z => 1 + ψ₁ z + ψ₂ z) x := hd1.add h3
      have hd3 : DifferentiableAt ℝ (fun z => ψ₁ z * ψ₂ z) x := h2.mul h3
      have hsum_d : DifferentiableAt ℝ (fun z => 1 + ψ₁ z + ψ₂ z + ψ₁ z * ψ₂ z) x := hd2.add hd3
      rw [dirDeriv_mul b3 k h1 hsum_d, hdE k x]
      have hd_inner : dirDeriv b3 k (fun z => 1 + ψ₁ z + ψ₂ z + ψ₁ z * ψ₂ z) x =
          dirDeriv b3 k ψ₁ x + dirDeriv b3 k ψ₂ x +
            (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x) := by
        rw [dirDeriv_add b3 k hd2 hd3, dirDeriv_add b3 k hd1 h3,
          dirDeriv_add b3 k (differentiableAt_const (1 : ℂ)) h2,
          show dirDeriv b3 k (fun _ : R3 => (1 : ℂ)) x = 0 by
            unfold dirDeriv; rw [fderiv_const_apply]; rfl,
          zero_add, dirDeriv_mul b3 k h2 h3]
      rw [hd_inner]
    have hvx : v₁ x * v₂ x = E x * (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) := congrFun hv12_eq x
    rw [hvx]
    simp_rw [hdv]
    have hsplit : (∑ k : Fin 3, (da k x : ℂ) *
          ((-2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * E x *
            (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) +
          E x * (dirDeriv b3 k ψ₁ x + dirDeriv b3 k ψ₂ x +
            (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)))) =
        -(∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) *
          E x * (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) +
        (∑ k : Fin 3, (da k x : ℂ) * E x * dirDeriv b3 k ψ₁ x) +
        (∑ k : Fin 3, (da k x : ℂ) * E x * dirDeriv b3 k ψ₂ x) +
        (∑ k : Fin 3, (da k x : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)) := by
      have ht : ∀ k : Fin 3, (da k x : ℂ) *
          ((-2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * E x *
            (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) +
          E x * (dirDeriv b3 k ψ₁ x + dirDeriv b3 k ψ₂ x +
            (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x))) =
        ((-(2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) *
          E x * (1 + ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) +
        (da k x : ℂ) * E x * dirDeriv b3 k ψ₁ x) +
        (da k x : ℂ) * E x * dirDeriv b3 k ψ₂ x +
        (da k x : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x) := fun k => by ring
      rw [Finset.sum_congr rfl fun k _ => ht k, Finset.sum_add_distrib, Finset.sum_add_distrib,
        Finset.sum_add_distrib]
      congr 3
      rw [← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_neg_distrib]
      congr 2; exact Finset.sum_congr rfl fun k _ => by ring
    rw [hsplit]; ring
  have hi_dist : IntegrableOn (fun x =>
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L
      (((continuous_finsetSum _ fun k _ => continuous_const.mul
        (Complex.continuous_ofReal.comp (hda_c k))).add
        (Complex.continuous_ofReal.comp hdq_c)).mul hE_c1.continuous)
  have hi_A : IntegrableOn (fun x =>
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L
      ((((continuous_finsetSum _ fun k _ => continuous_const.mul
        (Complex.continuous_ofReal.comp (hda_c k))).add
        (Complex.continuous_ofReal.comp hdq_c)).mul hE_c1.continuous).mul
        ((hψ₁_c.add hψ₂_c).add (hψ₁_c.mul hψ₂_c)))
  have hi_B1k : ∀ k : Fin 3, IntegrableOn (fun x =>
      ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x) (boxSetND b3 L) volume := fun k =>
    integrableOn_boxSetND_of_continuous b3 L
      (((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c1.continuous).mul (hdψ₁_c k))
  have hi_B2k : ∀ k : Fin 3, IntegrableOn (fun x =>
      ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x) (boxSetND b3 L) volume := fun k =>
    integrableOn_boxSetND_of_continuous b3 L
      (((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c1.continuous).mul (hdψ₂_c k))
  have hi_B1 : IntegrableOn (fun x =>
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x) (boxSetND b3 L) volume :=
    integrable_finsetSum _ fun k _ => hi_B1k k
  have hi_B2 : IntegrableOn (fun x =>
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x) (boxSetND b3 L) volume :=
    integrable_finsetSum _ fun k _ => hi_B2k k
  have hi_C : IntegrableOn (fun x =>
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
        (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L (continuous_finsetSum _ fun k _ =>
      ((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c1.continuous).mul
        (((hdψ₁_c k).mul hψ₂_c).add (hψ₁_c.mul (hdψ₂_c k))))
  have hi_dA : IntegrableOn (fun x =>
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x +
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)) (boxSetND b3 L) volume := hi_dist.add hi_A
  have hi_dAB1 : IntegrableOn (fun x =>
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x +
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) -
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x)
      (boxSetND b3 L) volume := hi_dA.sub hi_B1
  have hi_dAB12 : IntegrableOn (fun x =>
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x +
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
        E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x) -
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x -
      ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x)
      (boxSetND b3 L) volume := hi_dAB1.sub hi_B2
  rw [setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => hpt x,
    integral_sub hi_dAB12 hi_C, integral_sub hi_dAB1 hi_B2, integral_sub hi_dA hi_B1,
    integral_add hi_dist hi_A, ← hI_dist_eq,
    integral_finsetSum _ fun k _ => hi_B1k k, integral_finsetSum _ fun k _ => hi_B2k k]

/-- Linear gradient pairing bound for Term B (`‖∑_k ∫ da_k E ∂_k ψ‖ ≤ 9 (2 L)³ M_g B_w`). -/
private lemma distLiouvilleFourier3D_termB_bound_3D_sl {R L s M_g B_w : ℝ} (hL : 0 < L)
    (hRL : 2 * R < L) (hs : 0 < s) (hMg : 0 ≤ M_g) (hBw : 0 ≤ B_w) (ζ₀ : R3) (θ : ℝ)
    {σ : ℝ} (hσ : σ ^ 2 = 1) {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁ : ContDiff ℝ 1 γ₁) (hγ₂ : ContDiff ℝ 1 γ₂)
    (hγ₁_pos : ∀ x, 0 < γ₁ x) (hγ₂_pos : ∀ x, 0 < γ₂ x)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    {F : Finset (Fin 3 → ℤ)} {c : (Fin 3 → ℤ) → ℂ}
    (hcw : ∑ n ∈ F, (htWeight3D ((2 * Real.pi) • ζ₀) s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 ≤ B_w ^ 2)
    (hgE : ∀ k : Fin 3,
      htEnergy3D ((2 * Real.pi) • ζ₀) s θ σ L τ
        (fun x => conj (((b3GradLog γ₁ k x - b3GradLog γ₂ k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)))) ≤
        ENNReal.ofReal (M_g ^ 2)) :
    ‖∑ k : Fin 3, ∫ x in boxSetND b3 L,
        ((b3GradLog γ₁ k x - b3GradLog γ₂ k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)) *
          dirDeriv b3 k (tauFinRem3D (rotFrame3D ((2 * Real.pi) • ζ₀) θ) L τ F c) x‖ ≤
      9 * (2 * L) ^ 3 * M_g * B_w := by
  set ξ := (2 * Real.pi) • ζ₀
  set b := rotFrame3D ξ θ
  set ψ := tauFinRem3D b L τ F c
  let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
  let da : Fin 3 → R3 → ℝ := fun k x => b3GradLog γ₁ k x - b3GradLog γ₂ k x
  have hE_c : Continuous E := Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
  have hda_c : ∀ k, Continuous (da k) := fun k =>
    (continuous_b3GradLog hγ₁ hγ₁_pos k).sub (continuous_b3GradLog hγ₂ hγ₂_pos k)
  have hdψ_b : ∀ j, Continuous (dirDeriv b j ψ) := fun j =>
    (ContinuousLinearMap.apply ℝ ℂ (b j)).continuous.comp
      (((contDiff_tauFinRem3D b L τ F c).of_le (by simp)).continuous_fderiv one_ne_zero)
  have hda_z : ∀ k x, x ∉ boxSetND b3 L → conj (((da k x : ℝ) : ℂ) * E x) = 0 := fun k x hx => by
    have hnot : R < ‖x‖ := by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND hRL b3 (by
        rwa [Metric.mem_closedBall, dist_zero_right]))
    dsimp only [da]
    rw [b3GradLog_eq_zero_of_notMem_closedBall hsupp₁ k hnot,
      b3GradLog_eq_zero_of_notMem_closedBall hsupp₂ k hnot]
    simp
  have hterm : ∀ k : Fin 3,
      ‖∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ x‖ ≤
        3 * (2 * L) ^ 3 * M_g * B_w := fun k => by
    have hrot : ∀ x : R3, dirDeriv b3 k ψ x =
        ∑ j : Fin 3, (⟪b j, b3 k⟫ : ℂ) * dirDeriv b j ψ x := fun x => by
      unfold dirDeriv
      have hvec : b3 k = ∑ j : Fin 3, ⟪b j, b3 k⟫ • b j := by
        have h1 := (b.sum_repr (b3 k)).symm
        exact h1.trans (Finset.sum_congr rfl fun j _ => by rw [b.repr_apply_apply])
      conv_lhs => rw [hvec]
      rw [map_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [map_smul, Complex.real_smul]
    have hint_eq : ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ x =
        ∑ j : Fin 3, (⟪b j, b3 k⟫ : ℂ) *
          ∫ x in boxSetND b3 L, conj (conj (((da k x : ℝ) : ℂ) * E x)) *
            dirDeriv b j ψ x := by
      have hcongr : ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ x =
          ∫ x in boxSetND b3 L, ∑ j : Fin 3, (⟪b j, b3 k⟫ : ℂ) *
            (conj (conj (((da k x : ℝ) : ℂ) * E x)) * dirDeriv b j ψ x) :=
        setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => by
          rw [hrot x, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [starRingEnd_self_apply]; ring
      rw [hcongr, integral_finsetSum]
      · exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _
      · intro j _
        exact integrableOn_boxSetND_of_continuous b3 L
          (continuous_const.mul
            ((Complex.continuous_conj.comp (Complex.continuous_conj.comp
              ((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c))).mul (hdψ_b j)))
    rw [hint_eq]
    calc ‖∑ j : Fin 3, (⟪b j, b3 k⟫ : ℂ) *
            ∫ x in boxSetND b3 L, conj (conj (((da k x : ℝ) : ℂ) * E x)) *
              dirDeriv b j ψ x‖
        ≤ ∑ j : Fin 3, ‖(⟪b j, b3 k⟫ : ℂ) *
            ∫ x in boxSetND b3 L, conj (conj (((da k x : ℝ) : ℂ) * E x)) *
              dirDeriv b j ψ x‖ := norm_sum_le _ _
      _ ≤ ∑ _j : Fin 3, (2 * L) ^ 3 * M_g * B_w := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
          have hcs : |⟪b j, b3 k⟫| ≤ 1 := by
            calc |⟪b j, b3 k⟫| ≤ ‖b j‖ * ‖b3 k‖ := abs_real_inner_le_norm _ _
              _ = 1 := by rw [b.orthonormal.1 j, b3.orthonormal.1 k, mul_one]
          have hlin := ht_linear_grad_pairing_bound_3D_sl ξ hL hs hMg hBw θ hσ hτ
            (Complex.continuous_conj.comp ((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c))
            (hda_z k) (hgE k) hcw j
          calc |⟪b j, b3 k⟫| * _ ≤ 1 * ((2 * L) ^ 3 * M_g * B_w) :=
                mul_le_mul hcs hlin (norm_nonneg _) zero_le_one
            _ = _ := one_mul _
      _ = 3 * (2 * L) ^ 3 * M_g * B_w := by simp; ring
  calc ‖∑ k : Fin 3, ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ x‖
      ≤ ∑ k : Fin 3, ‖∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ x‖ :=
        norm_sum_le _ _
    _ ≤ ∑ _k : Fin 3, 3 * (2 * L) ^ 3 * M_g * B_w := Finset.sum_le_sum fun k _ => hterm k
    _ = 9 * (2 * L) ^ 3 * M_g * B_w := by simp; ring

/-- Quadratic gradient×remainder bound for Term C (`β` cancels completely!). -/
private lemma distLiouvilleFourier3D_termC_bound_3D_sl {L M_a β B_w : ℝ} (hL : 0 < L)
    (hMa : 0 ≤ M_a) (hβ : 0 < β) (_hBw : 0 ≤ B_w) (ζ₀ : R3) (b : OrthonormalBasis (Fin 3) ℝ R3)
    (τ : Fin 3 → ℝ) {da : Fin 3 → R3 → ℝ} (hda_c : ∀ k, Continuous (da k))
    (hda_bd : ∀ x ∈ boxSetND b3 L, ∀ k : Fin 3, |da k x| ≤ M_a)
    (F₁ F₂ : Finset (Fin 3 → ℤ)) (c₁ c₂ : (Fin 3 → ℤ) → ℂ)
    (hL2_ψ₁ : ∫ x in boxSetND b3 L, ‖tauFinRem3D b L τ F₁ c₁ x‖ ^ 2 ≤
      (2 * L) ^ 3 * ((2 * L / (Real.pi * β)) * B_w ^ 2))
    (hL2_ψ₂ : ∫ x in boxSetND b3 L, ‖tauFinRem3D b L τ F₂ c₂ x‖ ^ 2 ≤
      (2 * L) ^ 3 * ((2 * L / (Real.pi * β)) * B_w ^ 2))
    (hL2_dψ₁ : ∫ x in boxSetND b3 L,
      ∑ k : Fin 3, ‖dirDeriv b3 k (tauFinRem3D b L τ F₁ c₁) x‖ ^ 2 ≤
        (2 * L) ^ 3 * ((32 * L * β / Real.pi) * B_w ^ 2))
    (hL2_dψ₂ : ∫ x in boxSetND b3 L,
      ∑ k : Fin 3, ‖dirDeriv b3 k (tauFinRem3D b L τ F₂ c₂) x‖ ^ 2 ≤
        (2 * L) ^ 3 * ((32 * L * β / Real.pi) * B_w ^ 2)) :
    let ψ₁ := tauFinRem3D b L τ F₁ c₁
    let ψ₂ := tauFinRem3D b L τ F₂ c₂
    let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
    ‖∫ x in boxSetND b3 L, ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
        (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖ ≤
      2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 := by
  intro ψ₁ ψ₂ E
  have hE_c : Continuous E := Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
  have hE_norm : ∀ x : R3, ‖E x‖ = 1 := fun x => by
    dsimp only [E]
    have hre : (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)).re = 0 := by simp [mul_assoc]
    rw [Complex.norm_exp, hre, Real.exp_zero]
  have hψ₁_c : Continuous ψ₁ := (contDiff_tauFinRem3D b L τ F₁ c₁).continuous
  have hψ₂_c : Continuous ψ₂ := (contDiff_tauFinRem3D b L τ F₂ c₂).continuous
  have hdψ₁_c : ∀ k, Continuous (dirDeriv b3 k ψ₁) := fun k =>
    (ContinuousLinearMap.apply ℝ ℂ (b3 k)).continuous.comp
      (((contDiff_tauFinRem3D b L τ F₁ c₁).of_le (by simp)).continuous_fderiv one_ne_zero)
  have hdψ₂_c : ∀ k, Continuous (dirDeriv b3 k ψ₂) := fun k =>
    (ContinuousLinearMap.apply ℝ ℂ (b3 k)).continuous.comp
      (((contDiff_tauFinRem3D b L τ F₂ c₂).of_le (by simp)).continuous_fderiv one_ne_zero)
  let g1 : R3 → ℝ := fun x => Real.sqrt (∑ k : Fin 3, ‖dirDeriv b3 k ψ₁ x‖ ^ 2)
  let g2 : R3 → ℝ := fun x => Real.sqrt (∑ k : Fin 3, ‖dirDeriv b3 k ψ₂ x‖ ^ 2)
  have hg1_c : Continuous g1 := (continuous_finsetSum _ fun k _ => (hdψ₁_c k).norm.pow 2).sqrt
  have hg2_c : Continuous g2 := (continuous_finsetSum _ fun k _ => (hdψ₂_c k).norm.pow 2).sqrt
  have hsum_le_sqrt3 : ∀ f : Fin 3 → ℝ, (∀ k, 0 ≤ f k) →
      ∑ k : Fin 3, f k ≤ Real.sqrt 3 * Real.sqrt (∑ k : Fin 3, (f k) ^ 2) := fun f hf => by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3)) (fun _ => (1 : ℝ)) f
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, Nat.cast_ofNat] at hcs
    have hrt := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq (Finset.sum_nonneg fun k _ => hf k),
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)] at hrt
    simpa using hrt
  have hpt : ∀ x ∈ boxSetND b3 L,
      ‖∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖ ≤
        (Real.sqrt 3 * M_a) * (g1 x * ‖ψ₂ x‖ + g2 x * ‖ψ₁ x‖) := fun x hx => by
    have h1 : ‖∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖ ≤
        M_a * ((∑ k : Fin 3, ‖dirDeriv b3 k ψ₁ x‖) * ‖ψ₂ x‖ +
          (∑ k : Fin 3, ‖dirDeriv b3 k ψ₂ x‖) * ‖ψ₁ x‖) := by
      calc _ ≤ ∑ k : Fin 3, ‖((da k x : ℝ) : ℂ) * E x *
            (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖ := norm_sum_le _ _
        _ ≤ ∑ k : Fin 3, M_a * (‖dirDeriv b3 k ψ₁ x‖ * ‖ψ₂ x‖ +
            ‖dirDeriv b3 k ψ₂ x‖ * ‖ψ₁ x‖) := by
            refine Finset.sum_le_sum fun k _ => ?_
            rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x, mul_one]
            refine mul_le_mul (hda_bd x hx k) ?_ (norm_nonneg _) hMa
            calc _ ≤ ‖dirDeriv b3 k ψ₁ x * ψ₂ x‖ + ‖ψ₁ x * dirDeriv b3 k ψ₂ x‖ := norm_add_le _ _
              _ = ‖dirDeriv b3 k ψ₁ x‖ * ‖ψ₂ x‖ + ‖dirDeriv b3 k ψ₂ x‖ * ‖ψ₁ x‖ := by
                  rw [norm_mul, norm_mul, mul_comm ‖ψ₁ x‖]
        _ = M_a * ((∑ k : Fin 3, ‖dirDeriv b3 k ψ₁ x‖) * ‖ψ₂ x‖ +
            (∑ k : Fin 3, ‖dirDeriv b3 k ψ₂ x‖) * ‖ψ₁ x‖) := by
            rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
    have h2 := hsum_le_sqrt3 (fun k => ‖dirDeriv b3 k ψ₁ x‖) (fun _ => norm_nonneg _)
    have h3 := hsum_le_sqrt3 (fun k => ‖dirDeriv b3 k ψ₂ x‖) (fun _ => norm_nonneg _)
    calc _ ≤ M_a * ((Real.sqrt 3 * g1 x) * ‖ψ₂ x‖ + (Real.sqrt 3 * g2 x) * ‖ψ₁ x‖) :=
          h1.trans (mul_le_mul_of_nonneg_left (add_le_add
            (mul_le_mul_of_nonneg_right h2 (norm_nonneg _))
            (mul_le_mul_of_nonneg_right h3 (norm_nonneg _))) hMa)
      _ = (Real.sqrt 3 * M_a) * (g1 x * ‖ψ₂ x‖ + g2 x * ‖ψ₁ x‖) := by ring
  have hprod_eq : Real.sqrt ((2 * L) ^ 3 * ((32 * L * β / Real.pi) * B_w ^ 2)) *
      Real.sqrt ((2 * L) ^ 3 * ((2 * L / (Real.pi * β)) * B_w ^ 2)) =
      (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 := by
    rw [← Real.sqrt_mul (by positivity)]
    have hsq : ((2 * L) ^ 3 * ((32 * L * β / Real.pi) * B_w ^ 2)) *
        ((2 * L) ^ 3 * ((2 * L / (Real.pi * β)) * B_w ^ 2)) =
        ((2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2) ^ 2 := by
      field_simp [Real.pi_ne_zero, hβ.ne']; ring
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hcs_1 : ∫ x in boxSetND b3 L, g1 x * ‖ψ₂ x‖ ≤
      (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 := by
    have h1 := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
      (integrableOn_boxSetND_real_of_continuous b3 L (hg1_c.mul hψ₂_c.norm))
      (integrableOn_boxSetND_real_of_continuous b3 L (hg1_c.pow 2))
      (integrableOn_boxSetND_real_of_continuous b3 L (hψ₂_c.norm.pow 2))
    have hg1_sq : (fun x => (g1 x) ^ 2) = fun x => ∑ k : Fin 3, ‖dirDeriv b3 k ψ₁ x‖ ^ 2 :=
      funext fun x => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    rw [hg1_sq] at h1
    exact h1.trans ((mul_le_mul (Real.sqrt_le_sqrt hL2_dψ₁) (Real.sqrt_le_sqrt hL2_ψ₂)
      (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)).trans_eq hprod_eq)
  have hcs_2 : ∫ x in boxSetND b3 L, g2 x * ‖ψ₁ x‖ ≤
      (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 := by
    have h1 := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
      (integrableOn_boxSetND_real_of_continuous b3 L (hg2_c.mul hψ₁_c.norm))
      (integrableOn_boxSetND_real_of_continuous b3 L (hg2_c.pow 2))
      (integrableOn_boxSetND_real_of_continuous b3 L (hψ₁_c.norm.pow 2))
    have hg2_sq : (fun x => (g2 x) ^ 2) = fun x => ∑ k : Fin 3, ‖dirDeriv b3 k ψ₂ x‖ ^ 2 :=
      funext fun x => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    rw [hg2_sq] at h1
    exact h1.trans ((mul_le_mul (Real.sqrt_le_sqrt hL2_dψ₂) (Real.sqrt_le_sqrt hL2_ψ₁)
      (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)).trans_eq hprod_eq)
  have hi_Cn : IntegrableOn (fun x =>
      ‖∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
        (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_real_of_continuous b3 L (continuous_finsetSum _ fun k _ =>
      ((Complex.continuous_ofReal.comp (hda_c k)).mul hE_c).mul
        (((hdψ₁_c k).mul hψ₂_c).add (hψ₁_c.mul (hdψ₂_c k)))).norm
  have hi_g1 : IntegrableOn (fun x => g1 x * ‖ψ₂ x‖) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_real_of_continuous b3 L (hg1_c.mul hψ₂_c.norm)
  have hi_g2 : IntegrableOn (fun x => g2 x * ‖ψ₁ x‖) (boxSetND b3 L) volume :=
    integrableOn_boxSetND_real_of_continuous b3 L (hg2_c.mul hψ₁_c.norm)
  have hi_g12 : IntegrableOn (fun x => (Real.sqrt 3 * M_a) * (g1 x * ‖ψ₂ x‖ + g2 x * ‖ψ₁ x‖))
      (boxSetND b3 L) volume := (hi_g1.add hi_g2).const_mul _
  calc ‖∫ x in boxSetND b3 L, ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖
      ≤ ∫ x in boxSetND b3 L, ‖∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
          (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)‖ :=
        norm_integral_le_integral_norm _
    _ ≤ ∫ x in boxSetND b3 L, (Real.sqrt 3 * M_a) * (g1 x * ‖ψ₂ x‖ + g2 x * ‖ψ₁ x‖) :=
        setIntegral_mono_on hi_Cn hi_g12 (measurableSet_boxSetND b3 L) hpt
    _ = (Real.sqrt 3 * M_a) *
          ((∫ x in boxSetND b3 L, g1 x * ‖ψ₂ x‖) + (∫ x in boxSetND b3 L, g2 x * ‖ψ₁ x‖)) := by
        rw [integral_const_mul, integral_add hi_g1 hi_g2]
    _ ≤ (Real.sqrt 3 * M_a) *
          ((2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 +
            (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2) :=
        mul_le_mul_of_nonneg_left (add_le_add hcs_1 hcs_2) (by positivity)
    _ = _ := by ring

/-- **5-Term Haberman–Tataru Fourier-Mode Bound with Explicit DtN Mismatch:**
same as `AH60`'s 4-term bound plus an explicit `+ D_dtn` term for the DtN difference
`‖weakIsoDtNPairingC γ₁ V₁ V₂ - weakIsoDtNPairingC γ₂ V₁ V₂‖ ≤ D_dtn`! -/
private lemma distLiouvilleFourier3D_sub_approx_with_dtn_gap_3D
    {R L c_min C_max M₁ s B_w M_g ε_lift D_dtn : ℝ}
    (hL : 0 < L) (hR : 0 ≤ R) (hRL : 2 * R < L) (hc_min : 0 < c_min)
    (hM₁ : 0 ≤ M₁) (hs : 0 < s) (hBw : 0 ≤ B_w) (hMg : 0 ≤ M_g) (hε_lift : 0 ≤ ε_lift)
    (ζ₀ : R3) (hs_xi : ‖(2 * Real.pi) • ζ₀‖ ≤ s) (hs_L : Real.pi / (8 * L) ≤ s)
    (hβ_L : 2 * L / Real.pi ≤ cgoBetaND ((2 * Real.pi) • ζ₀) s)
    (θ : ℝ) {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁ : ContDiff ℝ 1 γ₁) (hγ₂ : ContDiff ℝ 1 γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hγ₁_grad : ∀ x ∈ boxSetND b3 L, ∀ j : Fin 3, |fderiv ℝ γ₁ x (b3 j)| ≤ M₁)
    (hγ₂_grad : ∀ x ∈ boxSetND b3 L, ∀ j : Fin 3, |fderiv ℝ γ₂ x (b3 j)| ≤ M₁)
    {F₁ F₂ : Finset (Fin 3 → ℤ)} {c₁ c₂ : (Fin 3 → ℤ) → ℂ}
    (hc₁_w : ∑ n ∈ F₁, (htWeight3D ((2 * Real.pi) • ζ₀) s θ 1 L τ n) ^ 2 * ‖c₁ n‖ ^ 2 ≤ B_w ^ 2)
    (hc₂_w : ∑ n ∈ F₂, (htWeight3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ n) ^ 2 * ‖c₂ n‖ ^ 2 ≤
      B_w ^ 2)
    (hg_E1 : ∀ k : Fin 3,
      htEnergy3D ((2 * Real.pi) • ζ₀) s θ 1 L τ
        (fun x => conj (((b3GradLog γ₁ k x - b3GradLog γ₂ k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)))) ≤
        ENNReal.ofReal (M_g ^ 2))
    (hg_E2 : ∀ k : Fin 3,
      htEnergy3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ
        (fun x => conj (((b3GradLog γ₁ k x - b3GradLog γ₂ k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)))) ≤
        ENNReal.ofReal (M_g ^ 2))
    (hlift₁ :
      have hγ₁_pos : ∀ x, 0 < γ₁ x := fun x => lt_of_lt_of_le hc_min (hbnd₁ x).1
      let v₁ := tauFinWave3D ((2 * Real.pi) • ζ₀) s θ 1 L τ F₁ c₁
      let u₁ := fun x => (realCondSqrt γ₁ x)⁻¹ * v₁ x
      have hu₁ : ContDiff ℝ 1 u₁ :=
        (contDiff_inv_realCondSqrt_C1 hγ₁ hγ₁_pos).mul
          ((contDiff_tauFinWave3D ((2 * Real.pi) • ζ₀) s θ 1 L τ F₁ c₁).of_le (by norm_num))
      let U₁ := embH1C L hL u₁ hu₁
      let H₁ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₁.continuous)
        (isAnisoElliptic_isoMat3 hbnd₁) U₁
      h1GradNormSqC L (U₁.1 - H₁.1, U₁.2 - H₁.2) ≤ ε_lift ^ 2)
    (hlift₂ :
      have hγ₂_pos : ∀ x, 0 < γ₂ x := fun x => lt_of_lt_of_le hc_min (hbnd₂ x).1
      let v₂ := tauFinWave3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ F₂ c₂
      let u₂ := fun x => (realCondSqrt γ₂ x)⁻¹ * v₂ x
      have hu₂ : ContDiff ℝ 1 u₂ :=
        (contDiff_inv_realCondSqrt_C1 hγ₂ hγ₂_pos).mul
          ((contDiff_tauFinWave3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ F₂ c₂).of_le (by norm_num))
      let U₂ := embH1C L hL u₂ hu₂
      let H₂ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₂.continuous)
        (isAnisoElliptic_isoMat3 hbnd₂) U₂
      h1GradNormSqC L (U₂.1 - H₂.1, U₂.2 - H₂.2) ≤ ε_lift ^ 2)
    (hdtn_gap :
      let v₁ := tauFinWave3D ((2 * Real.pi) • ζ₀) s θ 1 L τ F₁ c₁
      let v₂ := tauFinWave3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ F₂ c₂
      let V₁ := embH1C L hL v₁
        ((contDiff_tauFinWave3D ((2 * Real.pi) • ζ₀) s θ 1 L τ F₁ c₁).of_le (by norm_num))
      let V₂ := embH1C L hL v₂
        ((contDiff_tauFinWave3D ((2 * Real.pi) • ζ₀) s θ (-1) L τ F₂ c₂).of_le (by norm_num))
      ‖weakIsoDtNPairingC hL hc_min hγ₁.continuous hbnd₁ V₁ V₂ -
        weakIsoDtNPairingC hL hc_min hγ₂.continuous hbnd₂ V₁ V₂‖ ≤ D_dtn) :
    let ξ := (2 * Real.pi) • ζ₀
    let β := cgoBetaND ξ s
    let ρ_sq := (2 * L / (Real.pi * β)) * B_w ^ 2
    let G_sq := (32 * L * β / Real.pi) * B_w ^ 2
    let G_bd := ((3 * M₁ ^ 2 / (2 * c_min ^ 3)) * (2 * (2 * L) ^ 3 * (1 + ρ_sq)) +
      (2 / c_min) * (2 * (2 * L) ^ 3 * (12 * β ^ 2 * (1 + ρ_sq) + G_sq))) *
      Real.exp (Real.sqrt 3 * L * β)
    let M_a := M₁ / c_min
    let M_q0 := 6 * (M₁ / (2 * c_min)) ^ 2
    let W₀ := 2 * Real.pi * ‖ζ₀‖ * (3 * M_a) + M_q0
    ‖distLiouvilleFourier3D L γ₁ ζ₀ - distLiouvilleFourier3D L γ₂ ζ₀‖ ≤
      4 * C_max * Real.sqrt G_bd * ε_lift + D_dtn +
      W₀ * (2 * L) ^ 3 * (2 * B_w + B_w ^ 2) * Real.sqrt (2 * L / (Real.pi * β)) +
      18 * (2 * L) ^ 3 * M_g * B_w +
      2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 := by
  intro ξ β ρ_sq G_sq G_bd M_a M_q0 W₀
  set b := rotFrame3D ξ θ
  have hβ : 0 < β := cgoBetaND_pos ξ hs
  have hσ1 : (1 : ℝ) ^ 2 = 1 := by norm_num
  have hσ2 : (-1 : ℝ) ^ 2 = 1 := by norm_num
  have hγ₁_pos : ∀ x, 0 < γ₁ x := fun x => lt_of_lt_of_le hc_min (hbnd₁ x).1
  have hγ₂_pos : ∀ x, 0 < γ₂ x := fun x => lt_of_lt_of_le hc_min (hbnd₂ x).1
  have hC_max : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  set ψ₁ := tauFinRem3D b L τ F₁ c₁
  set ψ₂ := tauFinRem3D b L τ F₂ c₂
  set v₁ := tauFinWave3D ξ s θ 1 L τ F₁ c₁
  set v₂ := tauFinWave3D ξ s θ (-1) L τ F₂ c₂
  have hv₁ : ContDiff ℝ 2 v₁ := contDiff_tauFinWave3D ξ s θ 1 L τ F₁ c₁
  have hv₂ : ContDiff ℝ 2 v₂ := contDiff_tauFinWave3D ξ s θ (-1) L τ F₂ c₂
  let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
  have hE_c : Continuous E := Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
  have hE_norm : ∀ x : R3, ‖E x‖ = 1 := fun x => by
    dsimp only [E]
    have hre : (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)).re = 0 := by simp [mul_assoc]
    rw [Complex.norm_exp, hre, Real.exp_zero]
  let da : Fin 3 → R3 → ℝ := fun k x => b3GradLog γ₁ k x - b3GradLog γ₂ k x
  let dq : R3 → ℝ := fun x => ∑ k : Fin 3, ((b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2)
  have hda_c : ∀ k, Continuous (da k) := fun k =>
    (continuous_b3GradLog hγ₁ hγ₁_pos k).sub (continuous_b3GradLog hγ₂ hγ₂_pos k)
  have hdq_c : Continuous dq := continuous_finsetSum _ fun k _ =>
    ((continuous_b3GradLog hγ₁ hγ₁_pos k).pow 2).sub ((continuous_b3GradLog hγ₂ hγ₂_pos k).pow 2)
  have hda_bd : ∀ x ∈ boxSetND b3 L, ∀ k : Fin 3, |da k x| ≤ M_a := fun x hx k => by
    have h1 : |b3GradLog γ₁ k x| ≤ M₁ / (2 * c_min) := by
      unfold b3GradLog
      rw [abs_div, abs_of_pos (mul_pos two_pos (hγ₁_pos x))]
      exact div_le_div₀ hM₁ (hγ₁_grad x hx k) (by positivity)
        (mul_le_mul_of_nonneg_left (hbnd₁ x).1 zero_le_two)
    have h2 : |b3GradLog γ₂ k x| ≤ M₁ / (2 * c_min) := by
      unfold b3GradLog
      rw [abs_div, abs_of_pos (mul_pos two_pos (hγ₂_pos x))]
      exact div_le_div₀ hM₁ (hγ₂_grad x hx k) (by positivity)
        (mul_le_mul_of_nonneg_left (hbnd₂ x).1 zero_le_two)
    calc |da k x| ≤ |b3GradLog γ₁ k x| + |b3GradLog γ₂ k x| := abs_sub _ _
      _ ≤ M₁ / (2 * c_min) + M₁ / (2 * c_min) := add_le_add h1 h2
      _ = M_a := by dsimp only [M_a]; ring
  have hdq_bd : ∀ x ∈ boxSetND b3 L, |dq x| ≤ M_q0 := fun x hx => by
    have hterm : ∀ k : Fin 3, |(b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2| ≤
        2 * (M₁ / (2 * c_min)) ^ 2 := fun k => by
      have h1 : |b3GradLog γ₁ k x| ≤ M₁ / (2 * c_min) := by
        unfold b3GradLog
        rw [abs_div, abs_of_pos (mul_pos two_pos (hγ₁_pos x))]
        exact div_le_div₀ hM₁ (hγ₁_grad x hx k) (by positivity)
          (mul_le_mul_of_nonneg_left (hbnd₁ x).1 zero_le_two)
      have h2 : |b3GradLog γ₂ k x| ≤ M₁ / (2 * c_min) := by
        unfold b3GradLog
        rw [abs_div, abs_of_pos (mul_pos two_pos (hγ₂_pos x))]
        exact div_le_div₀ hM₁ (hγ₂_grad x hx k) (by positivity)
          (mul_le_mul_of_nonneg_left (hbnd₂ x).1 zero_le_two)
      calc |(b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2|
          ≤ |(b3GradLog γ₁ k x) ^ 2| + |(b3GradLog γ₂ k x) ^ 2| := abs_sub _ _
        _ = |b3GradLog γ₁ k x| ^ 2 + |b3GradLog γ₂ k x| ^ 2 := by rw [abs_pow, abs_pow]
        _ ≤ (M₁ / (2 * c_min)) ^ 2 + (M₁ / (2 * c_min)) ^ 2 :=
            add_le_add (pow_le_pow_left₀ (abs_nonneg _) h1 2) (pow_le_pow_left₀ (abs_nonneg _) h2 2)
        _ = 2 * (M₁ / (2 * c_min)) ^ 2 := by ring
    calc |dq x| ≤ ∑ k : Fin 3, |(b3GradLog γ₁ k x) ^ 2 - (b3GradLog γ₂ k x) ^ 2| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin 3, 2 * (M₁ / (2 * c_min)) ^ 2 := Finset.sum_le_sum fun k _ => hterm k
      _ = M_q0 := by simp [M_q0]; ring
  obtain ⟨hL2_ψ₁, hL2_dψ₁⟩ := ht_rem_l2_and_grad_bounds_3D_sl ξ hL hs hs_xi hs_L θ hσ1 hτ hc₁_w
  obtain ⟨hL2_ψ₂, hL2_dψ₂⟩ := ht_rem_l2_and_grad_bounds_3D_sl ξ hL hs hs_xi hs_L θ hσ2 hτ hc₂_w
  have hvol : ∫ _x in boxSetND b3 L, (1 : ℝ) ≤ (2 * L) ^ 3 := by
    have h1 := setIntegral_boxSetND_b3_le_torus_any b hL
      (continuous_const : Continuous fun _ : R3 => (1 : ℝ)) (fun _ => zero_le_one)
    simpa [Measure.real] using h1
  have haless := c1_weak_alessandrini_with_dtn_gap_3D hL hR hRL hc_min hγ₁ hγ₂ hsupp₁ hsupp₂
    hbnd₁ hbnd₂ hv₁ hv₂
  have hdecomp := distLiouvilleFourier3D_sub_decomp_3D_sl (L := L) (s := s) ζ₀ θ τ
    hγ₁ hγ₂ hγ₁_pos hγ₂_pos F₁ F₂ c₁ c₂
  let I_dist : ℂ := distLiouvilleFourier3D L γ₁ ζ₀ - distLiouvilleFourier3D L γ₂ ζ₀
  let I_A : ℂ := ∫ x in boxSetND b3 L,
    ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) + (dq x : ℂ)) *
      E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)
  let I_B1 : ℂ := ∑ k : Fin 3, ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₁ x
  let I_B2 : ℂ := ∑ k : Fin 3, ∫ x in boxSetND b3 L, ((da k x : ℝ) : ℂ) * E x * dirDeriv b3 k ψ₂ x
  let I_C : ℂ := ∫ x in boxSetND b3 L,
    ∑ k : Fin 3, ((da k x : ℝ) : ℂ) * E x *
      (dirDeriv b3 k ψ₁ x * ψ₂ x + ψ₁ x * dirDeriv b3 k ψ₂ x)
  let I_L : ℂ := ∫ x in boxSetND b3 L,
    (-(∑ k : Fin 3, ((da k x : ℝ) : ℂ) * dirDeriv b3 k (fun z => v₁ z * v₂ z) x) +
      (dq x : ℂ) * (v₁ x * v₂ x))
  have hdecomp' : I_L = I_dist + I_A - I_B1 - I_B2 - I_C := hdecomp
  have hψ₁_c : Continuous ψ₁ := (contDiff_tauFinRem3D b L τ F₁ c₁).continuous
  have hψ₂_c : Continuous ψ₂ := (contDiff_tauFinRem3D b L τ F₂ c₂).continuous
  -- Bound 1: Lift error + DtN gap
  have hbound_L : ‖I_L‖ ≤ 4 * C_max * Real.sqrt G_bd * ε_lift + D_dtn := by
    change ‖∫ x in boxSetND b3 L, _‖ ≤ _
    rw [haless]
    let u₁ := fun x => (realCondSqrt γ₁ x)⁻¹ * v₁ x
    let w₂ := fun x => (realCondSqrt γ₁ x)⁻¹ * v₂ x
    let w₁ := fun x => (realCondSqrt γ₂ x)⁻¹ * v₁ x
    let u₂ := fun x => (realCondSqrt γ₂ x)⁻¹ * v₂ x
    have hu₁ : ContDiff ℝ 1 u₁ :=
      (contDiff_inv_realCondSqrt_C1 hγ₁ hγ₁_pos).mul (hv₁.of_le (by norm_num))
    have hw₂ : ContDiff ℝ 1 w₂ :=
      (contDiff_inv_realCondSqrt_C1 hγ₁ hγ₁_pos).mul (hv₂.of_le (by norm_num))
    have hw₁ : ContDiff ℝ 1 w₁ :=
      (contDiff_inv_realCondSqrt_C1 hγ₂ hγ₂_pos).mul (hv₁.of_le (by norm_num))
    have hu₂ : ContDiff ℝ 1 u₂ :=
      (contDiff_inv_realCondSqrt_C1 hγ₂ hγ₂_pos).mul (hv₂.of_le (by norm_num))
    let V₁ := embH1C L hL v₁ (hv₁.of_le (by norm_num))
    let V₂ := embH1C L hL v₂ (hv₂.of_le (by norm_num))
    let U₁ := embH1C L hL u₁ hu₁
    let W₂ := embH1C L hL w₂ hw₂
    let W₁ := embH1C L hL w₁ hw₁
    let U₂ := embH1C L hL u₂ hu₂
    let H₁ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) U₁
    let H₂ := weakAnisoDirichletLiftC hL hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) U₂
    have hW2_bd : h1GradNormSqC L W₂ ≤ G_bd :=
      tau_fin_wave_h1_grad_bound_3D ξ hL hs hc_min hM₁ hBw hs_xi hs_L θ hσ2 hτ hγ₁ hbnd₁
        hγ₁_grad hc₂_w
    have hW1_bd : h1GradNormSqC L W₁ ≤ G_bd :=
      tau_fin_wave_h1_grad_bound_3D ξ hL hs hc_min hM₁ hBw hs_xi hs_L θ hσ1 hτ hγ₂ hbnd₂
        hγ₂_grad hc₁_w
    have hb1 := norm_h1AnisoBilinC_le hc_min (continuous_isoMat3 hγ₁.continuous)
      (isAnisoElliptic_isoMat3 hbnd₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂
    have hb2 := norm_h1AnisoBilinC_le hc_min (continuous_isoMat3 hγ₂.continuous)
      (isAnisoElliptic_isoMat3 hbnd₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2)
    have hrt1 : Real.sqrt (h1GradNormSqC L (U₁.1 - H₁.1, U₁.2 - H₁.2)) ≤ ε_lift := by
      calc _ ≤ Real.sqrt (ε_lift ^ 2) := Real.sqrt_le_sqrt hlift₁
        _ = ε_lift := Real.sqrt_sq hε_lift
    have hrt2 : Real.sqrt (h1GradNormSqC L (U₂.1 - H₂.1, U₂.2 - H₂.2)) ≤ ε_lift := by
      calc _ ≤ Real.sqrt (ε_lift ^ 2) := Real.sqrt_le_sqrt hlift₂
        _ = ε_lift := Real.sqrt_sq hε_lift
    have hterm1 : ‖h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂‖ ≤
        2 * C_max * Real.sqrt G_bd * ε_lift := by
      calc _ ≤ 2 * C_max * Real.sqrt (h1GradNormSqC L (U₁.1 - H₁.1, U₁.2 - H₁.2)) *
            Real.sqrt (h1GradNormSqC L W₂) := hb1
        _ ≤ 2 * C_max * ε_lift * Real.sqrt G_bd :=
            mul_le_mul (mul_le_mul_of_nonneg_left hrt1 (by positivity))
              (Real.sqrt_le_sqrt hW2_bd) (Real.sqrt_nonneg _) (by positivity)
        _ = _ := by ring
    have hterm2 : ‖h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2)‖ ≤
        2 * C_max * Real.sqrt G_bd * ε_lift := by
      calc _ ≤ 2 * C_max * Real.sqrt (h1GradNormSqC L W₁) *
            Real.sqrt (h1GradNormSqC L (U₂.1 - H₂.1, U₂.2 - H₂.2)) := hb2
        _ ≤ 2 * C_max * Real.sqrt G_bd * ε_lift :=
            mul_le_mul (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hW1_bd) (by positivity))
              hrt2 (Real.sqrt_nonneg _) (by positivity)
    calc _ ≤ ‖h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂ -
            h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2)‖ +
          ‖weakIsoDtNPairingC hL hc_min hγ₁.continuous hbnd₁ V₁ V₂ -
            weakIsoDtNPairingC hL hc_min hγ₂.continuous hbnd₂ V₁ V₂‖ := norm_add_le _ _
      _ ≤ (‖h1AnisoBilinC L (isoMat3 γ₁) (U₁.1 - H₁.1, U₁.2 - H₁.2) W₂‖ +
            ‖h1AnisoBilinC L (isoMat3 γ₂) W₁ (U₂.1 - H₂.1, U₂.2 - H₂.2)‖) + D_dtn :=
          add_le_add (norm_sub_le _ _) hdtn_gap
      _ ≤ (2 * C_max * Real.sqrt G_bd * ε_lift + 2 * C_max * Real.sqrt G_bd * ε_lift) + D_dtn :=
          add_le_add (add_le_add hterm1 hterm2) le_rfl
      _ = 4 * C_max * Real.sqrt G_bd * ε_lift + D_dtn := by ring
  -- Bound 2: Term A
  have hbound_A : ‖I_A‖ ≤
      W₀ * (2 * L) ^ 3 * (2 * B_w + B_w ^ 2) * Real.sqrt (2 * L / (Real.pi * β)) := by
    have hW_pt : ∀ x ∈ boxSetND b3 L,
        ‖((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) +
          (dq x : ℂ)) * E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)‖ ≤
          W₀ * (1 * ‖ψ₁ x‖ + 1 * ‖ψ₂ x‖ + ‖ψ₁ x‖ * ‖ψ₂ x‖) := fun x hx => by
      rw [norm_mul, norm_mul, hE_norm x, mul_one]
      have hw : ‖(∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) +
            (dq x : ℂ)‖ ≤ W₀ := by
        have hs : ‖∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)‖ ≤
            2 * Real.pi * ‖ζ₀‖ * (3 * M_a) := by
          calc _ ≤ ∑ k : Fin 3, ‖(2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)‖ :=
                norm_sum_le _ _
            _ ≤ ∑ _k : Fin 3, 2 * Real.pi * ‖ζ₀‖ * M_a := by
                refine Finset.sum_le_sum fun k _ => ?_
                rw [norm_mul, norm_mul, norm_mul, norm_mul, Complex.norm_ofNat, Complex.norm_real,
                  Real.norm_eq_abs, abs_of_pos Real.pi_pos, Complex.norm_I, mul_one,
                  Complex.norm_real, Real.norm_eq_abs, Complex.norm_real, Real.norm_eq_abs]
                have hcs : |⟪b3 k, ζ₀⟫| ≤ ‖ζ₀‖ := by
                  calc |⟪b3 k, ζ₀⟫| ≤ ‖b3 k‖ * ‖ζ₀‖ := abs_real_inner_le_norm _ _
                    _ = ‖ζ₀‖ := by rw [b3.orthonormal.1 k, one_mul]
                exact mul_le_mul (mul_le_mul_of_nonneg_left hcs (by positivity))
                  (hda_bd x hx k) (abs_nonneg _) (by positivity)
            _ = 2 * Real.pi * ‖ζ₀‖ * (3 * M_a) := by simp; ring
        have hq : ‖(dq x : ℂ)‖ ≤ M_q0 := by
          rw [Complex.norm_real, Real.norm_eq_abs]; exact hdq_bd x hx
        exact (norm_add_le _ _).trans (add_le_add hs hq)
      have hψ : ‖ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x‖ ≤ 1 * ‖ψ₁ x‖ + 1 * ‖ψ₂ x‖ + ‖ψ₁ x‖ * ‖ψ₂ x‖ := by
        calc _ ≤ ‖ψ₁ x + ψ₂ x‖ + ‖ψ₁ x * ψ₂ x‖ := norm_add_le _ _
          _ ≤ (‖ψ₁ x‖ + ‖ψ₂ x‖) + ‖ψ₁ x‖ * ‖ψ₂ x‖ := by
              rw [norm_mul]; exact add_le_add (norm_add_le _ _) le_rfl
          _ = _ := by ring
      exact mul_le_mul hw hψ (norm_nonneg _) (by dsimp only [W₀, M_a, M_q0]; positivity)
    have hi_norm : IntegrableOn (fun x =>
        ‖((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) +
          (dq x : ℂ)) * E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)‖) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L
        ((((continuous_finsetSum _ fun k _ => continuous_const.mul
          (Complex.continuous_ofReal.comp (hda_c k))).add
          (Complex.continuous_ofReal.comp hdq_c)).mul hE_c).mul
          ((hψ₁_c.add hψ₂_c).add (hψ₁_c.mul hψ₂_c))).norm
    have hi_p1 : IntegrableOn (fun x => (1 : ℝ) * ‖ψ₁ x‖) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L (continuous_const.mul hψ₁_c.norm)
    have hi_p2 : IntegrableOn (fun x => (1 : ℝ) * ‖ψ₂ x‖) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L (continuous_const.mul hψ₂_c.norm)
    have hi_p12 : IntegrableOn (fun x => ‖ψ₁ x‖ * ‖ψ₂ x‖) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L (hψ₁_c.norm.mul hψ₂_c.norm)
    have hcs1 : ∫ x in boxSetND b3 L, (1 : ℝ) * ‖ψ₁ x‖ ≤
        (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w := by
      have h1 := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
        hi_p1 (integrableOn_boxSetND_real_of_continuous b3 L continuous_const)
        (integrableOn_boxSetND_real_of_continuous b3 L (hψ₁_c.norm.pow 2))
      have h1sq : ∫ _x in boxSetND b3 L, (1 : ℝ) ^ 2 ≤ (2 * L) ^ 3 := by
        simpa [one_pow] using hvol
      calc _ ≤ Real.sqrt ((2 * L) ^ 3) * Real.sqrt ((2 * L) ^ 3 * ρ_sq) :=
            h1.trans (mul_le_mul (Real.sqrt_le_sqrt h1sq) (Real.sqrt_le_sqrt hL2_ψ₁)
              (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
        _ = (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w := by
            rw [Real.sqrt_mul (by positivity), ← mul_assoc,
              Real.mul_self_sqrt (by positivity),
              show ρ_sq = (2 * L / (Real.pi * β)) * B_w ^ 2 from rfl,
              Real.sqrt_mul (by positivity), Real.sqrt_sq hBw]; ring
    have hcs2 : ∫ x in boxSetND b3 L, (1 : ℝ) * ‖ψ₂ x‖ ≤
        (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w := by
      have h1 := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
        hi_p2 (integrableOn_boxSetND_real_of_continuous b3 L continuous_const)
        (integrableOn_boxSetND_real_of_continuous b3 L (hψ₂_c.norm.pow 2))
      have h1sq : ∫ _x in boxSetND b3 L, (1 : ℝ) ^ 2 ≤ (2 * L) ^ 3 := by
        simpa [one_pow] using hvol
      calc _ ≤ Real.sqrt ((2 * L) ^ 3) * Real.sqrt ((2 * L) ^ 3 * ρ_sq) :=
            h1.trans (mul_le_mul (Real.sqrt_le_sqrt h1sq) (Real.sqrt_le_sqrt hL2_ψ₂)
              (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
        _ = (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w := by
            rw [Real.sqrt_mul (by positivity), ← mul_assoc,
              Real.mul_self_sqrt (by positivity),
              show ρ_sq = (2 * L / (Real.pi * β)) * B_w ^ 2 from rfl,
              Real.sqrt_mul (by positivity), Real.sqrt_sq hBw]; ring
    have hcs12 : ∫ x in boxSetND b3 L, ‖ψ₁ x‖ * ‖ψ₂ x‖ ≤
        (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w ^ 2 := by
      have h1 := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
        hi_p12 (integrableOn_boxSetND_real_of_continuous b3 L (hψ₁_c.norm.pow 2))
        (integrableOn_boxSetND_real_of_continuous b3 L (hψ₂_c.norm.pow 2))
      have ht_le1 : 2 * L / (Real.pi * β) ≤ 1 := by
        rw [div_le_one (by positivity)]
        have h2 := mul_le_mul_of_nonneg_left hβ_L Real.pi_pos.le
        rwa [mul_div_cancel₀ _ Real.pi_ne_zero] at h2
      have ht_le_sqrt : 2 * L / (Real.pi * β) ≤ Real.sqrt (2 * L / (Real.pi * β)) := by
        have hsq : (2 * L / (Real.pi * β)) ^ 2 ≤ 2 * L / (Real.pi * β) := by
          nlinarith [show (0 : ℝ) ≤ 2 * L / (Real.pi * β) by positivity]
        calc 2 * L / (Real.pi * β)
            = Real.sqrt ((2 * L / (Real.pi * β)) ^ 2) := (Real.sqrt_sq (by positivity)).symm
          _ ≤ Real.sqrt (2 * L / (Real.pi * β)) := Real.sqrt_le_sqrt hsq
      calc _ ≤ Real.sqrt ((2 * L) ^ 3 * ρ_sq) * Real.sqrt ((2 * L) ^ 3 * ρ_sq) :=
            h1.trans (mul_le_mul (Real.sqrt_le_sqrt hL2_ψ₁) (Real.sqrt_le_sqrt hL2_ψ₂)
              (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
        _ = (2 * L) ^ 3 * (2 * L / (Real.pi * β)) * B_w ^ 2 := by
            rw [Real.mul_self_sqrt (by dsimp only [ρ_sq]; positivity)]; dsimp only [ρ_sq]; ring
        _ ≤ (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w ^ 2 := by gcongr
    have hW0_nn : 0 ≤ W₀ := by dsimp only [W₀, M_a, M_q0]; positivity
    have hi_p12_sum : IntegrableOn (fun x => (1 : ℝ) * ‖ψ₁ x‖ + 1 * ‖ψ₂ x‖)
        (boxSetND b3 L) volume := hi_p1.add hi_p2
    have hi_p_all : IntegrableOn (fun x => W₀ * (1 * ‖ψ₁ x‖ + 1 * ‖ψ₂ x‖ + ‖ψ₁ x‖ * ‖ψ₂ x‖))
        (boxSetND b3 L) volume := (hi_p12_sum.add hi_p12).const_mul W₀
    calc ‖I_A‖ ≤ ∫ x in boxSetND b3 L,
          ‖((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) * (da k x : ℂ)) +
            (dq x : ℂ)) * E x * (ψ₁ x + ψ₂ x + ψ₁ x * ψ₂ x)‖ := norm_integral_le_integral_norm _
      _ ≤ ∫ x in boxSetND b3 L, W₀ * (1 * ‖ψ₁ x‖ + 1 * ‖ψ₂ x‖ + ‖ψ₁ x‖ * ‖ψ₂ x‖) :=
          setIntegral_mono_on hi_norm hi_p_all (measurableSet_boxSetND b3 L) hW_pt
      _ = W₀ * ((∫ x in boxSetND b3 L, (1 : ℝ) * ‖ψ₁ x‖) +
            (∫ x in boxSetND b3 L, (1 : ℝ) * ‖ψ₂ x‖) +
            (∫ x in boxSetND b3 L, ‖ψ₁ x‖ * ‖ψ₂ x‖)) := by
          rw [integral_const_mul, integral_add hi_p12_sum hi_p12, integral_add hi_p1 hi_p2]
      _ ≤ W₀ * ((2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w +
            (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w +
            (2 * L) ^ 3 * Real.sqrt (2 * L / (Real.pi * β)) * B_w ^ 2) :=
          mul_le_mul_of_nonneg_left (add_le_add (add_le_add hcs1 hcs2) hcs12) hW0_nn
      _ = _ := by ring
  have hbound_B1 : ‖I_B1‖ ≤ 9 * (2 * L) ^ 3 * M_g * B_w :=
    distLiouvilleFourier3D_termB_bound_3D_sl hL hRL hs hMg hBw ζ₀ θ hσ1 hτ hγ₁ hγ₂
      hγ₁_pos hγ₂_pos hsupp₁ hsupp₂ hc₁_w hg_E1
  have hbound_B2 : ‖I_B2‖ ≤ 9 * (2 * L) ^ 3 * M_g * B_w :=
    distLiouvilleFourier3D_termB_bound_3D_sl hL hRL hs hMg hBw ζ₀ θ hσ2 hτ hγ₁ hγ₂
      hγ₁_pos hγ₂_pos hsupp₁ hsupp₂ hc₂_w hg_E2
  have hbound_C : ‖I_C‖ ≤
      2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) * B_w ^ 2 :=
    distLiouvilleFourier3D_termC_bound_3D_sl hL (by dsimp only [M_a]; positivity) hβ hBw ζ₀ b τ
      hda_c hda_bd F₁ F₂ c₁ c₂ hL2_ψ₁ hL2_ψ₂ hL2_dψ₁ hL2_dψ₂
  have hrearr : I_dist = I_L - I_A + I_B1 + I_B2 + I_C := by rw [hdecomp']; ring
  change ‖I_dist‖ ≤ _
  rw [hrearr]
  have htri : ‖I_L - I_A + I_B1 + I_B2 + I_C‖ ≤ ‖I_L‖ + ‖I_A‖ + ‖I_B1‖ + ‖I_B2‖ + ‖I_C‖ := by
    calc _ ≤ ‖I_L - I_A + I_B1 + I_B2‖ + ‖I_C‖ := norm_add_le _ _
      _ ≤ (‖I_L - I_A + I_B1‖ + ‖I_B2‖) + ‖I_C‖ := add_le_add (norm_add_le _ _) le_rfl
      _ ≤ ((‖I_L - I_A‖ + ‖I_B1‖) + ‖I_B2‖) + ‖I_C‖ :=
          add_le_add (add_le_add (norm_add_le _ _) le_rfl) le_rfl
      _ ≤ (((‖I_L‖ + ‖I_A‖) + ‖I_B1‖) + ‖I_B2‖) + ‖I_C‖ :=
          add_le_add (add_le_add (add_le_add (norm_sub_le _ _) le_rfl) le_rfl) le_rfl
  linarith only [htri, hbound_L, hbound_A, hbound_B1, hbound_B2, hbound_C]

/-- **Explicit `ε`-Independent Smooth-Potential Bound `M_q(r)`:**
for ANY `C¹` conductivity `γ` with `c_min ≤ γ` and `|∂_k γ| ≤ K` everywhere, and any splitting
scale `r > 0`, `|∑_k ∂_k (mollify3D r (b3GradLog γ k)) x + ∑_k (b3GradLog γ k x)²|` is bounded by
`3 * ((35 / 16) / r) * (K / (2 * c_min)) + 3 * (K / (2 * c_min)) ^ 2` — completely independent of
the inner mollification scale `ε`! -/
private lemma abs_fderiv_mollify3D_b3GradLog_le {r K c_min : ℝ} (hr : 0 < r) (hK : 0 ≤ K)
    (hc_min : 0 < c_min) {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ)
    (hγ_lo : ∀ x, c_min ≤ γ x) (hγ_grad : ∀ (x : R3) (k : Fin 3), |fderiv ℝ γ x (b3 k)| ≤ K)
    (x : R3) :
    |∑ k : Fin 3, fderiv ℝ (mollify3D r (b3GradLog γ k)) x (b3 k) +
        ∑ k : Fin 3, (b3GradLog γ k x) ^ 2| ≤
      3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) + 3 * (K / (2 * c_min)) ^ 2 := by
  have hγ_pos : ∀ z, 0 < γ z := fun z => lt_of_lt_of_le hc_min (hγ_lo z)
  have ha_bd : ∀ (k : Fin 3) (z : R3), |b3GradLog γ k z| ≤ K / (2 * c_min) := fun k z => by
    unfold b3GradLog
    rw [abs_div, abs_of_pos (mul_pos two_pos (hγ_pos z))]
    exact div_le_div₀ hK (hγ_grad z k) (by positivity)
      (mul_le_mul_of_nonneg_left (hγ_lo z) zero_le_two)
  have hd_bd : ∀ k : Fin 3, |fderiv ℝ (mollify3D r (b3GradLog γ k)) x (b3 k)| ≤
      ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) := fun k => by
    have hcd := contDiff_mollify3D_two hr (by positivity : 0 ≤ K / (2 * c_min))
      (continuous_b3GradLog hγ hγ_pos k).aestronglyMeasurable (ha_bd k)
    rw [hcd.2.1 k x]
    have hd1_c : Continuous (polyMollifier3D_d1 r k) := by
      have heq : polyMollifier3D_d1 r k = fun y => fderiv ℝ (polyMollifier3D r) y (b3 k) :=
        funext fun y => (fderiv_polyMollifier3D_basis hr k y).symm
      rw [heq]
      exact (ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp
        ((contDiff_polyMollifier3D hr).continuous_fderiv (by norm_num))
    have hd1_int : Integrable (fun y : R3 => |polyMollifier3D_d1 r k y|) volume := by
      refine hd1_c.abs.integrable_of_hasCompactSupport
        (HasCompactSupport.of_support_subset_isCompact
          (isCompact_closedBall (0 : R3) (Real.sqrt 3 * r + 1)) fun y hy => ?_)
      rw [Metric.mem_closedBall, dist_zero_right]
      by_contra hgt; push Not at hgt
      have hgt0 : Real.sqrt 3 * r < ‖y‖ := by linarith
      have hev : polyMollifier3D r =ᶠ[𝓝 y] 0 := by
        filter_upwards [(isOpen_lt continuous_const continuous_norm).mem_nhds hgt0] with z hz
        exact polyMollifier3D_eq_zero_of_norm_gt hr hz
      have h0 : polyMollifier3D_d1 r k y = 0 := by
        rw [← fderiv_polyMollifier3D_basis hr k y, hev.fderiv_eq]; simp
      exact hy (by dsimp only; rw [h0, abs_zero])
    have hi_lhs : Integrable (fun y : R3 =>
        |polyMollifier3D_d1 r k y * b3GradLog γ k (x - y)|) volume :=
      (hd1_int.mul_const (K / (2 * c_min))).mono'
        ((hd1_c.mul ((continuous_b3GradLog hγ hγ_pos k).comp
          (continuous_const.sub continuous_id))).abs.aestronglyMeasurable)
        (Eventually.of_forall fun y => by
          rw [Real.norm_of_nonneg (abs_nonneg _), abs_mul]
          exact mul_le_mul_of_nonneg_left (ha_bd k (x - y)) (abs_nonneg _))
    calc |∫ y : R3, polyMollifier3D_d1 r k y * b3GradLog γ k (x - y)|
        ≤ ∫ y : R3, |polyMollifier3D_d1 r k y * b3GradLog γ k (x - y)| :=
          abs_integral_le_integral_abs
      _ ≤ ∫ y : R3, |polyMollifier3D_d1 r k y| * (K / (2 * c_min)) :=
          integral_mono hi_lhs (hd1_int.mul_const _) fun y => by
            rw [abs_mul]; exact mul_le_mul_of_nonneg_left (ha_bd k (x - y)) (abs_nonneg _)
      _ = ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) := by
          rw [integral_mul_const, integral_abs_polyMollifier3D_d1_eq hr k]
  have h1 : |∑ k : Fin 3, fderiv ℝ (mollify3D r (b3GradLog γ k)) x (b3 k)| ≤
      3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) := by
    calc _ ≤ ∑ k : Fin 3, |fderiv ℝ (mollify3D r (b3GradLog γ k)) x (b3 k)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin 3, ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) :=
          Finset.sum_le_sum fun k _ => hd_bd k
      _ = 3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) := by simp; ring
  have h2 : |∑ k : Fin 3, (b3GradLog γ k x) ^ 2| ≤ 3 * (K / (2 * c_min)) ^ 2 := by
    rw [abs_of_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    calc _ ≤ ∑ _k : Fin 3, (K / (2 * c_min)) ^ 2 := Finset.sum_le_sum fun k _ => by
          rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (ha_bd k x) 2
      _ = 3 * (K / (2 * c_min)) ^ 2 := by simp
  exact (abs_add_le _ _).trans (add_le_add h1 h2)

/-- **Quantitative Convergence of Mollified to Weak Distributional Liouville Fourier:**
explicitly bounds the Fourier-mode approximation error in terms of `L²` gradient convergence. -/
private lemma distLiouvilleFourier3D_mollify_sub_weak_le {L K c_min C_max ε δ_L2 : ℝ}
    (hL : 0 < L) (hK : 0 ≤ K) (hc_min : 0 < c_min) (hε : 0 < ε) (hδ : 0 ≤ δ_L2)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ)
    (hbnd : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    {g : Fin 3 → R3 → ℝ} (hg_mem : ∀ k, MemLp (g k) 2 volume) (hg_bd : ∀ k x, |g k x| ≤ K)
    (hg_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h (g k) x)
    (hL2 : ∀ k : Fin 3, ∫ x : R3, (b3GradLog (mollify3D ε γ) k x - g k x / (2 * γ x)) ^ 2 ≤
      δ_L2 ^ 2)
    (ζ₀ : R3) :
    ‖distLiouvilleFourier3D L (mollify3D ε γ) ζ₀ - distLiouvilleFourier3D_weak L γ g ζ₀‖ ≤
      3 * (2 * Real.pi * ‖ζ₀‖ + K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd 0).1.trans (hbnd 0).2)
  have hγ_pos : ∀ x, 0 < γ x := fun x => lt_of_lt_of_le hc_min (hbnd x).1
  have hγ_bd : ∀ z, |γ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd z).1], (hbnd z).2⟩
  have hm_cd : ContDiff ℝ 2 (mollify3D ε γ) :=
    (contDiff_mollify3D_two hε hCmax.le hγ_cont.aestronglyMeasurable hγ_bd).1
  have hm_bnd : ∀ x, c_min ≤ mollify3D ε γ x ∧ mollify3D ε γ x ≤ C_max :=
    mollify3D_bounds hε hγ_cont.aestronglyMeasurable hbnd
  have hm_pos : ∀ x, 0 < mollify3D ε γ x := fun x => lt_of_lt_of_le hc_min (hm_bnd x).1
  let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
  have hE_c : Continuous E := Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
  have hE_norm : ∀ x, ‖E x‖ = 1 := fun x => by
    dsimp only [E]
    have hre : (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)).re = 0 := by simp [mul_assoc]
    rw [Complex.norm_exp, hre, Real.exp_zero]
  let a_ε : Fin 3 → R3 → ℝ := fun k x => b3GradLog (mollify3D ε γ) k x
  let a : Fin 3 → R3 → ℝ := fun k x => g k x / (2 * γ x)
  have haε_c : ∀ k, Continuous (a_ε k) := fun k =>
    continuous_b3GradLog (hm_cd.of_le (by norm_num)) hm_pos k
  have haε_bd : ∀ k x, |a_ε k x| ≤ K / (2 * c_min) := fun k x => by
    dsimp only [a_ε, b3GradLog]
    rw [abs_div, abs_of_pos (mul_pos two_pos (hm_pos x))]
    exact div_le_div₀ hK
      (abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ_cont.aestronglyMeasurable hγ_bd hlip k x)
      (by positivity) (mul_le_mul_of_nonneg_left (hm_bnd x).1 zero_le_two)
  have ha_bd : ∀ k x, |a k x| ≤ K / (2 * c_min) := fun k x => by
    dsimp only [a]
    rw [abs_div, abs_of_pos (mul_pos two_pos (hγ_pos x))]
    exact div_le_div₀ hK (hg_bd k x) (by positivity)
      (mul_le_mul_of_nonneg_left (hbnd x).1 zero_le_two)
  have ha_sm : ∀ k, AEStronglyMeasurable (a k) volume := fun k => by
    have heq : a k = fun x => g k x * (2 * γ x)⁻¹ := funext fun x => div_eq_mul_inv _ _
    rw [heq]
    exact (hg_mem k).aestronglyMeasurable.mul
      ((continuous_const.mul hγ_cont).inv₀ fun x =>
        (mul_pos two_pos (hγ_pos x)).ne').aestronglyMeasurable
  have hvol : ∫ _x in boxSetND b3 L, (1 : ℝ) ≤ (2 * L) ^ 3 := by
    have h1 := setIntegral_boxSetND_b3_le_torus_any b3 hL
      (continuous_const : Continuous fun _ : R3 => (1 : ℝ)) (fun _ => zero_le_one)
    simpa [Measure.real] using h1
  have hL1_diff : ∀ k : Fin 3, ∫ x in boxSetND b3 L, |a_ε k x - a k x| ≤
      Real.sqrt ((2 * L) ^ 3) * δ_L2 := fun k => by
    have hi_1 : IntegrableOn (fun _ : R3 => (1 : ℝ) ^ 2) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L continuous_const
    have hi_d : IntegrableOn (fun x => |a_ε k x - a k x|) (boxSetND b3 L) volume := by
      refine (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => K / c_min)).mono'
        ((continuous_abs.comp_aestronglyMeasurable
          ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).restrict)
        (Eventually.of_forall fun x => ?_)
      rw [Real.norm_of_nonneg (abs_nonneg _)]
      calc |a_ε k x - a k x| ≤ |a_ε k x| + |a k x| := abs_sub _ _
        _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
        _ = K / c_min := by ring
    have hi_d2 : IntegrableOn (fun x => |a_ε k x - a k x| ^ 2) (boxSetND b3 L) volume := by
      refine (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => (K / c_min) ^ 2)).mono'
        (((continuous_abs.comp_aestronglyMeasurable
          ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).pow 2).restrict)
        (Eventually.of_forall fun x => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _)]
      have h1 : |a_ε k x - a k x| ≤ K / c_min := by
        calc |a_ε k x - a k x| ≤ |a_ε k x| + |a k x| := abs_sub _ _
          _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
          _ = K / c_min := by ring
      exact pow_le_pow_left₀ (abs_nonneg _) h1 2
    have hcs := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
      (f := fun _ => (1 : ℝ)) (g := fun x => |a_ε k x - a k x|)
      (by simpa [one_mul] using hi_d) hi_1 hi_d2
    have hbox_le : ∫ x in boxSetND b3 L, |a_ε k x - a k x| ^ 2 ≤ δ_L2 ^ 2 := by
      have hsq_eq : (fun x => |a_ε k x - a k x| ^ 2) = fun x => (a_ε k x - a k x) ^ 2 :=
        funext fun x => sq_abs _
      rw [hsq_eq]
      have hfull_int : Integrable (fun x : R3 => (a_ε k x - a k x) ^ 2) volume := by
        have h1 : Integrable (fun x : R3 => (mollify3D ε (g k) x) ^ 2) volume :=
          (mollify3D_L2_le_L2 hε (hg_mem k)).1
        have h2 : Integrable (fun x : R3 => (g k x) ^ 2) volume :=
          ((memLp_two_iff_integrable_sq_norm (hg_mem k).aestronglyMeasurable).mp (hg_mem k)).congr
            (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
        refine ((h1.add h2).const_mul (1 / (2 * c_min ^ 2))).mono'
          (((haε_c k).aestronglyMeasurable.sub (ha_sm k)).pow 2)
          (Eventually.of_forall fun x => ?_)
        rw [Real.norm_of_nonneg (sq_nonneg _)]
        have haε_sq : (a_ε k x) ^ 2 ≤ (mollify3D ε (g k) x) ^ 2 / (4 * c_min ^ 2) := by
          dsimp only [a_ε, b3GradLog]
          rw [hg_comm k ε hε x, div_pow, mul_pow]
          have hden : 4 * c_min ^ 2 ≤ 2 ^ 2 * mollify3D ε γ x ^ 2 := by
            have := pow_le_pow_left₀ hc_min.le (hm_bnd x).1 2; linarith
          exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hden
        have ha_sq : (a k x) ^ 2 ≤ (g k x) ^ 2 / (4 * c_min ^ 2) := by
          dsimp only [a]; rw [div_pow, mul_pow]
          have hden : 4 * c_min ^ 2 ≤ 2 ^ 2 * γ x ^ 2 := by
            have := pow_le_pow_left₀ hc_min.le (hbnd x).1 2; linarith
          exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hden
        have hsq2 : (a_ε k x - a k x) ^ 2 ≤ 2 * (a_ε k x) ^ 2 + 2 * (a k x) ^ 2 := by
          nlinarith [sq_nonneg (a_ε k x + a k x)]
        dsimp only [Pi.add_apply]
        have hcomb : 2 * ((mollify3D ε (g k) x) ^ 2 / (4 * c_min ^ 2)) +
            2 * ((g k x) ^ 2 / (4 * c_min ^ 2)) =
            1 / (2 * c_min ^ 2) * (mollify3D ε (g k) x ^ 2 + g k x ^ 2) := by ring
        linarith only [hsq2, haε_sq, ha_sq, hcomb]
      exact (setIntegral_le_integral hfull_int (Eventually.of_forall fun _ => sq_nonneg _)).trans
        (hL2 k)
    calc ∫ x in boxSetND b3 L, |a_ε k x - a k x|
        = ∫ x in boxSetND b3 L, (1 : ℝ) * |a_ε k x - a k x| := by simp [one_mul]
      _ ≤ Real.sqrt (∫ _x in boxSetND b3 L, (1 : ℝ) ^ 2) *
          Real.sqrt (∫ x in boxSetND b3 L, |a_ε k x - a k x| ^ 2) := hcs
      _ ≤ Real.sqrt ((2 * L) ^ 3) * Real.sqrt (δ_L2 ^ 2) :=
          mul_le_mul (Real.sqrt_le_sqrt (by simpa [one_pow] using hvol))
            (Real.sqrt_le_sqrt hbox_le) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      _ = Real.sqrt ((2 * L) ^ 3) * δ_L2 := by rw [Real.sqrt_sq hδ]
  -- Now bound linear part and quadratic part
  unfold distLiouvilleFourier3D distLiouvilleFourier3D_weak
  have hlin_int1 : ∀ k : Fin 3, IntegrableOn (fun x => ((a_ε k x : ℝ) : ℂ) * E x)
      (boxSetND b3 L) volume := fun k =>
    integrableOn_boxSetND_of_continuous b3 L ((Complex.continuous_ofReal.comp (haε_c k)).mul hE_c)
  have hlin_int2 : ∀ k : Fin 3, IntegrableOn (fun x => ((a k x : ℝ) : ℂ) * E x)
      (boxSetND b3 L) volume := fun k => by
    refine (integrableOn_boxSetND_real_of_continuous b3 L
      (continuous_const : Continuous fun _ : R3 => K / (2 * c_min))).mono'
      (((Complex.continuous_ofReal.comp_aestronglyMeasurable (ha_sm k)).mul
        hE_c.aestronglyMeasurable).restrict)
      (Eventually.of_forall fun x => ?_)
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x, mul_one]; exact ha_bd k x
  have hlin_bd : ‖(∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
      (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x)‖ ≤
      3 * (2 * Real.pi * ‖ζ₀‖) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
    rw [← Finset.sum_sub_distrib]
    calc _ ≤ ∑ k : Fin 3, ‖(2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
            (∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
            (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
            (∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x)‖ := norm_sum_le _ _
      _ ≤ ∑ _k : Fin 3, (2 * Real.pi * ‖ζ₀‖) * (Real.sqrt ((2 * L) ^ 3) * δ_L2) := by
          refine Finset.sum_le_sum fun k _ => ?_
          rw [← mul_sub, norm_mul, ← integral_sub (hlin_int1 k) (hlin_int2 k)]
          have hc : ‖2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)‖ ≤ 2 * Real.pi * ‖ζ₀‖ := by
            rw [norm_mul, norm_mul, norm_mul, Complex.norm_ofNat, Complex.norm_real,
              Real.norm_eq_abs, abs_of_pos Real.pi_pos, Complex.norm_I, mul_one,
              Complex.norm_real, Real.norm_eq_abs]
            have hcs : |⟪b3 k, ζ₀⟫| ≤ ‖ζ₀‖ := by
              calc |⟪b3 k, ζ₀⟫| ≤ ‖b3 k‖ * ‖ζ₀‖ := abs_real_inner_le_norm _ _
                _ = ‖ζ₀‖ := by rw [b3.orthonormal.1 k, one_mul]
            exact mul_le_mul_of_nonneg_left hcs (by positivity)
          have hi : ‖∫ x in boxSetND b3 L, (((a_ε k x : ℝ) : ℂ) * E x -
              ((a k x : ℝ) : ℂ) * E x)‖ ≤ Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
            calc _ ≤ ∫ x in boxSetND b3 L, ‖((a_ε k x : ℝ) : ℂ) * E x -
                  ((a k x : ℝ) : ℂ) * E x‖ := norm_integral_le_integral_norm _
              _ = ∫ x in boxSetND b3 L, |a_ε k x - a k x| :=
                  setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => by
                    rw [← sub_mul, norm_mul, hE_norm x, mul_one, ← Complex.ofReal_sub,
                      Complex.norm_real, Real.norm_eq_abs]
              _ ≤ Real.sqrt ((2 * L) ^ 3) * δ_L2 := hL1_diff k
          exact mul_le_mul hc hi (norm_nonneg _) (by positivity)
      _ = 3 * (2 * Real.pi * ‖ζ₀‖) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by simp; ring
  have hq_int1 : IntegrableOn (fun x => ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x)
      (boxSetND b3 L) volume :=
    integrableOn_boxSetND_of_continuous b3 L
      ((Complex.continuous_ofReal.comp
        (continuous_finsetSum _ fun k _ => (haε_c k).pow 2)).mul hE_c)
  have hq_int2 : IntegrableOn (fun x => ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)
      (boxSetND b3 L) volume := by
    refine (integrableOn_boxSetND_real_of_continuous b3 L
      (continuous_const : Continuous fun _ : R3 => 3 * (K / (2 * c_min)) ^ 2)).mono'
      (((Complex.continuous_ofReal.comp_aestronglyMeasurable
        (Finset.aestronglyMeasurable_fun_sum _ fun k _ => (ha_sm k).pow 2)).mul
        hE_c.aestronglyMeasurable).restrict)
      (Eventually.of_forall fun x => ?_)
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x, mul_one,
      abs_of_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    calc _ ≤ ∑ _k : Fin 3, (K / (2 * c_min)) ^ 2 := Finset.sum_le_sum fun k _ => by
          rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (ha_bd k x) 2
      _ = 3 * (K / (2 * c_min)) ^ 2 := by simp
  have hq_bd : ‖(∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
      (∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)‖ ≤
      3 * (K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
    rw [← integral_sub hq_int1 hq_int2]
    have hi_norm : IntegrableOn (fun x => ‖((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x -
        ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x‖) (boxSetND b3 L) volume :=
      (hq_int1.sub hq_int2).norm
    have hi_rhs_k : ∀ k : Fin 3, IntegrableOn (fun x => (K / c_min) * |a_ε k x - a k x|)
        (boxSetND b3 L) volume := fun k => by
      have hi_d : IntegrableOn (fun x => |a_ε k x - a k x|) (boxSetND b3 L) volume := by
        refine (integrableOn_boxSetND_real_of_continuous b3 L
          (continuous_const : Continuous fun _ : R3 => K / c_min)).mono'
          ((continuous_abs.comp_aestronglyMeasurable
            ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).restrict)
          (Eventually.of_forall fun x => ?_)
        rw [Real.norm_of_nonneg (abs_nonneg _)]
        calc |a_ε k x - a k x| ≤ |a_ε k x| + |a k x| := abs_sub _ _
          _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
          _ = K / c_min := by ring
      exact hi_d.const_mul _
    calc _ ≤ ∫ x in boxSetND b3 L, ‖((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x -
            ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x‖ := norm_integral_le_integral_norm _
      _ ≤ ∫ x in boxSetND b3 L, ∑ k : Fin 3, (K / c_min) * |a_ε k x - a k x| :=
          setIntegral_mono_on hi_norm (integrable_finsetSum _ fun k _ => hi_rhs_k k)
            (measurableSet_boxSetND b3 L) fun x _ => by
            rw [← sub_mul, norm_mul, hE_norm x, mul_one, ← Complex.ofReal_sub,
              Complex.norm_real, Real.norm_eq_abs, ← Finset.sum_sub_distrib]
            refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
            have hdiff : (a_ε k x) ^ 2 - (a k x) ^ 2 = (a_ε k x + a k x) * (a_ε k x - a k x) := by
              ring
            rw [hdiff, abs_mul]
            have hsum_le : |a_ε k x + a k x| ≤ K / c_min := by
              calc |a_ε k x + a k x| ≤ |a_ε k x| + |a k x| := abs_add_le _ _
                _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
                _ = K / c_min := by ring
            exact mul_le_mul_of_nonneg_right hsum_le (abs_nonneg _)
      _ = ∑ k : Fin 3, (K / c_min) * ∫ x in boxSetND b3 L, |a_ε k x - a k x| := by
          rw [integral_finsetSum _ fun k _ => hi_rhs_k k]
          exact Finset.sum_congr rfl fun k _ => integral_const_mul _ _
      _ ≤ ∑ _k : Fin 3, (K / c_min) * (Real.sqrt ((2 * L) ^ 3) * δ_L2) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hL1_diff k) (by positivity)
      _ = 3 * (K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by simp; ring
  have hrew : ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) +
      ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
    ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) +
      ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x) =
    ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
      (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x)) +
    ((∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
      (∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)) := by ring
  change ‖((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) +
      ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
    ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ₀⟫ : ℂ)) *
        ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) +
      ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)‖ ≤ _
  rw [hrew]
  calc _ ≤ _ + _ := norm_add_le _ _
    _ ≤ 3 * (2 * Real.pi * ‖ζ₀‖) * Real.sqrt ((2 * L) ^ 3) * δ_L2 +
        3 * (K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := add_le_add hlin_bd hq_bd
    _ = 3 * (2 * Real.pi * ‖ζ₀‖ + K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by ring

/-- `L²` tail bound for the Haberman–Tataru high-frequency splitting of a mollified Lipschitz
conductivity `γ_ε = mollify3D ε γ` in terms of the `L²` mollification errors of the weak
gradient `a = g / (2γ)`. -/
private lemma mollify3D_b3GradLog_tail_L2_le {L r ε K c_min C_max δ_r δ_ε : ℝ}
    (hr : 0 < r) (hε : 0 < ε) (hK : 0 ≤ K) (hc_min : 0 < c_min)
    (_hδr : 0 ≤ δ_r) (_hδε : 0 ≤ δ_ε)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    {g : Fin 3 → R3 → ℝ} (hg_mem : ∀ k, MemLp (g k) 2 volume) (hg_bd : ∀ k x, |g k x| ≤ K)
    (hg_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h (g k) x)
    (k : Fin 3)
    (hr_L2 : ∫ x : R3, (mollify3D r (fun z => g k z / (2 * γ z)) x - g k x / (2 * γ x)) ^ 2 ≤
      δ_r ^ 2)
    (hε_L2 : ∫ x : R3, (b3GradLog (mollify3D ε γ) k x - g k x / (2 * γ x)) ^ 2 ≤ δ_ε ^ 2) :
    ∫ x in boxSetND b3 L,
      ‖((b3GradLog (mollify3D ε γ) k x -
          mollify3D r (b3GradLog (mollify3D ε γ) k) x : ℝ) : ℂ)‖ ^ 2 ≤
      6 * δ_ε ^ 2 + 3 * δ_r ^ 2 := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd 0).1.trans (hbnd 0).2)
  have hγ_pos : ∀ x, 0 < γ x := fun x => lt_of_lt_of_le hc_min (hbnd x).1
  have hγ_bd : ∀ z, |γ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd z).1], (hbnd z).2⟩
  have hm_cd : ContDiff ℝ 2 (mollify3D ε γ) :=
    (contDiff_mollify3D_two hε hCmax.le hγ_cont.aestronglyMeasurable hγ_bd).1
  have hm_bnd : ∀ x, c_min ≤ mollify3D ε γ x ∧ mollify3D ε γ x ≤ C_max :=
    mollify3D_bounds hε hγ_cont.aestronglyMeasurable hbnd
  have hm_pos : ∀ x, 0 < mollify3D ε γ x := fun x => lt_of_lt_of_le hc_min (hm_bnd x).1
  let a_ε : R3 → ℝ := b3GradLog (mollify3D ε γ) k
  let a : R3 → ℝ := fun x => g k x / (2 * γ x)
  let Δ : R3 → ℝ := fun x => a_ε x - a x
  have haε_c : Continuous a_ε := continuous_b3GradLog (hm_cd.of_le (by norm_num)) hm_pos k
  have haε_bd : ∀ x, |a_ε x| ≤ K / (2 * c_min) := fun x => by
    dsimp only [a_ε, b3GradLog]
    rw [abs_div, abs_of_pos (mul_pos two_pos (hm_pos x))]
    exact div_le_div₀ hK
      (abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ_cont.aestronglyMeasurable hγ_bd hlip k x)
      (by positivity) (mul_le_mul_of_nonneg_left (hm_bnd x).1 zero_le_two)
  have ha_bd : ∀ x, |a x| ≤ K / (2 * c_min) := fun x => by
    dsimp only [a]; rw [abs_div, abs_of_pos (mul_pos two_pos (hγ_pos x))]
    exact div_le_div₀ hK (hg_bd k x) (by positivity)
      (mul_le_mul_of_nonneg_left (hbnd x).1 zero_le_two)
  have ha_sm : AEStronglyMeasurable a volume := by
    have heq : a = fun x => g k x * (2 * γ x)⁻¹ := funext fun x => div_eq_mul_inv _ _
    rw [heq]
    exact (hg_mem k).aestronglyMeasurable.mul
      ((continuous_const.mul hγ_cont).inv₀ fun x =>
        (mul_pos two_pos (hγ_pos x)).ne').aestronglyMeasurable
  have ha_mem : MemLp a 2 volume := by
    refine ((hg_mem k).const_mul (1 / (2 * c_min))).mono ha_sm (Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_div, abs_of_pos (mul_pos two_pos (hγ_pos x)), Real.norm_eq_abs,
      abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 1 / (2 * c_min)), one_div_mul_eq_div]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
      (mul_le_mul_of_nonneg_left (hbnd x).1 zero_le_two)
  have hmg_c : Continuous (mollify3D ε (g k)) :=
    (contDiff_mollify3D_two hε hK (hg_mem k).aestronglyMeasurable (hg_bd k)).1.continuous
  have hmg_mem : MemLp (mollify3D ε (g k)) 2 volume :=
    (memLp_two_iff_integrable_sq_norm hmg_c.aestronglyMeasurable).mpr
      ((mollify3D_L2_le_L2 hε (hg_mem k)).1.congr (Eventually.of_forall fun x => by
        simp [Real.norm_eq_abs, sq_abs]))
  have haε_mem : MemLp a_ε 2 volume := by
    refine (hmg_mem.const_mul (1 / (2 * c_min))).mono haε_c.aestronglyMeasurable
      (Eventually.of_forall fun x => ?_)
    dsimp only [a_ε, b3GradLog]
    rw [hg_comm k ε hε x, Real.norm_eq_abs, abs_div, abs_of_pos (mul_pos two_pos (hm_pos x)),
      Real.norm_eq_abs, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 1 / (2 * c_min)),
      one_div_mul_eq_div]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
      (mul_le_mul_of_nonneg_left (hm_bnd x).1 zero_le_two)
  have hΔ_mem : MemLp Δ 2 volume := haε_mem.sub ha_mem
  have hm_lin : ∀ x : R3, mollify3D r a_ε x - mollify3D r a x = mollify3D r Δ x := fun x => by
    unfold mollify3D
    have hphi_int : Integrable (polyMollifier3D r) volume :=
      (contDiff_polyMollifier3D hr).continuous.integrable_of_hasCompactSupport
        (HasCompactSupport.of_support_subset_isCompact
          (isCompact_closedBall (0 : R3) (Real.sqrt 3 * r)) fun y hy => by
          rw [Metric.mem_closedBall, dist_zero_right]
          by_contra hgt; push Not at hgt
          exact hy (polyMollifier3D_eq_zero_of_norm_gt hr hgt))
    have hsub_mp : MeasurePreserving (fun y : R3 => x - y) (volume : Measure R3) volume := by
      have h1 : MeasurePreserving (fun y : R3 => x + -y) (volume : Measure R3) volume :=
        (measurePreserving_add_left (volume : Measure R3) x).comp
          (Measure.measurePreserving_neg (volume : Measure R3))
      simpa only [sub_eq_add_neg] using h1
    have hi1 : Integrable (fun y : R3 => polyMollifier3D r y * a_ε (x - y)) volume :=
      (hphi_int.mul_const (K / (2 * c_min))).mono'
        ((contDiff_polyMollifier3D hr).continuous.aestronglyMeasurable.mul
          (haε_c.comp (continuous_const.sub continuous_id)).aestronglyMeasurable)
        (Eventually.of_forall fun y => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (polyMollifier3D_nonneg hr y)]
          exact mul_le_mul_of_nonneg_left (haε_bd (x - y)) (polyMollifier3D_nonneg hr y))
    have hi2 : Integrable (fun y : R3 => polyMollifier3D r y * a (x - y)) volume :=
      (hphi_int.mul_const (K / (2 * c_min))).mono'
        ((contDiff_polyMollifier3D hr).continuous.aestronglyMeasurable.mul
          (ha_sm.comp_measurePreserving hsub_mp))
        (Eventually.of_forall fun y => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (polyMollifier3D_nonneg hr y)]
          exact mul_le_mul_of_nonneg_left (ha_bd (x - y)) (polyMollifier3D_nonneg hr y))
    rw [← integral_sub hi1 hi2]
    exact integral_congr_ae (Eventually.of_forall fun y => by dsimp only [Δ]; ring)
  have hi_Δ : Integrable (fun x : R3 => (Δ x) ^ 2) volume :=
    ((memLp_two_iff_integrable_sq_norm hΔ_mem.aestronglyMeasurable).mp hΔ_mem).congr
      (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hi_mΔ : Integrable (fun x : R3 => (mollify3D r Δ x) ^ 2) volume :=
    (mollify3D_L2_le_L2 hr hΔ_mem).1
  have hmΔ_le : ∫ x : R3, (mollify3D r Δ x) ^ 2 ≤ ∫ x : R3, (Δ x) ^ 2 :=
    (mollify3D_L2_le_L2 hr hΔ_mem).2
  have hma_c : Continuous (mollify3D r a) :=
    (contDiff_mollify3D_two hr (by positivity : 0 ≤ K / (2 * c_min)) ha_sm ha_bd).1.continuous
  have hma_mem : MemLp (mollify3D r a) 2 volume :=
    (memLp_two_iff_integrable_sq_norm hma_c.aestronglyMeasurable).mpr
      ((mollify3D_L2_le_L2 hr ha_mem).1.congr (Eventually.of_forall fun x => by
        simp [Real.norm_eq_abs, sq_abs]))
  have hi_ar : Integrable (fun x : R3 => (mollify3D r a x - a x) ^ 2) volume := by
    have hsub := hma_mem.sub ha_mem
    exact ((memLp_two_iff_integrable_sq_norm hsub.aestronglyMeasurable).mp hsub).congr
      (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hmaε_c : Continuous (mollify3D r a_ε) :=
    (contDiff_mollify3D_two hr (by positivity : 0 ≤ K / (2 * c_min))
      haε_c.aestronglyMeasurable haε_bd).1.continuous
  have hmaε_mem : MemLp (mollify3D r a_ε) 2 volume :=
    (memLp_two_iff_integrable_sq_norm hmaε_c.aestronglyMeasurable).mpr
      ((mollify3D_L2_le_L2 hr haε_mem).1.congr (Eventually.of_forall fun x => by
        simp [Real.norm_eq_abs, sq_abs]))
  have htail_mem : MemLp (fun x => a_ε x - mollify3D r a_ε x) 2 volume := haε_mem.sub hmaε_mem
  have hi_tail : Integrable (fun x : R3 => (a_ε x - mollify3D r a_ε x) ^ 2) volume :=
    ((memLp_two_iff_integrable_sq_norm htail_mem.aestronglyMeasurable).mp htail_mem).congr
      (Eventually.of_forall fun x => by simp [Real.norm_eq_abs, sq_abs])
  have hi_rhs1 : Integrable (fun x : R3 => 3 * (Δ x) ^ 2 + 3 * (mollify3D r a x - a x) ^ 2)
      volume := (hi_Δ.const_mul 3).add (hi_ar.const_mul 3)
  have hi_rhs : Integrable (fun x : R3 =>
      3 * (Δ x) ^ 2 + 3 * (mollify3D r a x - a x) ^ 2 + 3 * (mollify3D r Δ x) ^ 2) volume :=
    hi_rhs1.add (hi_mΔ.const_mul 3)
  have hbox_eq : ∫ x in boxSetND b3 L,
      ‖((a_ε x - mollify3D r a_ε x : ℝ) : ℂ)‖ ^ 2 =
      ∫ x in boxSetND b3 L, (a_ε x - mollify3D r a_ε x) ^ 2 :=
    setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => by
      rw [Complex.norm_real, Real.norm_eq_abs, sq_abs]
  rw [hbox_eq]
  have hpt : ∀ x : R3, (a_ε x - mollify3D r a_ε x) ^ 2 ≤
      3 * (Δ x) ^ 2 + 3 * (mollify3D r a x - a x) ^ 2 + 3 * (mollify3D r Δ x) ^ 2 := fun x => by
    have hsplit : a_ε x - mollify3D r a_ε x = Δ x - (mollify3D r a x - a x) - mollify3D r Δ x := by
      have hl := hm_lin x; dsimp only [Δ] at hl ⊢; linarith
    rw [hsplit]
    nlinarith [sq_nonneg (Δ x + (mollify3D r a x - a x)),
      sq_nonneg (Δ x + mollify3D r Δ x),
      sq_nonneg ((mollify3D r a x - a x) - mollify3D r Δ x)]
  calc ∫ x in boxSetND b3 L, (a_ε x - mollify3D r a_ε x) ^ 2
      ≤ ∫ x : R3, (a_ε x - mollify3D r a_ε x) ^ 2 :=
        setIntegral_le_integral hi_tail (Eventually.of_forall fun _ => sq_nonneg _)
    _ ≤ ∫ x : R3, (3 * (Δ x) ^ 2 + 3 * (mollify3D r a x - a x) ^ 2 +
          3 * (mollify3D r Δ x) ^ 2) := integral_mono hi_tail hi_rhs hpt
    _ = 3 * (∫ x : R3, (Δ x) ^ 2) + 3 * (∫ x : R3, (mollify3D r a x - a x) ^ 2) +
          3 * (∫ x : R3, (mollify3D r Δ x) ^ 2) := by
        rw [integral_add hi_rhs1 (hi_mΔ.const_mul 3), integral_add (hi_Δ.const_mul 3)
          (hi_ar.const_mul 3), integral_const_mul, integral_const_mul, integral_const_mul]
    _ ≤ 3 * δ_ε ^ 2 + 3 * δ_r ^ 2 + 3 * δ_ε ^ 2 := by
        have h1 : ∫ x : R3, (Δ x) ^ 2 ≤ δ_ε ^ 2 := hε_L2
        have h2 : ∫ x : R3, (mollify3D r a x - a x) ^ 2 ≤ δ_r ^ 2 := hr_L2
        have h3 : ∫ x : R3, (mollify3D r Δ x) ^ 2 ≤ δ_ε ^ 2 := hmΔ_le.trans h1
        linarith
    _ = 6 * δ_ε ^ 2 + 3 * δ_r ^ 2 := by ring

/-- Simultaneous splitting scale `r > 0` achieving `L²` mollification error `≤ δ_r²` for all six
weak log-gradient components `a₁ k, a₂ k` inside the geometric collar `√3 * r ≤ (L / 2 - R) / 4`. -/
private lemma exists_r_mollify_a_L2_sub_le {R L c_min C_max δ_r : ℝ}
    (hRL : 2 * R < L) (hc_min : 0 < c_min) (hδr : 0 < δ_r)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    {g₁ g₂ : Fin 3 → R3 → ℝ}
    (hg₁_mem : ∀ k, MemLp (g₁ k) 2 volume) (hg₂_mem : ∀ k, MemLp (g₂ k) 2 volume) :
    ∃ r > 0, Real.sqrt 3 * r ≤ (L / 2 - R) / 4 ∧
      (∀ k : Fin 3, ∫ x : R3,
        (mollify3D r (fun z => g₁ k z / (2 * γ₁ z)) x - g₁ k x / (2 * γ₁ x)) ^ 2 ≤ δ_r ^ 2) ∧
      (∀ k : Fin 3, ∫ x : R3,
        (mollify3D r (fun z => g₂ k z / (2 * γ₂ z)) x - g₂ k x / (2 * γ₂ x)) ^ 2 ≤ δ_r ^ 2) := by
  have ha_mem : ∀ {γ : R3 → ℝ} (hγ_c : Continuous γ) (hb : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
      {g : R3 → ℝ} (hg : MemLp g 2 volume),
      MemLp (fun z => g z / (2 * γ z)) 2 volume := by
    intro γ hγ_c hb g hg
    have hγ_pos : ∀ x, 0 < γ x := fun x => lt_of_lt_of_le hc_min (hb x).1
    have hsm : AEStronglyMeasurable (fun z => g z / (2 * γ z)) volume := by
      have heq : (fun z => g z / (2 * γ z)) = fun z => g z * (2 * γ z)⁻¹ :=
        funext fun z => div_eq_mul_inv _ _
      rw [heq]
      exact hg.aestronglyMeasurable.mul
        ((continuous_const.mul hγ_c).inv₀ fun x =>
          (mul_pos two_pos (hγ_pos x)).ne').aestronglyMeasurable
    refine (hg.const_mul (1 / (2 * c_min))).mono hsm (Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_div, abs_of_pos (mul_pos two_pos (hγ_pos x)), Real.norm_eq_abs,
      abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 1 / (2 * c_min)), one_div_mul_eq_div]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
      (mul_le_mul_of_nonneg_left (hb x).1 zero_le_two)
  have h1 : ∀ k : Fin 3, ∃ r₀ > 0, ∀ h : ℝ, 0 < h → h ≤ r₀ →
      ∫ x : R3, (mollify3D h (fun z => g₁ k z / (2 * γ₁ z)) x - g₁ k x / (2 * γ₁ x)) ^ 2 ≤
        δ_r ^ 2 :=
    fun k => exists_mollify3D_L2_sub_le (ha_mem hγ₁_cont hbnd₁ (hg₁_mem k)) (sq_pos_of_pos hδr)
  have h2 : ∀ k : Fin 3, ∃ r₀ > 0, ∀ h : ℝ, 0 < h → h ≤ r₀ →
      ∫ x : R3, (mollify3D h (fun z => g₂ k z / (2 * γ₂ z)) x - g₂ k x / (2 * γ₂ x)) ^ 2 ≤
        δ_r ^ 2 :=
    fun k => exists_mollify3D_L2_sub_le (ha_mem hγ₂_cont hbnd₂ (hg₂_mem k)) (sq_pos_of_pos hδr)
  choose r₁ hr₁_pos hr₁ using h1
  choose r₂ hr₂_pos hr₂ using h2
  set r_geom : ℝ := (L / 2 - R) / (4 * Real.sqrt 3)
  have hr_geom_pos : 0 < r_geom := by
    have hnum : 0 < L / 2 - R := by linarith
    dsimp only [r_geom]; positivity
  set r : ℝ := min r_geom
    (min (min (r₁ 0) (min (r₁ 1) (r₁ 2))) (min (r₂ 0) (min (r₂ 1) (r₂ 2))))
  have hr_pos : 0 < r :=
    lt_min hr_geom_pos (lt_min (lt_min (hr₁_pos 0) (lt_min (hr₁_pos 1) (hr₁_pos 2)))
      (lt_min (hr₂_pos 0) (lt_min (hr₂_pos 1) (hr₂_pos 2))))
  have hr_geom_le : Real.sqrt 3 * r ≤ (L / 2 - R) / 4 := by
    have hle : r ≤ r_geom := min_le_left _ _
    have hmul := mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg 3)
    have hcancel : Real.sqrt 3 * r_geom = (L / 2 - R) / 4 := by
      dsimp only [r_geom]
      field_simp [(Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne']
    exact hmul.trans_eq hcancel
  refine ⟨r, hr_pos, hr_geom_le, fun k => hr₁ k r hr_pos ?_, fun k => hr₂ k r hr_pos ?_⟩
  · fin_cases k
    · exact (min_le_right _ _).trans ((min_le_left _ _).trans (min_le_left _ _))
    · exact (min_le_right _ _).trans ((min_le_left _ _).trans
        ((min_le_right _ _).trans (min_le_left _ _)))
    · exact (min_le_right _ _).trans ((min_le_left _ _).trans
        ((min_le_right _ _).trans (min_le_right _ _)))
  · fin_cases k
    · exact (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
    · exact (min_le_right _ _).trans ((min_le_right _ _).trans
        ((min_le_right _ _).trans (min_le_left _ _)))
    · exact (min_le_right _ _).trans ((min_le_right _ _).trans
        ((min_le_right _ _).trans (min_le_right _ _)))

/-- Averaged Haberman–Tataru energy pigeonhole specialized to mollified Lipschitz conductivities
`(mollify3D ε γ₁, mollify3D ε γ₂)`. -/
private lemma exists_good_ht_params_mollify_3D
    {R L c_min C_max K r ε S δ_ht : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    (hr : 0 < r) (hε : 0 < ε) (hδht : 0 < δ_ht)
    (hRεr : R + Real.sqrt 3 * ε + Real.sqrt 3 * r < L / 2)
    (ζ₀ : R3)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hS1 : 1 ≤ S)
    (hSxi1 : 8 * ‖(2 * Real.pi) • ζ₀‖ ≤ S)
    (hSxi2 : (8 * ‖(2 * Real.pi) • ζ₀‖) ^ 2 ≤ S)
    (hd₁_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
      ‖((b3GradLog (mollify3D ε γ₁) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₁) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2)
    (hd₂_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
      ‖((b3GradLog (mollify3D ε γ₂) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₂) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2) :
    let C_p : ℝ := 24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L
    let M_g_base : ℝ := Real.sqrt ((2 * L) ^ 3) * (K / c_min + 1)
    let ξ := (2 * Real.pi) • ζ₀
    ∃ s ∈ Set.Ioc S (2 * S), ∃ θ ∈ Set.Ioc (0 : ℝ) (2 * Real.pi), ∃ τ ∈ tauBox3D L,
      (∀ k : Fin 3, htEnergy3D ξ s θ 1 L τ
        (fun x => ((b3GradLog (mollify3D ε γ₁) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₁) k) x : ℝ) : ℂ)) ≤
        ENNReal.ofReal (C_p * δ_ht ^ 2)) ∧
      (∀ k : Fin 3, htEnergy3D ξ s θ (-1) L τ
        (fun x => ((b3GradLog (mollify3D ε γ₂) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₂) k) x : ℝ) : ℂ)) ≤
        ENNReal.ofReal (C_p * δ_ht ^ 2)) ∧
      (∀ k : Fin 3, htEnergy3D ξ s θ 1 L τ
        (fun x => conj (((b3GradLog (mollify3D ε γ₁) k x -
          b3GradLog (mollify3D ε γ₂) k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)))) ≤
        ENNReal.ofReal (C_p * M_g_base ^ 2)) ∧
      (∀ k : Fin 3, htEnergy3D ξ s θ (-1) L τ
        (fun x => conj (((b3GradLog (mollify3D ε γ₁) k x -
          b3GradLog (mollify3D ε γ₂) k x : ℝ) : ℂ) *
          Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)))) ≤
        ENNReal.ofReal (C_p * M_g_base ^ 2)) := by
  intro C_p M_g_base ξ
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  have hγ₁_bd : ∀ z, |γ₁ z| ≤ C_max := fun z =>
    abs_le.mpr ⟨by linarith [(hbnd₁ z).1], (hbnd₁ z).2⟩
  have hγ₂_bd : ∀ z, |γ₂ z| ≤ C_max := fun z =>
    abs_le.mpr ⟨by linarith [(hbnd₂ z).1], (hbnd₂ z).2⟩
  set γ₁_ε := mollify3D ε γ₁
  set γ₂_ε := mollify3D ε γ₂
  set R_ε := R + Real.sqrt 3 * ε
  have hRL_ε : 2 * R_ε < L := by
    have : 0 < Real.sqrt 3 * r := by positivity
    dsimp only [R_ε]; linarith
  have hγ₁ε_c1 : ContDiff ℝ 1 γ₁_ε :=
    (contDiff_mollify3D_two hε hCmax.le hγ₁_cont.aestronglyMeasurable hγ₁_bd).1.of_le (by norm_num)
  have hγ₂ε_c1 : ContDiff ℝ 1 γ₂_ε :=
    (contDiff_mollify3D_two hε hCmax.le hγ₂_cont.aestronglyMeasurable hγ₂_bd).1.of_le (by norm_num)
  have hm₁_b : ∀ x, c_min ≤ γ₁_ε x ∧ γ₁_ε x ≤ C_max :=
    mollify3D_bounds hε hγ₁_cont.aestronglyMeasurable hbnd₁
  have hm₂_b : ∀ x, c_min ≤ γ₂_ε x ∧ γ₂_ε x ≤ C_max :=
    mollify3D_bounds hε hγ₂_cont.aestronglyMeasurable hbnd₂
  have hm₁_pos : ∀ x, 0 < γ₁_ε x := fun x => lt_of_lt_of_le hc_min (hm₁_b x).1
  have hm₂_pos : ∀ x, 0 < γ₂_ε x := fun x => lt_of_lt_of_le hc_min (hm₂_b x).1
  have hsupp₁_ε : tsupport (fun x => γ₁_ε x - 1) ⊆ Metric.closedBall (0 : R3) R_ε :=
    tsupport_mollify3D_sub_one_subset hε Set.Subset.rfl hsupp₁
  have hsupp₂_ε : tsupport (fun x => γ₂_ε x - 1) ⊆ Metric.closedBall (0 : R3) R_ε :=
    tsupport_mollify3D_sub_one_subset hε Set.Subset.rfl hsupp₂
  have hgrad₁_ε : ∀ x (k : Fin 3), |fderiv ℝ γ₁_ε x (b3 k)| ≤ K := fun x k =>
    abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ₁_cont.aestronglyMeasurable hγ₁_bd hlip₁ k x
  have hgrad₂_ε : ∀ x (k : Fin 3), |fderiv ℝ γ₂_ε x (b3 k)| ≤ K := fun x k =>
    abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ₂_cont.aestronglyMeasurable hγ₂_bd hlip₂ k x
  let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ))
  have hE_c : Continuous E := Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
  have hE_norm : ∀ x, ‖E x‖ = 1 := fun x => by
    dsimp only [E]
    have hre : (-2 * Real.pi * Complex.I * (⟪x, ζ₀⟫ : ℂ)).re = 0 := by simp [mul_assoc]
    rw [Complex.norm_exp, hre, Real.exp_zero]
  let d₁ : Fin 3 → R3 → ℂ := fun k x =>
    ((b3GradLog γ₁_ε k x - mollify3D r (b3GradLog γ₁_ε k) x : ℝ) : ℂ)
  let d₂ : Fin 3 → R3 → ℂ := fun k x =>
    ((b3GradLog γ₂_ε k x - mollify3D r (b3GradLog γ₂_ε k) x : ℝ) : ℂ)
  let g : Fin 3 → R3 → ℂ := fun k x =>
    conj (((b3GradLog γ₁_ε k x - b3GradLog γ₂_ε k x : ℝ) : ℂ) * E x)
  have hd_cont : ∀ {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ) (hb : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
      (hgr : ∀ x (k : Fin 3), |fderiv ℝ γ x (b3 k)| ≤ K) (k : Fin 3),
      Continuous (fun x => ((b3GradLog γ k x - mollify3D r (b3GradLog γ k) x : ℝ) : ℂ)) := by
    intro γ hγ hb hgr k
    have hp : ∀ z, 0 < γ z := fun z => lt_of_lt_of_le hc_min (hb z).1
    have ha_b : ∀ z, |b3GradLog γ k z| ≤ K / (2 * c_min) := fun z => by
      unfold b3GradLog; rw [abs_div, abs_of_pos (mul_pos two_pos (hp z))]
      exact div_le_div₀ hK (hgr z k) (by positivity)
        (mul_le_mul_of_nonneg_left (hb z).1 zero_le_two)
    have hm_c : Continuous (mollify3D r (b3GradLog γ k)) :=
      (contDiff_mollify3D_two hr (by positivity : 0 ≤ K / (2 * c_min))
        (continuous_b3GradLog hγ hp k).aestronglyMeasurable ha_b).1.continuous
    exact Complex.continuous_ofReal.comp ((continuous_b3GradLog hγ hp k).sub hm_c)
  have hd₁_c : ∀ k, Continuous (d₁ k) := hd_cont hγ₁ε_c1 hm₁_b hgrad₁_ε
  have hd₂_c : ∀ k, Continuous (d₂ k) := hd_cont hγ₂ε_c1 hm₂_b hgrad₂_ε
  have hg_c : ∀ k, Continuous (g k) := fun k =>
    Complex.continuous_conj.comp ((Complex.continuous_ofReal.comp
      ((continuous_b3GradLog hγ₁ε_c1 hm₁_pos k).sub
        (continuous_b3GradLog hγ₂ε_c1 hm₂_pos k))).mul hE_c)
  have h2Rεr : 2 * (R_ε + Real.sqrt 3 * r) < L := by dsimp only [R_ε]; linarith
  have hd_zero : ∀ {γ : R3 → ℝ}, (tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R_ε) →
      ∀ k x, x ∉ boxSetND b3 L →
        ((b3GradLog γ k x - mollify3D r (b3GradLog γ k) x : ℝ) : ℂ) = 0 := by
    intro γ hsp k x hx
    have hbig : R_ε + Real.sqrt 3 * r < ‖x‖ := by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND h2Rεr b3 (by
        rwa [Metric.mem_closedBall, dist_zero_right]))
    have hR_lt : R_ε < ‖x‖ :=
      lt_of_le_of_lt (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg 3) hr.le)) hbig
    rw [b3GradLog_eq_zero_of_notMem_closedBall hsp k hR_lt,
      mollify3D_eq_zero_outside hr
        (fun w hw => b3GradLog_eq_zero_of_notMem_closedBall hsp k hw) hbig]
    simp
  have hg_z : ∀ k x, x ∉ boxSetND b3 L → g k x = 0 := fun k x hx => by
    have hR_lt : R_ε < ‖x‖ := by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND hRL_ε b3 (by
        rwa [Metric.mem_closedBall, dist_zero_right]))
    dsimp only [g]
    rw [b3GradLog_eq_zero_of_notMem_closedBall hsupp₁_ε k hR_lt,
      b3GradLog_eq_zero_of_notMem_closedBall hsupp₂_ε k hR_lt]
    simp
  have hvol : ∫ _x in boxSetND b3 L, (1 : ℝ) ≤ (2 * L) ^ 3 := by
    have h1 := setIntegral_boxSetND_b3_le_torus_any b3 hL
      (continuous_const : Continuous fun _ : R3 => (1 : ℝ)) (fun _ => zero_le_one)
    simpa [Measure.real] using h1
  have hMg_base_pos : 0 < M_g_base := by dsimp only [M_g_base]; positivity
  have hg_L2 : ∀ k, ∫ x in boxSetND b3 L, ‖g k x‖ ^ 2 ≤ M_g_base ^ 2 := fun k => by
    have hi1 := integrableOn_boxSetND_real_of_continuous b3 L ((hg_c k).norm.pow 2)
    have hi2 := integrableOn_boxSetND_real_of_continuous b3 L
      (continuous_const : Continuous fun _ : R3 => (K / c_min + 1) ^ 2 * (1 : ℝ))
    calc ∫ x in boxSetND b3 L, ‖g k x‖ ^ 2
        ≤ ∫ _x in boxSetND b3 L, (K / c_min + 1) ^ 2 * (1 : ℝ) :=
          setIntegral_mono_on hi1 hi2 (measurableSet_boxSetND b3 L) fun x _ => by
            dsimp only [g]
            rw [RCLike.norm_conj, norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x,
              mul_one, mul_one]
            have h1 : |b3GradLog γ₁_ε k x| ≤ K / (2 * c_min) := by
              unfold b3GradLog; rw [abs_div, abs_of_pos (mul_pos two_pos (hm₁_pos x))]
              exact div_le_div₀ hK (hgrad₁_ε x k) (by positivity)
                (mul_le_mul_of_nonneg_left (hm₁_b x).1 zero_le_two)
            have h2 : |b3GradLog γ₂_ε k x| ≤ K / (2 * c_min) := by
              unfold b3GradLog; rw [abs_div, abs_of_pos (mul_pos two_pos (hm₂_pos x))]
              exact div_le_div₀ hK (hgrad₂_ε x k) (by positivity)
                (mul_le_mul_of_nonneg_left (hm₂_b x).1 zero_le_two)
            have h3 : |b3GradLog γ₁_ε k x - b3GradLog γ₂_ε k x| ≤ K / c_min + 1 := by
              have hsub := (abs_sub _ _).trans (add_le_add h1 h2)
              have heq : K / (2 * c_min) + K / (2 * c_min) = K / c_min := by ring
              linarith only [hsub, heq]
            exact pow_le_pow_left₀ (abs_nonneg _) h3 2
      _ = (K / c_min + 1) ^ 2 * ∫ _x in boxSetND b3 L, (1 : ℝ) := integral_const_mul _ _
      _ ≤ (K / c_min + 1) ^ 2 * (2 * L) ^ 3 := mul_le_mul_of_nonneg_left hvol (sq_nonneg _)
      _ = M_g_base ^ 2 := by
          dsimp only [M_g_base]
          rw [mul_pow (Real.sqrt ((2 * L) ^ 3)), Real.sq_sqrt (by positivity)]; ring
  exact exists_good_ht_params_3D ξ hL hS1 hSxi1 hSxi2 hδht hMg_base_pos
    hd₁_c hd₂_c hg_c (hd_zero hsupp₁_ε) (hd_zero hsupp₂_ε) hg_z hd₁_L2 hd₂_L2 hg_L2

/-- DtN perturbation gap on a pair of `C¹` CGO quasimodes for mollified Lipschitz conductivities. -/
private lemma dtn_gap_of_mollify_cgo_3D
    {L c_min C_max K ε S B₀ η s β : ℝ}
    (hL : 0 < L) (hc_min : 0 < c_min) (hK : 0 ≤ K) (hε : 0 < ε) (hB0 : 0 < B₀)
    (hs_pos : 0 < s) (hβ_pos : 0 < β) (hβ_le_3S : β ≤ 3 * S) (hβ_L : 2 * L / Real.pi ≤ β)
    (hS_pos : 0 < S)
    {ξ : R3} (hs_xi : ‖ξ‖ ≤ s) (hs_L : Real.pi / (8 * L) ≤ s) (hβ_eq : β = cgoBetaND ξ s)
    (θ : ℝ) {τ : Fin 3 → ℝ} (hτ : τ ∈ tauBox3D L)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hdtn : HasEqualWeakH1MeasurableAnisoDtN hL hc_min
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)))
    (hε_dtn : 24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) *
      (2 * (2 * (2 * L) ^ 3 * (12 * (3 * S) ^ 2 * (1 + B₀ ^ 2) +
        (32 * L * (3 * S) / Real.pi) * B₀ ^ 2)) *
        Real.exp (Real.sqrt 3 * L * (3 * S))) ≤ η / 8)
    {F₁ F₂ : Finset (Fin 3 → ℤ)} {c₁ c₂ : (Fin 3 → ℤ) → ℂ}
    (hc₁_w : ∑ n ∈ F₁, (htWeight3D ξ s θ 1 L τ n) ^ 2 * ‖c₁ n‖ ^ 2 ≤ B₀ ^ 2)
    (hc₂_w : ∑ n ∈ F₂, (htWeight3D ξ s θ (-1) L τ n) ^ 2 * ‖c₂ n‖ ^ 2 ≤ B₀ ^ 2)
    (hγ₁ε_c : Continuous (mollify3D ε γ₁)) (hγ₂ε_c : Continuous (mollify3D ε γ₂))
    (hm₁_b : ∀ x, c_min ≤ mollify3D ε γ₁ x ∧ mollify3D ε γ₁ x ≤ C_max)
    (hm₂_b : ∀ x, c_min ≤ mollify3D ε γ₂ x ∧ mollify3D ε γ₂ x ≤ C_max) :
    ‖weakIsoDtNPairingC hL hc_min hγ₁ε_c hm₁_b
        (embH1C L hL (tauFinWave3D ξ s θ 1 L τ F₁ c₁)
          ((contDiff_tauFinWave3D ξ s θ 1 L τ F₁ c₁).of_le (by norm_num)))
        (embH1C L hL (tauFinWave3D ξ s θ (-1) L τ F₂ c₂)
          ((contDiff_tauFinWave3D ξ s θ (-1) L τ F₂ c₂).of_le (by norm_num))) -
      weakIsoDtNPairingC hL hc_min hγ₂ε_c hm₂_b
        (embH1C L hL (tauFinWave3D ξ s θ 1 L τ F₁ c₁)
          ((contDiff_tauFinWave3D ξ s θ 1 L τ F₁ c₁).of_le (by norm_num)))
        (embH1C L hL (tauFinWave3D ξ s θ (-1) L τ F₂ c₂)
          ((contDiff_tauFinWave3D ξ s θ (-1) L τ F₂ c₂).of_le (by norm_num)))‖ ≤ η / 8 := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  set v₁ := tauFinWave3D ξ s θ 1 L τ F₁ c₁
  set v₂ := tauFinWave3D ξ s θ (-1) L τ F₂ c₂
  have hv₁ : ContDiff ℝ 2 v₁ := contDiff_tauFinWave3D ξ s θ 1 L τ F₁ c₁
  have hv₂ : ContDiff ℝ 2 v₂ := contDiff_tauFinWave3D ξ s θ (-1) L τ F₂ c₂
  set V₁ := embH1C L hL v₁ (hv₁.of_le (by norm_num))
  set V₂ := embH1C L hL v₂ (hv₂.of_le (by norm_num))
  set G_u := 2 * (2 * (2 * L) ^ 3 * (12 * (3 * S) ^ 2 * (1 + B₀ ^ 2) +
    (32 * L * (3 * S) / Real.pi) * B₀ ^ 2)) * Real.exp (Real.sqrt 3 * L * (3 * S))
  have hunit_le : ∀ {σ : ℝ} (hσ : σ ^ 2 = 1) {F : Finset (Fin 3 → ℤ)} {c : (Fin 3 → ℤ) → ℂ},
      (∑ n ∈ F, (htWeight3D ξ s θ σ L τ n) ^ 2 * ‖c n‖ ^ 2 ≤ B₀ ^ 2) →
      h1GradNormSqC L (embH1C L hL (tauFinWave3D ξ s θ σ L τ F c)
        ((contDiff_tauFinWave3D ξ s θ σ L τ F c).of_le (by norm_num))) ≤ G_u := by
    intro σ hσ F c hcw
    have hu := tau_fin_wave_h1_grad_bound_unit_3D ξ hL hs_pos hB0.le hs_xi hs_L θ hσ hτ hcw
    rw [← hβ_eq] at hu
    have hρ_le : (2 * L / (Real.pi * β)) * B₀ ^ 2 ≤ B₀ ^ 2 := by
      have h1 : 2 * L / (Real.pi * β) ≤ 1 := by
        rw [div_le_one (by positivity)]
        have := mul_le_mul_of_nonneg_left hβ_L Real.pi_pos.le
        rwa [mul_div_cancel₀ _ Real.pi_ne_zero] at this
      calc (2 * L / (Real.pi * β)) * B₀ ^ 2 ≤ 1 * B₀ ^ 2 :=
            mul_le_mul_of_nonneg_right h1 (sq_nonneg B₀)
        _ = B₀ ^ 2 := one_mul _
    have hG_le : (32 * L * β / Real.pi) * B₀ ^ 2 ≤ (32 * L * (3 * S) / Real.pi) * B₀ ^ 2 := by
      gcongr
    have hβ2_le : β ^ 2 ≤ (3 * S) ^ 2 := pow_le_pow_left₀ hβ_pos.le hβ_le_3S 2
    have hexp_le : Real.exp (Real.sqrt 3 * L * β) ≤ Real.exp (Real.sqrt 3 * L * (3 * S)) :=
      Real.exp_le_exp.mpr (by gcongr)
    refine hu.trans ?_
    dsimp only [G_u]
    refine mul_le_mul ?_ hexp_le (Real.exp_pos _).le (by positivity)
    gcongr
  have hV1_bd : h1GradNormSqC L V₁ ≤ G_u := hunit_le (by norm_num : (1 : ℝ) ^ 2 = 1) hc₁_w
  have hV2_bd : h1GradNormSqC L V₂ ≤ G_u := hunit_le (by norm_num : (-1 : ℝ) ^ 2 = 1) hc₂_w
  have hraw := norm_weakIsoDtNPairingC_mollify_sub_le hL hc_min hK hε hγ₁_cont hγ₂_cont
    hbnd₁ hbnd₂ hlip₁ hlip₂ hdtn hv₁ hv₂
  dsimp only at hraw
  have hprod_le : Real.sqrt (h1GradNormSqC L V₁) * Real.sqrt (h1GradNormSqC L V₂) ≤ G_u := by
    calc Real.sqrt (h1GradNormSqC L V₁) * Real.sqrt (h1GradNormSqC L V₂)
        ≤ Real.sqrt G_u * Real.sqrt G_u :=
          mul_le_mul (Real.sqrt_le_sqrt hV1_bd) (Real.sqrt_le_sqrt hV2_bd)
            (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      _ = G_u := Real.mul_self_sqrt (by dsimp only [G_u]; positivity)
  have hstep : 24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) *
      Real.sqrt (h1GradNormSqC L V₁) * Real.sqrt (h1GradNormSqC L V₂) ≤
      24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) * G_u := by
    rw [mul_assoc (24 * (K * Real.sqrt 3 * ε) * (C_max / c_min))]
    exact mul_le_mul_of_nonneg_left hprod_le (by positivity)
  exact (hraw.trans hstep).trans hε_dtn

/-- Inner Haberman–Tataru assembly step for fixed `(r, S, ε, B₀, δ_ht, η)`: invokes the averaged
energy pigeonhole, builds both `C¹` CGO quasimodes for `(mollify3D ε γ₁, mollify3D ε γ₂)`, and
applies the five-term Alessandrini bound with explicit DtN perturbation gap. -/
private lemma distLiouvilleFourier3D_mollify_sub_le_of_params
    {R L c_min C_max K r ε S B₀ δ_ht η : ℝ}
    (hL : 0 < L) (_hR : 0 < R) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    (hr : 0 < r) (hε : 0 < ε) (hB0 : 0 < B₀) (hδht : 0 < δ_ht) (hη : 0 < η)
    (hsmall : (144 * L / Real.pi) * (K / c_min) ≤ 1 / 4)
    (hRεr : R + Real.sqrt 3 * ε + Real.sqrt 3 * r < L / 2)
    (ζ₀ : R3)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max) (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hdtn : HasEqualWeakH1MeasurableAnisoDtN hL hc_min
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)))
    (hS1 : 1 ≤ S)
    (hSxi1 : 8 * ‖(2 * Real.pi) • ζ₀‖ ≤ S)
    (hSxi2 : (8 * ‖(2 * Real.pi) • ζ₀‖) ^ 2 ≤ S)
    (hSL : Real.pi / (8 * L) ≤ S)
    (hS2L : 2 * L / Real.pi ≤ S)
    (hSq : (8 * L / Real.pi) *
      (3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) + 3 * (K / (2 * c_min)) ^ 2 + 1) ≤ S)
    (hSAS : (4 * (3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) +
      3 * (K / (2 * c_min)) ^ 2 + 1) / B₀) ^ 2 * (2 * L / Real.pi) ≤ S)
    (hSAW : (8 * ((2 * Real.pi * ‖ζ₀‖ * (3 * (K / c_min)) + 6 * (K / (2 * c_min)) ^ 2) *
      (2 * L) ^ 3 * (2 * B₀ + B₀ ^ 2) + 1) / η) ^ 2 * (2 * L / Real.pi) ≤ S)
    (hB_term : 18 * (2 * L) ^ 3 *
      (Real.sqrt (24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L) *
        (Real.sqrt ((2 * L) ^ 3) * (K / c_min + 1))) * B₀ ≤ η / 8)
    (hC_term : 2 * (Real.sqrt 3 * (K / c_min)) * (2 * L) ^ 3 * (8 * L / Real.pi) * B₀ ^ 2 ≤ η / 8)
    (hδ_B0 : 18 * Real.sqrt (24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L) * δ_ht ≤ B₀ / 2)
    (hε_dtn : 24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) *
      (2 * (2 * (2 * L) ^ 3 * (12 * (3 * S) ^ 2 * (1 + B₀ ^ 2) +
        (32 * L * (3 * S) / Real.pi) * B₀ ^ 2)) *
        Real.exp (Real.sqrt 3 * L * (3 * S))) ≤ η / 8)
    (hd₁_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
      ‖((b3GradLog (mollify3D ε γ₁) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₁) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2)
    (hd₂_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
      ‖((b3GradLog (mollify3D ε γ₂) k x -
          mollify3D r (b3GradLog (mollify3D ε γ₂) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2) :
    ‖distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
      distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀‖ ≤ 5 * η / 8 := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  have hγ₁_bd : ∀ z, |γ₁ z| ≤ C_max := fun z =>
    abs_le.mpr ⟨by linarith [(hbnd₁ z).1], (hbnd₁ z).2⟩
  have hγ₂_bd : ∀ z, |γ₂ z| ≤ C_max := fun z =>
    abs_le.mpr ⟨by linarith [(hbnd₂ z).1], (hbnd₂ z).2⟩
  set γ₁_ε := mollify3D ε γ₁
  set γ₂_ε := mollify3D ε γ₂
  set R_ε := R + Real.sqrt 3 * ε
  have hRε_nn : 0 ≤ R_ε := by dsimp only [R_ε]; positivity
  have hRL_ε : 2 * R_ε < L := by
    have : 0 < Real.sqrt 3 * r := by positivity
    dsimp only [R_ε]; linarith
  have hγ₁ε_c1 : ContDiff ℝ 1 γ₁_ε :=
    (contDiff_mollify3D_two hε hCmax.le hγ₁_cont.aestronglyMeasurable hγ₁_bd).1.of_le (by norm_num)
  have hγ₂ε_c1 : ContDiff ℝ 1 γ₂_ε :=
    (contDiff_mollify3D_two hε hCmax.le hγ₂_cont.aestronglyMeasurable hγ₂_bd).1.of_le (by norm_num)
  have hm₁_b : ∀ x, c_min ≤ γ₁_ε x ∧ γ₁_ε x ≤ C_max :=
    mollify3D_bounds hε hγ₁_cont.aestronglyMeasurable hbnd₁
  have hm₂_b : ∀ x, c_min ≤ γ₂_ε x ∧ γ₂_ε x ≤ C_max :=
    mollify3D_bounds hε hγ₂_cont.aestronglyMeasurable hbnd₂
  have hsupp₁_ε : tsupport (fun x => γ₁_ε x - 1) ⊆ Metric.closedBall (0 : R3) R_ε :=
    tsupport_mollify3D_sub_one_subset hε Set.Subset.rfl hsupp₁
  have hsupp₂_ε : tsupport (fun x => γ₂_ε x - 1) ⊆ Metric.closedBall (0 : R3) R_ε :=
    tsupport_mollify3D_sub_one_subset hε Set.Subset.rfl hsupp₂
  have hgrad₁_ε : ∀ x (k : Fin 3), |fderiv ℝ γ₁_ε x (b3 k)| ≤ K := fun x k =>
    abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ₁_cont.aestronglyMeasurable hγ₁_bd hlip₁ k x
  have hgrad₂_ε : ∀ x (k : Fin 3), |fderiv ℝ γ₂_ε x (b3 k)| ≤ K := fun x k =>
    abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ₂_cont.aestronglyMeasurable hγ₂_bd hlip₂ k x
  set ξ := (2 * Real.pi) • ζ₀
  set M_a := K / c_min
  set M_q0 := 6 * (K / (2 * c_min)) ^ 2
  set W₀ := 2 * Real.pi * ‖ζ₀‖ * (3 * M_a) + M_q0
  set M_q := 3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) + 3 * (K / (2 * c_min)) ^ 2
  set M_g_base : ℝ := Real.sqrt ((2 * L) ^ 3) * (M_a + 1)
  have hMq_nn : 0 ≤ M_q := by dsimp only [M_q]; positivity
  have hMq1_pos : 0 < M_q + 1 := by linarith only [hMq_nn]
  have hd_unif : ∀ {γ : R3 → ℝ} (hγ : ContDiff ℝ 1 γ) (hb : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
      (hgr : ∀ x (k : Fin 3), |fderiv ℝ γ x (b3 k)| ≤ K) (k : Fin 3) (x : R3),
      |b3GradLog γ k x - mollify3D r (b3GradLog γ k) x| ≤ K / c_min := by
    intro γ hγ hb hgr k x
    have hp : ∀ z, 0 < γ z := fun z => lt_of_lt_of_le hc_min (hb z).1
    have ha_b : ∀ z, |b3GradLog γ k z| ≤ K / (2 * c_min) := fun z => by
      unfold b3GradLog; rw [abs_div, abs_of_pos (mul_pos two_pos (hp z))]
      exact div_le_div₀ hK (hgr z k) (by positivity)
        (mul_le_mul_of_nonneg_left (hb z).1 zero_le_two)
    have hm_b := mollify3D_bounds hr (continuous_b3GradLog hγ hp k).aestronglyMeasurable
      (fun z => abs_le.mp (ha_b z)) x
    have hma_b : |mollify3D r (b3GradLog γ k) x| ≤ K / (2 * c_min) := abs_le.mpr hm_b
    calc |b3GradLog γ k x - mollify3D r (b3GradLog γ k) x|
        ≤ |b3GradLog γ k x| + |mollify3D r (b3GradLog γ k) x| := abs_sub _ _
      _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (ha_b x) hma_b
      _ = K / c_min := by ring
  obtain ⟨s, hs_mem, θ, _, τ, hτ, hEd₁, hEd₂, hgE₁, hgE₂⟩ :=
    exists_good_ht_params_mollify_3D hL hc_min hK hr hε hδht hRεr ζ₀ hγ₁_cont hγ₂_cont
      hsupp₁ hsupp₂ hbnd₁ hbnd₂ hlip₁ hlip₂ hS1 hSxi1 hSxi2 hd₁_L2 hd₂_L2
  have hS_lt_s : S < s := hs_mem.1
  have hs_le_2S : s ≤ 2 * S := hs_mem.2
  have hs_pos : 0 < s := lt_of_lt_of_le zero_lt_one (hS1.trans hS_lt_s.le)
  have hs_xi : ‖ξ‖ ≤ s := by linarith only [hSxi1, hS_lt_s, norm_nonneg ξ]
  have hs_L : Real.pi / (8 * L) ≤ s := hSL.trans hS_lt_s.le
  set β := cgoBetaND ξ s
  have hβ_pos : 0 < β := cgoBetaND_pos ξ hs_pos
  have hs_le_β : s ≤ β := by
    change s ≤ Real.sqrt (s ^ 2 + ‖ξ‖ ^ 2 / 4)
    calc s = Real.sqrt (s ^ 2) := (Real.sqrt_sq hs_pos.le).symm
      _ ≤ Real.sqrt (s ^ 2 + ‖ξ‖ ^ 2 / 4) :=
          Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))
  have hS_lt_β : S < β := lt_of_lt_of_le hS_lt_s hs_le_β
  have hβ_le_3S : β ≤ 3 * S := by
    change Real.sqrt (s ^ 2 + ‖ξ‖ ^ 2 / 4) ≤ 3 * S
    have hS_pos : 0 < S := lt_of_lt_of_le zero_lt_one hS1
    have hsq : s ^ 2 + ‖ξ‖ ^ 2 / 4 ≤ (3 * S) ^ 2 := by
      have h1 : s ^ 2 ≤ (2 * S) ^ 2 := pow_le_pow_left₀ hs_pos.le hs_le_2S 2
      have h2 : ‖ξ‖ ^ 2 ≤ S ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) (by linarith only [hSxi1, norm_nonneg ξ]) 2
      nlinarith
    calc Real.sqrt (s ^ 2 + ‖ξ‖ ^ 2 / 4) ≤ Real.sqrt ((3 * S) ^ 2) := Real.sqrt_le_sqrt hsq
      _ = 3 * S := Real.sqrt_sq (by positivity)
  have hβ_L : 2 * L / Real.pi ≤ β := hS2L.trans hS_lt_β.le
  have hC_p_pos : 0 < 24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L := by
    unfold htAvgConst3D htPointwiseAvgConst
    have h200 : (0 : ℝ) < max (2 * L / Real.pi) 200 :=
      lt_of_lt_of_le (by norm_num) (le_max_right _ _)
    positivity
  set C_p : ℝ := 24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L
  have hS_pos : 0 < S := lt_of_lt_of_le zero_lt_one hS1
  have hcontr_q : (2 * L / (Real.pi * β)) * M_q ≤ 1 / 4 := by
    have h1 : (2 * L / (Real.pi * β)) * M_q ≤ (2 * L / (Real.pi * S)) * (M_q + 1) :=
      mul_le_mul (div_le_div_of_nonneg_left (by positivity) (by positivity)
        (mul_le_mul_of_nonneg_left hS_lt_β.le Real.pi_pos.le))
        (le_add_of_nonneg_right zero_le_one) hMq_nn (by positivity)
    have h2 : (2 * L / (Real.pi * S)) * (M_q + 1) ≤ 1 / 4 := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      have h3 := mul_le_mul_of_nonneg_left hSq Real.pi_pos.le
      have h4 : Real.pi * ((8 * L / Real.pi) * (M_q + 1)) = 8 * L * (M_q + 1) := by
        field_simp [Real.pi_ne_zero]
      linarith only [h3, h4]
    exact h1.trans h2
  have hsqrt_le_AS : 2 * Real.sqrt (2 * L / (Real.pi * β)) * M_q ≤ B₀ / 2 := by
    have h1 : 2 * L / (Real.pi * β) ≤ (B₀ / (4 * (M_q + 1))) ^ 2 := by
      refine (div_le_div_of_nonneg_left (by positivity) (by positivity)
        (mul_le_mul_of_nonneg_left hS_lt_β.le Real.pi_pos.le)).trans ?_
      rw [div_le_iff₀ (by positivity)]
      have hA : (4 * (M_q + 1) / B₀) ^ 2 * (2 * L / Real.pi) * (B₀ / (4 * (M_q + 1))) ^ 2 =
          2 * L / Real.pi := by field_simp [hB0.ne', hMq1_pos.ne', Real.pi_ne_zero]
      have hmul := mul_le_mul_of_nonneg_right hSAS (sq_nonneg (B₀ / (4 * (M_q + 1))))
      rw [hA] at hmul
      have hpi := mul_le_mul_of_nonneg_left hmul Real.pi_pos.le
      rw [mul_div_cancel₀ _ Real.pi_ne_zero] at hpi
      linarith only [hpi]
    have hrt : Real.sqrt (2 * L / (Real.pi * β)) ≤ B₀ / (4 * (M_q + 1)) := by
      calc _ ≤ Real.sqrt ((B₀ / (4 * (M_q + 1))) ^ 2) := Real.sqrt_le_sqrt h1
        _ = B₀ / (4 * (M_q + 1)) := Real.sqrt_sq (by positivity)
    calc 2 * Real.sqrt (2 * L / (Real.pi * β)) * M_q
        ≤ 2 * (B₀ / (4 * (M_q + 1))) * (M_q + 1) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hrt zero_le_two)
            (le_add_of_nonneg_right zero_le_one) hMq_nn (by positivity)
      _ = B₀ / 2 := by field_simp [hMq1_pos.ne']; ring
  have htermA_le : W₀ * (2 * L) ^ 3 * (2 * B₀ + B₀ ^ 2) * Real.sqrt (2 * L / (Real.pi * β)) ≤
      η / 8 := by
    set W_tot := W₀ * (2 * L) ^ 3 * (2 * B₀ + B₀ ^ 2)
    have hWt_nn : 0 ≤ W_tot := by dsimp only [W_tot, W₀, M_a, M_q0]; positivity
    have hWt1_pos : 0 < W_tot + 1 := by linarith only [hWt_nn]
    have h1 : 2 * L / (Real.pi * β) ≤ (η / (8 * (W_tot + 1))) ^ 2 := by
      refine (div_le_div_of_nonneg_left (by positivity) (by positivity)
        (mul_le_mul_of_nonneg_left hS_lt_β.le Real.pi_pos.le)).trans ?_
      rw [div_le_iff₀ (by positivity)]
      have hA : (8 * (W_tot + 1) / η) ^ 2 * (2 * L / Real.pi) * (η / (8 * (W_tot + 1))) ^ 2 =
          2 * L / Real.pi := by field_simp [hη.ne', hWt1_pos.ne', Real.pi_ne_zero]
      have hmul := mul_le_mul_of_nonneg_right hSAW (sq_nonneg (η / (8 * (W_tot + 1))))
      rw [hA] at hmul
      have hpi := mul_le_mul_of_nonneg_left hmul Real.pi_pos.le
      rw [mul_div_cancel₀ _ Real.pi_ne_zero] at hpi
      linarith only [hpi]
    have hrt : Real.sqrt (2 * L / (Real.pi * β)) ≤ η / (8 * (W_tot + 1)) := by
      calc _ ≤ Real.sqrt ((η / (8 * (W_tot + 1))) ^ 2) := Real.sqrt_le_sqrt h1
        _ = η / (8 * (W_tot + 1)) := Real.sqrt_sq (by positivity)
    calc W_tot * Real.sqrt (2 * L / (Real.pi * β))
        ≤ (W_tot + 1) * (η / (8 * (W_tot + 1))) :=
          mul_le_mul (le_add_of_nonneg_right zero_le_one) hrt (Real.sqrt_nonneg _) hWt1_pos.le
      _ = η / 8 := by field_simp [hWt1_pos.ne']
  -- Build both C¹ CGO quasimodes for (γ₁_ε, γ₂_ε)
  set ρ_sq := (2 * L / (Real.pi * β)) * B₀ ^ 2
  set G_sq := (32 * L * β / Real.pi) * B₀ ^ 2
  set G_bd := ((3 * K ^ 2 / (2 * c_min ^ 3)) * (2 * (2 * L) ^ 3 * (1 + ρ_sq)) +
    (2 / c_min) * (2 * (2 * L) ^ 3 * (12 * β ^ 2 * (1 + ρ_sq) + G_sq))) *
    Real.exp (Real.sqrt 3 * L * β)
  have hGbd_nn : 0 ≤ G_bd := by dsimp only [G_bd, ρ_sq, G_sq]; positivity
  set ε_lift := η / (8 * (4 * C_max * Real.sqrt G_bd + 1))
  have hε_lift_pos : 0 < ε_lift := by dsimp only [ε_lift]; positivity
  have hBw_comb : 18 * Real.sqrt (C_p * δ_ht ^ 2) + 2 * Real.sqrt (2 * L / (Real.pi * β)) * M_q ≤
      B₀ := by
    have hrt : Real.sqrt (C_p * δ_ht ^ 2) = Real.sqrt C_p * δ_ht := by
      rw [Real.sqrt_mul hC_p_pos.le, Real.sqrt_sq hδht.le]
    rw [hrt]; linarith only [hδ_B0, hsqrt_le_AS]
  have hBw_sq : (18 * Real.sqrt (C_p * δ_ht ^ 2) + 2 * Real.sqrt (2 * L / (Real.pi * β)) * M_q) ^ 2
      ≤ B₀ ^ 2 := pow_le_pow_left₀ (by positivity) hBw_comb 2
  obtain ⟨F₁, c₁, hlift₁, hc₁_raw⟩ := ht_c1_cgo_quasimode_exists_3D ξ hL hRε_nn hRL_ε hr hRεr
    hc_min hs_pos hs_xi hs_L θ (by norm_num : (1 : ℝ) ^ 2 = 1) hτ hγ₁ε_c1 hsupp₁_ε hm₁_b
    (by positivity : 0 ≤ K / c_min) hMq_nn (by positivity : 0 ≤ C_p * δ_ht ^ 2) hε_lift_pos
    (hd_unif hγ₁ε_c1 hm₁_b hgrad₁_ε)
    (fun x => abs_fderiv_mollify3D_b3GradLog_le hr hK hc_min hγ₁ε_c1 (fun z => (hm₁_b z).1)
      hgrad₁_ε x)
    hEd₁ hsmall hcontr_q
  obtain ⟨F₂, c₂, hlift₂, hc₂_raw⟩ := ht_c1_cgo_quasimode_exists_3D ξ hL hRε_nn hRL_ε hr hRεr
    hc_min hs_pos hs_xi hs_L θ (by norm_num : (-1 : ℝ) ^ 2 = 1) hτ hγ₂ε_c1 hsupp₂_ε hm₂_b
    (by positivity : 0 ≤ K / c_min) hMq_nn (by positivity : 0 ≤ C_p * δ_ht ^ 2) hε_lift_pos
    (hd_unif hγ₂ε_c1 hm₂_b hgrad₂_ε)
    (fun x => abs_fderiv_mollify3D_b3GradLog_le hr hK hc_min hγ₂ε_c1 (fun z => (hm₂_b z).1)
      hgrad₂_ε x)
    hEd₂ hsmall hcontr_q
  have hc₁_w : ∑ n ∈ F₁, (htWeight3D ξ s θ 1 L τ n) ^ 2 * ‖c₁ n‖ ^ 2 ≤ B₀ ^ 2 :=
    hc₁_raw.trans hBw_sq
  have hc₂_w : ∑ n ∈ F₂, (htWeight3D ξ s θ (-1) L τ n) ^ 2 * ‖c₂ n‖ ^ 2 ≤ B₀ ^ 2 :=
    hc₂_raw.trans hBw_sq
  -- Bound the DtN perturbation gap on the CGO pair (V₁, V₂) by η / 8
  have hdtn_gap := dtn_gap_of_mollify_cgo_3D hL hc_min hK hε hB0 hs_pos hβ_pos hβ_le_3S hβ_L
    hS_pos hs_xi hs_L rfl θ hτ hγ₁_cont hγ₂_cont hbnd₁ hbnd₂ hlip₁ hlip₂ hdtn hε_dtn
    hc₁_w hc₂_w hγ₁ε_c1.continuous hγ₂ε_c1.continuous hm₁_b hm₂_b
  -- Apply the 5-term approximate Alessandrini bound with D_dtn = η / 8
  set M_g : ℝ := Real.sqrt C_p * M_g_base
  have hMg_nn : 0 ≤ M_g := by dsimp only [M_g]; positivity
  have hMg_sq : C_p * (Real.sqrt ((2 * L) ^ 3) * (K / c_min + 1)) ^ 2 = M_g ^ 2 := by
    dsimp only [M_g, M_g_base, M_a]
    rw [mul_pow (Real.sqrt C_p), Real.sq_sqrt hC_p_pos.le]
  have happrox := distLiouvilleFourier3D_sub_approx_with_dtn_gap_3D hL hRε_nn hRL_ε hc_min hK
    hs_pos hB0.le hMg_nn hε_lift_pos.le ζ₀ hs_xi hs_L hβ_L θ hτ
    hγ₁ε_c1 hγ₂ε_c1 hsupp₁_ε hsupp₂_ε hm₁_b hm₂_b (fun x _ k => hgrad₁_ε x k)
    (fun x _ k => hgrad₂_ε x k) hc₁_w hc₂_w
    (fun k => by rw [← hMg_sq]; exact hgE₁ k) (fun k => by rw [← hMg_sq]; exact hgE₂ k)
    hlift₁ hlift₂ hdtn_gap
  dsimp only at happrox
  have hlift_bd : 4 * C_max * Real.sqrt G_bd * ε_lift ≤ η / 8 := by
    have hden : 0 < 4 * C_max * Real.sqrt G_bd + 1 := by positivity
    calc 4 * C_max * Real.sqrt G_bd * (η / (8 * (4 * C_max * Real.sqrt G_bd + 1)))
        ≤ (4 * C_max * Real.sqrt G_bd + 1) * (η / (8 * (4 * C_max * Real.sqrt G_bd + 1))) :=
          mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (by positivity)
      _ = η / 8 := by field_simp [hden.ne']
  linarith only [happrox, hlift_bd, htermA_le, hB_term, hC_term]

/-- **Haberman–Tataru Weak Distributional Liouville Fourier Identity for Small-Lipschitz
Conductivities (`W^{1,∞} \ C¹`):**
if two raw `K`-Lipschitz conductivities `γ₁, γ₂` with `c_min ≤ γ_j ≤ C_max`,
`tsupport (γ_j - 1) ⊆ closedBall 0 R`, `2 * R < L`, and
`(144 * L / π) * (K / c_min) ≤ 1 / 4` share their measurable weak `H¹(Q_L)` conormal DtN map,
then their weak distributional Liouville Fourier transforms (using their weak `L²` gradients
`g₁, g₂`) agree identically at EVERY frequency `ζ₀ ∈ ℝ³`! -/
theorem distLiouvilleFourier3D_weak_eq_of_small_lip_dtn_3D {R L c_min C_max K : ℝ}
    (hL : 0 < L) (hR : 0 < R) (hRL : 2 * R < L) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    (hsmall : (144 * L / Real.pi) * (K / c_min) ≤ 1 / 4)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max)
    (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    {g₁ g₂ : Fin 3 → R3 → ℝ}
    (hg₁_mem : ∀ k, MemLp (g₁ k) 2 volume) (hg₂_mem : ∀ k, MemLp (g₂ k) 2 volume)
    (hg₁_bd : ∀ k x, |g₁ k x| ≤ K) (hg₂_bd : ∀ k x, |g₂ k x| ≤ K)
    (hg₁_supp : ∀ k x, R < ‖x‖ → g₁ k x = 0) (hg₂_supp : ∀ k x, R < ‖x‖ → g₂ k x = 0)
    (hg₁_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ₁) x (b3 k) = mollify3D h (g₁ k) x)
    (hg₂_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ₂) x (b3 k) = mollify3D h (g₂ k) x)
    (hdtn : HasEqualWeakH1MeasurableAnisoDtN hL hc_min
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂)))
    (ζ₀ : R3) :
    distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀ = distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀ := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  have hnorm_zero : ‖distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀ -
      distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀‖ = 0 := by
    refine le_antisymm (le_of_forall_pos_le_add fun η hη => ?_) (norm_nonneg _)
    rw [zero_add]
    set ξ := (2 * Real.pi) • ζ₀
    set M_a := K / c_min
    set M_q0 := 6 * (K / (2 * c_min)) ^ 2
    set W₀ := 2 * Real.pi * ‖ζ₀‖ * (3 * M_a) + M_q0
    set C_p : ℝ := 24 * (2 * L / Real.pi) ^ 3 * htAvgConst3D L
    have hCp_pos : 0 < C_p := by
      dsimp only [C_p]; unfold htAvgConst3D htPointwiseAvgConst
      have h200 : (0 : ℝ) < max (2 * L / Real.pi) 200 :=
        lt_of_lt_of_le (by norm_num) (le_max_right _ _)
      positivity
    set M_g := Real.sqrt C_p * (Real.sqrt ((2 * L) ^ 3) * (M_a + 1))
    set D_B := 18 * (2 * L) ^ 3 * M_g + 1
    set D_C := 2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) + 1
    have hDB_pos : 0 < D_B := by dsimp only [D_B, M_g, M_a]; positivity
    have hDC_pos : 0 < D_C := by dsimp only [D_C, M_a]; positivity
    set B₀ := min 1 (min (η / (8 * D_B)) (η / (8 * D_C)))
    have hB0_pos : 0 < B₀ := lt_min zero_lt_one (lt_min (by positivity) (by positivity))
    have hB0_le1 : B₀ ≤ 1 := min_le_left _ _
    have hB_term : 18 * (2 * L) ^ 3 * M_g * B₀ ≤ η / 8 := by
      have hle : B₀ ≤ η / (8 * D_B) := (min_le_right _ _).trans (min_le_left _ _)
      calc 18 * (2 * L) ^ 3 * M_g * B₀ ≤ D_B * (η / (8 * D_B)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) hle hB0_pos.le hDB_pos.le
        _ = η / 8 := by field_simp [hDB_pos.ne']
    have hC_term : 2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) * B₀ ^ 2 ≤ η / 8 := by
      have hle : B₀ ≤ η / (8 * D_C) := (min_le_right _ _).trans (min_le_right _ _)
      have hsq : B₀ ^ 2 ≤ B₀ := by nlinarith
      calc 2 * (Real.sqrt 3 * M_a) * (2 * L) ^ 3 * (8 * L / Real.pi) * B₀ ^ 2
          ≤ D_C * (η / (8 * D_C)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) (hsq.trans hle) (sq_nonneg _) hDC_pos.le
        _ = η / 8 := by field_simp [hDC_pos.ne']
    set δ_ht := B₀ / (36 * Real.sqrt C_p)
    have hδht_pos : 0 < δ_ht := by dsimp only [δ_ht]; positivity
    have hδ_B0 : 18 * Real.sqrt C_p * δ_ht ≤ B₀ / 2 := by
      dsimp only [δ_ht]
      have hrt : Real.sqrt C_p ≠ 0 := (Real.sqrt_pos.mpr hCp_pos).ne'
      field_simp [hrt]; linarith
    -- Step 1: Choose r > 0 (independent of S and ε)
    obtain ⟨r, hr_pos, hr_geom_le, hr₁_L2, hr₂_L2⟩ := exists_r_mollify_a_L2_sub_le hRL hc_min
      (by positivity : 0 < δ_ht / 3) hγ₁_cont hγ₂_cont hbnd₁ hbnd₂ hg₁_mem hg₂_mem
    -- Step 2: Fix ε-independent M_q(r) and choose S ≥ 1
    set M_q := 3 * ((35 / 16 : ℝ) / r) * (K / (2 * c_min)) + 3 * (K / (2 * c_min)) ^ 2
    set A_S := (4 * (M_q + 1) / B₀) ^ 2 * (2 * L / Real.pi)
    set A_W := (8 * (W₀ * (2 * L) ^ 3 * (2 * B₀ + B₀ ^ 2) + 1) / η) ^ 2 * (2 * L / Real.pi)
    set S := max (max (max 1 (8 * ‖ξ‖)) (max ((8 * ‖ξ‖) ^ 2) (Real.pi / (8 * L))))
      (max (max (2 * L / Real.pi) ((8 * L / Real.pi) * (M_q + 1))) (max A_S A_W))
    have hS1 : 1 ≤ S := ((le_max_left _ _).trans (le_max_left _ _)).trans (le_max_left _ _)
    have hSxi1 : 8 * ‖ξ‖ ≤ S :=
      ((le_max_right _ _).trans (le_max_left _ _)).trans (le_max_left _ _)
    have hSxi2 : (8 * ‖ξ‖) ^ 2 ≤ S :=
      ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_left _ _)
    have hSL : Real.pi / (8 * L) ≤ S :=
      ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_left _ _)
    have hS2L : 2 * L / Real.pi ≤ S :=
      ((le_max_left _ _).trans (le_max_left _ _)).trans (le_max_right _ _)
    have hSq : (8 * L / Real.pi) * (M_q + 1) ≤ S :=
      ((le_max_right _ _).trans (le_max_left _ _)).trans (le_max_right _ _)
    have hSAS : A_S ≤ S :=
      ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
    have hSAW : A_W ≤ S :=
      ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
    -- Step 3: Choose ε > 0 tiny relative to r, S, and η
    set D_F := 3 * (2 * Real.pi * ‖ζ₀‖ + K / c_min) * Real.sqrt ((2 * L) ^ 3) + 1
    have hDF_pos : 0 < D_F := by dsimp only [D_F]; positivity
    set δ_ε := min (δ_ht / 3) (η / (8 * D_F))
    have hδε_pos : 0 < δ_ε := lt_min (by positivity) (by positivity)
    obtain ⟨ε₁, hε₁_pos, hε₁⟩ := exists_b3GradLog_mollify3D_L2_sub_le hR hK hc_min hγ₁_cont
      hbnd₁ hlip₁ hsupp₁ hg₁_mem hg₁_bd hg₁_supp hg₁_comm (sq_pos_of_pos hδε_pos)
    obtain ⟨ε₂, hε₂_pos, hε₂⟩ := exists_b3GradLog_mollify3D_L2_sub_le hR hK hc_min hγ₂_cont
      hbnd₂ hlip₂ hsupp₂ hg₂_mem hg₂_bd hg₂_supp hg₂_comm (sq_pos_of_pos hδε_pos)
    set G_u := 2 * (2 * (2 * L) ^ 3 * (12 * (3 * S) ^ 2 * (1 + B₀ ^ 2) +
      (32 * L * (3 * S) / Real.pi) * B₀ ^ 2)) * Real.exp (Real.sqrt 3 * L * (3 * S))
    have hS_pos : 0 < S := lt_of_lt_of_le zero_lt_one hS1
    set D_dtn := 24 * (K * Real.sqrt 3) * (C_max / c_min) * G_u + 1
    have hDdtn_pos : 0 < D_dtn := by dsimp only [D_dtn, G_u]; positivity
    set r_geom := (L / 2 - R) / (4 * Real.sqrt 3)
    have hr_geom_pos : 0 < r_geom := by
      have : 0 < L / 2 - R := by linarith
      dsimp only [r_geom]; positivity
    set ε := min (min r_geom (η / (8 * D_dtn))) (min ε₁ ε₂)
    have hε_pos : 0 < ε :=
      lt_min (lt_min hr_geom_pos (by positivity)) (lt_min hε₁_pos hε₂_pos)
    have hRεr : R + Real.sqrt 3 * ε + Real.sqrt 3 * r < L / 2 := by
      have hε_g : Real.sqrt 3 * ε ≤ (L / 2 - R) / 4 := by
        have hle : ε ≤ r_geom := (min_le_left _ _).trans (min_le_left _ _)
        have hmul := mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg 3)
        have hc : Real.sqrt 3 * r_geom = (L / 2 - R) / 4 := by
          dsimp only [r_geom]; field_simp [(Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne']
        exact hmul.trans_eq hc
      linarith only [hRL, hε_g, hr_geom_le]
    have hε_dtn : 24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) * G_u ≤ η / 8 := by
      have hle : ε ≤ η / (8 * D_dtn) := (min_le_left _ _).trans (min_le_right _ _)
      have hrew : 24 * (K * Real.sqrt 3 * ε) * (C_max / c_min) * G_u =
          (24 * (K * Real.sqrt 3) * (C_max / c_min) * G_u) * ε := by ring
      rw [hrew]
      calc _ ≤ D_dtn * (η / (8 * D_dtn)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) hle hε_pos.le hDdtn_pos.le
        _ = η / 8 := by field_simp [hDdtn_pos.ne']
    have hL2_1 : ∀ k, ∫ x : R3, (b3GradLog (mollify3D ε γ₁) k x - g₁ k x / (2 * γ₁ x)) ^ 2 ≤
        δ_ε ^ 2 := hε₁ ε hε_pos ((min_le_right _ _).trans (min_le_left _ _))
    have hL2_2 : ∀ k, ∫ x : R3, (b3GradLog (mollify3D ε γ₂) k x - g₂ k x / (2 * γ₂ x)) ^ 2 ≤
        δ_ε ^ 2 := hε₂ ε hε_pos ((min_le_right _ _).trans (min_le_right _ _))
    have h63 : 6 * δ_ε ^ 2 + 3 * (δ_ht / 3) ^ 2 ≤ δ_ht ^ 2 := by
      have hle : δ_ε ^ 2 ≤ (δ_ht / 3) ^ 2 :=
        pow_le_pow_left₀ hδε_pos.le (min_le_left _ _) 2
      nlinarith
    have hd₁_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
        ‖((b3GradLog (mollify3D ε γ₁) k x -
            mollify3D r (b3GradLog (mollify3D ε γ₁) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2 := fun k =>
      (mollify3D_b3GradLog_tail_L2_le hr_pos hε_pos hK hc_min (by positivity) hδε_pos.le
        hγ₁_cont hbnd₁ hlip₁ hg₁_mem hg₁_bd hg₁_comm k (hr₁_L2 k) (hL2_1 k)).trans h63
    have hd₂_L2 : ∀ k : Fin 3, ∫ x in boxSetND b3 L,
        ‖((b3GradLog (mollify3D ε γ₂) k x -
            mollify3D r (b3GradLog (mollify3D ε γ₂) k) x : ℝ) : ℂ)‖ ^ 2 ≤ δ_ht ^ 2 := fun k =>
      (mollify3D_b3GradLog_tail_L2_le hr_pos hε_pos hK hc_min (by positivity) hδε_pos.le
        hγ₂_cont hbnd₂ hlip₂ hg₂_mem hg₂_bd hg₂_comm k (hr₂_L2 k) (hL2_2 k)).trans h63
    -- Step 4: Combine mollified Fourier difference with weak convergence bounds
    have hmid := distLiouvilleFourier3D_mollify_sub_le_of_params hL hR hc_min hK hr_pos hε_pos
      hB0_pos hδht_pos hη hsmall hRεr ζ₀ hγ₁_cont hγ₂_cont hsupp₁ hsupp₂ hbnd₁ hbnd₂ hlip₁ hlip₂
      hdtn hS1 hSxi1 hSxi2 hSL hS2L hSq hSAS hSAW hB_term hC_term hδ_B0 hε_dtn hd₁_L2 hd₂_L2
    have hF1 : ‖distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
        distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀‖ ≤ η / 8 := by
      refine (distLiouvilleFourier3D_mollify_sub_weak_le hL hK hc_min hε_pos hδε_pos.le
        hγ₁_cont hbnd₁ hlip₁ hg₁_mem hg₁_bd hg₁_comm hL2_1 ζ₀).trans ?_
      have hle : δ_ε ≤ η / (8 * D_F) := min_le_right _ _
      calc 3 * (2 * Real.pi * ‖ζ₀‖ + K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_ε
          ≤ D_F * (η / (8 * D_F)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) hle hδε_pos.le hDF_pos.le
        _ = η / 8 := by field_simp [hDF_pos.ne']
    have hF2 : ‖distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀ -
        distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀‖ ≤ η / 8 := by
      refine (distLiouvilleFourier3D_mollify_sub_weak_le hL hK hc_min hε_pos hδε_pos.le
        hγ₂_cont hbnd₂ hlip₂ hg₂_mem hg₂_bd hg₂_comm hL2_2 ζ₀).trans ?_
      have hle : δ_ε ≤ η / (8 * D_F) := min_le_right _ _
      calc 3 * (2 * Real.pi * ‖ζ₀‖ + K / c_min) * Real.sqrt ((2 * L) ^ 3) * δ_ε
          ≤ D_F * (η / (8 * D_F)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) hle hδε_pos.le hDF_pos.le
        _ = η / 8 := by field_simp [hDF_pos.ne']
    have htri : ‖distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀ - distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀‖ ≤
        ‖distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ - distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀‖ +
        ‖distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
          distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀‖ +
        ‖distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀ -
          distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀‖ := by
      have hsplit : distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀ -
          distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀ =
          -(distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
            distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀) +
          (distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
            distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀) +
          (distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀ -
            distLiouvilleFourier3D_weak L γ₂ g₂ ζ₀) := by ring
      rw [hsplit]
      calc _ ≤ ‖-(distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
              distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀) +
            (distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
              distLiouvilleFourier3D L (mollify3D ε γ₂) ζ₀)‖ + _ := norm_add_le _ _
        _ ≤ (‖-(distLiouvilleFourier3D L (mollify3D ε γ₁) ζ₀ -
              distLiouvilleFourier3D_weak L γ₁ g₁ ζ₀)‖ + _) + _ :=
            add_le_add (norm_add_le _ _) le_rfl
        _ = _ := by rw [norm_neg]
    linarith only [htri, hF1, hmid, hF2, hη]
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm_zero)

/-- Elementary Lipschitz bound for `Real.log` on `[c_min, ∞)`:
`|log a - log b| ≤ |a - b| / c_min`. -/
private lemma abs_log_sub_log_le_div {c_min a b : ℝ} (hc_min : 0 < c_min)
    (ha : c_min ≤ a) (hb : c_min ≤ b) :
    |Real.log a - Real.log b| ≤ |a - b| / c_min := by
  have ha_pos : 0 < a := lt_of_lt_of_le hc_min ha
  have hb_pos : 0 < b := lt_of_lt_of_le hc_min hb
  have h1 : Real.log a - Real.log b ≤ |a - b| / c_min := by
    rw [← Real.log_div ha_pos.ne' hb_pos.ne']
    have hlog := Real.log_le_sub_one_of_pos (div_pos ha_pos hb_pos)
    have hsub : a / b - 1 = (a - b) / b := by field_simp [hb_pos.ne']
    rw [hsub] at hlog
    calc Real.log (a / b) ≤ (a - b) / b := hlog
      _ ≤ |a - b| / b := div_le_div_of_nonneg_right (le_abs_self _) hb_pos.le
      _ ≤ |a - b| / c_min := div_le_div_of_nonneg_left (abs_nonneg _) hc_min hb
  have h2 : Real.log b - Real.log a ≤ |a - b| / c_min := by
    rw [← Real.log_div hb_pos.ne' ha_pos.ne']
    have hlog := Real.log_le_sub_one_of_pos (div_pos hb_pos ha_pos)
    have hsub : b / a - 1 = (b - a) / a := by field_simp [ha_pos.ne']
    rw [hsub] at hlog
    calc Real.log (b / a) ≤ (b - a) / a := hlog
      _ ≤ |b - a| / a := div_le_div_of_nonneg_right (le_abs_self _) ha_pos.le
      _ = |a - b| / a := by rw [abs_sub_comm]
      _ ≤ |a - b| / c_min := div_le_div_of_nonneg_left (abs_nonneg _) hc_min ha
  exact abs_le.mpr ⟨by linarith, h1⟩

/-- Plancherel pairing bound between a compactly supported `C¹` test function `φ` and the
mollification defect
`distLiouvilleFourier3D L (mollify3D ε γ) - distLiouvilleFourier3D_weak L γ g`. -/
private lemma pl_weak_diff_pairing_bound_3D {R L K c_min C_max ε δ_L2 B_φ B_dφ : ℝ}
    (hL : 0 < L) (hRL_ε : 2 * (R + Real.sqrt 3 * ε) < L) (hK : 0 ≤ K) (hc_min : 0 < c_min)
    (hε : 0 < ε) (hδ : 0 ≤ δ_L2) (hBφ : 0 ≤ B_φ) (hBdφ : 0 ≤ B_dφ)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hbnd : ∀ x, c_min ≤ γ x ∧ γ x ≤ C_max)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    {g : Fin 3 → R3 → ℝ} (hg_mem : ∀ k, MemLp (g k) 2 volume) (hg_bd : ∀ k x, |g k x| ≤ K)
    (hg_supp : ∀ k x, R < ‖x‖ → g k x = 0)
    (_hg_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h (g k) x)
    (hL2 : ∀ k : Fin 3, ∫ x : R3, (b3GradLog (mollify3D ε γ) k x - g k x / (2 * γ x)) ^ 2 ≤
      δ_L2 ^ 2)
    {φ : R3 → ℂ} (hφ : ContDiff ℝ 1 φ)
    (hφ_supp : tsupport φ ⊆ Metric.closedBall (0 : R3) (R + Real.sqrt 3 * ε))
    (hφ_bd : ∀ x, ‖φ x‖ ≤ B_φ) (hdφ_bd : ∀ (k : Fin 3) (x : R3), ‖dirDeriv b3 k φ x‖ ≤ B_dφ) :
    Integrable (fun ζ : R3 => conj (𝓕 φ ζ) *
      (distLiouvilleFourier3D L (mollify3D ε γ) ζ - distLiouvilleFourier3D_weak L γ g ζ)) volume ∧
    ‖∫ ζ : R3, conj (𝓕 φ ζ) *
      (distLiouvilleFourier3D L (mollify3D ε γ) ζ - distLiouvilleFourier3D_weak L γ g ζ)‖ ≤
      3 * (B_dφ + B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd 0).1.trans (hbnd 0).2)
  have hγ_pos : ∀ x, 0 < γ x := fun x => lt_of_lt_of_le hc_min (hbnd x).1
  have hγ_bd : ∀ z, |γ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd z).1], (hbnd z).2⟩
  set γ_ε := mollify3D ε γ
  set R_ε := R + Real.sqrt 3 * ε
  have hm_cd : ContDiff ℝ 2 γ_ε :=
    (contDiff_mollify3D_two hε hCmax.le hγ_cont.aestronglyMeasurable hγ_bd).1
  have hm_bnd : ∀ x, c_min ≤ γ_ε x ∧ γ_ε x ≤ C_max :=
    mollify3D_bounds hε hγ_cont.aestronglyMeasurable hbnd
  have hm_pos : ∀ x, 0 < γ_ε x := fun x => lt_of_lt_of_le hc_min (hm_bnd x).1
  have hsupp_ε : tsupport (fun x => γ_ε x - 1) ⊆ Metric.closedBall (0 : R3) R_ε :=
    tsupport_mollify3D_sub_one_subset hε Set.Subset.rfl hsupp
  let a_ε : Fin 3 → R3 → ℝ := fun k => b3GradLog γ_ε k
  let a : Fin 3 → R3 → ℝ := fun k x => g k x / (2 * γ x)
  let Δa : Fin 3 → R3 → ℂ := fun k x => ((a_ε k x - a k x : ℝ) : ℂ)
  let Δq : R3 → ℂ := fun x => ((∑ k : Fin 3, ((a_ε k x) ^ 2 - (a k x) ^ 2) : ℝ) : ℂ)
  have haε_c : ∀ k, Continuous (a_ε k) := fun k =>
    continuous_b3GradLog (hm_cd.of_le (by norm_num)) hm_pos k
  have haε_bd : ∀ k x, |a_ε k x| ≤ K / (2 * c_min) := fun k x => by
    dsimp only [a_ε, b3GradLog]
    rw [abs_div, abs_of_pos (mul_pos two_pos (hm_pos x))]
    exact div_le_div₀ hK
      (abs_fderiv_mollify3D_le_lip hε hK hCmax.le hγ_cont.aestronglyMeasurable hγ_bd hlip k x)
      (by positivity) (mul_le_mul_of_nonneg_left (hm_bnd x).1 zero_le_two)
  have ha_bd : ∀ k x, |a k x| ≤ K / (2 * c_min) := fun k x => by
    dsimp only [a]; rw [abs_div, abs_of_pos (mul_pos two_pos (hγ_pos x))]
    exact div_le_div₀ hK (hg_bd k x) (by positivity)
      (mul_le_mul_of_nonneg_left (hbnd x).1 zero_le_two)
  have ha_sm : ∀ k, AEStronglyMeasurable (a k) volume := fun k => by
    have heq : a k = fun x => g k x * (2 * γ x)⁻¹ := funext fun x => div_eq_mul_inv _ _
    rw [heq]
    exact (hg_mem k).aestronglyMeasurable.mul
      ((continuous_const.mul hγ_cont).inv₀ fun x =>
        (mul_pos two_pos (hγ_pos x)).ne').aestronglyMeasurable
  have hΔa_zero : ∀ k x, x ∉ boxSetND b3 L → Δa k x = 0 := fun k x hx => by
    have hgt : R_ε < ‖x‖ := by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND hRL_ε b3 (by
        rwa [Metric.mem_closedBall, dist_zero_right]))
    have hgtR : R < ‖x‖ := lt_of_le_of_lt (le_add_of_nonneg_right (by positivity)) hgt
    dsimp only [Δa, a_ε, a]
    rw [b3GradLog_eq_zero_of_notMem_closedBall hsupp_ε k hgt, hg_supp k x hgtR]; simp
  have hΔq_zero : ∀ x, x ∉ boxSetND b3 L → Δq x = 0 := fun x hx => by
    have hgt : R_ε < ‖x‖ := by
      by_contra hle; push Not at hle
      exact hx (closedBall_subset_boxSetND hRL_ε b3 (by
        rwa [Metric.mem_closedBall, dist_zero_right]))
    have hgtR : R < ‖x‖ := lt_of_le_of_lt (le_add_of_nonneg_right (by positivity)) hgt
    dsimp only [Δq, a_ε, a]
    have hsum : ∑ k : Fin 3, ((b3GradLog γ_ε k x) ^ 2 - (g k x / (2 * γ x)) ^ 2) = 0 :=
      Finset.sum_eq_zero fun k _ => by
        rw [b3GradLog_eq_zero_of_notMem_closedBall hsupp_ε k hgt, hg_supp k x hgtR]; simp
    rw [hsum, Complex.ofReal_zero]
  have hΔa_bd : ∀ k x, ‖Δa k x‖ ≤ K / c_min := fun k x => by
    dsimp only [Δa]; rw [Complex.norm_real, Real.norm_eq_abs]
    calc |a_ε k x - a k x| ≤ |a_ε k x| + |a k x| := abs_sub _ _
      _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
      _ = K / c_min := by ring
  have hΔq_bd : ∀ x, ‖Δq x‖ ≤ 3 * (K / c_min) ^ 2 := fun x => by
    dsimp only [Δq]; rw [Complex.norm_real, Real.norm_eq_abs]
    calc |∑ k : Fin 3, ((a_ε k x) ^ 2 - (a k x) ^ 2)|
        ≤ ∑ k : Fin 3, |(a_ε k x) ^ 2 - (a k x) ^ 2| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _k : Fin 3, (K / c_min) ^ 2 := Finset.sum_le_sum fun k _ => by
          have h1 : (a_ε k x) ^ 2 - (a k x) ^ 2 = (a_ε k x + a k x) * (a_ε k x - a k x) := by ring
          rw [h1, abs_mul]
          have hs1 : |a_ε k x + a k x| ≤ K / c_min := by
            calc _ ≤ |a_ε k x| + |a k x| := abs_add_le _ _
              _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
              _ = K / c_min := by ring
          have hs2 : |a_ε k x - a k x| ≤ K / c_min := by
            calc _ ≤ |a_ε k x| + |a k x| := abs_sub _ _
              _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
              _ = K / c_min := by ring
          exact (mul_le_mul hs1 hs2 (abs_nonneg _) (by positivity)).trans_eq (by ring)
      _ = 3 * (K / c_min) ^ 2 := by simp
  have hmem_of_bdd_box : ∀ {f : R3 → ℂ} {M : ℝ}, 0 ≤ M → AEStronglyMeasurable f volume →
      (∀ x, x ∉ boxSetND b3 L → f x = 0) → (∀ x, ‖f x‖ ≤ M) →
      Integrable f volume ∧ MemLp f 2 volume := by
    intro f M hM hsm hz hbd
    have hind : f = (boxSetND b3 L).indicator f := funext fun x => by
      by_cases hx : x ∈ boxSetND b3 L
      · rw [Set.indicator_of_mem hx]
      · rw [Set.indicator_of_notMem hx, hz x hx]
    have hi_on : IntegrableOn f (boxSetND b3 L) volume :=
      (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => M)).mono'
        hsm.restrict (Eventually.of_forall hbd)
    have hi : Integrable f volume := by
      rw [hind]; exact hi_on.integrable_indicator (measurableSet_boxSetND b3 L)
    have hi2_on : IntegrableOn (fun x => ‖f x‖ ^ 2) (boxSetND b3 L) volume :=
      (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => M ^ 2)).mono'
        (hsm.norm.pow 2).restrict (Eventually.of_forall fun x => by
          rw [Real.norm_of_nonneg (sq_nonneg _)]; exact pow_le_pow_left₀ (norm_nonneg _) (hbd x) 2)
    have hi2 : Integrable (fun x => ‖f x‖ ^ 2) volume := by
      have hind2 : (fun x => ‖f x‖ ^ 2) = (boxSetND b3 L).indicator (fun x => ‖f x‖ ^ 2) :=
        funext fun x => by
          by_cases hx : x ∈ boxSetND b3 L
          · rw [Set.indicator_of_mem hx]
          · rw [Set.indicator_of_notMem hx, hz x hx, norm_zero, zero_pow two_ne_zero]
      rw [hind2]; exact hi2_on.integrable_indicator (measurableSet_boxSetND b3 L)
    exact ⟨hi, (memLp_two_iff_integrable_sq_norm hsm).mpr hi2⟩
  have hΔa_im : ∀ k, Integrable (Δa k) volume ∧ MemLp (Δa k) 2 volume := fun k =>
    hmem_of_bdd_box (by positivity)
      (Complex.continuous_ofReal.comp_aestronglyMeasurable
        ((haε_c k).aestronglyMeasurable.sub (ha_sm k)))
      (hΔa_zero k) (hΔa_bd k)
  have hΔq_im : Integrable Δq volume ∧ MemLp Δq 2 volume :=
    hmem_of_bdd_box (by positivity)
      (Complex.continuous_ofReal.comp_aestronglyMeasurable
        (Finset.aestronglyMeasurable_fun_sum _ fun k _ =>
          ((haε_c k).pow 2).aestronglyMeasurable.sub ((ha_sm k).pow 2)))
      hΔq_zero hΔq_bd
  have hφ_zero : ∀ x, x ∉ boxSetND b3 L → φ x = 0 ∧ ∀ k, dirDeriv b3 k φ x = 0 := fun x hx => by
    have hnot : x ∉ tsupport φ := fun h => hx (closedBall_subset_boxSetND hRL_ε b3 (hφ_supp h))
    have hev : φ =ᶠ[𝓝 x] 0 := by
      filter_upwards [(isClosed_tsupport _).isOpen_compl.mem_nhds hnot] with z hz
      exact image_eq_zero_of_notMem_tsupport hz
    refine ⟨hev.self_of_nhds, fun k => ?_⟩
    unfold dirDeriv; rw [hev.fderiv_eq]; simp
  have hφ_im : Integrable φ volume ∧ MemLp φ 2 volume :=
    hmem_of_bdd_box hBφ hφ.continuous.aestronglyMeasurable (fun x hx => (hφ_zero x hx).1) hφ_bd
  have hdφ_c : ∀ k, Continuous (dirDeriv b3 k φ) := fun k =>
    (ContinuousLinearMap.apply ℝ ℂ (b3 k)).continuous.comp (hφ.continuous_fderiv one_ne_zero)
  have hdφ_im : ∀ k, Integrable (dirDeriv b3 k φ) volume ∧
      MemLp (dirDeriv b3 k φ) 2 volume := fun k =>
    hmem_of_bdd_box hBdφ (hdφ_c k).aestronglyMeasurable (fun x hx => (hφ_zero x hx).2 k) (hdφ_bd k)
  -- Express (D(γ_ε) - D_weak(γ, g)) as ∑_k (2πi ⟨b3 k, ζ⟩) 𝓕(Δa k) ζ + 𝓕(Δq) ζ
  have hF_eq : ∀ ζ : R3,
      distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ =
        (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) * 𝓕 (Δa k) ζ) + 𝓕 Δq ζ := by
    intro ζ
    let E : R3 → ℂ := fun x => Complex.exp (-2 * Real.pi * Complex.I * (⟪x, ζ⟫ : ℂ))
    have hE_c : Continuous E := Complex.continuous_exp.comp
      (continuous_const.mul (Complex.continuous_ofReal.comp (continuous_id.inner continuous_const)))
    have hE_norm : ∀ x, ‖E x‖ = 1 := fun x => by
      dsimp only [E]
      have hre : (-2 * Real.pi * Complex.I * (⟪x, ζ⟫ : ℂ)).re = 0 := by simp [mul_assoc]
      rw [Complex.norm_exp, hre, Real.exp_zero]
    have hF_box : ∀ {f : R3 → ℂ}, (∀ x, x ∉ boxSetND b3 L → f x = 0) →
        𝓕 f ζ = ∫ x in boxSetND b3 L, f x * E x := fun {f} hz => by
      rw [Real.fourier_eq', ← setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
        rw [hz x hx, smul_zero]]
      refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
      simp only [E, smul_eq_mul]; rw [mul_comm]; congr 2; push_cast; ring
    have hlin : ∀ k : Fin 3,
        (∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
          (∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) = 𝓕 (Δa k) ζ := fun k => by
      have hi1 : IntegrableOn (fun x => ((a_ε k x : ℝ) : ℂ) * E x) (boxSetND b3 L) volume :=
        integrableOn_boxSetND_of_continuous b3 L
          ((Complex.continuous_ofReal.comp (haε_c k)).mul hE_c)
      have hi2 : IntegrableOn (fun x => ((a k x : ℝ) : ℂ) * E x) (boxSetND b3 L) volume :=
        (integrableOn_boxSetND_real_of_continuous b3 L
          (continuous_const : Continuous fun _ : R3 => K / (2 * c_min))).mono'
          (((Complex.continuous_ofReal.comp_aestronglyMeasurable (ha_sm k)).mul
            hE_c.aestronglyMeasurable).restrict)
          (Eventually.of_forall fun x => by
            rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x, mul_one]; exact ha_bd k x)
      rw [← integral_sub hi1 hi2, hF_box (hΔa_zero k)]
      refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
      dsimp only [Δa]; push_cast; ring
    have hquad : (∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
        (∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x) = 𝓕 Δq ζ := by
      have hi1 : IntegrableOn (fun x => ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x)
          (boxSetND b3 L) volume :=
        integrableOn_boxSetND_of_continuous b3 L
          ((Complex.continuous_ofReal.comp
            (continuous_finsetSum _ fun k _ => (haε_c k).pow 2)).mul hE_c)
      have hi2 : IntegrableOn (fun x => ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)
          (boxSetND b3 L) volume :=
        (integrableOn_boxSetND_real_of_continuous b3 L
          (continuous_const : Continuous fun _ : R3 => 3 * (K / (2 * c_min)) ^ 2)).mono'
          (((Complex.continuous_ofReal.comp_aestronglyMeasurable
            (Finset.aestronglyMeasurable_fun_sum _ fun k _ => (ha_sm k).pow 2)).mul
            hE_c.aestronglyMeasurable).restrict)
          (Eventually.of_forall fun x => by
            rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, hE_norm x, mul_one,
              abs_of_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
            calc _ ≤ ∑ _k : Fin 3, (K / (2 * c_min)) ^ 2 := Finset.sum_le_sum fun k _ => by
                  rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (ha_bd k x) 2
              _ = 3 * (K / (2 * c_min)) ^ 2 := by simp)
      rw [← integral_sub hi1 hi2, hF_box hΔq_zero]
      refine setIntegral_congr_fun (measurableSet_boxSetND b3 L) fun x _ => ?_
      dsimp only [Δq]; rw [← sub_mul, ← Complex.ofReal_sub, ← Finset.sum_sub_distrib]
    unfold distLiouvilleFourier3D distLiouvilleFourier3D_weak
    have hsplit : ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) +
        ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) +
        ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x) =
      (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
          ((∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
            (∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x))) +
      ((∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
        (∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x)) := by
      rw [show (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
            ((∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
              (∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x))) =
          (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
            ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) -
          (∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
            ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) from by
        rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring]
      ring
    change ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((a_ε k x : ℝ) : ℂ) * E x) +
        ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a_ε k x) ^ 2 : ℝ) : ℂ) * E x) -
      ((∑ k : Fin 3, (2 * Real.pi * Complex.I * (⟪b3 k, ζ⟫ : ℂ)) *
          ∫ x in boxSetND b3 L, ((a k x : ℝ) : ℂ) * E x) +
        ∫ x in boxSetND b3 L, ((∑ k : Fin 3, (a k x) ^ 2 : ℝ) : ℂ) * E x) = _
    rw [hsplit, hquad]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by rw [hlin k]
  -- Apply Plancherel to each term using fourier_dirDeriv_eq_mul_of_supp
  have hpl_k : ∀ k : Fin 3, Integrable (fun ζ : R3 => conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ)
      volume ∧ ∫ ζ : R3, conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ =
        ∫ x : R3, conj (dirDeriv b3 k φ x) * Δa k x := fun k =>
    plancherel_inner_fourier_3D_sl (hdφ_im k).1 (hdφ_im k).2 (hΔa_im k).1 (hΔa_im k).2
  have hpl_q : Integrable (fun ζ : R3 => conj (𝓕 φ ζ) * 𝓕 Δq ζ) volume ∧
      ∫ ζ : R3, conj (𝓕 φ ζ) * 𝓕 Δq ζ = ∫ x : R3, conj (φ x) * Δq x :=
    plancherel_inner_fourier_3D_sl hφ_im.1 hφ_im.2 hΔq_im.1 hΔq_im.2
  have hpt_ζ : ∀ ζ : R3, conj (𝓕 φ ζ) *
      (distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ) =
      -(∑ k : Fin 3, conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ) +
        conj (𝓕 φ ζ) * 𝓕 Δq ζ := fun ζ => by
    rw [hF_eq ζ, mul_add, Finset.mul_sum]
    congr 1
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [fourier_dirDeriv_eq_mul_of_supp hL hRL_ε hφ hφ_supp k ζ]
    simp only [map_mul, map_ofNat, Complex.conj_ofReal, Complex.conj_I]
    ring
  have hi_neg : Integrable (fun ζ : R3 =>
      -(∑ k : Fin 3, conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ)) volume :=
    (integrable_finsetSum _ fun k _ => (hpl_k k).1).neg
  have hint_all : Integrable (fun ζ : R3 => conj (𝓕 φ ζ) *
      (distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ)) volume := by
    rw [show (fun ζ => conj (𝓕 φ ζ) *
        (distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ)) =
        fun ζ => -(∑ k : Fin 3, conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ) +
          conj (𝓕 φ ζ) * 𝓕 Δq ζ from funext hpt_ζ]
    exact hi_neg.add hpl_q.1
  refine ⟨hint_all, ?_⟩
  have hint_eq : ∫ ζ : R3, conj (𝓕 φ ζ) *
      (distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ) =
      -(∑ k : Fin 3, ∫ x in boxSetND b3 L, conj (dirDeriv b3 k φ x) * Δa k x) +
        ∫ x in boxSetND b3 L, conj (φ x) * Δq x := by
    rw [show (fun ζ => conj (𝓕 φ ζ) *
        (distLiouvilleFourier3D L γ_ε ζ - distLiouvilleFourier3D_weak L γ g ζ)) =
        fun ζ => -(∑ k : Fin 3, conj (𝓕 (dirDeriv b3 k φ) ζ) * 𝓕 (Δa k) ζ) +
          conj (𝓕 φ ζ) * 𝓕 Δq ζ from funext hpt_ζ]
    rw [integral_add hi_neg hpl_q.1,
      integral_neg, integral_finsetSum _ fun k _ => (hpl_k k).1, hpl_q.2]
    congr 1
    · congr 1
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [(hpl_k k).2, setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
        rw [hΔa_zero k x hx, mul_zero]]
    · exact (setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
        rw [hΔq_zero x hx, mul_zero]).symm
  rw [hint_eq]
  -- L¹ Cauchy-Schwarz bound on |a_ε k - a k| over boxSetND b3 L
  have hvol : ∫ _x in boxSetND b3 L, (1 : ℝ) ≤ (2 * L) ^ 3 := by
    have h1 := setIntegral_boxSetND_b3_le_torus_any b3 hL
      (continuous_const : Continuous fun _ : R3 => (1 : ℝ)) (fun _ => zero_le_one)
    simpa [Measure.real] using h1
  have hL1_diff : ∀ k : Fin 3, ∫ x in boxSetND b3 L, |a_ε k x - a k x| ≤
      Real.sqrt ((2 * L) ^ 3) * δ_L2 := fun k => by
    have hi_d : IntegrableOn (fun x => |a_ε k x - a k x|) (boxSetND b3 L) volume :=
      (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => K / c_min)).mono'
        ((continuous_abs.comp_aestronglyMeasurable
          ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).restrict)
        (Eventually.of_forall fun x => by
          rw [Real.norm_of_nonneg (abs_nonneg _)]
          calc |a_ε k x - a k x| ≤ |a_ε k x| + |a k x| := abs_sub _ _
            _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
            _ = K / c_min := by ring)
    have hi_d2 : IntegrableOn (fun x => |a_ε k x - a k x| ^ 2) (boxSetND b3 L) volume :=
      (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => (K / c_min) ^ 2)).mono'
        (((continuous_abs.comp_aestronglyMeasurable
          ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).pow 2).restrict)
        (Eventually.of_forall fun x => by
          rw [Real.norm_of_nonneg (sq_nonneg _)]
          have h1 : |a_ε k x - a k x| ≤ K / c_min := by
            calc _ ≤ |a_ε k x| + |a k x| := abs_sub _ _
              _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
              _ = K / c_min := by ring
          exact pow_le_pow_left₀ (abs_nonneg _) h1 2)
    have hcs := setIntegral_mul_le_sqrt_mul_sqrt_box_sl (L := L)
      (f := fun _ => (1 : ℝ)) (g := fun x => |a_ε k x - a k x|)
      (by simpa [one_mul] using hi_d)
      (integrableOn_boxSetND_real_of_continuous b3 L continuous_const) hi_d2
    have hbox_le : ∫ x in boxSetND b3 L, |a_ε k x - a k x| ^ 2 ≤ δ_L2 ^ 2 := by
      have hsq_eq : (fun x => |a_ε k x - a k x| ^ 2) = fun x => (a_ε k x - a k x) ^ 2 :=
        funext fun x => sq_abs _
      rw [hsq_eq]
      have hfull : Integrable (fun x : R3 => (a_ε k x - a k x) ^ 2) volume :=
        ((memLp_two_iff_integrable_sq_norm (hΔa_im k).2.aestronglyMeasurable).mp
          (hΔa_im k).2).congr (Eventually.of_forall fun x => by
            dsimp only [Δa]; rw [Complex.norm_real, Real.norm_eq_abs, sq_abs])
      exact (setIntegral_le_integral hfull (Eventually.of_forall fun _ => sq_nonneg _)).trans
        (hL2 k)
    calc ∫ x in boxSetND b3 L, |a_ε k x - a k x|
        = ∫ x in boxSetND b3 L, (1 : ℝ) * |a_ε k x - a k x| := by simp [one_mul]
      _ ≤ Real.sqrt (∫ _x in boxSetND b3 L, (1 : ℝ) ^ 2) *
          Real.sqrt (∫ x in boxSetND b3 L, |a_ε k x - a k x| ^ 2) := hcs
      _ ≤ Real.sqrt ((2 * L) ^ 3) * Real.sqrt (δ_L2 ^ 2) :=
          mul_le_mul (Real.sqrt_le_sqrt (by simpa [one_pow] using hvol))
            (Real.sqrt_le_sqrt hbox_le) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      _ = Real.sqrt ((2 * L) ^ 3) * δ_L2 := by rw [Real.sqrt_sq hδ]
  have hterm1 : ‖-(∑ k : Fin 3, ∫ x in boxSetND b3 L, conj (dirDeriv b3 k φ x) * Δa k x)‖ ≤
      3 * B_dφ * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
    rw [norm_neg]
    calc _ ≤ ∑ k : Fin 3, ‖∫ x in boxSetND b3 L, conj (dirDeriv b3 k φ x) * Δa k x‖ :=
          norm_sum_le _ _
      _ ≤ ∑ _k : Fin 3, B_dφ * (Real.sqrt ((2 * L) ^ 3) * δ_L2) := by
          refine Finset.sum_le_sum fun k _ => ?_
          have hi_l : IntegrableOn (fun x => ‖conj (dirDeriv b3 k φ x) * Δa k x‖)
              (boxSetND b3 L) volume :=
            (integrableOn_boxSetND_real_of_continuous b3 L
              (continuous_const : Continuous fun _ : R3 => B_dφ * (K / c_min))).mono'
              (((Complex.continuous_conj.comp (hdφ_c k)).aestronglyMeasurable.mul
                (hΔa_im k).1.aestronglyMeasurable).norm.restrict)
              (Eventually.of_forall fun x => by
                rw [Real.norm_of_nonneg (norm_nonneg _), norm_mul, RCLike.norm_conj]
                exact mul_le_mul (hdφ_bd k x) (hΔa_bd k x) (norm_nonneg _) hBdφ)
          have hi_r : IntegrableOn (fun x => B_dφ * |a_ε k x - a k x|) (boxSetND b3 L) volume :=
            ((integrableOn_boxSetND_real_of_continuous b3 L
              (continuous_const : Continuous fun _ : R3 => K / c_min)).mono'
              ((continuous_abs.comp_aestronglyMeasurable
                ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).restrict)
              (Eventually.of_forall fun x => by
                rw [Real.norm_of_nonneg (abs_nonneg _)]
                calc _ ≤ |a_ε k x| + |a k x| := abs_sub _ _
                  _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
                  _ = K / c_min := by ring)).const_mul B_dφ
          calc _ ≤ ∫ x in boxSetND b3 L, ‖conj (dirDeriv b3 k φ x) * Δa k x‖ :=
                norm_integral_le_integral_norm _
            _ ≤ ∫ x in boxSetND b3 L, B_dφ * |a_ε k x - a k x| :=
                setIntegral_mono_on hi_l hi_r (measurableSet_boxSetND b3 L) fun x _ => by
                  rw [norm_mul, RCLike.norm_conj]
                  dsimp only [Δa]; rw [Complex.norm_real, Real.norm_eq_abs]
                  exact mul_le_mul_of_nonneg_right (hdφ_bd k x) (abs_nonneg _)
            _ = B_dφ * ∫ x in boxSetND b3 L, |a_ε k x - a k x| := integral_const_mul _ _
            _ ≤ B_dφ * (Real.sqrt ((2 * L) ^ 3) * δ_L2) :=
                mul_le_mul_of_nonneg_left (hL1_diff k) hBdφ
      _ = 3 * B_dφ * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by simp; ring
  have hterm2 : ‖∫ x in boxSetND b3 L, conj (φ x) * Δq x‖ ≤
      3 * (B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
    have hi_l : IntegrableOn (fun x => ‖conj (φ x) * Δq x‖) (boxSetND b3 L) volume :=
      (integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => B_φ * (3 * (K / c_min) ^ 2))).mono'
        (((Complex.continuous_conj.comp hφ.continuous).aestronglyMeasurable.mul
          hΔq_im.1.aestronglyMeasurable).norm.restrict)
        (Eventually.of_forall fun x => by
          rw [Real.norm_of_nonneg (norm_nonneg _), norm_mul, RCLike.norm_conj]
          exact mul_le_mul (hφ_bd x) (hΔq_bd x) (norm_nonneg _) hBφ)
    have hi_r : ∀ k : Fin 3, IntegrableOn (fun x => B_φ * (K / c_min) * |a_ε k x - a k x|)
        (boxSetND b3 L) volume := fun k =>
      ((integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const : Continuous fun _ : R3 => K / c_min)).mono'
        ((continuous_abs.comp_aestronglyMeasurable
          ((haε_c k).aestronglyMeasurable.sub (ha_sm k))).restrict)
        (Eventually.of_forall fun x => by
          rw [Real.norm_of_nonneg (abs_nonneg _)]
          calc _ ≤ |a_ε k x| + |a k x| := abs_sub _ _
            _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
            _ = K / c_min := by ring)).const_mul _
    calc _ ≤ ∫ x in boxSetND b3 L, ‖conj (φ x) * Δq x‖ := norm_integral_le_integral_norm _
      _ ≤ ∫ x in boxSetND b3 L, ∑ k : Fin 3, B_φ * (K / c_min) * |a_ε k x - a k x| :=
          setIntegral_mono_on hi_l (integrable_finsetSum _ fun k _ => hi_r k)
            (measurableSet_boxSetND b3 L) fun x _ => by
            rw [norm_mul, RCLike.norm_conj]
            dsimp only [Δq]; rw [Complex.norm_real, Real.norm_eq_abs]
            have hsum_le : |∑ k : Fin 3, ((a_ε k x) ^ 2 - (a k x) ^ 2)| ≤
                ∑ k : Fin 3, (K / c_min) * |a_ε k x - a k x| :=
              (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => by
                have hdiff : (a_ε k x) ^ 2 - (a k x) ^ 2 = (a_ε k x + a k x) * (a_ε k x - a k x) :=
                  by ring
                rw [hdiff, abs_mul]
                have hs : |a_ε k x + a k x| ≤ K / c_min := by
                  calc _ ≤ |a_ε k x| + |a k x| := abs_add_le _ _
                    _ ≤ K / (2 * c_min) + K / (2 * c_min) := add_le_add (haε_bd k x) (ha_bd k x)
                    _ = K / c_min := by ring
                exact mul_le_mul_of_nonneg_right hs (abs_nonneg _))
            calc ‖φ x‖ * |∑ k : Fin 3, ((a_ε k x) ^ 2 - (a k x) ^ 2)|
                ≤ B_φ * ∑ k : Fin 3, (K / c_min) * |a_ε k x - a k x| :=
                  mul_le_mul (hφ_bd x) hsum_le (abs_nonneg _) hBφ
              _ = ∑ k : Fin 3, B_φ * (K / c_min) * |a_ε k x - a k x| := by
                  rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = ∑ k : Fin 3, B_φ * (K / c_min) * ∫ x in boxSetND b3 L, |a_ε k x - a k x| := by
          rw [integral_finsetSum _ fun k _ => hi_r k]
          exact Finset.sum_congr rfl fun k _ => integral_const_mul _ _
      _ ≤ ∑ _k : Fin 3, B_φ * (K / c_min) * (Real.sqrt ((2 * L) ^ 3) * δ_L2) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hL1_diff k) (by positivity)
      _ = 3 * (B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by simp; ring
  calc _ ≤ _ + _ := norm_add_le _ _
    _ ≤ 3 * B_dφ * Real.sqrt ((2 * L) ^ 3) * δ_L2 +
        3 * (B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := add_le_add hterm1 hterm2
    _ = 3 * (B_dφ + B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by ring

/-- **Plancherel `ε → 0` Passage for Raw Lipschitz Conductivities:**
if `distLiouvilleFourier3D_weak L γ₁ g₁ ζ = distLiouvilleFourier3D_weak L γ₂ g₂ ζ` for all
`ζ ∈ ℝ³`, then `γ₁ = γ₂` everywhere on `ℝ³`! -/
private lemma pl_weak_energy_limit_3D {R L c_min C_max K : ℝ}
    (hL : 0 < L) (hR : 0 < R) (hRL : 2 * R < L) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max)
    (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    {g₁ g₂ : Fin 3 → R3 → ℝ}
    (hg₁_mem : ∀ k, MemLp (g₁ k) 2 volume) (hg₂_mem : ∀ k, MemLp (g₂ k) 2 volume)
    (hg₁_bd : ∀ k x, |g₁ k x| ≤ K) (hg₂_bd : ∀ k x, |g₂ k x| ≤ K)
    (hg₁_supp : ∀ k x, R < ‖x‖ → g₁ k x = 0) (hg₂_supp : ∀ k x, R < ‖x‖ → g₂ k x = 0)
    (hg₁_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ₁) x (b3 k) = mollify3D h (g₁ k) x)
    (hg₂_comm : ∀ (k : Fin 3) (h : ℝ), 0 < h → ∀ x : R3,
      fderiv ℝ (mollify3D h γ₂) x (b3 k) = mollify3D h (g₂ k) x)
    (hF_eq : ∀ ζ : R3, distLiouvilleFourier3D_weak L γ₁ g₁ ζ =
      distLiouvilleFourier3D_weak L γ₂ g₂ ζ) :
    γ₁ = γ₂ := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  have hγ₁_pos : ∀ x, 0 < γ₁ x := fun x => lt_of_lt_of_le hc_min (hbnd₁ x).1
  have hγ₂_pos : ∀ x, 0 < γ₂ x := fun x => lt_of_lt_of_le hc_min (hbnd₂ x).1
  have hγ₁_bd : ∀ z, |γ₁ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd₁ z).1], (hbnd₁ z).2⟩
  have hγ₂_bd : ∀ z, |γ₂ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd₂ z).1], (hbnd₂ z).2⟩
  let ℓ : R3 → ℝ := fun x => (1 / 2) * (Real.log (γ₁ x) - Real.log (γ₂ x))
  have hℓ_c : Continuous ℓ :=
    continuous_const.mul ((hγ₁_cont.log fun x => (hγ₁_pos x).ne').sub
      (hγ₂_cont.log fun x => (hγ₂_pos x).ne'))
  have hℓ_zero_out : ∀ x, x ∉ boxSetND b3 L → ℓ x = 0 := fun x hx => by
    have h1 : x ∉ tsupport (fun z => γ₁ z - 1) :=
      fun h => hx (closedBall_subset_boxSetND hRL b3 (hsupp₁ h))
    have h2 : x ∉ tsupport (fun z => γ₂ z - 1) :=
      fun h => hx (closedBall_subset_boxSetND hRL b3 (hsupp₂ h))
    have e1 : γ₁ x - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun z => γ₁ z - 1) h1
    have e2 : γ₂ x - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun z => γ₂ z - 1) h2
    dsimp only [ℓ]; rw [show γ₁ x = 1 by linarith, show γ₂ x = 1 by linarith]; simp
  -- Show ∫_{Q_L} ℓ² = 0 by taking ε → 0
  have hint_ℓ2_zero : ∫ x in boxSetND b3 L, (ℓ x) ^ 2 = 0 := by
    refine le_antisymm (le_of_forall_pos_le_add fun η hη => ?_)
      (setIntegral_nonneg (measurableSet_boxSetND b3 L) fun _ _ => sq_nonneg _)
    rw [zero_add]
    set L_log : ℝ := max |Real.log c_min| |Real.log C_max|
    have hLlog_nn : 0 ≤ L_log := (abs_nonneg _).trans (le_max_left _ _)
    set B_φ : ℝ := C_max * L_log
    set B_dφ : ℝ := (K * C_max / c_min) * L_log + C_max * (K / c_min)
    have hBφ_nn : 0 ≤ B_φ := by dsimp only [B_φ]; positivity
    have hBdφ_nn : 0 ≤ B_dφ := by dsimp only [B_dφ]; positivity
    set C_poin : ℝ := (L ^ 2 / (6 * c_min)) * 6 * (B_dφ + B_φ * (K / c_min)) *
      Real.sqrt ((2 * L) ^ 3) + 1
    have hCpoin_pos : 0 < C_poin := by dsimp only [C_poin]; positivity
    set δ_L2 : ℝ := η / (2 * C_poin)
    have hδL2_pos : 0 < δ_L2 := by positivity
    obtain ⟨ε₁, hε₁_pos, hε₁⟩ := exists_b3GradLog_mollify3D_L2_sub_le hR hK hc_min hγ₁_cont
      hbnd₁ hlip₁ hsupp₁ hg₁_mem hg₁_bd hg₁_supp hg₁_comm (sq_pos_of_pos hδL2_pos)
    obtain ⟨ε₂, hε₂_pos, hε₂⟩ := exists_b3GradLog_mollify3D_L2_sub_le hR hK hc_min hγ₂_cont
      hbnd₂ hlip₂ hsupp₂ hg₂_mem hg₂_bd hg₂_supp hg₂_comm (sq_pos_of_pos hδL2_pos)
    set C_unif : ℝ := 2 * (2 * L) ^ 3 * (K * Real.sqrt 3 / c_min) ^ 2 + 1
    have hCunif_pos : 0 < C_unif := by dsimp only [C_unif]; positivity
    set r_geom : ℝ := (L / 2 - R) / (4 * Real.sqrt 3)
    have hr_geom_pos : 0 < r_geom := by
      have : 0 < L / 2 - R := by linarith
      dsimp only [r_geom]; positivity
    set ε : ℝ := min (min r_geom (Real.sqrt (η / (2 * C_unif)))) (min ε₁ ε₂)
    have hε_pos : 0 < ε :=
      lt_min (lt_min hr_geom_pos (Real.sqrt_pos.mpr (by positivity))) (lt_min hε₁_pos hε₂_pos)
    have hRL_ε : 2 * (R + Real.sqrt 3 * ε) < L := by
      have hle : ε ≤ r_geom := (min_le_left _ _).trans (min_le_left _ _)
      have hmul := mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg 3)
      have hc : Real.sqrt 3 * r_geom = (L / 2 - R) / 4 := by
        dsimp only [r_geom]; field_simp [(Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 3)).ne']
      linarith [hmul.trans_eq hc]
    set γ₁_ε := mollify3D ε γ₁
    set γ₂_ε := mollify3D ε γ₂
    have hγ₁ε_c1 : ContDiff ℝ 1 γ₁_ε :=
      (contDiff_mollify3D_two hε_pos hCmax.le hγ₁_cont.aestronglyMeasurable hγ₁_bd).1.of_le
        (by norm_num)
    have hγ₂ε_c1 : ContDiff ℝ 1 γ₂_ε :=
      (contDiff_mollify3D_two hε_pos hCmax.le hγ₂_cont.aestronglyMeasurable hγ₂_bd).1.of_le
        (by norm_num)
    have hm₁_b : ∀ x, c_min ≤ γ₁_ε x ∧ γ₁_ε x ≤ C_max :=
      mollify3D_bounds hε_pos hγ₁_cont.aestronglyMeasurable hbnd₁
    have hm₂_b : ∀ x, c_min ≤ γ₂_ε x ∧ γ₂_ε x ≤ C_max :=
      mollify3D_bounds hε_pos hγ₂_cont.aestronglyMeasurable hbnd₂
    have hm₁_pos : ∀ x, 0 < γ₁_ε x := fun x => lt_of_lt_of_le hc_min (hm₁_b x).1
    have hm₂_pos : ∀ x, 0 < γ₂_ε x := fun x => lt_of_lt_of_le hc_min (hm₂_b x).1
    have hsupp₁_ε : tsupport (fun x => γ₁_ε x - 1) ⊆
        Metric.closedBall (0 : R3) (R + Real.sqrt 3 * ε) :=
      tsupport_mollify3D_sub_one_subset hε_pos Set.Subset.rfl hsupp₁
    have hsupp₂_ε : tsupport (fun x => γ₂_ε x - 1) ⊆
        Metric.closedBall (0 : R3) (R + Real.sqrt 3 * ε) :=
      tsupport_mollify3D_sub_one_subset hε_pos Set.Subset.rfl hsupp₂
    let ℓ_ε : R3 → ℝ := fun x => (1 / 2) * (Real.log (γ₁_ε x) - Real.log (γ₂_ε x))
    let σ_ε : R3 → ℝ := fun x => Real.sqrt (γ₁_ε x * γ₂_ε x)
    let φ_ε : R3 → ℂ := fun x => ((σ_ε x * ℓ_ε x : ℝ) : ℂ)
    have hℓε_c1 : ContDiff ℝ 1 ℓ_ε :=
      contDiff_const.mul ((hγ₁ε_c1.log fun x => (hm₁_pos x).ne').sub
        (hγ₂ε_c1.log fun x => (hm₂_pos x).ne'))
    have hσε_c1 : ContDiff ℝ 1 σ_ε := by
      rw [contDiff_iff_contDiffAt]; intro x
      exact (Real.contDiffAt_sqrt (mul_pos (hm₁_pos x) (hm₂_pos x)).ne').comp x
        (hγ₁ε_c1.mul hγ₂ε_c1).contDiffAt
    have hφε_c1 : ContDiff ℝ 1 φ_ε := Complex.ofRealCLM.contDiff.comp (hσε_c1.mul hℓε_c1)
    have hφε_supp : tsupport φ_ε ⊆ Metric.closedBall (0 : R3) (R + Real.sqrt 3 * ε) := by
      refine closure_minimal (fun x hx => ?_) Metric.isClosed_closedBall
      by_contra hnot
      have h1 : x ∉ tsupport (fun z => γ₁_ε z - 1) := fun h => hnot (hsupp₁_ε h)
      have h2 : x ∉ tsupport (fun z => γ₂_ε z - 1) := fun h => hnot (hsupp₂_ε h)
      have e1 : γ₁_ε x - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun z => γ₁_ε z - 1) h1
      have e2 : γ₂_ε x - 1 = 0 := image_eq_zero_of_notMem_tsupport (f := fun z => γ₂_ε z - 1) h2
      exact hx (by
        dsimp only [φ_ε, ℓ_ε]; rw [show γ₁_ε x = 1 by linarith, show γ₂_ε x = 1 by linarith]; simp)
    have hlog_bd : ∀ {y : ℝ}, c_min ≤ y → y ≤ C_max → |Real.log y| ≤ L_log := fun {y} hlo hhi => by
      have h1 : Real.log c_min ≤ Real.log y := Real.log_le_log hc_min hlo
      have h2 : Real.log y ≤ Real.log C_max := Real.log_le_log (lt_of_lt_of_le hc_min hlo) hhi
      exact abs_le.mpr ⟨by
          linarith [neg_abs_le (Real.log c_min), le_max_left |Real.log c_min| |Real.log C_max|],
        by linarith [le_abs_self (Real.log C_max), le_max_right |Real.log c_min| |Real.log C_max|]⟩
    have hℓε_bd : ∀ x, |ℓ_ε x| ≤ L_log := fun x => by
      dsimp only [ℓ_ε]; rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
      have h1 := hlog_bd (hm₁_b x).1 (hm₁_b x).2
      have h2 := hlog_bd (hm₂_b x).1 (hm₂_b x).2
      linarith [abs_sub (Real.log (γ₁_ε x)) (Real.log (γ₂_ε x))]
    have hσε_bd : ∀ x, c_min ≤ σ_ε x ∧ σ_ε x ≤ C_max := fun x => by
      dsimp only [σ_ε]; constructor
      · calc c_min = Real.sqrt (c_min ^ 2) := (Real.sqrt_sq hc_min.le).symm
          _ ≤ Real.sqrt (γ₁_ε x * γ₂_ε x) := Real.sqrt_le_sqrt (by
              rw [sq]; exact mul_le_mul (hm₁_b x).1 (hm₂_b x).1 hc_min.le (hm₁_pos x).le)
      · calc Real.sqrt (γ₁_ε x * γ₂_ε x) ≤ Real.sqrt (C_max ^ 2) := Real.sqrt_le_sqrt (by
              rw [sq]; exact mul_le_mul (hm₁_b x).2 (hm₂_b x).2 (hm₂_pos x).le hCmax.le)
          _ = C_max := Real.sqrt_sq hCmax.le
    have hφε_bd : ∀ x, ‖φ_ε x‖ ≤ B_φ := fun x => by
      dsimp only [φ_ε]; rw [Complex.norm_real, Real.norm_eq_abs, abs_mul,
        abs_of_pos (lt_of_lt_of_le hc_min (hσε_bd x).1)]
      exact mul_le_mul (hσε_bd x).2 (hℓε_bd x) (abs_nonneg _) hCmax.le
    have hdφε_bd : ∀ (k : Fin 3) (x : R3), ‖dirDeriv b3 k φ_ε x‖ ≤ B_dφ := fun k x => by
      have hd1 := abs_fderiv_mollify3D_le_lip hε_pos hK hCmax.le hγ₁_cont.aestronglyMeasurable
        hγ₁_bd hlip₁ k x
      have hd2 := abs_fderiv_mollify3D_le_lip hε_pos hK hCmax.le hγ₂_cont.aestronglyMeasurable
        hγ₂_bd hlip₂ k x
      have hd_prod : HasFDerivAt (fun z => σ_ε z * ℓ_ε z)
          (σ_ε x • fderiv ℝ ℓ_ε x + ℓ_ε x • fderiv ℝ σ_ε x) x :=
        ((hσε_c1.differentiable one_ne_zero x).hasFDerivAt.mul
          (hℓε_c1.differentiable one_ne_zero x).hasFDerivAt)
      have hfd_φ : fderiv ℝ φ_ε x (b3 k) =
          ((σ_ε x * fderiv ℝ ℓ_ε x (b3 k) + ℓ_ε x * fderiv ℝ σ_ε x (b3 k) : ℝ) : ℂ) := by
        have hcomp : HasFDerivAt φ_ε
            (Complex.ofRealCLM.comp (σ_ε x • fderiv ℝ ℓ_ε x + ℓ_ε x • fderiv ℝ σ_ε x)) x :=
          Complex.ofRealCLM.hasFDerivAt.comp x hd_prod
        rw [hcomp.fderiv]; simp
      have hd_ℓ : |fderiv ℝ ℓ_ε x (b3 k)| ≤ K / c_min := by
        have h1 : HasFDerivAt (fun z => Real.log (γ₁_ε z))
            ((γ₁_ε x)⁻¹ • fderiv ℝ γ₁_ε x) x :=
          (Real.hasDerivAt_log (hm₁_pos x).ne').comp_hasFDerivAt x
            (hγ₁ε_c1.differentiable one_ne_zero x).hasFDerivAt
        have h2 : HasFDerivAt (fun z => Real.log (γ₂_ε z))
            ((γ₂_ε x)⁻¹ • fderiv ℝ γ₂_ε x) x :=
          (Real.hasDerivAt_log (hm₂_pos x).ne').comp_hasFDerivAt x
            (hγ₂ε_c1.differentiable one_ne_zero x).hasFDerivAt
        have hℓ_fd : HasFDerivAt ℓ_ε
            ((1 / 2 : ℝ) • ((γ₁_ε x)⁻¹ • fderiv ℝ γ₁_ε x - (γ₂_ε x)⁻¹ • fderiv ℝ γ₂_ε x)) x :=
          (h1.sub h2).const_mul (1 / 2 : ℝ)
        have hfd : fderiv ℝ ℓ_ε x (b3 k) =
            (1 / 2) * ((γ₁_ε x)⁻¹ * fderiv ℝ γ₁_ε x (b3 k) -
              (γ₂_ε x)⁻¹ * fderiv ℝ γ₂_ε x (b3 k)) := by
          rw [hℓ_fd.fderiv]; simp [smul_eq_mul]
        rw [hfd, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
        have hb1 : |(γ₁_ε x)⁻¹ * fderiv ℝ γ₁_ε x (b3 k)| ≤ K / c_min := by
          rw [abs_mul, abs_of_pos (inv_pos.mpr (hm₁_pos x)), inv_mul_eq_div]
          exact div_le_div₀ hK hd1 hc_min (hm₁_b x).1
        have hb2 : |(γ₂_ε x)⁻¹ * fderiv ℝ γ₂_ε x (b3 k)| ≤ K / c_min := by
          rw [abs_mul, abs_of_pos (inv_pos.mpr (hm₂_pos x)), inv_mul_eq_div]
          exact div_le_div₀ hK hd2 hc_min (hm₂_b x).1
        linarith [abs_sub ((γ₁_ε x)⁻¹ * fderiv ℝ γ₁_ε x (b3 k))
          ((γ₂_ε x)⁻¹ * fderiv ℝ γ₂_ε x (b3 k))]
      have hd_σ : |fderiv ℝ σ_ε x (b3 k)| ≤ K * C_max / c_min := by
        have hprod := (hγ₁ε_c1.differentiable one_ne_zero x).hasFDerivAt.mul
          (hγ₂ε_c1.differentiable one_ne_zero x).hasFDerivAt
        have hsq : HasFDerivAt σ_ε
            ((1 / (2 * Real.sqrt (γ₁_ε x * γ₂_ε x))) •
              (γ₁_ε x • fderiv ℝ γ₂_ε x + γ₂_ε x • fderiv ℝ γ₁_ε x)) x :=
          (Real.hasDerivAt_sqrt (mul_pos (hm₁_pos x) (hm₂_pos x)).ne').comp_hasFDerivAt x hprod
        have hfd : fderiv ℝ σ_ε x (b3 k) =
            (γ₁_ε x * fderiv ℝ γ₂_ε x (b3 k) + γ₂_ε x * fderiv ℝ γ₁_ε x (b3 k)) /
              (2 * σ_ε x) := by
          rw [hsq.fderiv]; simp [σ_ε, smul_eq_mul]; ring
        rw [hfd, abs_div, abs_of_pos (mul_pos two_pos (lt_of_lt_of_le hc_min (hσε_bd x).1))]
        have hnum : |γ₁_ε x * fderiv ℝ γ₂_ε x (b3 k) + γ₂_ε x * fderiv ℝ γ₁_ε x (b3 k)| ≤
            2 * K * C_max := by
          have ha1 : |γ₁_ε x * fderiv ℝ γ₂_ε x (b3 k)| ≤ C_max * K := by
            rw [abs_mul, abs_of_pos (hm₁_pos x)]
            exact mul_le_mul (hm₁_b x).2 hd2 (abs_nonneg _) hCmax.le
          have ha2 : |γ₂_ε x * fderiv ℝ γ₁_ε x (b3 k)| ≤ C_max * K := by
            rw [abs_mul, abs_of_pos (hm₂_pos x)]
            exact mul_le_mul (hm₂_b x).2 hd1 (abs_nonneg _) hCmax.le
          linarith [abs_add_le (γ₁_ε x * fderiv ℝ γ₂_ε x (b3 k))
            (γ₂_ε x * fderiv ℝ γ₁_ε x (b3 k))]
        calc _ ≤ (2 * K * C_max) / (2 * c_min) :=
              div_le_div₀ (by positivity) hnum (by positivity)
                (mul_le_mul_of_nonneg_left (hσε_bd x).1 zero_le_two)
          _ = K * C_max / c_min := by field_simp [hc_min.ne']
      unfold dirDeriv; rw [hfd_φ, Complex.norm_real, Real.norm_eq_abs]
      calc _ ≤ |σ_ε x * fderiv ℝ ℓ_ε x (b3 k)| + |ℓ_ε x * fderiv ℝ σ_ε x (b3 k)| := abs_add_le _ _
        _ = σ_ε x * |fderiv ℝ ℓ_ε x (b3 k)| + |ℓ_ε x| * |fderiv ℝ σ_ε x (b3 k)| := by
            rw [abs_mul, abs_mul, abs_of_pos (lt_of_lt_of_le hc_min (hσε_bd x).1)]
        _ ≤ C_max * (K / c_min) + L_log * (K * C_max / c_min) :=
            add_le_add (mul_le_mul (hσε_bd x).2 hd_ℓ (abs_nonneg _) hCmax.le)
              (mul_le_mul (hℓε_bd x) hd_σ (abs_nonneg _) hLlog_nn)
        _ = B_dφ := by dsimp only [B_dφ]; ring
    -- Apply AH55 Plancherel energy identity + pl_weak_diff_pairing_bound_3D to γ₁, γ₂
    obtain ⟨_, hpl_id⟩ := dist_liouville_plancherel_energy_identity_C1 hL hRL_ε hc_min
      hγ₁ε_c1 hγ₂ε_c1 hsupp₁_ε hsupp₂_ε hm₁_b hm₂_b
    dsimp only at hpl_id
    have hL2_1 := hε₁ ε hε_pos ((min_le_right _ _).trans (min_le_left _ _))
    have hL2_2 := hε₂ ε hε_pos ((min_le_right _ _).trans (min_le_right _ _))
    obtain ⟨hi1, hbd1⟩ := pl_weak_diff_pairing_bound_3D hL hRL_ε hK hc_min hε_pos hδL2_pos.le
      hBφ_nn hBdφ_nn hγ₁_cont hbnd₁ hlip₁ hsupp₁ hg₁_mem hg₁_bd hg₁_supp hg₁_comm hL2_1
      hφε_c1 hφε_supp hφε_bd hdφε_bd
    obtain ⟨hi2, hbd2⟩ := pl_weak_diff_pairing_bound_3D hL hRL_ε hK hc_min hε_pos hδL2_pos.le
      hBφ_nn hBdφ_nn hγ₂_cont hbnd₂ hlip₂ hsupp₂ hg₂_mem hg₂_bd hg₂_supp hg₂_comm hL2_2
      hφε_c1 hφε_supp hφε_bd hdφε_bd
    have hdiff_eq : (fun ζ : R3 => conj (𝓕 φ_ε ζ) *
        (distLiouvilleFourier3D L γ₁_ε ζ - distLiouvilleFourier3D L γ₂_ε ζ)) =
        fun ζ => conj (𝓕 φ_ε ζ) *
          (distLiouvilleFourier3D L γ₁_ε ζ - distLiouvilleFourier3D_weak L γ₁ g₁ ζ) -
        conj (𝓕 φ_ε ζ) *
          (distLiouvilleFourier3D L γ₂_ε ζ - distLiouvilleFourier3D_weak L γ₂ g₂ ζ) :=
      funext fun ζ => by rw [hF_eq ζ]; ring
    have henergy_bd : ∫ x in boxSetND b3 L,
        σ_ε x * ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2 ≤
        6 * (B_dφ + B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
      have hnn : 0 ≤ ∫ x in boxSetND b3 L, σ_ε x * ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2 :=
        setIntegral_nonneg (measurableSet_boxSetND b3 L) fun x _ =>
          mul_nonneg (lt_of_lt_of_le hc_min (hσε_bd x).1).le
            (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      calc _ = ‖-((∫ x in boxSetND b3 L, σ_ε x * ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2 : ℝ) :
              ℂ)‖ := by rw [norm_neg, Complex.norm_real, Real.norm_of_nonneg hnn]
        _ = ‖∫ ζ : R3, conj (𝓕 φ_ε ζ) *
              (distLiouvilleFourier3D L γ₁_ε ζ - distLiouvilleFourier3D L γ₂_ε ζ)‖ := by
            rw [← hpl_id]
        _ = ‖(∫ ζ : R3, conj (𝓕 φ_ε ζ) *
              (distLiouvilleFourier3D L γ₁_ε ζ - distLiouvilleFourier3D_weak L γ₁ g₁ ζ)) -
            (∫ ζ : R3, conj (𝓕 φ_ε ζ) *
              (distLiouvilleFourier3D L γ₂_ε ζ - distLiouvilleFourier3D_weak L γ₂ g₂ ζ))‖ := by
            rw [hdiff_eq, integral_sub hi1 hi2]
        _ ≤ _ + _ := norm_sub_le _ _
        _ ≤ _ := by linarith only [hbd1, hbd2]
    have hgrad_bd : ∫ x in boxSetND b3 L, ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2 ≤
        (6 * (B_dφ + B_φ * (K / c_min)) * Real.sqrt ((2 * L) ^ 3) * δ_L2) / c_min := by
      have hgrad_c : Continuous (fun x => ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2) :=
        continuous_finsetSum _ fun k _ =>
          ((ContinuousLinearMap.apply ℝ ℝ (b3 k)).continuous.comp
            (hℓε_c1.continuous_fderiv one_ne_zero)).pow 2
      have hi_cmin : IntegrableOn (fun x => c_min * ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2)
          (boxSetND b3 L) volume :=
        integrableOn_boxSetND_real_of_continuous b3 L (continuous_const.mul hgrad_c)
      have hi_sig : IntegrableOn (fun x => σ_ε x * ∑ k : Fin 3, (fderiv ℝ ℓ_ε x (b3 k)) ^ 2)
          (boxSetND b3 L) volume :=
        integrableOn_boxSetND_real_of_continuous b3 L (hσε_c1.continuous.mul hgrad_c)
      have hmono := setIntegral_mono_on hi_cmin hi_sig
        (measurableSet_boxSetND b3 L) fun x _ =>
        mul_le_mul_of_nonneg_right (hσε_bd x).1 (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      rw [integral_const_mul] at hmono
      rw [le_div_iff₀ hc_min]; linarith only [hmono, henergy_bd]
    -- Box Poincaré on ℓ_ε
    have hℓε_bdry : ∀ (j : Fin 3) (y : Fin 2 → ℝ), y ∈ boxCube 2 L →
        ℓ_ε (boxPoint b3 j (L / 2) y) = 0 ∧ ℓ_ε (boxPoint b3 j (-L / 2) y) = 0 := fun j y _ => by
      have hface : ∀ s : ℝ, |s| = L / 2 → ℓ_ε (boxPoint b3 j s y) = 0 := fun s hs => by
        have hgt : R + Real.sqrt 3 * ε < ‖boxPoint b3 j s y‖ := by
          have h1 : L / 2 = |⟪boxPoint b3 j s y, b3 j⟫| := by
            rw [real_inner_comm, boxPoint_inner_same, hs]
          have h2 : |⟪boxPoint b3 j s y, b3 j⟫| ≤ ‖boxPoint b3 j s y‖ := by
            calc _ ≤ ‖boxPoint b3 j s y‖ * ‖b3 j‖ := abs_real_inner_le_norm _ _
              _ = ‖boxPoint b3 j s y‖ := by rw [b3.orthonormal.1 j, mul_one]
          linarith only [hRL_ε, h1, h2]
        have hnot1 : boxPoint b3 j s y ∉ tsupport (fun z => γ₁_ε z - 1) := fun h => by
          have := hsupp₁_ε h; rw [Metric.mem_closedBall, dist_zero_right] at this; linarith
        have hnot2 : boxPoint b3 j s y ∉ tsupport (fun z => γ₂_ε z - 1) := fun h => by
          have := hsupp₂_ε h; rw [Metric.mem_closedBall, dist_zero_right] at this; linarith
        have e1 : γ₁_ε (boxPoint b3 j s y) - 1 = 0 :=
          image_eq_zero_of_notMem_tsupport (f := fun z => γ₁_ε z - 1) hnot1
        have e2 : γ₂_ε (boxPoint b3 j s y) - 1 = 0 :=
          image_eq_zero_of_notMem_tsupport (f := fun z => γ₂_ε z - 1) hnot2
        dsimp only [ℓ_ε]; rw [show γ₁_ε _ = 1 by linarith, show γ₂_ε _ = 1 by linarith]; simp
      exact ⟨hface (L / 2) (abs_of_pos (by positivity)),
        hface (-L / 2) (by rw [neg_div, abs_neg, abs_of_pos (by positivity)])⟩
    have hpoin := box_poincare_ineq_C1_3D hL hℓε_c1 hℓε_bdry
    have hℓε_L2 : 2 * ∫ x in boxSetND b3 L, (ℓ_ε x) ^ 2 ≤ η / 2 := by
      have hstep : 2 * ∫ x in boxSetND b3 L, (ℓ_ε x) ^ 2 ≤
          (L ^ 2 / (6 * c_min)) * 6 * (B_dφ + B_φ * (K / c_min)) *
            Real.sqrt ((2 * L) ^ 3) * δ_L2 := by
        have hmul := mul_le_mul_of_nonneg_left hgrad_bd (by positivity : (0 : ℝ) ≤ L ^ 2 / 12)
        have hcomb := hpoin.trans hmul
        have hrew : 2 * ((L ^ 2 / 12) * ((6 * (B_dφ + B_φ * (K / c_min)) *
            Real.sqrt ((2 * L) ^ 3) * δ_L2) / c_min)) =
            (L ^ 2 / (6 * c_min)) * 6 * (B_dφ + B_φ * (K / c_min)) *
              Real.sqrt ((2 * L) ^ 3) * δ_L2 := by field_simp [hc_min.ne']; ring
        linarith only [hcomb, hrew]
      refine hstep.trans ?_
      calc _ ≤ C_poin * δ_L2 :=
            mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) hδL2_pos.le
        _ = η / 2 := by dsimp only [δ_L2]; field_simp [hCpoin_pos.ne']
    -- Pointwise uniform error |ℓ x - ℓ_ε x| ≤ (K * √3 * ε) / c_min
    have hpt_ℓ : ∀ x : R3, (ℓ x) ^ 2 ≤
        2 * ((K * Real.sqrt 3 / c_min) * ε) ^ 2 + 2 * (ℓ_ε x) ^ 2 := fun x => by
      have hhol1 : ∀ u v : R3, |γ₁ u - γ₁ v| ≤ K * ‖u - v‖ ^ (1 : ℝ) := fun u v => by
        simpa using hlip₁ u v
      have hhol2 : ∀ u v : R3, |γ₂ u - γ₂ v| ≤ K * ‖u - v‖ ^ (1 : ℝ) := fun u v => by
        simpa using hlip₂ u v
      have hm1 := abs_mollify3D_sub_le_holder hε_pos zero_lt_one hK
        hγ₁_cont.aestronglyMeasurable hhol1 x
      have hm2 := abs_mollify3D_sub_le_holder hε_pos zero_lt_one hK
        hγ₂_cont.aestronglyMeasurable hhol2 x
      rw [Real.rpow_one] at hm1 hm2
      have hlg1 := (abs_log_sub_log_le_div hc_min (hm₁_b x).1 (hbnd₁ x).1).trans
        (div_le_div_of_nonneg_right hm1 hc_min.le)
      have hlg2 := (abs_log_sub_log_le_div hc_min (hm₂_b x).1 (hbnd₂ x).1).trans
        (div_le_div_of_nonneg_right hm2 hc_min.le)
      have hdiff : |ℓ x - ℓ_ε x| ≤ (K * Real.sqrt 3 / c_min) * ε := by
        have hrew : ℓ x - ℓ_ε x = (1 / 2) * ((Real.log (γ₁ x) - Real.log (γ₁_ε x)) -
            (Real.log (γ₂ x) - Real.log (γ₂_ε x))) := by dsimp only [ℓ, ℓ_ε]; ring
        rw [hrew, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
        have h1' : |Real.log (γ₁ x) - Real.log (γ₁_ε x)| ≤ K * (Real.sqrt 3 * ε) / c_min := by
          rwa [abs_sub_comm]
        have h2' : |Real.log (γ₂ x) - Real.log (γ₂_ε x)| ≤ K * (Real.sqrt 3 * ε) / c_min := by
          rwa [abs_sub_comm]
        have hsub := (abs_sub _ _).trans (add_le_add h1' h2')
        have heq : (1 / 2) * (K * (Real.sqrt 3 * ε) / c_min + K * (Real.sqrt 3 * ε) / c_min) =
            (K * Real.sqrt 3 / c_min) * ε := by ring
        linarith only [hsub, heq]
      have hsq : (ℓ x - ℓ_ε x) ^ 2 ≤ ((K * Real.sqrt 3 / c_min) * ε) ^ 2 := by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hdiff 2
      nlinarith [sq_nonneg (ℓ x - 2 * ℓ_ε x)]
    have hvol : ∫ _x in boxSetND b3 L, (1 : ℝ) ≤ (2 * L) ^ 3 := by
      have h1 := setIntegral_boxSetND_b3_le_torus_any b3 hL
        (continuous_const : Continuous fun _ : R3 => (1 : ℝ)) (fun _ => zero_le_one)
      simpa [Measure.real] using h1
    have hi1 := integrableOn_boxSetND_real_of_continuous b3 L (hℓ_c.pow 2)
    have hi_c := integrableOn_boxSetND_real_of_continuous b3 L
      (continuous_const :
        Continuous fun _ : R3 => 2 * ((K * Real.sqrt 3 / c_min) * ε) ^ 2 * (1 : ℝ))
    have hi_e : IntegrableOn (fun x => 2 * (ℓ_ε x) ^ 2) (boxSetND b3 L) volume :=
      integrableOn_boxSetND_real_of_continuous b3 L
        (continuous_const.mul (hℓε_c1.continuous.pow 2))
    have hmono := setIntegral_mono_on hi1 (hi_c.add hi_e) (measurableSet_boxSetND b3 L)
      fun x _ => by dsimp only [Pi.add_apply]; rw [mul_one]; exact hpt_ℓ x
    dsimp only [Pi.add_apply, Pi.pow_apply] at hmono
    rw [integral_add hi_c hi_e, integral_const_mul, integral_const_mul] at hmono
    have hunif_le : 2 * ((K * Real.sqrt 3 / c_min) * ε) ^ 2 *
        (∫ _x in boxSetND b3 L, (1 : ℝ)) ≤ η / 2 := by
      have hε2 : ε ^ 2 ≤ η / (2 * C_unif) := by
        have hle : ε ≤ Real.sqrt (η / (2 * C_unif)) := (min_le_left _ _).trans (min_le_right _ _)
        calc ε ^ 2 ≤ (Real.sqrt (η / (2 * C_unif))) ^ 2 := pow_le_pow_left₀ hε_pos.le hle 2
          _ = η / (2 * C_unif) := Real.sq_sqrt (by positivity)
      calc _ ≤ 2 * ((K * Real.sqrt 3 / c_min) * ε) ^ 2 * (2 * L) ^ 3 :=
            mul_le_mul_of_nonneg_left hvol (by positivity)
        _ = (2 * (2 * L) ^ 3 * (K * Real.sqrt 3 / c_min) ^ 2) * ε ^ 2 := by ring
        _ ≤ C_unif * (η / (2 * C_unif)) :=
            mul_le_mul (le_add_of_nonneg_right zero_le_one) hε2 (sq_nonneg _) hCunif_pos.le
        _ = η / 2 := by field_simp [hCunif_pos.ne']
    linarith only [hmono, hunif_le, hℓε_L2]
  -- Conclude ℓ = 0 everywhere, hence γ₁ = γ₂
  have hfull_zero : ∫ x : R3, (ℓ x) ^ 2 = 0 := by
    rw [← setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
      rw [hℓ_zero_out x hx, zero_pow two_ne_zero]]
    exact hint_ℓ2_zero
  have hi_full : Integrable (fun x : R3 => (ℓ x) ^ 2) volume := by
    have hind : (fun x : R3 => (ℓ x) ^ 2) = (boxSetND b3 L).indicator (fun x => (ℓ x) ^ 2) :=
      funext fun x => by
        by_cases hx : x ∈ boxSetND b3 L
        · rw [Set.indicator_of_mem hx]
        · rw [Set.indicator_of_notMem hx, hℓ_zero_out x hx, zero_pow two_ne_zero]
    rw [hind]
    exact (integrableOn_boxSetND_real_of_continuous b3 L (hℓ_c.pow 2)).integrable_indicator
      (measurableSet_boxSetND b3 L)
  have hae : (fun x : R3 => (ℓ x) ^ 2) =ᵐ[volume] 0 :=
    (integral_eq_zero_iff_of_nonneg (fun _ => sq_nonneg _) hi_full).mp hfull_zero
  have hall : ∀ x : R3, (ℓ x) ^ 2 = 0 :=
    congrFun ((hℓ_c.pow 2).ae_eq_iff_eq volume continuous_const |>.mp hae)
  funext x
  have hℓx : ℓ x = 0 := sq_eq_zero_iff.mp (hall x)
  have hlog_eq : Real.log (γ₁ x) = Real.log (γ₂ x) := by dsimp only [ℓ] at hℓx; linarith
  exact Real.log_injOn_pos (Set.mem_Ioi.mpr (hγ₁_pos x)) (Set.mem_Ioi.mpr (hγ₂_pos x)) hlog_eq

/-- **Haberman–Tataru (2013, *Duke Math. J.*, Theorem 1) Small-Lipschitz 3D Calderón Global
Uniqueness in Measurable Weak `H¹(Q_L)` (Zero `C¹` Assumption):**
let `γ₁, γ₂ : ℝ³ → ℝ` be raw `K`-Lipschitz conductivities (NOT assumed differentiable!)
satisfying `c_min ≤ γ_j ≤ C_max`, `tsupport (γ_j - 1) ⊆ closedBall 0 R`, `2 * R < L`, and
the explicit small-Lipschitz contraction `(144 * L / π) * (K / c_min) ≤ 1 / 4`.
If `γ₁` and `γ₂` have the same measurable weak `H¹(Q_L)` Dirichlet-to-Neumann map
`HasEqualWeakH1MeasurableAnisoDtN`, then `γ₁ = γ₂` identically on `ℝ³`! -/
theorem small_lipschitz_calderon_uniqueness_3D_H1 {R L c_min C_max K : ℝ}
    (hL : 0 < L) (_hR : 0 ≤ R) (hRL : 2 * R < L) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    (hsmall : (144 * L / Real.pi) * (K / c_min) ≤ 1 / 4)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max)
    (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hdtn : HasEqualWeakH1MeasurableAnisoDtN hL hc_min
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
        (isAnisoElliptic_isoMat3 hbnd₁))
      (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
        (isAnisoElliptic_isoMat3 hbnd₂))) :
    γ₁ = γ₂ := by
  have hCmax : 0 < C_max := lt_of_lt_of_le hc_min ((hbnd₁ 0).1.trans (hbnd₁ 0).2)
  have hγ₁_bd : ∀ z, |γ₁ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd₁ z).1], (hbnd₁ z).2⟩
  have hγ₂_bd : ∀ z, |γ₂ z| ≤ C_max := fun z => abs_le.mpr ⟨by linarith [(hbnd₂ z).1], (hbnd₂ z).2⟩
  -- Enlarge R to R' = max R (L / 4) > 0 while preserving 2 * R' < L
  set R' : ℝ := max R (L / 4)
  have hR'_pos : 0 < R' := lt_of_lt_of_le (by positivity : (0 : ℝ) < L / 4) (le_max_right _ _)
  have hR'L : 2 * R' < L := by
    have h1 : 2 * R < L := hRL
    have h2 : 2 * (L / 4) < L := by linarith
    dsimp only [R']; rcases le_total R (L / 4) with h | h
    · rwa [max_eq_right h]
    · rwa [max_eq_left h]
  have hsupp₁' : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R' :=
    hsupp₁.trans (Metric.closedBall_subset_closedBall (le_max_left _ _))
  have hsupp₂' : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R' :=
    hsupp₂.trans (Metric.closedBall_subset_closedBall (le_max_left _ _))
  -- Extract Banach-Alaoglu weak L² gradients g₁, g₂ (zero Rademacher theorem!)
  have hex₁ := fun k => exists_weak_L2_grad_of_lipschitz hR'_pos hK hCmax.le hγ₁_cont hγ₁_bd
    hlip₁ hsupp₁' k
  have hex₂ := fun k => exists_weak_L2_grad_of_lipschitz hR'_pos hK hCmax.le hγ₂_cont hγ₂_bd
    hlip₂ hsupp₂' k
  choose g₁ hg₁_mem hg₁_bd hg₁_supp hg₁_comm using hex₁
  choose g₂ hg₂_mem hg₂_bd hg₂_supp hg₂_comm using hex₂
  have hF_eq : ∀ ζ : R3, distLiouvilleFourier3D_weak L γ₁ g₁ ζ =
      distLiouvilleFourier3D_weak L γ₂ g₂ ζ :=
    distLiouvilleFourier3D_weak_eq_of_small_lip_dtn_3D hL hR'_pos hR'L hc_min hK hsmall
      hγ₁_cont hγ₂_cont hsupp₁' hsupp₂' hbnd₁ hbnd₂ hlip₁ hlip₂
      hg₁_mem hg₂_mem hg₁_bd hg₂_bd hg₁_supp hg₂_supp hg₁_comm hg₂_comm hdtn
  exact pl_weak_energy_limit_3D hL hR'_pos hR'L hc_min hK hγ₁_cont hγ₂_cont hsupp₁' hsupp₂'
    hbnd₁ hbnd₂ hlip₁ hlip₂ hg₁_mem hg₂_mem hg₁_bd hg₂_bd hg₁_supp hg₂_supp hg₁_comm hg₂_comm hF_eq

end SmallLipschitzUniqueness3D

/-! ## Section 3: Non-`C¹` 3D Cone Witness & Small-Lipschitz Calderón Capstone -/

section SmallLipschitzWitnessAndCapstone

/-- Explicit non-`C¹` small-Lipschitz 3D cone conductivity
`γ₀(x) = 1 + (1 / 1000) * max 0 (1 - ‖x‖)`. It is globally `(1/1000)`-Lipschitz, satisfies
`1 ≤ γ₀ ≤ 2`, `tsupport (γ₀ - 1) ⊆ closedBall 0 1`, and the Haberman–Tataru smallness bound
`(144 * 3 / π) * ((1 / 1000) / 1) ≤ 1 / 4`, yet is **NOT differentiable at `0`** (genuinely
outside `C¹` and `AH60`!). -/
noncomputable def smallLipschitzConeCond (x : R3) : ℝ :=
  1 + (1 / 1000 : ℝ) * max 0 (1 - ‖x‖)

theorem smallLipschitzConeCond_lipschitz (x y : R3) :
    |smallLipschitzConeCond x - smallLipschitzConeCond y| ≤ (1 / 1000 : ℝ) * ‖x - y‖ := by
  unfold smallLipschitzConeCond
  have hrew : (1 + (1 / 1000 : ℝ) * max 0 (1 - ‖x‖)) -
      (1 + (1 / 1000 : ℝ) * max 0 (1 - ‖y‖)) =
      (1 / 1000 : ℝ) * (max 0 (1 - ‖x‖) - max 0 (1 - ‖y‖)) := by ring
  rw [hrew, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 1000)]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  have hmax : |max (0 : ℝ) (1 - ‖x‖) - max 0 (1 - ‖y‖)| ≤ |(1 - ‖x‖) - (1 - ‖y‖)| := by
    rw [max_comm (0 : ℝ) (1 - ‖x‖), max_comm (0 : ℝ) (1 - ‖y‖)]
    exact abs_max_sub_max_le_abs (1 - ‖x‖) (1 - ‖y‖) 0
  have hsub : |(1 - ‖x‖) - (1 - ‖y‖)| = |‖x‖ - ‖y‖| := by
    rw [show (1 - ‖x‖) - (1 - ‖y‖) = -(‖x‖ - ‖y‖) by ring, abs_neg]
  exact hmax.trans (hsub.trans_le (abs_norm_sub_norm_le x y))

theorem smallLipschitzConeCond_continuous : Continuous smallLipschitzConeCond := by
  unfold smallLipschitzConeCond
  exact continuous_const.add
    (continuous_const.mul (continuous_const.max (continuous_const.sub continuous_norm)))

theorem smallLipschitzConeCond_bounds (x : R3) :
    1 ≤ smallLipschitzConeCond x ∧ smallLipschitzConeCond x ≤ 2 := by
  unfold smallLipschitzConeCond
  have h0 : 0 ≤ max (0 : ℝ) (1 - ‖x‖) := le_max_left _ _
  have h1 : max (0 : ℝ) (1 - ‖x‖) ≤ 1 := max_le (by norm_num) (by linarith [norm_nonneg x])
  constructor <;> linarith

theorem smallLipschitzConeCond_tsupport :
    tsupport (fun x => smallLipschitzConeCond x - 1) ⊆ Metric.closedBall (0 : R3) 1 := by
  refine closure_minimal (fun x hx => ?_) Metric.isClosed_closedBall
  rw [Metric.mem_closedBall, dist_zero_right]
  by_contra hgt; push Not at hgt
  have h0 : max (0 : ℝ) (1 - ‖x‖) = 0 := max_eq_left (by linarith)
  exact hx (by dsimp only [smallLipschitzConeCond]; rw [h0]; ring)

theorem smallLipschitzConeCond_smallness :
    (144 * (3 : ℝ) / Real.pi) * ((1 / 1000 : ℝ) / 1) ≤ 1 / 4 := by
  have hpi : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have h1 : 144 * (3 : ℝ) / Real.pi ≤ 144 := by
    rw [div_le_iff₀ Real.pi_pos]; linarith
  nlinarith

/-- **Strict Non-`C¹` Witness Proof:** `smallLipschitzConeCond` is NOT differentiable at `0`
(its one-sided directional slopes along `b3 0` are `+1/1000` from the left and `-1/1000` from
the right). -/
theorem smallLipschitzConeCond_not_differentiableAt_zero :
    ¬ DifferentiableAt ℝ smallLipschitzConeCond (0 : R3) := by
  intro hd
  let g : ℝ → ℝ := fun t => smallLipschitzConeCond (t • b3 0)
  have hline : HasDerivAt (fun t : ℝ => t • b3 0) (b3 0) (0 : ℝ) := by
    simpa using (hasDerivAt_id (0 : ℝ)).smul_const (b3 0)
  have hdg : HasDerivAt g (fderiv ℝ smallLipschitzConeCond 0 (b3 0)) (0 : ℝ) := by
    have h0 : (0 : ℝ) • b3 0 = (0 : R3) := zero_smul ℝ (b3 0)
    have hfd : HasFDerivAt smallLipschitzConeCond (fderiv ℝ smallLipschitzConeCond 0)
        ((0 : ℝ) • b3 0) := by rw [h0]; exact hd.hasFDerivAt
    exact hfd.comp_hasDerivAt (0 : ℝ) hline
  have hg_right : HasDerivWithinAt g (-1 / 1000 : ℝ) (Set.Ici (0 : ℝ)) (0 : ℝ) := by
    have hbase : HasDerivWithinAt (fun t : ℝ => 1 + (1 / 1000 : ℝ) * (1 - t)) (-1 / 1000 : ℝ)
        (Set.Ici (0 : ℝ)) (0 : ℝ) := by
      have h1 : HasDerivAt (fun t : ℝ => 1 + (1 / 1000 : ℝ) * (1 - t))
          (-1 / 1000 : ℝ) (0 : ℝ) := by
        have hsub : HasDerivAt (fun t : ℝ => 1 - t) (-1 : ℝ) (0 : ℝ) :=
          (hasDerivAt_id (0 : ℝ)).const_sub 1
        exact ((hsub.const_mul (1 / 1000 : ℝ)).const_add 1).congr_deriv (by norm_num)
      exact h1.hasDerivWithinAt
    refine hbase.congr_of_eventuallyEq ?_ (by
      dsimp only [g, smallLipschitzConeCond]; simp)
    filter_upwards [nhdsWithin_le_nhds (Iio_mem_nhds zero_lt_one), self_mem_nhdsWithin] with
      t ht1 ht0
    have ht_lt : t < 1 := ht1
    have ht_nn : 0 ≤ t := ht0
    have hnorm : ‖t • b3 0‖ = t := by
      rw [norm_smul, Real.norm_of_nonneg ht_nn, b3.orthonormal.1 0, mul_one]
    dsimp only [g, smallLipschitzConeCond]
    rw [hnorm, max_eq_right (by linarith : (0 : ℝ) ≤ 1 - t)]
  have hg_left : HasDerivWithinAt g (1 / 1000 : ℝ) (Set.Iic (0 : ℝ)) (0 : ℝ) := by
    have hbase : HasDerivWithinAt (fun t : ℝ => 1 + (1 / 1000 : ℝ) * (1 + t)) (1 / 1000 : ℝ)
        (Set.Iic (0 : ℝ)) (0 : ℝ) := by
      have h1 : HasDerivAt (fun t : ℝ => 1 + (1 / 1000 : ℝ) * (1 + t))
          (1 / 1000 : ℝ) (0 : ℝ) := by
        have hadd : HasDerivAt (fun t : ℝ => 1 + t) (1 : ℝ) (0 : ℝ) :=
          (hasDerivAt_id (0 : ℝ)).const_add 1
        simpa using (hadd.const_mul (1 / 1000 : ℝ)).const_add 1
      exact h1.hasDerivWithinAt
    refine hbase.congr_of_eventuallyEq ?_ (by
      dsimp only [g, smallLipschitzConeCond]; simp)
    filter_upwards [nhdsWithin_le_nhds (Ioi_mem_nhds (by norm_num : (-1 : ℝ) < 0)),
      self_mem_nhdsWithin] with t ht1 ht0
    have ht_gt : -1 < t := ht1
    have ht_np : t ≤ 0 := ht0
    have hnorm : ‖t • b3 0‖ = -t := by
      rw [norm_smul, Real.norm_of_nonpos ht_np, b3.orthonormal.1 0, mul_one]
    dsimp only [g, smallLipschitzConeCond]
    rw [hnorm, show 1 - -t = 1 + t by ring, max_eq_right (by linarith : (0 : ℝ) ≤ 1 + t)]
  have heqR : fderiv ℝ smallLipschitzConeCond 0 (b3 0) = -1 / 1000 :=
    (hdg.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ici (0 : ℝ))).symm.trans
      (hg_right.derivWithin (uniqueDiffWithinAt_Ici (0 : ℝ)))
  have heqL : fderiv ℝ smallLipschitzConeCond 0 (b3 0) = 1 / 1000 :=
    (hdg.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Iic (0 : ℝ))).symm.trans
      (hg_left.derivWithin (uniqueDiffWithinAt_Iic (0 : ℝ)))
  linarith

/-- **Haberman–Tataru (2013) Small-Lipschitz 3D Calderón Grand Capstone:**
bundles:
1. Full global uniqueness `small_lipschitz_calderon_uniqueness_3D_H1` for arbitrary raw
   `K`-Lipschitz conductivities (`W^{1,∞} \ C¹`, zero differentiability hypothesis) directly from
   `HasEqualWeakH1MeasurableAnisoDtN` under `(144 * L / π) * (K / c_min) ≤ 1 / 4`.
2. Non-vacuity and strict non-`C¹` separation via the explicit 3D cone witness
   `γ₀(x) = 1 + (1/1000) * max 0 (1 - ‖x‖)` on `Q_3`:
   - `γ₀` satisfies all hypotheses of (1) with `R = 1, L = 3, c_min = 1, C_max = 2, K = 1/1000`,
   - `¬ DifferentiableAt ℝ γ₀ 0` (strictly outside `C¹` / `AH60`),
   - `HasEqualWeakH1MeasurableAnisoDtN` holds reflexively for `γ₀`, and
   - `γ₀` admits a UNIQUE weak `H¹(Q_3)` Dirichlet solution on the sharp corner-obstruction
     boundary trace `cornerSqTrace 3` (which has NO classical `C²` solution on `Q_3`). -/
theorem small_lipschitz_calderon_3D_capstone :
    (∀ {R L c_min C_max K : ℝ} (hL : 0 < L) (_hR : 0 ≤ R) (hRL : 2 * R < L)
        (hc_min : 0 < c_min) (hK : 0 ≤ K)
        (_hsmall : (144 * L / Real.pi) * (K / c_min) ≤ 1 / 4)
        {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
        (_hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
        (_hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
        (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max)
        (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
        (_hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
        (_hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖),
        HasEqualWeakH1MeasurableAnisoDtN hL hc_min
          (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₁_cont)
            (isAnisoElliptic_isoMat3 hbnd₁))
          (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₂_cont)
            (isAnisoElliptic_isoMat3 hbnd₂)) →
        γ₁ = γ₂) ∧
    (∃ (γ₀ : R3 → ℝ) (hγ₀_c : Continuous γ₀)
        (hbnd₀ : ∀ x, (1 : ℝ) ≤ γ₀ x ∧ γ₀ x ≤ 2),
      (∀ x y : R3, |γ₀ x - γ₀ y| ≤ (1 / 1000 : ℝ) * ‖x - y‖) ∧
      tsupport (fun x => γ₀ x - 1) ⊆ Metric.closedBall (0 : R3) 1 ∧
      (144 * (3 : ℝ) / Real.pi) * ((1 / 1000 : ℝ) / 1) ≤ 1 / 4 ∧
      ¬ DifferentiableAt ℝ γ₀ (0 : R3) ∧
      HasEqualWeakH1MeasurableAnisoDtN (by norm_num : (0 : ℝ) < 3) zero_lt_one
        (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₀_c)
          (isAnisoElliptic_isoMat3 hbnd₀))
        (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 hγ₀_c)
          (isAnisoElliptic_isoMat3 hbnd₀)) ∧
      ∃! u : H1Box3 3,
        u - embH1 3 (by norm_num) (cornerSqTrace 3)
            ((contDiff_cornerSqTrace 3).of_le (by simp)) ∈
          H10Box3 3 (by norm_num) ∧
        ∀ e ∈ H10Box3 3 (by norm_num), h1AnisoBilin 3 (isoMat3 γ₀) u e = 0) := by
  refine ⟨@small_lipschitz_calderon_uniqueness_3D_H1, ?_⟩
  refine ⟨smallLipschitzConeCond, smallLipschitzConeCond_continuous, smallLipschitzConeCond_bounds,
    smallLipschitzConeCond_lipschitz, smallLipschitzConeCond_tsupport,
    smallLipschitzConeCond_smallness, smallLipschitzConeCond_not_differentiableAt_zero,
    fun _ _ _ _ => rfl, ?_⟩
  exact exists_unique_weakAnisoDirichletLiftMeas (by norm_num : (0 : ℝ) < 3) zero_lt_one
    (isMeasurableAnisoElliptic_of_continuous (continuous_isoMat3 smallLipschitzConeCond_continuous)
      (isAnisoElliptic_isoMat3 smallLipschitzConeCond_bounds))
    (embH1 3 (by norm_num) (cornerSqTrace 3) ((contDiff_cornerSqTrace 3).of_le (by simp)))

end SmallLipschitzWitnessAndCapstone

end MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D
