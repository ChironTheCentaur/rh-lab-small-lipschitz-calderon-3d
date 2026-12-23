/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib
public import SmallLipschitzCalderon3D

/-!
# Solution: Haberman–Tataru (2013) Theorem 1 — Raw Small-Lipschitz (`W^{1,∞} \ C¹`) 3D Calderón Uniqueness in Weak `H¹(Q_L)`
-/

set_option autoImplicit false
@[expose] public section

noncomputable section
namespace SmallLipschitzCalderon3DChallenge
open MeasureTheory Metric Set Matrix
open scoped BigOperators RealInnerProductSpace

abbrev Rd (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev R3 := EuclideanSpace ℝ (Fin 3)
abbrev b3 : OrthonormalBasis (Fin 3) ℝ R3 := EuclideanSpace.basisFun (Fin 3) ℝ
abbrev AnisoMatR (d : ℕ) := Rd d → Matrix (Fin d) (Fin d) ℝ

noncomputable def isoMat3 (γ : R3 → ℝ) : AnisoMatR 3 :=
  fun x => γ x • (1 : Matrix (Fin 3) (Fin 3) ℝ)

def boxCoordEquiv {d : ℕ} (b : OrthonormalBasis (Fin d) ℝ (Rd d)) : (Fin d → ℝ) ≃ᵐ Rd d :=
  (MeasurableEquiv.toLp 2 (Fin d → ℝ)).trans b.repr.symm.toHomeomorph.toMeasurableEquiv
def boxCube (d : ℕ) (L : ℝ) : Set (Fin d → ℝ) :=
  Set.univ.pi fun _ : Fin d => Set.Ioc (-L / 2) (L / 2)
def boxPoint {m : ℕ} (b : OrthonormalBasis (Fin (m + 1)) ℝ (Rd (m + 1))) (j : Fin (m + 1))
    (t : ℝ) (y : Fin m → ℝ) : Rd (m + 1) :=
  boxCoordEquiv b (j.insertNth t y)
def boxSetND {d : ℕ} (b : OrthonormalBasis (Fin d) ℝ (Rd d)) (L : ℝ) : Set (Rd d) :=
  {x : Rd d | ∀ j : Fin d, ⟪b j, x⟫ ∈ Set.Ioc (-L / 2) (L / 2)}
noncomputable def gradVec {d : ℕ} (u : Rd d → ℝ) (x : Rd d) : Fin d → ℝ :=
  fun i => fderiv ℝ u x (EuclideanSpace.single i 1)
def VanishesBoxBdryR (L : ℝ) (e : R3 → ℝ) : Prop :=
  ∀ (j : Fin 3) (y : Fin 2 → ℝ), y ∈ boxCube 2 L →
    e (boxPoint b3 j (L / 2) y) = 0 ∧ e (boxPoint b3 j (-L / 2) y) = 0

noncomputable abbrev μBox3 (L : ℝ) : Measure R3 := volume.restrict (boxSetND b3 L)
noncomputable abbrev H1Ambient (L : ℝ) := Lp (EuclideanSpace ℝ (Fin 4)) 2 (μBox3 L)

noncomputable def jet4 (u : R3 → ℝ) (x : R3) : EuclideanSpace ℝ (Fin 4) :=
  WithLp.toLp 2 (fun k : Fin 4 => Fin.cases (u x) (fun j : Fin 3 => gradVec u x j) k)

def IsH1Jet (L : ℝ) (u : R3 → ℝ) (U : H1Ambient L) : Prop :=
  (U : R3 → EuclideanSpace ℝ (Fin 4)) =ᵐ[μBox3 L] jet4 u

def H1Box3 (L : ℝ) : Set (H1Ambient L) :=
  { U : H1Ambient L |
    ∀ (φ : R3 → ℝ), ContDiff ℝ 2 φ → VanishesBoxBdryR L φ → ∀ j : Fin 3,
      ∫ x, ((U x : EuclideanSpace ℝ (Fin 4)) 0 * gradVec φ x j +
            (U x : EuclideanSpace ℝ (Fin 4)) j.succ * φ x) ∂(μBox3 L) = 0 }

def H10Box3 (L : ℝ) : Set (H1Ambient L) :=
  closure { U : H1Ambient L |
    ∃ (e : R3 → ℝ), ContDiff ℝ 2 e ∧ VanishesBoxBdryR L e ∧ IsH1Jet L e U }

noncomputable def h1AnisoBilin (L : ℝ) (A : AnisoMatR 3) (U V : H1Ambient L) : ℝ :=
  ∫ x, dotProduct (fun i : Fin 3 => (U x : EuclideanSpace ℝ (Fin 4)) i.succ)
    ((A x).mulVec (fun j : Fin 3 => (V x : EuclideanSpace ℝ (Fin 4)) j.succ)) ∂(μBox3 L)

def IsWeakH1AnisoHarmonic (L : ℝ) (A : AnisoMatR 3) (U : H1Ambient L) : Prop :=
  U ∈ H1Box3 L ∧ ∀ E ∈ H10Box3 L, h1AnisoBilin L A U E = 0

/-- Weak conormal `H¹(Q_L)` DtN equality (`Λ_{A₁} = Λ_{A₂}`) on all `C²` boundary data. -/
def HasEqualWeakH1AnisoDtN (L : ℝ) (A₁ A₂ : AnisoMatR 3) : Prop :=
  ∀ (g h : R3 → ℝ), ContDiff ℝ 2 g → ContDiff ℝ 2 h →
    ∀ (G H U₁ U₂ : H1Ambient L), IsH1Jet L g G → IsH1Jet L h H →
      IsWeakH1AnisoHarmonic L A₁ U₁ → U₁ - G ∈ H10Box3 L →
      IsWeakH1AnisoHarmonic L A₂ U₂ → U₂ - G ∈ H10Box3 L →
      h1AnisoBilin L A₁ U₁ H = h1AnisoBilin L A₂ U₂ H

noncomputable def polyMollifier1D (t : ℝ) : ℝ :=
  if |t| ≤ 1 then (35 / 32 : ℝ) * (1 - t ^ 2) ^ 3 else 0

noncomputable def polyMollifier3D (h : ℝ) (y : R3) : ℝ :=
  (h⁻¹) ^ 3 * ∏ j : Fin 3, polyMollifier1D (y j / h)

/-- 3D polynomial mollification `(polyMollifier3D h ∗ γ)(x)`. -/
noncomputable def mollify3D (h : ℝ) (γ : R3 → ℝ) (x : R3) : ℝ :=
  ∫ y : R3, polyMollifier3D h y * γ (x - y)

/-- Explicit non-`C¹` small-Lipschitz 3D cone conductivity `γ₀(x) = 1 + (1/1000) max 0 (1 - ‖x‖)`. -/
noncomputable def smallLipschitzConeCond (x : R3) : ℝ :=
  1 + (1 / 1000 : ℝ) * max 0 (1 - ‖x‖)

noncomputable def cornerSqTrace (L : ℝ) (x : R3) : ℝ :=
  ‖x - WithLp.toLp 2 ![L / 2, L / 2, L / 2]‖ ^ 2


section Bridge

private lemma inner_vec_ibpTestVec (v : EuclideanSpace ℝ (Fin 4))
    (φ : MathlibExt.Analysis.Scattering.HelmholtzVolumeScattering.R3 → ℝ) (j : Fin 3)
    (x : MathlibExt.Analysis.Scattering.HelmholtzVolumeScattering.R3) :
    ⟪v, MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.ibpTestVec φ j x⟫ =
      v 0 * MathlibExt.Analysis.Scattering.AnisotropicCalderon3D.gradVec φ x j +
      v j.succ * φ x := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  have h1 : (1 : Fin 4) = Fin.succ 0 := rfl
  have h2 : (2 : Fin 4) = Fin.succ 1 := rfl
  have h3 : (3 : Fin 4) = Fin.succ 2 := rfl
  simp only [star_trivial, dotProduct, Fin.sum_univ_four,
    MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.ibpTestVec, WithLp.ofLp_toLp, h1, h2, h3]
  fin_cases j <;> simp [Fin.succ] <;> ring

private lemma inner_ibpTestLp_eq (L : ℝ)
    (U : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L)
    (φ : MathlibExt.Analysis.Scattering.HelmholtzVolumeScattering.R3 → ℝ)
    (hφ : ContDiff ℝ 2 φ) (j : Fin 3) :
    ⟪U, MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.ibpTestLp L φ
          (hφ.of_le (by norm_num)) j⟫ =
      ∫ x, ((U x : EuclideanSpace ℝ (Fin 4)) 0 *
            MathlibExt.Analysis.Scattering.AnisotropicCalderon3D.gradVec φ x j +
            (U x : EuclideanSpace ℝ (Fin 4)) j.succ * φ x)
        ∂(MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.μBox3 L) := by
  rw [MeasureTheory.L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [(MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.memLp_two_μBox3_of_continuous L
    (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.continuous_ibpTestVec
      (hφ.of_le (by norm_num)) j)).coeFn_toLp] with x hx
  dsimp only [MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.ibpTestLp]
  rw [hx, inner_vec_ibpTestVec]

private lemma mem_H1Box3_iff (L : ℝ) (U : H1Ambient L) :
    U ∈ H1Box3 L ↔ U ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L := by
  let U' : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L := U
  constructor
  · intro hU φ hφ hb j
    exact (inner_ibpTestLp_eq L U' φ hφ j).trans (hU φ hφ hb j)
  · intro hU φ hφ hb j
    exact (inner_ibpTestLp_eq L U' φ hφ j).symm.trans (hU φ hφ hb j)

private lemma isH1Jet_embH1 {L : ℝ} (hL : 0 < L) {u : R3 → ℝ} (hu : ContDiff ℝ 1 u) :
    IsH1Jet L u (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 L hL u hu).1 :=
  (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.memLp_two_μBox3_of_continuous L
    (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.continuous_jet4 hu)).coeFn_toLp

private lemma eq_embH1_of_isH1Jet {L : ℝ} (hL : 0 < L) {u : R3 → ℝ} (hu : ContDiff ℝ 1 u)
    {U : H1Ambient L} (hU : IsH1Jet L u U) :
    U = (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 L hL u hu).1 :=
  Lp.ext (hU.trans (isH1Jet_embH1 hL hu).symm)

private lemma mem_closure_ext_h10Pre_iff {L : ℝ} (hL : 0 < L)
    (U : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L) :
    U ∈ closure (Subtype.val '' (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
        Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L))) ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L,
        (⟨U, hU⟩ : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L) ∈
          MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H10Box3 L hL := by
  have hcl : closure (Subtype.val '' (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
        Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L))) =
      Subtype.val '' closure (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
        Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L)) := by
    apply Set.Subset.antisymm
    · have hclosed_img : IsClosed (Subtype.val '' closure
          (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
            Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L))) := by
        obtain ⟨t, ht_closed, ht_eq⟩ := isClosed_induced_iff.mp
          (isClosed_closure (s := (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
            Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L))))
        have himg_eq : Subtype.val '' closure
            (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
              Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L)) =
            t ∩ (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L :
              Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L)) := by
          rw [← ht_eq]
          ext x
          constructor
          · rintro ⟨⟨y, hy⟩, hyt, rfl⟩; exact ⟨hyt, hy⟩
          · rintro ⟨hxt, hx⟩; exact ⟨⟨x, hx⟩, hxt, rfl⟩
        rw [himg_eq]
        exact ht_closed.inter (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.isClosed_H1Box3 L)
      exact hclosed_img.closure_subset_iff.mpr (Set.image_mono subset_closure)
    · exact image_closure_subset_closure_image continuous_subtype_val
  rw [hcl]
  constructor
  · rintro ⟨⟨V, hV⟩, hmem, rfl⟩; exact ⟨hV, hmem⟩
  · rintro ⟨hU, hmem⟩; exact ⟨⟨U, hU⟩, hmem, rfl⟩

private lemma mem_H10Box3_iff {L : ℝ} (hL : 0 < L) (U : H1Ambient L) :
    U ∈ H10Box3 L ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L,
        (⟨U, hU⟩ : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L) ∈
          MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H10Box3 L hL := by
  let U' : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L := U
  have hset : ({ V : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L |
        ∃ (e : R3 → ℝ), ContDiff ℝ 2 e ∧ VanishesBoxBdryR L e ∧ IsH1Jet L e V }) =
      Subtype.val '' (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
        Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L)) := by
    ext V
    constructor
    · rintro ⟨e, he, hb, hjet⟩
      exact ⟨MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 L hL e (he.of_le (by norm_num)),
        ⟨e, he, hb, rfl⟩, (eq_embH1_of_isH1Jet hL (he.of_le (by norm_num)) hjet).symm⟩
    · rintro ⟨_, ⟨e, he, hb, rfl⟩, rfl⟩
      exact ⟨e, he, hb, isH1Jet_embH1 hL (he.of_le (by norm_num))⟩
  have hcl_eq : closure ({ V : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L |
        ∃ (e : R3 → ℝ), ContDiff ℝ 2 e ∧ VanishesBoxBdryR L e ∧ IsH1Jet L e V }) =
      closure (Subtype.val '' (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h10Pre L hL :
        Set (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L))) :=
    congrArg closure hset
  have hiff : U' ∈ closure ({ V : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Ambient L |
        ∃ (e : R3 → ℝ), ContDiff ℝ 2 e ∧ VanishesBoxBdryR L e ∧ IsH1Jet L e V }) ↔
      ∃ hU : U' ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L,
        (⟨U', hU⟩ : MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L) ∈
          MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H10Box3 L hL := by
    rw [hcl_eq]; exact mem_closure_ext_h10Pre_iff hL U'
  exact hiff

private lemma isWeakAnisoHarmonic_iff {L : ℝ} (hL : 0 < L) (A : AnisoMatR 3) (U : H1Ambient L) :
    IsWeakH1AnisoHarmonic L A U ↔
      ∃ hU : U ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H1Box3 L,
        ∀ e ∈ MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.H10Box3 L hL,
          MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.h1AnisoBilin L A ⟨U, hU⟩ e = 0 := by
  constructor
  · rintro ⟨hU, hharm⟩
    refine ⟨(mem_H1Box3_iff L U).mp hU, fun e he => ?_⟩
    exact hharm e.1 ((mem_H10Box3_iff hL e.1).mpr ⟨e.2, he⟩)
  · rintro ⟨hU, hharm⟩
    refine ⟨(mem_H1Box3_iff L U).mpr hU, fun E hE => ?_⟩
    obtain ⟨hE1, hE0⟩ := (mem_H10Box3_iff hL E).mp hE
    exact hharm ⟨E, hE1⟩ hE0

private lemma hasEqualWeakH1MeasurableAnisoDtN_toExt {L c_min C_max : ℝ} (hL : 0 < L)
    (hc_min : 0 < c_min) {A₁ A₂ : AnisoMatR 3}
    (hE₁ : MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.IsMeasurableAnisoElliptic L c_min C_max A₁)
    (hE₂ : MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.IsMeasurableAnisoElliptic L c_min C_max A₂)
    (hdtn : HasEqualWeakH1AnisoDtN L A₁ A₂) :
    MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.HasEqualWeakH1MeasurableAnisoDtN
      hL hc_min hE₁ hE₂ := by
  intro g h hg hh
  let G := MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 L hL g (hg.of_le (by norm_num))
  let H := MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 L hL h (hh.of_le (by norm_num))
  let U₁ := MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas hL hc_min hE₁ G
  let U₂ := MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas hL hc_min hE₂ G
  have hU₁ : IsWeakH1AnisoHarmonic L A₁ U₁.1 :=
    (isWeakAnisoHarmonic_iff hL A₁ U₁.1).mpr ⟨U₁.2,
      MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas_harmonic hL hc_min hE₁ G⟩
  have hU₂ : IsWeakH1AnisoHarmonic L A₂ U₂.1 :=
    (isWeakAnisoHarmonic_iff hL A₂ U₂.1).mpr ⟨U₂.2,
      MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas_harmonic hL hc_min hE₂ G⟩
  have hsub₁ : U₁.1 - G.1 ∈ H10Box3 L :=
    (mem_H10Box3_iff hL _).mpr ⟨(U₁ - G).2,
      MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas_sub_mem hL hc_min hE₁ G⟩
  have hsub₂ : U₂.1 - G.1 ∈ H10Box3 L :=
    (mem_H10Box3_iff hL _).mpr ⟨(U₂ - G).2,
      MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.weakAnisoDirichletLiftMeas_sub_mem hL hc_min hE₂ G⟩
  exact hdtn g h hg hh G.1 H.1 U₁.1 U₂.1
    (isH1Jet_embH1 hL (hg.of_le (by norm_num)))
    (isH1Jet_embH1 hL (hh.of_le (by norm_num)))
    hU₁ hsub₁ hU₂ hsub₂

private lemma mollify3D_eq_ext (h : ℝ) (γ : R3 → ℝ) :
    mollify3D h γ = MathlibExt.Analysis.Scattering.RoughCalderon3D.mollify3D h γ := by
  funext x
  simp only [mollify3D, MathlibExt.Analysis.Scattering.RoughCalderon3D.mollify3D,
    polyMollifier3D, MathlibExt.Analysis.Scattering.RoughCalderon3D.polyMollifier3D,
    polyMollifier1D, MathlibExt.Analysis.Scattering.RoughCalderon3D.polyMollifier1D]

end Bridge

theorem exists_weak_L2_grad_of_lipschitz {R K C_γ : ℝ} (hR : 0 < R) (hK : 0 ≤ K) (hCγ : 0 ≤ C_γ)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hγ_bd : ∀ z : R3, |γ z| ≤ C_γ)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R) (k : Fin 3) :
    ∃ g : R3 → ℝ, MemLp g 2 volume ∧ (∀ x : R3, |g x| ≤ K) ∧
      (∀ x : R3, R < ‖x‖ → g x = 0) ∧
      (∀ h : ℝ, 0 < h → ∀ x : R3, fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h g x) := by
  obtain ⟨g, hmem, hbd, hsp, hcomm⟩ :=
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.exists_weak_L2_grad_of_lipschitz
      hR hK hCγ hγ_cont hγ_bd hlip hsupp k
  refine ⟨g, hmem, hbd, hsp, fun h hh x => ?_⟩
  rw [mollify3D_eq_ext, mollify3D_eq_ext]
  exact hcomm h hh x

theorem small_lipschitz_calderon_uniqueness_3D_H1 {R L c_min C_max K : ℝ}
    (hL : 0 < L) (hR : 0 ≤ R) (hRL : 2 * R < L) (hc_min : 0 < c_min) (hK : 0 ≤ K)
    (hsmall : (144 * L / Real.pi) * (K / c_min) ≤ 1 / 4)
    {γ₁ γ₂ : R3 → ℝ} (hγ₁_cont : Continuous γ₁) (hγ₂_cont : Continuous γ₂)
    (hsupp₁ : tsupport (fun x => γ₁ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hsupp₂ : tsupport (fun x => γ₂ x - 1) ⊆ Metric.closedBall (0 : R3) R)
    (hbnd₁ : ∀ x, c_min ≤ γ₁ x ∧ γ₁ x ≤ C_max)
    (hbnd₂ : ∀ x, c_min ≤ γ₂ x ∧ γ₂ x ≤ C_max)
    (hlip₁ : ∀ x y : R3, |γ₁ x - γ₁ y| ≤ K * ‖x - y‖)
    (hlip₂ : ∀ x y : R3, |γ₂ x - γ₂ y| ≤ K * ‖x - y‖)
    (hdtn : HasEqualWeakH1AnisoDtN L (isoMat3 γ₁) (isoMat3 γ₂)) :
    γ₁ = γ₂ :=
  MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.small_lipschitz_calderon_uniqueness_3D_H1
    hL hR hRL hc_min hK hsmall hγ₁_cont hγ₂_cont hsupp₁ hsupp₂ hbnd₁ hbnd₂ hlip₁ hlip₂
    (hasEqualWeakH1MeasurableAnisoDtN_toExt hL hc_min
      (MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.isMeasurableAnisoElliptic_of_continuous
        (MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.continuous_isoMat3 hγ₁_cont)
        (MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.isAnisoElliptic_isoMat3 hbnd₁))
      (MathlibExt.Analysis.Scattering.BoxSobolevH1DtNMeasurable3D.isMeasurableAnisoElliptic_of_continuous
        (MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.continuous_isoMat3 hγ₂_cont)
        (MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.isAnisoElliptic_isoMat3 hbnd₂))
      hdtn)

theorem small_lipschitz_cone_strict_separation_witness :
    let γ₀ := smallLipschitzConeCond
    Continuous γ₀ ∧
    (∀ x, (1 : ℝ) ≤ γ₀ x ∧ γ₀ x ≤ 2) ∧
    (∀ x y : R3, |γ₀ x - γ₀ y| ≤ (1 / 1000 : ℝ) * ‖x - y‖) ∧
    tsupport (fun x => γ₀ x - 1) ⊆ Metric.closedBall (0 : R3) 1 ∧
    (144 * (3 : ℝ) / Real.pi) * ((1 / 1000 : ℝ) / 1) ≤ 1 / 4 ∧
    ¬ DifferentiableAt ℝ γ₀ (0 : R3) ∧
    (¬ HasEqualWeakH1AnisoDtN 3 (isoMat3 γ₀) (isoMat3 fun _ => 1)) ∧
    (∃ G : H1Ambient 3, IsH1Jet 3 (cornerSqTrace 3) G ∧
      ∃! U : H1Ambient 3, IsWeakH1AnisoHarmonic 3 (isoMat3 γ₀) U ∧ U - G ∈ H10Box3 3) := by
  refine ⟨MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_continuous,
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_bounds,
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_lipschitz,
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_tsupport,
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_smallness,
    MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_not_differentiableAt_zero,
    ?_, ?_⟩
  · intro hdtn
    have heq := small_lipschitz_calderon_uniqueness_3D_H1 (R := 1) (L := 3) (c_min := 1)
      (C_max := 2) (K := 1 / 1000) (by norm_num) zero_le_one (by norm_num) zero_lt_one
      (by norm_num)
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_smallness
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_continuous
      continuous_const
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_tsupport
      (by simp)
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_bounds
      (fun _ => ⟨le_rfl, by norm_num⟩)
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_lipschitz
      (fun x y => by simp) hdtn
    have h0 := congrFun heq (0 : R3)
    dsimp only [MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond] at h0
    rw [norm_zero, sub_zero, max_eq_right zero_le_one] at h0
    norm_num at h0
  · let hA := MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.continuous_isoMat3
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_continuous
    let hE := MathlibExt.Analysis.Scattering.CalderonEndToEndDtN3D.isAnisoElliptic_isoMat3
      MathlibExt.Analysis.Scattering.SmallLipschitzCalderon3D.smallLipschitzConeCond_bounds
    let G := MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.embH1 3 (by norm_num : (0 : ℝ) < 3)
      (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.cornerSqTrace 3)
      ((MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.contDiff_cornerSqTrace 3).of_le (by simp))
    let u := MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.weakAnisoDirichletLift
      (by norm_num : (0 : ℝ) < 3) zero_lt_one hA hE G
    refine ⟨G.1, isH1Jet_embH1 (by norm_num : (0 : ℝ) < 3)
      ((MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.contDiff_cornerSqTrace 3).of_le (by simp)),
      ⟨u.1, ⟨(isWeakAnisoHarmonic_iff (by norm_num : (0 : ℝ) < 3) _ u.1).mpr ⟨u.2,
        MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.weakAnisoDirichletLift_harmonic
          (by norm_num : (0 : ℝ) < 3) zero_lt_one hA hE G⟩,
        (mem_H10Box3_iff (by norm_num : (0 : ℝ) < 3) _).mpr ⟨(u - G).2,
          MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.weakAnisoDirichletLift_sub_mem
            (by norm_num : (0 : ℝ) < 3) zero_lt_one hA hE G⟩⟩,
        ?_⟩⟩
    rintro V ⟨hV_harm, hV_sub⟩
    obtain ⟨hV_mem, hV_h⟩ := (isWeakAnisoHarmonic_iff (by norm_num : (0 : ℝ) < 3) _ V).mp hV_harm
    obtain ⟨_, hV_0⟩ := (mem_H10Box3_iff (by norm_num : (0 : ℝ) < 3) _).mp hV_sub
    exact congrArg Subtype.val
      (MathlibExt.Analysis.Scattering.BoxSobolevH1DtN3D.weakAnisoDirichletLift_unique
        (by norm_num : (0 : ℝ) < 3) zero_lt_one hA hE hV_0 hV_h)

end SmallLipschitzCalderon3DChallenge
end
