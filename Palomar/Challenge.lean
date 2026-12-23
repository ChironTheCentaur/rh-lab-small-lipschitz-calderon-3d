/-
Copyright 2026 Skyler Niedzielski.
Licensed under the Apache License, Version 2.0 (see LICENSE).
-/
module

public import Mathlib

/-!
# Challenge: Haberman–Tataru (2013) Theorem 1 — Raw Small-Lipschitz (`W^{1,∞} \ C¹`) 3D Calderón Uniqueness in Weak `H¹(Q_L)`

Three self-contained Mathlib-only theorems formalizing Haberman–Tataru (2013, *Duke Math. J.*
162(3), Theorem 1) for raw Lipschitz conductivities (`W^{1,∞} \ C¹`, ZERO differentiability
assumption) in the non-vacuous Hilbert Sobolev space `H¹(Q_L)`:

1. `exists_weak_L2_grad_of_lipschitz`: Banach–Alaoglu weak-`L²` gradient extraction for raw
   `K`-Lipschitz conductivities with `tsupport (γ - 1) ⊆ closedBall 0 R`, satisfying `|g x| ≤ K`,
   `R < ‖x‖ → g x = 0`, and exact mollification commutation `∂_k (mollify3D h γ) = mollify3D h g`.
2. `small_lipschitz_calderon_uniqueness_3D_H1`: global uniqueness `γ₁ = γ₂` on `ℝ³` for arbitrary
   raw `K`-Lipschitz conductivities (`0 < c_min ≤ γ_k ≤ C_max`, `tsupport (γ_k - 1) ⊆ closedBall 0 R`,
   `2 R < L`) under `(144 * L / π) * (K / c_min) ≤ 1 / 4` directly from `HasEqualWeakH1AnisoDtN`.
3. `small_lipschitz_cone_strict_separation_witness`: explicit non-`C¹` 3D cone
   `γ₀(x) = 1 + (1/1000) max 0 (1 - ‖x‖)` on `Q_3` satisfying all hypotheses of (2), proved NOT
   differentiable at `0`, strictly separated from `1` by `HasEqualWeakH1AnisoDtN`, and uniquely
   solvable in `H¹(Q_3)` on `cornerSqTrace 3`.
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


/-- **Banach–Alaoglu Weak `L²` Gradient & Exact Mollification Commutation (Zero Rademacher):**
every raw `K`-Lipschitz conductivity with `tsupport (γ - 1) ⊆ closedBall 0 R` admits a weak `L²`
partial derivative `g` bounded by `K`, vanishing outside `closedBall 0 R`, and commuting identically
with `mollify3D h` for every `h > 0`. -/
theorem exists_weak_L2_grad_of_lipschitz {R K C_γ : ℝ} (hR : 0 < R) (hK : 0 ≤ K) (hCγ : 0 ≤ C_γ)
    {γ : R3 → ℝ} (hγ_cont : Continuous γ) (hγ_bd : ∀ z : R3, |γ z| ≤ C_γ)
    (hlip : ∀ x y : R3, |γ x - γ y| ≤ K * ‖x - y‖)
    (hsupp : tsupport (fun x => γ x - 1) ⊆ Metric.closedBall (0 : R3) R) (k : Fin 3) :
    ∃ g : R3 → ℝ, MemLp g 2 volume ∧ (∀ x : R3, |g x| ≤ K) ∧
      (∀ x : R3, R < ‖x‖ → g x = 0) ∧
      (∀ h : ℝ, 0 < h → ∀ x : R3, fderiv ℝ (mollify3D h γ) x (b3 k) = mollify3D h g x) := by
  sorry

/-- **Haberman–Tataru (2013, *Duke Math. J.*, Theorem 1) Raw Small-Lipschitz 3D Calderón Uniqueness
in Weak `H¹(Q_L)` (Zero `C¹` Assumption):**
raw `K`-Lipschitz conductivities `γ₁, γ₂` with `0 < c_min ≤ γ_k ≤ C_max`,
`tsupport (γ_k - 1) ⊆ closedBall 0 R` (`2 R < L`), and `(144 * L / π) * (K / c_min) ≤ 1 / 4` that
share equal weak `H¹(Q_L)` DtN pairings satisfy `γ₁ = γ₂` identically on `ℝ³`. -/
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
    γ₁ = γ₂ := by
  sorry

/-- **Sharp Non-`C¹` 3D Cone Witness & Strict DtN Separation:**
`γ₀ := smallLipschitzConeCond` satisfies every hypothesis of `small_lipschitz_calderon_uniqueness_3D_H1`
on `Q_3` (`R = 1`, `L = 3`, `c_min = 1`, `C_max = 2`, `K = 1/1000`), is NOT differentiable at `0`
(strictly outside `C¹`), is strictly separated from `1` by `HasEqualWeakH1AnisoDtN`, and admits a
unique weak `H¹(Q_3)` Dirichlet lift on `cornerSqTrace 3`. -/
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
  sorry

end SmallLipschitzCalderon3DChallenge
end
