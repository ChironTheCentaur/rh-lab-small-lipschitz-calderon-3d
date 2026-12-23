# Haberman–Tataru (2013) Theorem 1: Raw Small-Lipschitz (`W^{1,∞} \ C¹`) 3D Calderón Uniqueness in Weak `H¹(Q_L)` (Lean 4.36.0)

Standalone, axiom-clean Lean 4.36.0 + Mathlib formalization of **Haberman–Tataru (2013, *Duke Math. J.* 162(3), 496–516, Theorem 1)** for **raw Lipschitz conductivities (`W^{1,∞} \ C¹`, zero differentiability assumption)** on the cube `Q_L = (-L/2, L/2]³` in the non-vacuous Hilbert Sobolev space `H¹(Q_L)`:

1. **`exists_weak_L2_grad_of_lipschitz`** — Banach–Alaoglu weak `L²` gradient extraction for raw `K`-Lipschitz conductivities with `tsupport (γ - 1) ⊆ closedBall 0 R`, bounded by `K` and commuting identically with `mollify3D h` (no Rademacher theorem required).
2. **`small_lipschitz_calderon_uniqueness_3D_H1`** — Global uniqueness `γ₁ = γ₂` on `ℝ³` for arbitrary raw `K`-Lipschitz conductivities (`0 < c_min ≤ γ_k ≤ C_max`, `tsupport (γ_k - 1) ⊆ closedBall 0 R`, `2 R < L`) under `(144 L / π)(K / c_min) ≤ 1/4` directly from `HasEqualWeakH1AnisoDtN`.
3. **`small_lipschitz_cone_strict_separation_witness`** — Explicit 3D cone `γ₀(x) = 1 + (1/1000) max 0 (1 - ‖x‖)` on `Q_3`, proved **not differentiable at `0`** (`¬ DifferentiableAt ℝ γ₀ 0`), strictly separated from `1` by `HasEqualWeakH1AnisoDtN`, and uniquely solvable in `H¹(Q_3)` on the non-`C²`-solvable cube corner trace `cornerSqTrace 3`.

## Verification

```bash
python3 check.py
lake build Palomar.Challenge
```

All three comparator theorems depend solely on Lean's standard axioms `[propext, Classical.choice, Quot.sound]`.
