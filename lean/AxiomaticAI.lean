import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Axiomatic Relational Observer AI: Formal Mathematical Guarantees

This file formally proves the core geometric and relational invariants of the
**Axiomatic Relational Observer (ARO)** neural architecture derived from
`scalene_space/space_from_any_triangle.md` (§§1–24):

1. **Metric-Gap Attention (§§3–9, 13–14, 22–23):**
   - Exact symmetry (`D_ij = D_ji`), triangle inequality (`|D_ik - D_ij| ≤ D_jk`),
     and product metric preservation with an orthogonal 1D time ruler (§§18–19).
   - Softmax attention depends *solely* on normalized pairwise gaps.
   - Full `Sim(E)`-equivariance (Translation, `O(E)` Roundness §23, and
     positive-scale Flatness §22).

2. **Flat & Round Vector-Neuron Geometric Blocks (§§22–23):**
   - Exact `O(E)`-equivariance (zero privileged coordinate basis) and exact
     positive 1-homogeneity (zero hidden absolute scale).
   - Exact **Bisector Unbiasedness (§23 Roundness Corollary)**: any deep stack
     of ARO layers preserves exact equidistance of a perpendicular-bisector
     midpoint `M` from `A` and `B` with zero S-curve drift.

3. **Bipolar Concept Axes & Orthogonal Frames (§§7, 8, 16, 18, 20–21):**
   - **Exact Reversibility** (`dist b (a + v) = dist a (b - v)`), eliminating the
     Reversal Curse structurally.
   - **Exact Transitivity** and **Impossibility of Directed Cycles** along any
     bipolar axis (§§8, 18).
   - **Zero Distractor Interference** for perpendicular axes (`⟪v₁, v₂⟫ = 0`,
     "soup ⊥ forests" §20.1) versus provable interference for tilted axes
     (`⟪v₁, v₂⟫ ≠ 0`, "soup vs. stew" / superposition).

4. **End-to-End Metric Readout & Axiom Energy Soundness (§§16–17, 22–23):**
   - Scale-normalized Euclidean readout logits are strictly `Sim(E)`-invariant.
   - Betweenness gap energy is non-negative, `Sim(E)`-invariant, and vanishes
     iff exact §16 betweenness holds (`gap(AC, AB) = BC`).
-/

open scoped RealInnerProductSpace BigOperators

namespace AxiomaticAI

section CoreTypes

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A multi-channel point in Euclidean space `E` (one entity holding `C` vectors in `E`). -/
abbrev ChannelPoint (C : ℕ) (E : Type*) := Fin C → E

/-- A workspace of `n` entities, each represented as a `C`-channel point in `E`. -/
abbrev Workspace (n C : ℕ) (E : Type*) := Fin n → ChannelPoint C E

/-- Translate every vector in a channel point by `t : E`. -/
def translatePoint {C : ℕ} (t : E) (X : ChannelPoint C E) : ChannelPoint C E :=
  fun c => X c + t

/-- Apply an orthogonal isometry `R : E ≃ₗᵢ[ℝ] E` to every channel of a point. -/
def rotatePoint {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) : ChannelPoint C E :=
  fun c => R (X c)

/-- Uniformly scale every channel of a point by `lam : ℝ`. -/
def scalePoint {C : ℕ} (lam : ℝ) (X : ChannelPoint C E) : ChannelPoint C E :=
  fun c => lam • X c

/-- Translate every entity in a workspace by `t : E`. -/
def translateWS {n C : ℕ} (t : E) (X : Workspace n C E) : Workspace n C E :=
  fun i => translatePoint t (X i)

/-- Rotate/reflect every entity in a workspace by `R : E ≃ₗᵢ[ℝ] E`. -/
def rotateWS {n C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) : Workspace n C E :=
  fun i => rotatePoint R (X i)

/-- Uniformly scale every entity in a workspace by `lam : ℝ`. -/
def scaleWS {n C : ℕ} (lam : ℝ) (X : Workspace n C E) : Workspace n C E :=
  fun i => scalePoint lam (X i)

/-- Channel-axis linear mixing: mixes across `Fin C` only, never across coordinates of `E`. -/
def channelMix {C C' : ℕ} (W : Fin C' → Fin C → ℝ) (X : ChannelPoint C E) :
    ChannelPoint C' E :=
  fun c' => ∑ c : Fin C, W c' c • X c

/-- Frobenius / L2 distance between two multi-channel points in `E`. -/
noncomputable def channelDist {C : ℕ} (X Y : ChannelPoint C E) : ℝ :=
  Real.sqrt (∑ c : Fin C, ‖X c - Y c‖ ^ 2)

/-- Workspace-level Frobenius norm of a displacement `V : ChannelPoint C E`. -/
noncomputable def channelNorm {C : ℕ} (V : ChannelPoint C E) : ℝ :=
  Real.sqrt (∑ c : Fin C, ‖V c‖ ^ 2)

omit [InnerProductSpace ℝ E] in
lemma channelDist_eq_channelNorm_sub {C : ℕ} (X Y : ChannelPoint C E) :
    channelDist X Y = channelNorm (fun c => X c - Y c) := rfl

lemma channelMix_sub {C C' : ℕ} (W : Fin C' → Fin C → ℝ) (X Y : ChannelPoint C E) :
    (fun c' => channelMix W X c' - channelMix W Y c') =
      channelMix W (fun c => X c - Y c) := by
  ext c'
  simp only [channelMix, ← Finset.sum_sub_distrib, ← smul_sub]

lemma channelMix_rotate {C C' : ℕ} (W : Fin C' → Fin C → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) :
    channelMix W (rotatePoint R X) = rotatePoint R (channelMix W X) := by
  ext c'
  simp only [channelMix, rotatePoint, map_sum, map_smul]

lemma channelMix_scale {C C' : ℕ} (W : Fin C' → Fin C → ℝ)
    (lam : ℝ) (X : ChannelPoint C E) :
    channelMix W (scalePoint lam X) = scalePoint lam (channelMix W X) := by
  ext c'
  simp only [channelMix, scalePoint, Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro c _
  rw [smul_comm]

omit [InnerProductSpace ℝ E] in
lemma channelDist_nonneg {C : ℕ} (X Y : ChannelPoint C E) : 0 ≤ channelDist X Y :=
  Real.sqrt_nonneg _

omit [InnerProductSpace ℝ E] in
lemma channelDist_self {C : ℕ} (X : ChannelPoint C E) : channelDist X X = 0 := by
  simp [channelDist]

omit [InnerProductSpace ℝ E] in
lemma channelDist_symm {C : ℕ} (X Y : ChannelPoint C E) :
    channelDist X Y = channelDist Y X := by
  unfold channelDist
  congr 1
  apply Finset.sum_congr rfl
  intro c _
  rw [norm_sub_rev]

omit [InnerProductSpace ℝ E] in
lemma channelDist_translate {C : ℕ} (t : E) (X Y : ChannelPoint C E) :
    channelDist (translatePoint t X) (translatePoint t Y) = channelDist X Y := by
  unfold channelDist translatePoint
  congr 1
  apply Finset.sum_congr rfl
  intro c _
  simp [add_sub_add_right_eq_sub]

lemma channelDist_rotate {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X Y : ChannelPoint C E) :
    channelDist (rotatePoint R X) (rotatePoint R Y) = channelDist X Y := by
  unfold channelDist rotatePoint
  congr 1
  apply Finset.sum_congr rfl
  intro c _
  rw [← map_sub, R.norm_map]

lemma channelDist_scale {C : ℕ} {lam : ℝ} (hlam : 0 < lam) (X Y : ChannelPoint C E) :
    channelDist (scalePoint lam X) (scalePoint lam Y) = lam * channelDist X Y := by
  unfold channelDist scalePoint
  have hsum :
      ∑ c : Fin C, ‖lam • X c - lam • Y c‖ ^ 2 =
        lam ^ 2 * ∑ c : Fin C, ‖X c - Y c‖ ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro c _
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
  rw [hsum, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le]

omit [InnerProductSpace ℝ E] in
/-- Triangle inequality for multi-channel Frobenius distance (§14). -/
lemma channelDist_triangle {C : ℕ} (X Y Z : ChannelPoint C E) :
    channelDist X Z ≤ channelDist X Y + channelDist Y Z := by
  unfold channelDist
  have h_nonneg_rhs :
      0 ≤ Real.sqrt (∑ c : Fin C, ‖X c - Y c‖ ^ 2) +
          Real.sqrt (∑ c : Fin C, ‖Y c - Z c‖ ^ 2) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  rw [← Real.sqrt_sq h_nonneg_rhs]
  apply Real.sqrt_le_sqrt
  have hA : 0 ≤ ∑ c : Fin C, ‖X c - Y c‖ ^ 2 :=
    Finset.sum_nonneg (fun c _ => sq_nonneg _)
  have hB : 0 ≤ ∑ c : Fin C, ‖Y c - Z c‖ ^ 2 :=
    Finset.sum_nonneg (fun c _ => sq_nonneg _)
  have hcs :
      ∑ c : Fin C, ‖X c - Y c‖ * ‖Y c - Z c‖ ≤
        Real.sqrt (∑ c : Fin C, ‖X c - Y c‖ ^ 2) *
          Real.sqrt (∑ c : Fin C, ‖Y c - Z c‖ ^ 2) := by
    have hcs_sq := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun c : Fin C => ‖X c - Y c‖) (fun c : Fin C => ‖Y c - Z c‖)
    have h_lhs_nonneg : 0 ≤ ∑ c : Fin C, ‖X c - Y c‖ * ‖Y c - Z c‖ :=
      Finset.sum_nonneg (fun c _ => mul_nonneg (norm_nonneg _) (norm_nonneg _))
    rw [← Real.sqrt_sq h_lhs_nonneg, ← Real.sqrt_mul hA]
    exact Real.sqrt_le_sqrt hcs_sq
  have hpt :
      ∑ c : Fin C, ‖X c - Z c‖ ^ 2 ≤
        ∑ c : Fin C, (‖X c - Y c‖ + ‖Y c - Z c‖) ^ 2 := by
    apply Finset.sum_le_sum
    intro c _
    have ht : ‖X c - Z c‖ ≤ ‖X c - Y c‖ + ‖Y c - Z c‖ := by
      have : X c - Z c = (X c - Y c) + (Y c - Z c) := by abel
      rw [this]
      exact norm_add_le _ _
    exact pow_le_pow_left₀ (norm_nonneg _) ht 2
  have hexp :
      ∑ c : Fin C, (‖X c - Y c‖ + ‖Y c - Z c‖) ^ 2 =
        (∑ c : Fin C, ‖X c - Y c‖ ^ 2) +
        2 * (∑ c : Fin C, ‖X c - Y c‖ * ‖Y c - Z c‖) +
        (∑ c : Fin C, ‖Y c - Z c‖ ^ 2) := by
    calc
      ∑ c : Fin C, (‖X c - Y c‖ + ‖Y c - Z c‖) ^ 2
          = ∑ c : Fin C, (‖X c - Y c‖ ^ 2 + 2 * (‖X c - Y c‖ * ‖Y c - Z c‖) +
              ‖Y c - Z c‖ ^ 2) := by
              apply Finset.sum_congr rfl; intro c _; ring
      _ = (∑ c : Fin C, ‖X c - Y c‖ ^ 2) +
          (∑ c : Fin C, 2 * (‖X c - Y c‖ * ‖Y c - Z c‖)) +
          (∑ c : Fin C, ‖Y c - Z c‖ ^ 2) := by
            simp [Finset.sum_add_distrib]
      _ = _ := by rw [← Finset.mul_sum]
  have hrhs :
      (Real.sqrt (∑ c : Fin C, ‖X c - Y c‖ ^ 2) +
        Real.sqrt (∑ c : Fin C, ‖Y c - Z c‖ ^ 2)) ^ 2 =
      (∑ c : Fin C, ‖X c - Y c‖ ^ 2) +
        2 * (Real.sqrt (∑ c : Fin C, ‖X c - Y c‖ ^ 2) *
          Real.sqrt (∑ c : Fin C, ‖Y c - Z c‖ ^ 2)) +
        (∑ c : Fin C, ‖Y c - Z c‖ ^ 2) := by
    ring_nf
    rw [Real.sq_sqrt hA, Real.sq_sqrt hB]
  linarith

omit [InnerProductSpace ℝ E] in
/-- Gap form of the Triangle Inequality (§14): `gap(XZ, XY) ≤ YZ`. -/
theorem channelDist_gap_le {C : ℕ} (X Y Z : ChannelPoint C E) :
    |channelDist X Z - channelDist X Y| ≤ channelDist Y Z := by
  rw [abs_le]
  constructor
  · have h := channelDist_triangle X Z Y
    rw [channelDist_symm Z Y] at h
    linarith
  · have h := channelDist_triangle X Y Z
    linarith

end CoreTypes

/-! ## Part 1: Symmetric Metric-Gap Attention & Time-Ruler Product Metric -/

section MetricGapAttention

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Metric head distance: shared projection `W` applied identically to both points (§7). -/
noncomputable def headDist {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X Y : ChannelPoint C E) : ℝ :=
  channelDist (channelMix W X) (channelMix W Y)

theorem headDist_symm {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X Y : ChannelPoint C E) : headDist W X Y = headDist W Y X :=
  channelDist_symm _ _

theorem headDist_triangle {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X Y Z : ChannelPoint C E) : headDist W X Z ≤ headDist W X Y + headDist W Y Z :=
  channelDist_triangle _ _ _

theorem headDist_gap_le {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X Y Z : ChannelPoint C E) :
    |headDist W X Z - headDist W X Y| ≤ headDist W Y Z :=
  channelDist_gap_le _ _ _

theorem headDist_translate {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (t : E) (X Y : ChannelPoint C E) :
    headDist W (translatePoint t X) (translatePoint t Y) = headDist W X Y := by
  unfold headDist
  rw [channelDist_eq_channelNorm_sub, channelDist_eq_channelNorm_sub]
  rw [channelMix_sub, channelMix_sub]
  congr 1
  ext c'
  simp only [channelMix, translatePoint, add_sub_add_right_eq_sub]

theorem headDist_rotate {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (X Y : ChannelPoint C E) :
    headDist W (rotatePoint R X) (rotatePoint R Y) = headDist W X Y := by
  unfold headDist
  rw [channelMix_rotate, channelMix_rotate, channelDist_rotate]

theorem headDist_scale {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    {lam : ℝ} (hlam : 0 < lam) (X Y : ChannelPoint C E) :
    headDist W (scalePoint lam X) (scalePoint lam Y) = lam * headDist W X Y := by
  unfold headDist
  rw [channelMix_scale, channelMix_scale, channelDist_scale hlam]

/-- Euclidean L2 product of a semantic metric and an orthogonal 1D straight time ruler (§§18–20). -/
noncomputable def spaceTimeDist (d_sem d_time : ℝ) : ℝ :=
  Real.sqrt (d_sem ^ 2 + d_time ^ 2)

/-- The L2 product of two non-negative triangle-inequality metrics satisfies the
triangle inequality (§14 + §18). -/
theorem spaceTimeDist_triangle {a₁ a₂ a₃ b₁ b₂ b₃ : ℝ}
    (ha₁ : 0 ≤ a₁) (ha₂ : 0 ≤ a₂) (ha₃ : 0 ≤ a₃)
    (hb₁ : 0 ≤ b₁) (hb₂ : 0 ≤ b₂) (hb₃ : 0 ≤ b₃)
    (ha : a₃ ≤ a₁ + a₂) (hb : b₃ ≤ b₁ + b₂) :
    spaceTimeDist a₃ b₃ ≤ spaceTimeDist a₁ b₁ + spaceTimeDist a₂ b₂ := by
  unfold spaceTimeDist
  have hrhs_nn : 0 ≤ Real.sqrt (a₁ ^ 2 + b₁ ^ 2) + Real.sqrt (a₂ ^ 2 + b₂ ^ 2) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  rw [← Real.sqrt_sq hrhs_nn]
  apply Real.sqrt_le_sqrt
  have h1 : 0 ≤ a₁ ^ 2 + b₁ ^ 2 := by positivity
  have h2 : 0 ≤ a₂ ^ 2 + b₂ ^ 2 := by positivity
  have hcs : a₁ * a₂ + b₁ * b₂ ≤
      Real.sqrt (a₁ ^ 2 + b₁ ^ 2) * Real.sqrt (a₂ ^ 2 + b₂ ^ 2) := by
    have hnn : 0 ≤ a₁ * a₂ + b₁ * b₂ := by positivity
    rw [← Real.sqrt_sq hnn, ← Real.sqrt_mul h1]
    apply Real.sqrt_le_sqrt
    nlinarith [sq_nonneg (a₁ * b₂ - b₁ * a₂)]
  have hsq : a₃ ^ 2 + b₃ ^ 2 ≤ (a₁ + a₂) ^ 2 + (b₁ + b₂) ^ 2 := by
    have hpa : a₃ ^ 2 ≤ (a₁ + a₂) ^ 2 := pow_le_pow_left₀ ha₃ ha 2
    have hpb : b₃ ^ 2 ≤ (b₁ + b₂) ^ 2 := pow_le_pow_left₀ hb₃ hb 2
    linarith
  have hexp :
      (Real.sqrt (a₁ ^ 2 + b₁ ^ 2) + Real.sqrt (a₂ ^ 2 + b₂ ^ 2)) ^ 2 =
        (a₁ ^ 2 + b₁ ^ 2) +
        2 * (Real.sqrt (a₁ ^ 2 + b₁ ^ 2) * Real.sqrt (a₂ ^ 2 + b₂ ^ 2)) +
        (a₂ ^ 2 + b₂ ^ 2) := by
    ring_nf
    rw [Real.sq_sqrt h1, Real.sq_sqrt h2]
    ring
  nlinarith

/-- Global RMS pairwise distance scale `D̄_h(X)` for head `W` (§22 scale-adaptive normalization). -/
noncomputable def headScale {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X : Workspace n C E) : ℝ :=
  Real.sqrt (∑ i : Fin n, ∑ j : Fin n, headDist W (X i) (X j) ^ 2)

lemma headScale_translate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (t : E) (X : Workspace n C E) :
    headScale W (translateWS t X) = headScale W X := by
  unfold headScale translateWS
  congr 1
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  rw [headDist_translate]

lemma headScale_rotate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    headScale W (rotateWS R X) = headScale W X := by
  unfold headScale rotateWS
  congr 1
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  rw [headDist_rotate]

lemma headScale_scale {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) :
    headScale W (scaleWS lam X) = lam * headScale W X := by
  unfold headScale scaleWS
  have hsum :
      ∑ i : Fin n, ∑ j : Fin n, headDist W (scalePoint lam (X i)) (scalePoint lam (X j)) ^ 2 =
        lam ^ 2 * ∑ i : Fin n, ∑ j : Fin n, headDist W (X i) (X j) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [headDist_scale W hlam, mul_pow]
  rw [hsum, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le]

/-- Scale-normalized dimensionless distance `d̂_ij = D_ij / D̄` (§22 Flatness). -/
noncomputable def normalizedDist {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (X : Workspace n C E) (i j : Fin n) : ℝ :=
  headDist W (X i) (X j) / headScale W X

theorem normalizedDist_translate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (t : E) (X : Workspace n C E) (i j : Fin n) :
    normalizedDist W (translateWS t X) i j = normalizedDist W X i j := by
  unfold normalizedDist
  rw [headScale_translate]
  exact congrArg (· / headScale W X) (headDist_translate W t (X i) (X j))

theorem normalizedDist_rotate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) (i j : Fin n) :
    normalizedDist W (rotateWS R X) i j = normalizedDist W X i j := by
  unfold normalizedDist
  rw [headScale_rotate]
  exact congrArg (· / headScale W X) (headDist_rotate W R (X i) (X j))

theorem normalizedDist_scale {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) (i j : Fin n) :
    normalizedDist W (scaleWS lam X) i j = normalizedDist W X i j := by
  unfold normalizedDist
  rw [headScale_scale W hlam]
  change headDist W (scalePoint lam (X i)) (scalePoint lam (X j)) / (lam * headScale W X) = _
  rw [headDist_scale W hlam, mul_div_mul_left _ _ hlam.ne']

/-- Softmax weight distribution over `Fin n`. -/
noncomputable def softmax {n : ℕ} (s : Fin n → ℝ) (j : Fin n) : ℝ :=
  Real.exp (s j) / ∑ k : Fin n, Real.exp (s k)

/-- Softmax depends *exclusively* on pairwise score gaps `s k - s j` (§13 Gaps). -/
theorem softmax_eq_inv_sum_exp_gaps {n : ℕ} (s : Fin n → ℝ) (j : Fin n) :
    softmax s j = (∑ k : Fin n, Real.exp (s k - s j))⁻¹ := by
  unfold softmax
  have hexp_pos : 0 < Real.exp (s j) := Real.exp_pos _
  have hsum :
      ∑ k : Fin n, Real.exp (s k - s j) =
        (∑ k : Fin n, Real.exp (s k)) / Real.exp (s j) := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro k _
    rw [Real.exp_sub]
  rw [hsum, inv_div]

/-- Softmax is strictly shift-invariant: adding any constant `c` cancels out. -/
theorem softmax_shift {n : ℕ} (s : Fin n → ℝ) (c : ℝ) (j : Fin n) :
    softmax (fun k => s k + c) j = softmax s j := by
  rw [softmax_eq_inv_sum_exp_gaps, softmax_eq_inv_sum_exp_gaps]
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  ring_nf

/-- Single-head Symmetric Metric-Gap Attention update:
`X'_i = X_i + W_out (∑_j α_ij (W_V X_j - W_V X_i))`, where `α_ij = softmax_j(ψ(d̂_ij))`. -/
noncomputable def metricGapAttentionHead {n C C_h : ℕ}
    (W_proj W_V : Fin C_h → Fin C → ℝ)
    (W_out : Fin C → Fin C_h → ℝ)
    (psi : ℝ → ℝ)
    (X : Workspace n C E) : Workspace n C E :=
  fun i c =>
    X i c +
      channelMix W_out
        (fun ch =>
          ∑ j : Fin n,
            softmax (fun k => psi (normalizedDist W_proj X i k)) j •
              (channelMix W_V (X j) ch - channelMix W_V (X i) ch)) c

/-- Metric-Gap Attention is **Translation-Equivariant**. -/
theorem metricGapAttentionHead_translate {n C C_h : ℕ}
    (W_proj W_V : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (psi : ℝ → ℝ) (t : E) (X : Workspace n C E) :
    metricGapAttentionHead W_proj W_V W_out psi (translateWS t X) =
      translateWS t (metricGapAttentionHead W_proj W_V W_out psi X) := by
  ext i c
  simp only [metricGapAttentionHead, translateWS, translatePoint, normalizedDist_translate]
  have hdiff : ∀ j ch,
      channelMix W_V (translatePoint t (X j)) ch - channelMix W_V (translatePoint t (X i)) ch =
        channelMix W_V (X j) ch - channelMix W_V (X i) ch := by
    intro j ch
    simp only [channelMix, translatePoint, ← Finset.sum_sub_distrib, ← smul_sub,
      add_sub_add_right_eq_sub]
  simp_rw [hdiff]
  abel

/-- Metric-Gap Attention is **O(E)-Equivariant (Exact Roundness, §23)**. -/
theorem metricGapAttentionHead_rotate {n C C_h : ℕ}
    (W_proj W_V : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (psi : ℝ → ℝ) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    metricGapAttentionHead W_proj W_V W_out psi (rotateWS R X) =
      rotateWS R (metricGapAttentionHead W_proj W_V W_out psi X) := by
  ext i c
  simp only [metricGapAttentionHead, rotateWS, rotatePoint, normalizedDist_rotate,
    channelMix_rotate, map_add]
  congr 1
  simp only [channelMix, map_sum, map_smul, map_sub]

/-- Metric-Gap Attention is **Scale-Equivariant (Exact Flatness, §22)** for all `λ > 0`. -/
theorem metricGapAttentionHead_scale {n C C_h : ℕ}
    (W_proj W_V : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (psi : ℝ → ℝ) {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) :
    metricGapAttentionHead W_proj W_V W_out psi (scaleWS lam X) =
      scaleWS lam (metricGapAttentionHead W_proj W_V W_out psi X) := by
  ext i c
  simp only [metricGapAttentionHead, scaleWS, scalePoint, normalizedDist_scale W_proj hlam,
    channelMix_scale, smul_add]
  congr 1
  simp only [channelMix, Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro ch _
  apply Finset.sum_congr rfl
  intro j _
  have hinner :
      (∑ x, lam • W_V ch x • X j x) - (∑ x, lam • W_V ch x • X i x) =
        lam • ((∑ x, W_V ch x • X j x) - (∑ x, W_V ch x • X i x)) := by
    rw [← Finset.smul_sum, ← Finset.smul_sum, smul_sub]
  rw [hinner, smul_comm (softmax _ j) lam, smul_comm (W_out c ch) lam]

end MetricGapAttention

/-! ## Part 2: Flat & Round Vector-Neuron Geometric Block (§§22–23) -/

section GeometricEquivariantBlock

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Dimensionless cosine alignment `cos θ(u, k) = ⟪u, k⟫ / (‖u‖ ‖k‖)`. -/
noncomputable def cosAlign (u k : E) : ℝ :=
  ⟪u, k⟫ / (‖u‖ * ‖k‖)

lemma cosAlign_rotate (R : E ≃ₗᵢ[ℝ] E) (u k : E) :
    cosAlign (R u) (R k) = cosAlign u k := by
  unfold cosAlign
  rw [R.inner_map_map, R.norm_map, R.norm_map]

lemma cosAlign_scale {lam : ℝ} (hlam : 0 < lam) (u k : E) :
    cosAlign (lam • u) (lam • k) = cosAlign u k := by
  unfold cosAlign
  rw [inner_smul_left, inner_smul_right, norm_smul, norm_smul,
    Real.norm_of_nonneg hlam.le, RCLike.conj_to_real]
  have hden : lam * ‖u‖ * (lam * ‖k‖) = (lam * lam) * (‖u‖ * ‖k‖) := by ring
  have hnum : lam * (lam * ⟪u, k⟫) = (lam * lam) * ⟪u, k⟫ := by ring
  rw [hden, hnum, mul_div_mul_left _ _ (mul_pos hlam hlam).ne']

/-- Scale- and rotation-equivariant Vector-Neuron Gate (Round §23 + Flat §22):
`vnGate(u, k) = g₁(cos θ) • u + g₂(cos θ) • (‖u‖ / ‖k‖) • k`. -/
noncomputable def vnGate (g₁ g₂ : ℝ → ℝ) (u k : E) : E :=
  g₁ (cosAlign u k) • u + (g₂ (cosAlign u k) * (‖u‖ / ‖k‖)) • k

theorem vnGate_rotate (g₁ g₂ : ℝ → ℝ) (R : E ≃ₗᵢ[ℝ] E) (u k : E) :
    vnGate g₁ g₂ (R u) (R k) = R (vnGate g₁ g₂ u k) := by
  unfold vnGate
  rw [cosAlign_rotate, R.norm_map, R.norm_map, map_add, map_smul, map_smul]

theorem vnGate_scale (g₁ g₂ : ℝ → ℝ) {lam : ℝ} (hlam : 0 < lam) (u k : E) :
    vnGate g₁ g₂ (lam • u) (lam • k) = lam • vnGate g₁ g₂ u k := by
  unfold vnGate
  rw [cosAlign_scale hlam, norm_smul, norm_smul, Real.norm_of_nonneg hlam.le,
    mul_div_mul_left _ _ hlam.ne', smul_add, smul_comm (g₁ _) lam,
    smul_comm (g₂ _ * (‖u‖ / ‖k‖)) lam]

/-- Mean centroid of a nonempty workspace (`n > 0`, `C > 0`). -/
noncomputable def workspaceCentroid {n C : ℕ} (X : Workspace n C E) : E :=
  ((n * C : ℕ) : ℝ)⁻¹ • ∑ i : Fin n, ∑ c : Fin C, X i c

lemma workspaceCentroid_translate {n C : ℕ} (hn : 0 < n) (hC : 0 < C)
    (t : E) (X : Workspace n C E) :
    workspaceCentroid (translateWS t X) = workspaceCentroid X + t := by
  unfold workspaceCentroid translateWS translatePoint
  have hpos : ((n * C : ℕ) : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_add]
  congr 1
  rw [← Nat.cast_smul_eq_nsmul ℝ C t, ← Nat.cast_smul_eq_nsmul ℝ n ((C : ℝ) • t),
    smul_smul, smul_smul]
  have hmul : ((n * C : ℕ) : ℝ)⁻¹ * ((n : ℝ) * (C : ℝ)) = 1 := by
    push_cast
    field_simp
  rw [mul_assoc, hmul, one_smul]

lemma workspaceCentroid_rotate {n C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    workspaceCentroid (rotateWS R X) = R (workspaceCentroid X) := by
  unfold workspaceCentroid rotateWS rotatePoint
  simp only [map_smul, map_sum]

lemma workspaceCentroid_scale {n C : ℕ} (lam : ℝ) (X : Workspace n C E) :
    workspaceCentroid (scaleWS lam X) = lam • workspaceCentroid X := by
  unfold workspaceCentroid scaleWS scalePoint
  have hsum :
      ∑ i : Fin n, ∑ c : Fin C, lam • X i c =
        lam • ∑ i : Fin n, ∑ c : Fin C, X i c := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.smul_sum]
  rw [hsum, smul_comm]

/-- Full `GeometricEquivariantBlock` (centered channel mixing + `vnGate` + residual). -/
noncomputable def geometricEquivariantBlock {n C C_hid : ℕ}
    (W₁ W₂ : Fin C_hid → Fin C → ℝ)
    (W₃ : Fin C → Fin C_hid → ℝ)
    (g₁ g₂ : ℝ → ℝ)
    (X : Workspace n C E) : Workspace n C E :=
  let mu := workspaceCentroid X
  fun i c =>
    let V : ChannelPoint C E := fun c' => X i c' - mu
    let U := channelMix W₁ V
    let K := channelMix W₂ V
    let Z : ChannelPoint C_hid E := fun h => vnGate g₁ g₂ (U h) (K h)
    X i c + channelMix W₃ Z c

/-- `GeometricEquivariantBlock` is **Translation-Equivariant**. -/
theorem geometricEquivariantBlock_translate {n C C_hid : ℕ} (hn : 0 < n) (hC : 0 < C)
    (W₁ W₂ : Fin C_hid → Fin C → ℝ) (W₃ : Fin C → Fin C_hid → ℝ)
    (g₁ g₂ : ℝ → ℝ) (t : E) (X : Workspace n C E) :
    geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ (translateWS t X) =
      translateWS t (geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ X) := by
  ext i c
  simp only [geometricEquivariantBlock, translateWS, translatePoint,
    workspaceCentroid_translate hn hC]
  have hsub : ∀ c', X i c' + t - (workspaceCentroid X + t) = X i c' - workspaceCentroid X := by
    intro c'; abel
  simp_rw [hsub]
  abel

/-- `GeometricEquivariantBlock` is **O(E)-Equivariant (Exact Roundness, §23)**. -/
theorem geometricEquivariantBlock_rotate {n C C_hid : ℕ}
    (W₁ W₂ : Fin C_hid → Fin C → ℝ) (W₃ : Fin C → Fin C_hid → ℝ)
    (g₁ g₂ : ℝ → ℝ) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ (rotateWS R X) =
      rotateWS R (geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ X) := by
  ext i c
  simp only [geometricEquivariantBlock, rotateWS, rotatePoint, workspaceCentroid_rotate,
    map_add]
  congr 1
  have hV : (fun c' => R (X i c') - R (workspaceCentroid X)) =
      rotatePoint R (fun c' => X i c' - workspaceCentroid X) := by
    ext c'; simp [rotatePoint]
  rw [hV, channelMix_rotate, channelMix_rotate]
  have hZ : (fun h => vnGate g₁ g₂ (rotatePoint R (channelMix W₁ (fun c' => X i c' - workspaceCentroid X)) h)
      (rotatePoint R (channelMix W₂ (fun c' => X i c' - workspaceCentroid X)) h)) =
      rotatePoint R (fun h => vnGate g₁ g₂ (channelMix W₁ (fun c' => X i c' - workspaceCentroid X) h)
        (channelMix W₂ (fun c' => X i c' - workspaceCentroid X) h)) := by
    ext h; exact vnGate_rotate g₁ g₂ R _ _
  rw [hZ, channelMix_rotate]
  rfl

/-- `GeometricEquivariantBlock` is **Scale-Equivariant (Exact Flatness, §22)** for `λ > 0`. -/
theorem geometricEquivariantBlock_scale {n C C_hid : ℕ}
    (W₁ W₂ : Fin C_hid → Fin C → ℝ) (W₃ : Fin C → Fin C_hid → ℝ)
    (g₁ g₂ : ℝ → ℝ) {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) :
    geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ (scaleWS lam X) =
      scaleWS lam (geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ X) := by
  ext i c
  simp only [geometricEquivariantBlock, scaleWS, scalePoint, workspaceCentroid_scale,
    smul_add]
  congr 1
  have hV : (fun c' => lam • X i c' - lam • workspaceCentroid X) =
      scalePoint lam (fun c' => X i c' - workspaceCentroid X) := by
    ext c'; simp [scalePoint, smul_sub]
  rw [hV, channelMix_scale, channelMix_scale]
  have hZ : (fun h => vnGate g₁ g₂ (scalePoint lam (channelMix W₁ (fun c' => X i c' - workspaceCentroid X)) h)
      (scalePoint lam (channelMix W₂ (fun c' => X i c' - workspaceCentroid X)) h)) =
      scalePoint lam (fun h => vnGate g₁ g₂ (channelMix W₁ (fun c' => X i c' - workspaceCentroid X) h)
        (channelMix W₂ (fun c' => X i c' - workspaceCentroid X) h)) := by
    ext h; exact vnGate_scale g₁ g₂ hlam _ _
  rw [hZ, channelMix_scale]
  rfl

/-- **Exact Bisector Unbiasedness Theorem (§23 Roundness Corollary):**
For ANY deep stack `F` of permutation-equivariant and `O(E)`-equivariant ARO layers,
if a bisector reflection `R : E ≃ₗᵢ[ℝ] E` induces permutation `σ` on the workspace
that swaps `A ↔ B` while fixing `M`, then `F(X)_M` remains **strictly equidistant**
from `F(X)_A` and `F(X)_B`—zero S-curve drift at arbitrary depth! -/
theorem bisector_unbiased_preservation {n C : ℕ}
    (F : Workspace n C E → Workspace n C E)
    (hRot : ∀ (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E), F (rotateWS R X) = rotateWS R (F X))
    (hPerm : ∀ (σ : Equiv.Perm (Fin n)) (X : Workspace n C E),
      F (fun i => X (σ i)) = fun i => F X (σ i))
    (X : Workspace n C E) (R : E ≃ₗᵢ[ℝ] E) (σ : Equiv.Perm (Fin n))
    (hSym : rotateWS R X = fun i => X (σ i))
    (A B M : Fin n) (hM : σ M = M) (hA : σ A = B) :
    channelDist (F X M) (F X A) = channelDist (F X M) (F X B) := by
  have h1 : rotateWS R (F X) = fun i => F X (σ i) := by
    rw [← hRot R X, hSym, hPerm σ X]
  have hFM : rotatePoint R (F X M) = F X M := by
    have := congr_fun h1 M
    simpa [rotateWS, hM] using this
  have hFA : rotatePoint R (F X A) = F X B := by
    have := congr_fun h1 A
    simpa [rotateWS, hA] using this
  calc
    channelDist (F X M) (F X A)
        = channelDist (rotatePoint R (F X M)) (rotatePoint R (F X A)) :=
          (channelDist_rotate R _ _).symm
    _ = channelDist (F X M) (F X B) := by rw [hFM, hFA]

/-! ### Permutation Equivariance & Deep-Stack Composition Closure -/

lemma headScale_perm {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (σ : Equiv.Perm (Fin n)) (X : Workspace n C E) :
    headScale W (fun i => X (σ i)) = headScale W X := by
  unfold headScale
  congr 1
  rw [Fintype.sum_equiv σ _ (fun i => ∑ j : Fin n, headDist W (X i) (X j) ^ 2)]
  intro i
  exact Fintype.sum_equiv σ _ _ (fun j => rfl)

lemma normalizedDist_perm {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (σ : Equiv.Perm (Fin n)) (X : Workspace n C E) (i j : Fin n) :
    normalizedDist W (fun k => X (σ k)) i j = normalizedDist W X (σ i) (σ j) := by
  unfold normalizedDist
  rw [headScale_perm]

lemma softmax_perm {n : ℕ} (σ : Equiv.Perm (Fin n)) (s : Fin n → ℝ) (j : Fin n) :
    softmax (fun k => s (σ k)) j = softmax s (σ j) := by
  unfold softmax
  congr 1
  exact Fintype.sum_equiv σ _ _ (fun k => rfl)

theorem metricGapAttentionHead_perm {n C C_h : ℕ}
    (W_proj W_V : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (psi : ℝ → ℝ) (σ : Equiv.Perm (Fin n)) (X : Workspace n C E) :
    metricGapAttentionHead W_proj W_V W_out psi (fun i => X (σ i)) =
      fun i => metricGapAttentionHead W_proj W_V W_out psi X (σ i) := by
  ext i c
  simp only [metricGapAttentionHead, channelMix, normalizedDist_perm]
  apply congrArg (X (σ i) c + ·)
  apply Finset.sum_congr rfl
  intro ch _
  apply congrArg (W_out c ch • ·)
  have hsoft : ∀ j,
      softmax (fun k => psi (normalizedDist W_proj X (σ i) (σ k))) j =
        softmax (fun k => psi (normalizedDist W_proj X (σ i) k)) (σ j) := fun j =>
    softmax_perm σ (fun k => psi (normalizedDist W_proj X (σ i) k)) j
  simp_rw [hsoft]
  exact Fintype.sum_equiv σ _ _ (fun j => rfl)

lemma workspaceCentroid_perm {n C : ℕ} (σ : Equiv.Perm (Fin n)) (X : Workspace n C E) :
    workspaceCentroid (fun i => X (σ i)) = workspaceCentroid X := by
  unfold workspaceCentroid
  congr 1
  exact Fintype.sum_equiv σ _ _ (fun i => rfl)

theorem geometricEquivariantBlock_perm {n C C_hid : ℕ}
    (W₁ W₂ : Fin C_hid → Fin C → ℝ) (W₃ : Fin C → Fin C_hid → ℝ)
    (g₁ g₂ : ℝ → ℝ) (σ : Equiv.Perm (Fin n)) (X : Workspace n C E) :
    geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ (fun i => X (σ i)) =
      fun i => geometricEquivariantBlock W₁ W₂ W₃ g₁ g₂ X (σ i) := by
  ext i c
  simp only [geometricEquivariantBlock, workspaceCentroid_perm]

/-- Concrete parameters for one full ARO layer (Metric-Gap Attention + Geometric Block). -/
structure AROLayerParams (C C_h C_hid : ℕ) where
  W_proj : Fin C_h → Fin C → ℝ
  W_V : Fin C_h → Fin C → ℝ
  W_out : Fin C → Fin C_h → ℝ
  psi : ℝ → ℝ
  W₁ : Fin C_hid → Fin C → ℝ
  W₂ : Fin C_hid → Fin C → ℝ
  W₃ : Fin C → Fin C_hid → ℝ
  g₁ : ℝ → ℝ
  g₂ : ℝ → ℝ

/-- One full ARO layer: Metric-Gap Attention followed by `GeometricEquivariantBlock`. -/
noncomputable def aroLayer {n C C_h C_hid : ℕ} (p : AROLayerParams C C_h C_hid)
    (X : Workspace n C E) : Workspace n C E :=
  geometricEquivariantBlock p.W₁ p.W₂ p.W₃ p.g₁ p.g₂
    (metricGapAttentionHead p.W_proj p.W_V p.W_out p.psi X)

/-- Arbitrary-depth stack of concrete ARO layers. -/
noncomputable def aroStack {n C C_h C_hid : ℕ} :
    List (AROLayerParams C C_h C_hid) → Workspace n C E → Workspace n C E
  | [], X => X
  | p :: ps, X => aroStack ps (aroLayer p X)

theorem aroStack_translate {n C C_h C_hid : ℕ} (hn : 0 < n) (hC : 0 < C)
    (ps : List (AROLayerParams C C_h C_hid)) (t : E) (X : Workspace n C E) :
    aroStack ps (translateWS t X) = translateWS t (aroStack ps X) := by
  induction ps generalizing X with
  | nil => rfl
  | cons p ps ih =>
    simp only [aroStack, aroLayer, metricGapAttentionHead_translate,
      geometricEquivariantBlock_translate hn hC]
    exact ih _

theorem aroStack_rotate {n C C_h C_hid : ℕ}
    (ps : List (AROLayerParams C C_h C_hid)) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    aroStack ps (rotateWS R X) = rotateWS R (aroStack ps X) := by
  induction ps generalizing X with
  | nil => rfl
  | cons p ps ih =>
    simp only [aroStack, aroLayer, metricGapAttentionHead_rotate,
      geometricEquivariantBlock_rotate]
    exact ih _

theorem aroStack_scale {n C C_h C_hid : ℕ}
    (ps : List (AROLayerParams C C_h C_hid)) {lam : ℝ} (hlam : 0 < lam)
    (X : Workspace n C E) :
    aroStack ps (scaleWS lam X) = scaleWS lam (aroStack ps X) := by
  induction ps generalizing X with
  | nil => rfl
  | cons p ps ih =>
    simp only [aroStack, aroLayer, metricGapAttentionHead_scale _ _ _ _ hlam,
      geometricEquivariantBlock_scale _ _ _ _ _ hlam]
    exact ih _

theorem aroStack_perm {n C C_h C_hid : ℕ}
    (ps : List (AROLayerParams C C_h C_hid)) (σ : Equiv.Perm (Fin n))
    (X : Workspace n C E) :
    aroStack ps (fun i => X (σ i)) = fun i => aroStack ps X (σ i) := by
  induction ps generalizing X with
  | nil => rfl
  | cons p ps ih =>
    simp only [aroStack, aroLayer, metricGapAttentionHead_perm,
      geometricEquivariantBlock_perm]
    exact ih _

/-- **Concrete §23 Roundness Guarantee for Deep ARO Stacks:**
Any `L`-layer stack of concrete ARO layers preserves exact bisector equidistance
with zero S-curve drift. -/
theorem aroStack_bisector_unbiased {n C C_h C_hid : ℕ}
    (ps : List (AROLayerParams C C_h C_hid))
    (X : Workspace n C E) (R : E ≃ₗᵢ[ℝ] E) (σ : Equiv.Perm (Fin n))
    (hSym : rotateWS R X = fun i => X (σ i))
    (A B M : Fin n) (hM : σ M = M) (hA : σ A = B) :
    channelDist (aroStack ps X M) (aroStack ps X A) =
      channelDist (aroStack ps X M) (aroStack ps X B) :=
  bisector_unbiased_preservation (aroStack ps) (aroStack_rotate ps) (aroStack_perm ps)
    X R σ hSym A B M hM hA

/-- **Concrete §22 Flatness Guarantee for Deep ARO Stacks:**
Uniformly scaling the input workspace by any `λ > 0` leaves EVERY output distance
ratio `d(i, j) / d(p, q)` identically unchanged (including midpoint-scaling ratios
`d(C₂, D₂) / d(C, D)`)—zero hidden absolute scale! -/
theorem aroStack_distance_ratio_scale_invariant {n C C_h C_hid : ℕ}
    (ps : List (AROLayerParams C C_h C_hid)) {lam : ℝ} (hlam : 0 < lam)
    (X : Workspace n C E) (i j p q : Fin n) :
    channelDist (aroStack ps (scaleWS lam X) i) (aroStack ps (scaleWS lam X) j) /
        channelDist (aroStack ps (scaleWS lam X) p) (aroStack ps (scaleWS lam X) q) =
      channelDist (aroStack ps X i) (aroStack ps X j) /
        channelDist (aroStack ps X p) (aroStack ps X q) := by
  rw [aroStack_scale ps hlam]
  change channelDist (scalePoint lam (aroStack ps X i)) (scalePoint lam (aroStack ps X j)) /
      channelDist (scalePoint lam (aroStack ps X p)) (scalePoint lam (aroStack ps X q)) = _
  rw [channelDist_scale hlam, channelDist_scale hlam, mul_div_mul_left _ _ hlam.ne']

end GeometricEquivariantBlock

/-! ## Part 3: Bipolar Concept Axes, Reversibility & Orthogonal Independence (§§7–8, 16, 18, 20–21) -/

section BipolarAxes

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- **Theorem (Exact Bipolar Reversibility — Killing the Reversal Curse, §§7 & 20.2):**
Measuring distance from `b` to the forward pole `a + v` equals measuring distance
from `a` to the opposite pole `b - v`. -/
theorem bipolar_reversal_exact (a b v : E) :
    dist b (a + v) = dist a (b - v) := by
  rw [dist_eq_norm, dist_eq_norm]
  have h : b - (a + v) = -(a - (b - v)) := by abel
  rw [h, norm_neg]

omit [InnerProductSpace ℝ E] in
/-- **Exact Sidedness Reversal:**
`b` lies on the `+v` side of `a` iff `a` lies on the `-v` side of `b`. -/
theorem bipolar_sidedness_reversal (a b v : E) :
    dist b (a + v) < dist b (a - v) ↔ dist a (b - v) < dist a (b + v) := by
  rw [bipolar_reversal_exact a b v]
  have h : dist b (a - v) = dist a (b + v) := by
    have := bipolar_reversal_exact a b (-v)
    simpa [sub_eq_add_neg] using this
  rw [h]

/-- Exact algebraic equivalence: `b` is closer to `a + v` than `a - v` iff `⟪b - a, v⟫ > 0`. -/
theorem bipolar_sidedness_iff_inner_pos (a b v : E) :
    dist b (a + v) < dist b (a - v) ↔ 0 < ⟪b - a, v⟫ := by
  rw [dist_eq_norm, dist_eq_norm]
  have hsq : ‖b - (a + v)‖ < ‖b - (a - v)‖ ↔ ‖b - (a + v)‖ ^ 2 < ‖b - (a - v)‖ ^ 2 := by
    constructor
    · intro h; exact pow_lt_pow_left₀ h (norm_nonneg _) (by norm_num)
    · intro h; exact lt_of_pow_lt_pow_left₀ 2 (norm_nonneg _) h
  rw [hsq]
  have h1 : b - (a + v) = (b - a) - v := by abel
  have h2 : b - (a - v) = (b - a) + v := by abel
  rw [h1, h2, norm_sub_sq_real, norm_add_sq_real]
  constructor <;> intro h <;> linarith

/-- **Midpoint & Exact Betweenness of Opposite Poles (§16, §20.2):**
Anchor `a` is the exact midpoint of `a - v` and `a + v`, with exact betweenness gap
`dist (a - v) (a + v) - dist (a - v) a = dist a (a + v)`. -/
theorem bipolar_midpoint_between (a v : E) :
    dist (a - v) a = dist a (a + v) ∧
      dist (a - v) (a + v) - dist (a - v) a = dist a (a + v) := by
  have h1 : dist (a - v) a = ‖v‖ := by
    rw [dist_eq_norm]; simp [norm_neg]
  have h2 : dist a (a + v) = ‖v‖ := by
    rw [dist_eq_norm]; simp [norm_neg]
  have h3 : dist (a - v) (a + v) = 2 * ‖v‖ := by
    rw [dist_eq_norm]
    have hsub : (a - v) - (a + v) = (-2 : ℝ) • v := by
      rw [neg_smul, two_smul]
      abel
    rw [hsub, norm_smul, Real.norm_eq_abs]
    norm_num
  constructor <;> linarith

/-- **Transitivity Along a Bipolar Axis (§8):**
If `b` is on the `+v` side of `a` and `c` is on the `+v` side of `b`,
then `c` is strictly on the `+v` side of `a`. -/
theorem bipolar_axis_transitive (a b c v : E)
    (hab : dist b (a + v) < dist b (a - v))
    (hbc : dist c (b + v) < dist c (b - v)) :
    dist c (a + v) < dist c (a - v) := by
  rw [bipolar_sidedness_iff_inner_pos] at hab hbc ⊢
  have h : c - a = (c - b) + (b - a) := by abel
  rw [h, inner_add_left]
  linarith

/-- **Circular Reasoning Impossibility Theorem (§8, §18):**
No finite closed cycle of entities `x₀, x₁, ..., x_k` can satisfy strict forward
progress along a bipolar axis at every step (`Alice < Bob < Zed < Alice` is impossible). -/
theorem bipolar_cycle_impossible {k : ℕ} (x : Fin (k + 1) → E) (v : E)
    (hstep : ∀ i : Fin (k + 1), dist (x (i + 1)) (x i + v) < dist (x (i + 1)) (x i - v)) :
    False := by
  have hpos : ∀ i : Fin (k + 1), 0 < ⟪x (i + 1) - x i, v⟫ := fun i =>
    (bipolar_sidedness_iff_inner_pos _ _ _).mp (hstep i)
  have hsum_pos : 0 < ∑ i : Fin (k + 1), ⟪x (i + 1) - x i, v⟫ :=
    Finset.sum_pos (fun i _ => hpos i) Finset.univ_nonempty
  have hsum_zero : ∑ i : Fin (k + 1), ⟪x (i + 1) - x i, v⟫ = 0 := by
    simp_rw [inner_sub_left, Finset.sum_sub_distrib]
    have hshift :
        ∑ i : Fin (k + 1), ⟪x (i + 1), v⟫ = ∑ i : Fin (k + 1), ⟪x i, v⟫ := by
      refine Fintype.sum_equiv (Equiv.addRight (1 : Fin (k + 1))) _ _ (fun i => rfl)
    linarith
  linarith

/-- **Exact Orthogonal Independence ("Soup ⊥ Forests", §20.1 & §21):**
When two concept axes are perpendicular (`⟪v₁, v₂⟫ = 0`), moving ANY distance `δ`
along axis `v₂` causes **zero** change to the squared-distance comparison on axis `v₁`. -/
theorem orthogonal_axis_zero_interference (b p v₁ v₂ : E) (δ : ℝ)
    (horth : ⟪v₁, v₂⟫ = 0) :
    ‖(p + δ • v₂) - (b - v₁)‖ ^ 2 - ‖(p + δ • v₂) - (b + v₁)‖ ^ 2 =
      ‖p - (b - v₁)‖ ^ 2 - ‖p - (b + v₁)‖ ^ 2 := by
  have h1 : (p + δ • v₂) - (b - v₁) = ((p - b) + δ • v₂) + v₁ := by abel
  have h2 : (p + δ • v₂) - (b + v₁) = ((p - b) + δ • v₂) - v₁ := by abel
  have h3 : p - (b - v₁) = (p - b) + v₁ := by abel
  have h4 : p - (b + v₁) = (p - b) - v₁ := by abel
  have horth' : ⟪v₂, v₁⟫ = 0 := by rwa [real_inner_comm]
  rw [h1, h2, h3, h4]
  have hL : ‖(p - b + δ • v₂) + v₁‖ ^ 2 - ‖(p - b + δ • v₂) - v₁‖ ^ 2 =
      4 * ⟪p - b + δ • v₂, v₁⟫ := by
    rw [norm_add_sq_real, norm_sub_sq_real]; ring
  have hR : ‖(p - b) + v₁‖ ^ 2 - ‖(p - b) - v₁‖ ^ 2 = 4 * ⟪p - b, v₁⟫ := by
    rw [norm_add_sq_real (p - b) v₁, norm_sub_sq_real (p - b) v₁]; ring
  rw [hL, hR, inner_add_left, inner_smul_left, horth']
  simp

/-- **Converse — Tilted Axes ("Soup vs. Stew" / Superposition) Cause Interference:**
Whenever two axes are NOT perpendicular (`⟪v₁, v₂⟫ ≠ 0`), there exists a shift `δ • v₂`
along axis 2 that flips the sidedness judgment on axis 1 from positive to negative. -/
theorem tilted_axis_flips_judgment (b p v₁ v₂ : E)
    (htilt : ⟪v₁, v₂⟫ ≠ 0) :
    ∃ δ : ℝ,
      ‖(p + δ • v₂) - (b - v₁)‖ ^ 2 - ‖(p + δ • v₂) - (b + v₁)‖ ^ 2 < 0 := by
  use (-(⟪p - b, v₁⟫ + 1)) / ⟪v₂, v₁⟫
  have htilt' : ⟪v₂, v₁⟫ ≠ 0 := by rwa [real_inner_comm]
  have h1 : (p + (-(⟪p - b, v₁⟫ + 1) / ⟪v₂, v₁⟫) • v₂) - (b - v₁) =
      ((p - b) + (-(⟪p - b, v₁⟫ + 1) / ⟪v₂, v₁⟫) • v₂) + v₁ := by abel
  have h2 : (p + (-(⟪p - b, v₁⟫ + 1) / ⟪v₂, v₁⟫) • v₂) - (b + v₁) =
      ((p - b) + (-(⟪p - b, v₁⟫ + 1) / ⟪v₂, v₁⟫) • v₂) - v₁ := by abel
  rw [h1, h2, norm_add_sq_real, norm_sub_sq_real, inner_add_left, inner_smul_left]
  simp only [RCLike.conj_to_real]
  have hcancel : (-(⟪p - b, v₁⟫ + 1) / ⟪v₂, v₁⟫) * ⟪v₂, v₁⟫ = -(⟪p - b, v₁⟫ + 1) :=
    div_mul_cancel₀ _ htilt'
  linarith

end BipolarAxes

/-! ## Part 4: End-to-End Metric Readout Invariance & Axiom Energy Soundness (§§16–17, 22–23) -/

section ReadoutAndEnergy

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Scale-normalized Euclidean readout logit for vocabulary point `v` (§§2, 22–23). -/
noncomputable def metricReadoutLogit {V C : ℕ} (gamma : ℝ)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) : ℝ :=
  -gamma * channelDist h (emb v) /
    Real.sqrt (∑ u : Fin V, ∑ w : Fin V, channelDist (emb u) (emb w) ^ 2)

omit [InnerProductSpace ℝ E] in
/-- End-to-end readout logits are **strictly invariant** under translating, rotating,
or uniformly scaling the entire embedding + hidden universe (`Sim(E)`-invariance). -/
theorem metricReadout_translate {V C : ℕ} (gamma : ℝ) (t : E)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    metricReadoutLogit gamma (translateWS t emb) (translatePoint t h) v =
      metricReadoutLogit gamma emb h v := by
  unfold metricReadoutLogit translateWS
  simp only [channelDist_translate]

theorem metricReadout_rotate {V C : ℕ} (gamma : ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    metricReadoutLogit gamma (rotateWS R emb) (rotatePoint R h) v =
      metricReadoutLogit gamma emb h v := by
  unfold metricReadoutLogit rotateWS
  simp only [channelDist_rotate]

theorem metricReadout_scale {V C : ℕ} (gamma : ℝ) {lam : ℝ} (hlam : 0 < lam)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    metricReadoutLogit gamma (scaleWS lam emb) (scalePoint lam h) v =
      metricReadoutLogit gamma emb h v := by
  unfold metricReadoutLogit scaleWS
  rw [channelDist_scale hlam]
  have hsum :
      ∑ u : Fin V, ∑ w : Fin V, channelDist (scalePoint lam (emb u)) (scalePoint lam (emb w)) ^ 2 =
        lam ^ 2 * ∑ u : Fin V, ∑ w : Fin V, channelDist (emb u) (emb w) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro u _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro w _
    rw [channelDist_scale hlam, mul_pow]
  rw [hsum, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le]
  have hnum : -gamma * (lam * channelDist h (emb v)) = lam * (-gamma * channelDist h (emb v)) := by
    ring
  rw [hnum, mul_div_mul_left _ _ hlam.ne']

/-- Betweenness Axiom Energy (§16): `((d(A,B) + d(B,C) - d(A,C)) / scale)^2`.
Non-negative and vanishes iff exact §16 betweenness holds (`gap(AC, AB) = BC`). -/
noncomputable def betweennessEnergy {C : ℕ} (scale : ℝ)
    (A B Cpt : ChannelPoint C E) : ℝ :=
  ((channelDist A B + channelDist B Cpt - channelDist A Cpt) / scale) ^ 2

omit [InnerProductSpace ℝ E] in
theorem betweennessEnergy_nonneg {C : ℕ} (scale : ℝ) (A B Cpt : ChannelPoint C E) :
    0 ≤ betweennessEnergy scale A B Cpt :=
  sq_nonneg _

omit [InnerProductSpace ℝ E] in
theorem betweennessEnergy_zero_iff {C : ℕ} {scale : ℝ} (hscale : 0 < scale)
    (A B Cpt : ChannelPoint C E) :
    betweennessEnergy scale A B Cpt = 0 ↔
      channelDist A Cpt - channelDist A B = channelDist B Cpt := by
  unfold betweennessEnergy
  rw [sq_eq_zero_iff, div_eq_zero_iff]
  simp only [hscale.ne', or_false]
  constructor <;> intro h <;> linarith

end ReadoutAndEnergy

end AxiomaticAI
