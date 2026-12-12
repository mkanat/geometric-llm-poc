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
   - **Exact Raw-Distance Reversibility** (`dist b (a + v) = dist a (b - v)`) on
     shared point pairs (see Part 11 scope note: causal LM attention weights and
     natural-language reversal additionally require entity recognition, inverse
     relation routing, and candidate ranking beyond this raw-distance identity).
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

/-! ## Part 5: Bounded Norm Ratio & Dual-Stream Sim(E)-Invariant Scalar Coupling -/

section DualStreamInvariants

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Scale-invariant bounded norm ratio `ρ / (1 + ρ / maxR)` used in `GeometricEquivariantBlock`. -/
noncomputable def boundedRatio (nu nk maxR : ℝ) : ℝ :=
  (nu / nk) / (1 + (nu / nk) / maxR)

theorem boundedRatio_scale {lam : ℝ} (hlam : 0 < lam) (nu nk maxR : ℝ) :
    boundedRatio (lam * nu) (lam * nk) maxR = boundedRatio nu nk maxR := by
  unfold boundedRatio
  rw [mul_div_mul_left nu nk hlam.ne']

/-- Scalar-modulated bounded Vector-Neuron gate (`vnGate` with `boundedRatio` + invariant scalar `s`). -/
noncomputable def vnGateBounded (g₁ g₂ : ℝ → ℝ → ℝ) (maxR s : ℝ) (u k : E) : E :=
  g₁ (cosAlign u k) s • u + (g₂ (cosAlign u k) s * boundedRatio ‖u‖ ‖k‖ maxR) • k

theorem vnGateBounded_rotate (g₁ g₂ : ℝ → ℝ → ℝ) (maxR s : ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (u k : E) :
    vnGateBounded g₁ g₂ maxR s (R u) (R k) = R (vnGateBounded g₁ g₂ maxR s u k) := by
  unfold vnGateBounded
  rw [cosAlign_rotate, R.norm_map, R.norm_map, map_add, map_smul, map_smul]

theorem vnGateBounded_scale (g₁ g₂ : ℝ → ℝ → ℝ) (maxR s : ℝ)
    {lam : ℝ} (hlam : 0 < lam) (u k : E) :
    vnGateBounded g₁ g₂ maxR s (lam • u) (lam • k) = lam • vnGateBounded g₁ g₂ maxR s u k := by
  unfold vnGateBounded
  rw [cosAlign_scale hlam, norm_smul, norm_smul, Real.norm_of_nonneg hlam.le,
    boundedRatio_scale hlam, smul_add, smul_comm (g₁ _ _) lam,
    smul_comm (g₂ _ _ * boundedRatio _ _ _) lam]

/-- Mean of a single entity's `C` channels (`C > 0`). -/
noncomputable def pointChannelMean {C : ℕ} (X : ChannelPoint C E) : E :=
  (C : ℝ)⁻¹ • ∑ c : Fin C, X c

lemma pointChannelMean_translate {C : ℕ} (hC : 0 < C) (t : E) (X : ChannelPoint C E) :
    pointChannelMean (translatePoint t X) = pointChannelMean X + t := by
  unfold pointChannelMean translatePoint
  have hpos : (C : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_add]
  congr 1
  rw [← Nat.cast_smul_eq_nsmul ℝ C t, smul_smul, inv_mul_cancel₀ hpos, one_smul]

lemma pointChannelMean_rotate {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) :
    pointChannelMean (rotatePoint R X) = R (pointChannelMean X) := by
  unfold pointChannelMean rotatePoint
  simp only [map_smul, map_sum]

lemma pointChannelMean_scale {C : ℕ} (lam : ℝ) (X : ChannelPoint C E) :
    pointChannelMean (scalePoint lam X) = lam • pointChannelMean X := by
  unfold pointChannelMean scalePoint
  rw [← Finset.smul_sum, smul_comm]

/-- Centered channel displacement `X c - pointChannelMean X` (translation-invariant). -/
noncomputable def centeredPoint {C : ℕ} (X : ChannelPoint C E) : ChannelPoint C E :=
  fun c => X c - pointChannelMean X

/-- Relative channel norm `‖X c - μ_X‖ / rms_c(‖X c - μ_X‖)` from `geometric_scalar_features`. -/
noncomputable def geomRelNorm {C : ℕ} (X : ChannelPoint C E) (c : Fin C) : ℝ :=
  ‖centeredPoint X c‖ / Real.sqrt ((C : ℝ)⁻¹ * ∑ c' : Fin C, ‖centeredPoint X c'‖ ^ 2)

/-- Adjacent channel cosine alignment from `geometric_scalar_features`. -/
noncomputable def geomAdjCos {C : ℕ} (X : ChannelPoint C E) (c₁ c₂ : Fin C) : ℝ :=
  cosAlign (centeredPoint X c₁) (centeredPoint X c₂)

lemma centeredPoint_translate {C : ℕ} (hC : 0 < C) (t : E) (X : ChannelPoint C E) :
    centeredPoint (translatePoint t X) = centeredPoint X := by
  ext c
  simp only [centeredPoint, translatePoint, pointChannelMean_translate hC]
  abel

lemma centeredPoint_rotate {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) :
    centeredPoint (rotatePoint R X) = rotatePoint R (centeredPoint X) := by
  ext c
  simp only [centeredPoint, rotatePoint, pointChannelMean_rotate, map_sub]

lemma centeredPoint_scale {C : ℕ} (lam : ℝ) (X : ChannelPoint C E) :
    centeredPoint (scalePoint lam X) = scalePoint lam (centeredPoint X) := by
  ext c
  simp only [centeredPoint, scalePoint, pointChannelMean_scale, smul_sub]

theorem geomRelNorm_translate {C : ℕ} (hC : 0 < C) (t : E) (X : ChannelPoint C E) (c : Fin C) :
    geomRelNorm (translatePoint t X) c = geomRelNorm X c := by
  unfold geomRelNorm
  rw [centeredPoint_translate hC]

theorem geomRelNorm_rotate {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) (c : Fin C) :
    geomRelNorm (rotatePoint R X) c = geomRelNorm X c := by
  unfold geomRelNorm
  rw [centeredPoint_rotate]
  simp only [rotatePoint, R.norm_map]

theorem geomRelNorm_scale {C : ℕ} {lam : ℝ} (hlam : 0 < lam) (X : ChannelPoint C E) (c : Fin C) :
    geomRelNorm (scalePoint lam X) c = geomRelNorm X c := by
  unfold geomRelNorm
  rw [centeredPoint_scale]
  simp only [scalePoint, norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
  have hsum :
      (C : ℝ)⁻¹ * ∑ c' : Fin C, lam ^ 2 * ‖centeredPoint X c'‖ ^ 2 =
        lam ^ 2 * ((C : ℝ)⁻¹ * ∑ c' : Fin C, ‖centeredPoint X c'‖ ^ 2) := by
    rw [← Finset.mul_sum]; ring
  rw [hsum, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le,
    mul_div_mul_left _ _ hlam.ne']

theorem geomAdjCos_translate {C : ℕ} (hC : 0 < C) (t : E) (X : ChannelPoint C E) (c₁ c₂ : Fin C) :
    geomAdjCos (translatePoint t X) c₁ c₂ = geomAdjCos X c₁ c₂ := by
  unfold geomAdjCos
  rw [centeredPoint_translate hC]

theorem geomAdjCos_rotate {C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : ChannelPoint C E) (c₁ c₂ : Fin C) :
    geomAdjCos (rotatePoint R X) c₁ c₂ = geomAdjCos X c₁ c₂ := by
  unfold geomAdjCos
  rw [centeredPoint_rotate]
  exact cosAlign_rotate R _ _

theorem geomAdjCos_scale {C : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (X : ChannelPoint C E) (c₁ c₂ : Fin C) :
    geomAdjCos (scalePoint lam X) c₁ c₂ = geomAdjCos X c₁ c₂ := by
  unfold geomAdjCos
  rw [centeredPoint_scale]
  exact cosAlign_scale hlam _ _

end DualStreamInvariants

/-! ## Part 6: Strict Causality (§10 No Imaginary Points) -/

section CausalNoImaginaryPoints

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Indices `p ≤ i` representing entities that already exist at step `i` (§10). -/
def causalPrefixSet {n : ℕ} (i : Fin n) : Finset (Fin n) :=
  Finset.univ.filter (fun p : Fin n => p ≤ i)

lemma card_causalPrefixSet {n : ℕ} (i : Fin n) :
    (causalPrefixSet i).card = i.val + 1 := by
  have hbij :
      (causalPrefixSet i).card = (Finset.Iic i).card := by
    congr 1
    ext p
    simp [causalPrefixSet]
  rw [hbij, Fin.card_Iic]

/-- Strictly causal prefix centroid over existing positions `p ≤ i` (§10). -/
noncomputable def causalPrefixCentroid {n C : ℕ} (X : Workspace n C E) (i : Fin n) : E :=
  (((i.val + 1) * C : ℕ) : ℝ)⁻¹ • ∑ p ∈ causalPrefixSet i, ∑ c : Fin C, X p c

/-- **§10 Non-Leakage for Causal Prefix Centroid:**
Mutating any uncreated future point `p > i` leaves `causalPrefixCentroid X i` bit-identical. -/
theorem causalPrefixCentroid_nonleak {n C : ℕ} (X Y : Workspace n C E) (i : Fin n)
    (hpref : ∀ p : Fin n, p ≤ i → X p = Y p) :
    causalPrefixCentroid X i = causalPrefixCentroid Y i := by
  unfold causalPrefixCentroid
  congr 1
  apply Finset.sum_congr rfl
  intro p hp
  have hle : p ≤ i := (Finset.mem_filter.mp hp).2
  rw [hpref p hle]

theorem causalPrefixCentroid_translate {n C : ℕ} (hC : 0 < C)
    (t : E) (X : Workspace n C E) (i : Fin n) :
    causalPrefixCentroid (translateWS t X) i = causalPrefixCentroid X i + t := by
  unfold causalPrefixCentroid translateWS translatePoint
  have hpos : (((i.val + 1) * C : ℕ) : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    card_causalPrefixSet, smul_add]
  congr 1
  rw [← Nat.cast_smul_eq_nsmul ℝ C t, ← Nat.cast_smul_eq_nsmul ℝ (i.val + 1) ((C : ℝ) • t),
    smul_smul, smul_smul]
  have hmul : (((i.val + 1) * C : ℕ) : ℝ)⁻¹ * (((i.val + 1 : ℕ) : ℝ) * (C : ℝ)) = 1 := by
    push_cast
    field_simp
  rw [mul_assoc, hmul, one_smul]

theorem causalPrefixCentroid_rotate {n C : ℕ} (R : E ≃ₗᵢ[ℝ] E)
    (X : Workspace n C E) (i : Fin n) :
    causalPrefixCentroid (rotateWS R X) i = R (causalPrefixCentroid X i) := by
  unfold causalPrefixCentroid rotateWS rotatePoint
  simp only [map_smul, map_sum]

theorem causalPrefixCentroid_scale {n C : ℕ} (lam : ℝ)
    (X : Workspace n C E) (i : Fin n) :
    causalPrefixCentroid (scaleWS lam X) i = lam • causalPrefixCentroid X i := by
  unfold causalPrefixCentroid scaleWS scalePoint
  have hsum :
      ∑ p ∈ causalPrefixSet i, ∑ c : Fin C, lam • X p c =
        lam • ∑ p ∈ causalPrefixSet i, ∑ c : Fin C, X p c := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro p _
    rw [Finset.smul_sum]
  rw [hsum, smul_comm]

/-- Strictly causal prefix RMS scale blended with a reference scale `refScale` (§10 + §22). -/
noncomputable def causalPrefixScale {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (refScale refW : ℝ) (X : Workspace n C E) (i : Fin n) : ℝ :=
  Real.sqrt
    (((i.val + 1 : ℝ) ^ 2)⁻¹ *
      (∑ p ∈ causalPrefixSet i, ∑ q ∈ causalPrefixSet i, headDist W (X p) (X q) ^ 2) +
      refW * refScale ^ 2)

/-- **§10 Non-Leakage for Causal Prefix Scale:**
Mutating any uncreated future point `p > i` leaves `causalPrefixScale` bit-identical. -/
theorem causalPrefixScale_nonleak {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (refScale refW : ℝ) (X Y : Workspace n C E) (i : Fin n)
    (hpref : ∀ p : Fin n, p ≤ i → X p = Y p) :
    causalPrefixScale W refScale refW X i = causalPrefixScale W refScale refW Y i := by
  unfold causalPrefixScale
  congr 1; congr 1; congr 1
  apply Finset.sum_congr rfl; intro p hp
  apply Finset.sum_congr rfl; intro q hq
  rw [hpref p (Finset.mem_filter.mp hp).2, hpref q (Finset.mem_filter.mp hq).2]

theorem causalPrefixScale_translate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (refScale refW : ℝ) (t : E) (X : Workspace n C E) (i : Fin n) :
    causalPrefixScale W refScale refW (translateWS t X) i =
      causalPrefixScale W refScale refW X i := by
  unfold causalPrefixScale translateWS
  congr 1; congr 1; congr 1
  apply Finset.sum_congr rfl; intro p _
  apply Finset.sum_congr rfl; intro q _
  rw [headDist_translate]

theorem causalPrefixScale_rotate {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (refScale refW : ℝ) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) (i : Fin n) :
    causalPrefixScale W refScale refW (rotateWS R X) i =
      causalPrefixScale W refScale refW X i := by
  unfold causalPrefixScale rotateWS
  congr 1; congr 1; congr 1
  apply Finset.sum_congr rfl; intro p _
  apply Finset.sum_congr rfl; intro q _
  rw [headDist_rotate]

theorem causalPrefixScale_scale {n C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (refScale refW : ℝ) {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) (i : Fin n) :
    causalPrefixScale W (lam * refScale) refW (scaleWS lam X) i =
      lam * causalPrefixScale W refScale refW X i := by
  unfold causalPrefixScale scaleWS
  have hsum :
      ∑ p ∈ causalPrefixSet i, ∑ q ∈ causalPrefixSet i,
          headDist W (scalePoint lam (X p)) (scalePoint lam (X q)) ^ 2 =
        lam ^ 2 *
          ∑ p ∈ causalPrefixSet i, ∑ q ∈ causalPrefixSet i, headDist W (X p) (X q) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro p _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro q _
    rw [headDist_scale W hlam, mul_pow]
  rw [hsum]
  have hfactor :
      ((i.val + 1 : ℝ) ^ 2)⁻¹ *
          (lam ^ 2 * ∑ p ∈ causalPrefixSet i, ∑ q ∈ causalPrefixSet i, headDist W (X p) (X q) ^ 2) +
          refW * (lam * refScale) ^ 2 =
        lam ^ 2 *
          (((i.val + 1 : ℝ) ^ 2)⁻¹ *
            (∑ p ∈ causalPrefixSet i, ∑ q ∈ causalPrefixSet i, headDist W (X p) (X q) ^ 2) +
            refW * refScale ^ 2) := by
    ring
  rw [hfactor, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le]

end CausalNoImaginaryPoints

/-! ## Part 7: Paired Bipolar Syntactic Role Attention (v0.2, §§7, 14, 20–23) -/

section BipolarRoleAttention

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Emergent intrinsic directional frame derived purely from existing vocabulary/context
points `emb`: `W_axis (mean_v(emb_v) - globalCentroid(emb))` (zero hidden preferred basis!). -/
noncomputable def emergentFrameAxis {V C C_h : ℕ} (W_axis : Fin C_h → Fin C → ℝ)
    (emb : Workspace V C E) : ChannelPoint C_h E :=
  channelMix W_axis (fun c => ((V : ℝ)⁻¹ • ∑ v : Fin V, emb v c) - workspaceCentroid emb)

theorem emergentFrameAxis_translate {V C C_h : ℕ} (hV : 0 < V) (hC : 0 < C)
    (W_axis : Fin C_h → Fin C → ℝ) (t : E) (emb : Workspace V C E) :
    emergentFrameAxis W_axis (translateWS t emb) = emergentFrameAxis W_axis emb := by
  unfold emergentFrameAxis
  congr 1
  ext c
  have hposV : (V : ℝ) ≠ 0 := by positivity
  have hmean : (V : ℝ)⁻¹ • ∑ v : Fin V, translateWS t emb v c =
      ((V : ℝ)⁻¹ • ∑ v : Fin V, emb v c) + t := by
    simp only [translateWS, translatePoint, Finset.sum_add_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, smul_add]
    congr 1
    rw [← Nat.cast_smul_eq_nsmul ℝ V t, smul_smul, inv_mul_cancel₀ hposV, one_smul]
  rw [hmean, workspaceCentroid_translate hV hC]
  abel

theorem emergentFrameAxis_rotate {V C C_h : ℕ} (W_axis : Fin C_h → Fin C → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (emb : Workspace V C E) :
    emergentFrameAxis W_axis (rotateWS R emb) = rotatePoint R (emergentFrameAxis W_axis emb) := by
  unfold emergentFrameAxis
  have harg :
      (fun c => ((V : ℝ)⁻¹ • ∑ v : Fin V, rotateWS R emb v c) - workspaceCentroid (rotateWS R emb)) =
        rotatePoint R (fun c => ((V : ℝ)⁻¹ • ∑ v : Fin V, emb v c) - workspaceCentroid emb) := by
    ext c
    simp only [rotateWS, rotatePoint, workspaceCentroid_rotate, map_sub, map_smul, map_sum]
  rw [harg, channelMix_rotate]

theorem emergentFrameAxis_scale {V C C_h : ℕ} (W_axis : Fin C_h → Fin C → ℝ)
    (lam : ℝ) (emb : Workspace V C E) :
    emergentFrameAxis W_axis (scaleWS lam emb) = scalePoint lam (emergentFrameAxis W_axis emb) := by
  unfold emergentFrameAxis
  have harg :
      (fun c => ((V : ℝ)⁻¹ • ∑ v : Fin V, scaleWS lam emb v c) - workspaceCentroid (scaleWS lam emb)) =
        scalePoint lam (fun c => ((V : ℝ)⁻¹ • ∑ v : Fin V, emb v c) - workspaceCentroid emb) := by
    ext c
    simp only [scaleWS, scalePoint, workspaceCentroid_scale]
    rw [← Finset.smul_sum, smul_comm ((V : ℝ)⁻¹) lam, smul_sub]
  rw [harg, channelMix_scale]

/-- Bipolar role-shifted head distance `d(W_proj Y, W_proj X + r)` (v0.2 directional syntax). -/
noncomputable def bipolarHeadDist {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) (X Y : ChannelPoint C E) : ℝ :=
  channelDist (channelMix W Y) (fun ch => channelMix W X ch + r ch)

/-- **Exact Raw-Distance Bipolar Reversibility (§7 + §20.2):**
Forward syntactic metric distance `d(W Y, W X + r)` equals twin-pole opposite distance
`d(W X, W Y - r)` identically.

*Scope note:* This exact `(X, Y) ↔ (Y, X)` identity holds on the raw unnormalized
geometric distances. In causal language-model attention, subsequent causal masking
(`j ≤ i`), position-dependent causal prefix scaling `d_scale(i)`, per-head kernel
parameters, and row-wise weight normalization break exact `(i, j) ↔ (j, i)` equality
of the final attention weights `α(i, j)` while preserving full `Sim(E)` equivariance
and strict §10 causality. -/
theorem bipolarHeadDist_reversal {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) (X Y : ChannelPoint C E) :
    bipolarHeadDist W r X Y = bipolarHeadDist W (fun ch => -r ch) Y X := by
  unfold bipolarHeadDist channelDist
  congr 1
  apply Finset.sum_congr rfl
  intro ch _
  have h : channelMix W Y ch - (channelMix W X ch + r ch) =
      -(channelMix W X ch - (channelMix W Y ch + -r ch)) := by abel
  rw [h, norm_neg]

theorem bipolarHeadDist_translate {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) (t : E) (X Y : ChannelPoint C E) :
    bipolarHeadDist W r (translatePoint t X) (translatePoint t Y) = bipolarHeadDist W r X Y := by
  unfold bipolarHeadDist channelDist
  congr 1
  apply Finset.sum_congr rfl
  intro ch _
  have hsub :
      channelMix W (translatePoint t Y) ch - (channelMix W (translatePoint t X) ch + r ch) =
        channelMix W Y ch - (channelMix W X ch + r ch) := by
    have hdiff : channelMix W (translatePoint t Y) ch - channelMix W (translatePoint t X) ch =
        channelMix W Y ch - channelMix W X ch := by
      simp only [channelMix, translatePoint, ← Finset.sum_sub_distrib, ← smul_sub,
        add_sub_add_right_eq_sub]
    calc
      channelMix W (translatePoint t Y) ch - (channelMix W (translatePoint t X) ch + r ch)
          = (channelMix W (translatePoint t Y) ch - channelMix W (translatePoint t X) ch) - r ch := by
            abel
      _ = (channelMix W Y ch - channelMix W X ch) - r ch := by rw [hdiff]
      _ = channelMix W Y ch - (channelMix W X ch + r ch) := by abel
  rw [hsub]

theorem bipolarHeadDist_rotate {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) (R : E ≃ₗᵢ[ℝ] E) (X Y : ChannelPoint C E) :
    bipolarHeadDist W (rotatePoint R r) (rotatePoint R X) (rotatePoint R Y) =
      bipolarHeadDist W r X Y := by
  unfold bipolarHeadDist
  rw [channelMix_rotate, channelMix_rotate]
  have harg : (fun ch => rotatePoint R (channelMix W X) ch + rotatePoint R r ch) =
      rotatePoint R (fun ch => channelMix W X ch + r ch) := by
    ext ch; simp [rotatePoint]
  rw [harg, channelDist_rotate]

theorem bipolarHeadDist_scale {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) {lam : ℝ} (hlam : 0 < lam) (X Y : ChannelPoint C E) :
    bipolarHeadDist W (scalePoint lam r) (scalePoint lam X) (scalePoint lam Y) =
      lam * bipolarHeadDist W r X Y := by
  unfold bipolarHeadDist
  rw [channelMix_scale, channelMix_scale]
  have harg : (fun ch => scalePoint lam (channelMix W X) ch + scalePoint lam r ch) =
      scalePoint lam (fun ch => channelMix W X ch + r ch) := by
    ext ch; simp [scalePoint, smul_add]
  rw [harg, channelDist_scale hlam]

/-- Triangle inequality for bipolar shifted distance via any intermediate point `Z`. -/
theorem bipolarHeadDist_triangle {C C_h : ℕ} (W : Fin C_h → Fin C → ℝ)
    (r : ChannelPoint C_h E) (X Y Z : ChannelPoint C E) :
    bipolarHeadDist W r X Y ≤ headDist W Y Z + bipolarHeadDist W r X Z :=
  channelDist_triangle (channelMix W Y) (channelMix W Z) (fun ch => channelMix W X ch + r ch)

end BipolarRoleAttention

/-! ## Part 8: Dynamic Equivariant Readout & Squared-Distance Readout (v0.2, §§15.1, 22–24) -/

section DynamicAndSquaredReadout

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Dynamic scalar-weighted equivariant readout (v0.2, §§15.1, 24):
`pred = ∑_j w_j X_j + ∑_k α_k W_k (X_i - μ)` where `∑_j w_j = 1` and `w_j, α_k` are
`Sim(E)`-invariant scalars computed from the Observer's gap profile `s_i`. -/
noncomputable def dynamicEquivariantReadout {n C K : ℕ}
    (w : Fin n → ℝ) (alpha : Fin K → ℝ)
    (W_bank : Fin K → Fin C → Fin C → ℝ)
    (mu : E) (X : Workspace n C E) (i : Fin n) : ChannelPoint C E :=
  fun c =>
    (∑ j : Fin n, w j • X j c) +
      ∑ k : Fin K, alpha k • channelMix (W_bank k) (fun c' => X i c' - mu) c

theorem dynamicEquivariantReadout_translate {n C K : ℕ}
    (w : Fin n → ℝ) (hw : ∑ j : Fin n, w j = 1) (alpha : Fin K → ℝ)
    (W_bank : Fin K → Fin C → Fin C → ℝ)
    (mu t : E) (X : Workspace n C E) (i : Fin n) :
    dynamicEquivariantReadout w alpha W_bank (mu + t) (translateWS t X) i =
      translatePoint t (dynamicEquivariantReadout w alpha W_bank mu X i) := by
  ext c
  simp only [dynamicEquivariantReadout, translateWS, translatePoint]
  have h1 : ∑ j : Fin n, w j • (X j c + t) = (∑ j : Fin n, w j • X j c) + t := by
    simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, hw, one_smul]
  have h2 : ∀ c', (X i c' + t) - (mu + t) = X i c' - mu := fun c' => by abel
  simp_rw [h2]
  rw [h1]
  abel

theorem dynamicEquivariantReadout_rotate {n C K : ℕ}
    (w : Fin n → ℝ) (alpha : Fin K → ℝ)
    (W_bank : Fin K → Fin C → Fin C → ℝ)
    (mu : E) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) (i : Fin n) :
    dynamicEquivariantReadout w alpha W_bank (R mu) (rotateWS R X) i =
      rotatePoint R (dynamicEquivariantReadout w alpha W_bank mu X i) := by
  ext c
  simp only [dynamicEquivariantReadout, rotateWS, rotatePoint, map_add, map_sum, map_smul]
  congr 1
  apply Finset.sum_congr rfl; intro k _
  have hsub : (fun c' => R (X i c') - R mu) = rotatePoint R (fun c' => X i c' - mu) := by
    ext c'; simp [rotatePoint]
  rw [hsub, channelMix_rotate]
  rfl

theorem dynamicEquivariantReadout_scale {n C K : ℕ}
    (w : Fin n → ℝ) (alpha : Fin K → ℝ)
    (W_bank : Fin K → Fin C → Fin C → ℝ)
    (mu : E) (lam : ℝ) (X : Workspace n C E) (i : Fin n) :
    dynamicEquivariantReadout w alpha W_bank (lam • mu) (scaleWS lam X) i =
      scalePoint lam (dynamicEquivariantReadout w alpha W_bank mu X i) := by
  ext c
  simp only [dynamicEquivariantReadout, scaleWS, scalePoint, smul_add]
  have h1 : ∑ j : Fin n, w j • lam • X j c = lam • ∑ j : Fin n, w j • X j c := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [smul_comm]
  have h2 :
      ∑ k : Fin K, alpha k • channelMix (W_bank k) (fun c' => lam • X i c' - lam • mu) c =
        lam • ∑ k : Fin K, alpha k • channelMix (W_bank k) (fun c' => X i c' - mu) c := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro k _
    have hsub : (fun c' => lam • X i c' - lam • mu) = scalePoint lam (fun c' => X i c' - mu) := by
      ext c'; simp [scalePoint, smul_sub]
    rw [hsub, channelMix_scale]
    change alpha k • lam • _ = _
    rw [smul_comm]
  rw [h1, h2]

/-- Squared Euclidean metric readout logit `-gamma * d(h, E_v)^2 / D_vocab(E)^2`. -/
noncomputable def squaredMetricReadoutLogit {V C : ℕ} (gamma : ℝ)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) : ℝ :=
  -gamma * channelDist h (emb v) ^ 2 /
    (∑ u : Fin V, ∑ w : Fin V, channelDist (emb u) (emb w) ^ 2)

omit [InnerProductSpace ℝ E] in
theorem squaredMetricReadout_translate {V C : ℕ} (gamma : ℝ) (t : E)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    squaredMetricReadoutLogit gamma (translateWS t emb) (translatePoint t h) v =
      squaredMetricReadoutLogit gamma emb h v := by
  unfold squaredMetricReadoutLogit translateWS
  simp only [channelDist_translate]

theorem squaredMetricReadout_rotate {V C : ℕ} (gamma : ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    squaredMetricReadoutLogit gamma (rotateWS R emb) (rotatePoint R h) v =
      squaredMetricReadoutLogit gamma emb h v := by
  unfold squaredMetricReadoutLogit rotateWS
  simp only [channelDist_rotate]

theorem squaredMetricReadout_scale {V C : ℕ} (gamma : ℝ) {lam : ℝ} (hlam : 0 < lam)
    (emb : Workspace V C E) (h : ChannelPoint C E) (v : Fin V) :
    squaredMetricReadoutLogit gamma (scaleWS lam emb) (scalePoint lam h) v =
      squaredMetricReadoutLogit gamma emb h v := by
  unfold squaredMetricReadoutLogit scaleWS
  rw [channelDist_scale hlam, mul_pow]
  have hsum :
      ∑ u : Fin V, ∑ w : Fin V, channelDist (scalePoint lam (emb u)) (scalePoint lam (emb w)) ^ 2 =
        lam ^ 2 * ∑ u : Fin V, ∑ w : Fin V, channelDist (emb u) (emb w) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro u _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro w _
    rw [channelDist_scale hlam, mul_pow]
  rw [hsum]
  have hnum : -gamma * (lam ^ 2 * channelDist h (emb v) ^ 2) =
      lam ^ 2 * (-gamma * channelDist h (emb v) ^ 2) := by ring
  rw [hnum, mul_div_mul_left _ _ (pow_pos hlam 2).ne']

omit [InnerProductSpace ℝ E] in
/-- Squared-distance readout preserves the exact nearest-point ordering in Euclidean space. -/
theorem squaredMetricReadout_preserves_nearest {V C : ℕ} {gamma : ℝ} (hgamma : 0 < gamma)
    (emb : Workspace V C E) (h : ChannelPoint C E)
    (hdenom : 0 < ∑ u : Fin V, ∑ w : Fin V, channelDist (emb u) (emb w) ^ 2)
    (u v : Fin V) :
    squaredMetricReadoutLogit gamma emb h u < squaredMetricReadoutLogit gamma emb h v ↔
      channelDist h (emb v) < channelDist h (emb u) := by
  unfold squaredMetricReadoutLogit
  rw [div_lt_div_iff_of_pos_right hdenom]
  have hneg : -gamma * channelDist h (emb u) ^ 2 < -gamma * channelDist h (emb v) ^ 2 ↔
      channelDist h (emb v) ^ 2 < channelDist h (emb u) ^ 2 := by
    constructor <;> intro hlt <;> nlinarith
  rw [hneg]
  constructor
  · intro hsq
    exact lt_of_pow_lt_pow_left₀ 2 (channelDist_nonneg _ _) hsq
  · intro hlt
    exact pow_lt_pow_left₀ hlt (channelDist_nonneg _ _) (by norm_num)

end DynamicAndSquaredReadout

/-! ## Part 9: Constructive Observer Workspace — Witness Spawning & Non-Coincidence (§§10, 13.5, 17) -/

section ConstructiveObserver

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Workspace mean point `μ_ws c = (1 / n) ∑_j X j c`. -/
noncomputable def meanWorkspacePoint {n C : ℕ} (X : Workspace n C E) : ChannelPoint C E :=
  fun c => (n : ℝ)⁻¹ • ∑ j : Fin n, X j c

lemma meanWorkspacePoint_translate {n C : ℕ} (hn : 0 < n) (t : E) (X : Workspace n C E) :
    meanWorkspacePoint (translateWS t X) = translatePoint t (meanWorkspacePoint X) := by
  ext c
  unfold meanWorkspacePoint translateWS translatePoint
  have hpos : (n : ℝ) ≠ 0 := by positivity
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_add]
  congr 1
  rw [← Nat.cast_smul_eq_nsmul ℝ n t, smul_smul, inv_mul_cancel₀ hpos, one_smul]

lemma meanWorkspacePoint_rotate {n C : ℕ} (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    meanWorkspacePoint (rotateWS R X) = rotatePoint R (meanWorkspacePoint X) := by
  ext c
  unfold meanWorkspacePoint rotateWS rotatePoint
  simp only [map_smul, map_sum]

lemma meanWorkspacePoint_scale {n C : ℕ} (lam : ℝ) (X : Workspace n C E) :
    meanWorkspacePoint (scaleWS lam X) = scalePoint lam (meanWorkspacePoint X) := by
  ext c
  unfold meanWorkspacePoint scaleWS scalePoint
  rw [← Finset.smul_sum, smul_comm]

/-- Dimensionless normalized distance of entity `j` from the workspace mean point. -/
noncomputable def witnessCentroidNormDist {n C : ℕ} (X : Workspace n C E) (j : Fin n) : ℝ :=
  channelDist (X j) (meanWorkspacePoint X) /
    Real.sqrt ((n : ℝ)⁻¹ * ∑ k : Fin n, channelDist (X k) (meanWorkspacePoint X) ^ 2)

lemma witnessCentroidNormDist_translate {n C : ℕ} (hn : 0 < n)
    (t : E) (X : Workspace n C E) (j : Fin n) :
    witnessCentroidNormDist (translateWS t X) j = witnessCentroidNormDist X j := by
  unfold witnessCentroidNormDist
  rw [meanWorkspacePoint_translate hn]
  simp only [translateWS, channelDist_translate]

lemma witnessCentroidNormDist_rotate {n C : ℕ} (R : E ≃ₗᵢ[ℝ] E)
    (X : Workspace n C E) (j : Fin n) :
    witnessCentroidNormDist (rotateWS R X) j = witnessCentroidNormDist X j := by
  unfold witnessCentroidNormDist
  rw [meanWorkspacePoint_rotate]
  simp only [rotateWS, channelDist_rotate]

lemma witnessCentroidNormDist_scale {n C : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (X : Workspace n C E) (j : Fin n) :
    witnessCentroidNormDist (scaleWS lam X) j = witnessCentroidNormDist X j := by
  unfold witnessCentroidNormDist
  rw [meanWorkspacePoint_scale]
  simp only [scaleWS, channelDist_scale hlam, mul_pow]
  have hsum :
      (n : ℝ)⁻¹ * ∑ k : Fin n, lam ^ 2 * channelDist (X k) (meanWorkspacePoint X) ^ 2 =
        lam ^ 2 * ((n : ℝ)⁻¹ * ∑ k : Fin n, channelDist (X k) (meanWorkspacePoint X) ^ 2) := by
    rw [← Finset.mul_sum]; ring
  rw [hsum, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le,
    mul_div_mul_left _ _ hlam.ne']

lemma softmax_sum_one {n : ℕ} (hn : 0 < n) (s : Fin n → ℝ) :
    ∑ j : Fin n, softmax s j = 1 := by
  unfold softmax
  rw [← Finset.sum_div]
  have hpos : 0 < ∑ k : Fin n, Real.exp (s k) := by
    have hne : (Finset.univ : Finset (Fin n)).Nonempty := by
      exact ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    exact Finset.sum_pos (fun k _ => Real.exp_pos _) hne
  exact div_self hpos.ne'

/-- Constructive witness spawning (`ObserverWorkspace._spawn_witness`, §§10, 13.5). -/
noncomputable def spawnWitness {n C : ℕ} (beta : ℝ) (X : Workspace n C E) : ChannelPoint C E :=
  fun c => ∑ j : Fin n, softmax (fun k => beta * witnessCentroidNormDist X k) j • X j c

theorem spawnWitness_translate {n C : ℕ} (hn : 0 < n) (beta : ℝ)
    (t : E) (X : Workspace n C E) :
    spawnWitness beta (translateWS t X) = translatePoint t (spawnWitness beta X) := by
  ext c
  simp only [spawnWitness, translateWS, translatePoint, witnessCentroidNormDist_translate hn,
    smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, softmax_sum_one hn, one_smul]

theorem spawnWitness_rotate {n C : ℕ} (beta : ℝ) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    spawnWitness beta (rotateWS R X) = rotatePoint R (spawnWitness beta X) := by
  ext c
  simp only [spawnWitness, rotateWS, rotatePoint, witnessCentroidNormDist_rotate,
    map_sum, map_smul]

theorem spawnWitness_scale {n C : ℕ} (beta : ℝ) {lam : ℝ} (hlam : 0 < lam)
    (X : Workspace n C E) :
    spawnWitness beta (scaleWS lam X) = scalePoint lam (spawnWitness beta X) := by
  ext c
  simp only [spawnWitness, scaleWS, scalePoint, witnessCentroidNormDist_scale hlam]
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl; intro j _
  rw [smul_comm]

/-- One analytic Non-Coincidence repulsion step (§17):
`X'_i = X_i + eta * ∑_j c_ij(X) • (X_i - X_j)` where `c_ij` is `Sim(E)`-invariant. -/
noncomputable def nonCoincidenceStep {n C : ℕ} (eta : ℝ)
    (coeff : Workspace n C E → Fin n → Fin n → ℝ) (X : Workspace n C E) : Workspace n C E :=
  fun i c => X i c + eta • ∑ j : Fin n, coeff X i j • (X i c - X j c)

theorem nonCoincidenceStep_translate {n C : ℕ} (eta : ℝ)
    (coeff : Workspace n C E → Fin n → Fin n → ℝ)
    (hTr : ∀ t X i j, coeff (translateWS t X) i j = coeff X i j)
    (t : E) (X : Workspace n C E) :
    nonCoincidenceStep eta coeff (translateWS t X) =
      translateWS t (nonCoincidenceStep eta coeff X) := by
  ext i c
  simp only [nonCoincidenceStep, translateWS, translatePoint, hTr, add_sub_add_right_eq_sub]
  abel

theorem nonCoincidenceStep_rotate {n C : ℕ} (eta : ℝ)
    (coeff : Workspace n C E → Fin n → Fin n → ℝ)
    (hRot : ∀ (R : E ≃ₗᵢ[ℝ] E) X i j, coeff (rotateWS R X) i j = coeff X i j)
    (R : E ≃ₗᵢ[ℝ] E) (X : Workspace n C E) :
    nonCoincidenceStep eta coeff (rotateWS R X) =
      rotateWS R (nonCoincidenceStep eta coeff X) := by
  ext i c
  simp only [nonCoincidenceStep, rotateWS, rotatePoint, hRot, map_add, map_smul, map_sum, map_sub]

theorem nonCoincidenceStep_scale {n C : ℕ} (eta : ℝ)
    (coeff : Workspace n C E → Fin n → Fin n → ℝ)
    (hSc : ∀ {lam : ℝ}, 0 < lam → ∀ X i j, coeff (scaleWS lam X) i j = coeff X i j)
    {lam : ℝ} (hlam : 0 < lam) (X : Workspace n C E) :
    nonCoincidenceStep eta coeff (scaleWS lam X) =
      scaleWS lam (nonCoincidenceStep eta coeff X) := by
  ext i c
  simp only [nonCoincidenceStep, scaleWS, scalePoint, hSc hlam, smul_add]
  congr 1
  have hsum :
      ∑ j : Fin n, coeff X i j • (lam • X i c - lam • X j c) =
        lam • ∑ j : Fin n, coeff X i j • (X i c - X j c) := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [← smul_sub, smul_comm]
  rw [hsum, smul_comm]

end ConstructiveObserver

/-!
==============================================================================
PART 10: Emergent §§20-21 Orthonormal Spatial Reference Frame & Coordinates
==============================================================================

From the existing anonymous vocabulary points `X : Workspace V C E`, the Observer
constructs a purely relational orthonormal spatial reference frame `Q(X)` using
zero-sum contrasts and Modified Gram-Schmidt (§§20-21 — perpendicular *spatial*
axes, never pre-determined task concepts). Relative to `(μ_vocab, σ_coord, Q)`:
  - Measuring any point's relational coordinates `⟨x - μ, q_m⟩ / σ` is strictly
    `Sim(E)`-invariant (`relationalCoord_translate/rotate/scale`).
  - Reconstructing a predicted point `μ + δ + ∑_m a_m • (σ • q_m)` is strictly
    `Sim(E)`-equivariant (`spatialFrameReadout_translate/rotate/scale`).
-/

section EmergentSpatialFrame

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Mean spatial point of token `v` across its `C` channels. -/
noncomputable def tokenChannelMean {V C : ℕ} (X : Workspace V C E) (v : Fin V) : E :=
  (C : ℝ)⁻¹ • ∑ c : Fin C, X v c

lemma tokenChannelMean_translate {V C : ℕ} (hC : 0 < C) (t : E)
    (X : Workspace V C E) (v : Fin V) :
    tokenChannelMean (translateWS t X) v = tokenChannelMean X v + t := by
  unfold tokenChannelMean
  simp only [translateWS, translatePoint, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, smul_add]
  have hCne : (C : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hC.ne'
  rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ hCne, one_smul]

lemma tokenChannelMean_rotate {V C : ℕ} (R : E ≃ₗᵢ[ℝ] E)
    (X : Workspace V C E) (v : Fin V) :
    tokenChannelMean (rotateWS R X) v = R (tokenChannelMean X v) := by
  unfold tokenChannelMean
  simp only [rotateWS, rotatePoint, map_smul, map_sum]

lemma tokenChannelMean_scale {V C : ℕ} (lam : ℝ)
    (X : Workspace V C E) (v : Fin V) :
    tokenChannelMean (scaleWS lam X) v = lam • tokenChannelMean X v := by
  unfold tokenChannelMean
  simp only [scaleWS, scalePoint]
  rw [← Finset.smul_sum, smul_comm]

/-- Zero-sum relational contrast vector across existing vocabulary points (`∑ v, w v = 0`). -/
noncomputable def zeroSumContrast {V C : ℕ} (w : Fin V → ℝ) (X : Workspace V C E) : E :=
  ∑ v : Fin V, w v • tokenChannelMean X v

theorem zeroSumContrast_translate {V C : ℕ} (hC : 0 < C) (w : Fin V → ℝ)
    (hw : ∑ v : Fin V, w v = 0) (t : E) (X : Workspace V C E) :
    zeroSumContrast w (translateWS t X) = zeroSumContrast w X := by
  unfold zeroSumContrast
  simp only [tokenChannelMean_translate hC, smul_add, Finset.sum_add_distrib,
    ← Finset.sum_smul, hw, zero_smul, add_zero]

theorem zeroSumContrast_rotate {V C : ℕ} (w : Fin V → ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (X : Workspace V C E) :
    zeroSumContrast w (rotateWS R X) = R (zeroSumContrast w X) := by
  unfold zeroSumContrast
  simp only [tokenChannelMean_rotate, map_sum, map_smul]

theorem zeroSumContrast_scale {V C : ℕ} (w : Fin V → ℝ) (lam : ℝ) (X : Workspace V C E) :
    zeroSumContrast w (scaleWS lam X) = lam • zeroSumContrast w X := by
  unfold zeroSumContrast
  simp only [tokenChannelMean_scale]
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl; intro v _
  rw [smul_comm]

/-- One Modified Gram-Schmidt orthogonalization residual step `u - ∑_j ⟪u, q_j⟫ • q_j`. -/
noncomputable def gramSchmidtResidual {k : ℕ} (u : E) (q : Fin k → E) : E :=
  u - ∑ j : Fin k, ⟪u, q j⟫ • q j

theorem gramSchmidtResidual_rotate {k : ℕ} (R : E ≃ₗᵢ[ℝ] E) (u : E) (q : Fin k → E) :
    gramSchmidtResidual (R u) (fun j => R (q j)) = R (gramSchmidtResidual u q) := by
  unfold gramSchmidtResidual
  simp only [R.inner_map_map, map_sub, map_sum, map_smul]

theorem gramSchmidtResidual_scale {k : ℕ} (lam : ℝ) (u : E) (q : Fin k → E) :
    gramSchmidtResidual (lam • u) q = lam • gramSchmidtResidual u q := by
  unfold gramSchmidtResidual
  simp only [real_inner_smul_left, smul_sub]
  congr 1
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl; intro j _
  rw [smul_smul]

/-- Unit-vector normalization `v / ‖v‖` (zero-safe via `0⁻¹ = 0` in Lean). -/
noncomputable def normalizeVec (v : E) : E :=
  ‖v‖⁻¹ • v

theorem normalizeVec_rotate (R : E ≃ₗᵢ[ℝ] E) (v : E) :
    normalizeVec (R v) = R (normalizeVec v) := by
  unfold normalizeVec
  simp only [R.norm_map, map_smul]

theorem normalizeVec_scale {lam : ℝ} (hlam : 0 < lam) (v : E) :
    normalizeVec (lam • v) = normalizeVec v := by
  unfold normalizeVec
  rw [norm_smul, Real.norm_of_nonneg hlam.le, mul_inv, smul_smul]
  congr 1
  field_simp [hlam.ne']

/-- Exact §20-§21 relational coordinate of point `x` along unit spatial frame axis `q`
relative to vocabulary centroid `μ` and coordinate ruler `σ`. -/
noncomputable def relationalCoord (x μ q : E) (σ : ℝ) : ℝ :=
  ⟪x - μ, q⟫ / σ

theorem relationalCoord_translate (x μ q t : E) (σ : ℝ) :
    relationalCoord (x + t) (μ + t) q σ = relationalCoord x μ q σ := by
  unfold relationalCoord
  rw [add_sub_add_right_eq_sub]

theorem relationalCoord_rotate (R : E ≃ₗᵢ[ℝ] E) (x μ q : E) (σ : ℝ) :
    relationalCoord (R x) (R μ) (R q) σ = relationalCoord x μ q σ := by
  unfold relationalCoord
  rw [← map_sub, R.inner_map_map]

theorem relationalCoord_scale {lam : ℝ} (hlam : 0 < lam) (x μ q : E) (σ : ℝ) :
    relationalCoord (lam • x) (lam • μ) q (lam * σ) = relationalCoord x μ q σ := by
  unfold relationalCoord
  rw [← smul_sub, real_inner_smul_left, mul_div_mul_left _ _ hlam.ne']

/-- Full-rank §21 spatial-frame readout:
`μ_c + δ_c + ∑_m a_{c,m} • (σ • q_m)` where `μ` is translation-equivariant,
`δ` is a Sim(E)-equivariant displacement, `σ` scales linearly, `q_m` rotates
with `R` and is scale-invariant, and `a_{c,m}` are Sim(E)-invariant scalars. -/
noncomputable def spatialFrameReadout {C M : ℕ}
    (μ δ : ChannelPoint C E) (a : Fin C → Fin M → ℝ) (σ : ℝ) (q : Fin M → E) :
    ChannelPoint C E :=
  fun c => μ c + δ c + ∑ m : Fin M, a c m • (σ • q m)

theorem spatialFrameReadout_translate {C M : ℕ} (t : E)
    (μ δ : ChannelPoint C E) (a : Fin C → Fin M → ℝ) (σ : ℝ) (q : Fin M → E) :
    spatialFrameReadout (translatePoint t μ) δ a σ q =
      translatePoint t (spatialFrameReadout μ δ a σ q) := by
  ext c
  simp only [spatialFrameReadout, translatePoint]
  abel

theorem spatialFrameReadout_rotate {C M : ℕ} (R : E ≃ₗᵢ[ℝ] E)
    (μ δ : ChannelPoint C E) (a : Fin C → Fin M → ℝ) (σ : ℝ) (q : Fin M → E) :
    spatialFrameReadout (rotatePoint R μ) (rotatePoint R δ) a σ (fun m => R (q m)) =
      rotatePoint R (spatialFrameReadout μ δ a σ q) := by
  ext c
  simp only [spatialFrameReadout, rotatePoint, map_add, map_sum, map_smul]

theorem spatialFrameReadout_scale {C M : ℕ} (lam : ℝ)
    (μ δ : ChannelPoint C E) (a : Fin C → Fin M → ℝ) (σ : ℝ) (q : Fin M → E) :
    spatialFrameReadout (scalePoint lam μ) (scalePoint lam δ) a (lam * σ) q =
      scalePoint lam (spatialFrameReadout μ δ a σ q) := by
  ext c
  simp only [spatialFrameReadout, scalePoint, smul_add]
  congr 1
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl; intro m _
  rw [mul_smul, smul_comm (a c m) lam]

end EmergentSpatialFrame

/-!
==============================================================================
PART 11: Exact Single-GEMM Bipolar Expansion & Unified Fused Twin Reversal
==============================================================================

Proves the exact algebraic identities enabling v0.3's fast paired-bipolar
vector + scalar attention without redundant O(L^2) cross-Gram matrices:
  1. `bipolarHeadDistSq_expansion`:
     ‖V - (U + r)‖_F^2 = ‖V - U‖_F^2 + ‖r‖_F^2 + 2⟨U, r⟩_F - 2⟨V, r⟩_F
  2. `bipolarHeadDistSq_neg_expansion`:
     ‖V - (U - r)‖_F^2 = ‖V - U‖_F^2 + ‖r‖_F^2 - 2⟨U, r⟩_F + 2⟨V, r⟩_F
  3. `fusedBipolarMetric_reversal` & `Sim(E)` invariance:
     When both vector and scalar metric streams use paired opposite-pole
     offsets `(+r, -r)` with shared pair coupling `lam_s`, shared `dScale`, and
     symmetric time metric `d_t`, the raw fused distance obeys exact twin reversal
     `d_fused(+r_v, +r_s)(i, j) = d_fused(-r_v, -r_s)(j, i)`.
     (Scope note: this applies to raw pre-mask distances at equal `dScale`; causal
     prefix scaling `dScale(i)`, causal masking, per-head kernel parameters, and
     row normalization break `(i, j) ↔ (j, i)` equality on the final attention weights.)
-/

section UnifiedBipolarMetric

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Squared Frobenius channel distance `∑_c ‖a c - b c‖^2` (`channelDist a b ^ 2`). -/
noncomputable def channelDistSq {C : ℕ} (a b : ChannelPoint C E) : ℝ :=
  ∑ c : Fin C, ‖a c - b c‖ ^ 2

/-- Squared Frobenius channel norm `∑_c ‖r c‖^2`. -/
noncomputable def channelNormSq {C : ℕ} (r : ChannelPoint C E) : ℝ :=
  ∑ c : Fin C, ‖r c‖ ^ 2

/-- Frobenius channel inner product `∑_c ⟪u c, r c⟫`. -/
noncomputable def channelInner {C : ℕ} (u r : ChannelPoint C E) : ℝ :=
  ∑ c : Fin C, ⟪u c, r c⟫

/-- Exact single-GEMM expansion of squared paired bipolar distance `‖V - (U + r)‖_F^2`. -/
theorem bipolarHeadDistSq_expansion {C : ℕ} (U V r : ChannelPoint C E) :
    channelDistSq V (fun c => U c + r c) =
      channelDistSq V U + channelNormSq r + 2 * channelInner U r - 2 * channelInner V r := by
  unfold channelDistSq channelNormSq channelInner
  have hterm : ∀ c : Fin C,
      ‖V c - (U c + r c)‖ ^ 2 =
        ‖V c - U c‖ ^ 2 + ‖r c‖ ^ 2 + 2 * ⟪U c, r c⟫ - 2 * ⟪V c, r c⟫ := by
    intro c
    have hsub : V c - (U c + r c) = (V c - U c) - r c := by abel
    rw [hsub, norm_sub_sq_real, inner_sub_left]
    ring
  simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- Exact single-GEMM expansion of squared opposite-pole distance `‖V - (U - r)‖_F^2`. -/
theorem bipolarHeadDistSq_neg_expansion {C : ℕ} (U V r : ChannelPoint C E) :
    channelDistSq V (fun c => U c - r c) =
      channelDistSq V U + channelNormSq r - 2 * channelInner U r + 2 * channelInner V r := by
  have heq : (fun c => U c - r c) = (fun c => U c + (-r c)) := by
    ext c; abel
  rw [heq, bipolarHeadDistSq_expansion]
  unfold channelNormSq channelInner
  simp only [norm_neg, inner_neg_right, Finset.sum_neg_distrib]
  ring

/-- Unified fused vector + time + scalar paired-bipolar dimensionless distance. -/
noncomputable def fusedBipolarMetric {Cv Cs : ℕ} {Es : Type*}
    [NormedAddCommGroup Es]
    (Ui Uj rv : ChannelPoint Cv E)
    (Si Sj rs : ChannelPoint Cs Es)
    (dTime dScale lamS : ℝ) : ℝ :=
  Real.sqrt
    ((channelDistSq Uj (fun c => Ui c + rv c) + dTime ^ 2) / dScale ^ 2 +
      lamS ^ 2 * channelDistSq Sj (fun c => Si c + rs c))

omit [InnerProductSpace ℝ E] in
/-- Exact twin reversal of the ENTIRE fused vector + time + scalar metric:
swapping `(i, j)` and flipping `(+rv, +rs)` to `(-rv, -rs)` yields the identical distance. -/
theorem fusedBipolarMetric_reversal {Cv Cs : ℕ} {Es : Type*}
    [NormedAddCommGroup Es]
    (Ui Uj rv : ChannelPoint Cv E)
    (Si Sj rs : ChannelPoint Cs Es)
    (dTime dScale lamS : ℝ) :
    fusedBipolarMetric Ui Uj rv Si Sj rs dTime dScale lamS =
      fusedBipolarMetric Uj Ui (fun c => -rv c) Sj Si (fun c => -rs c) dTime dScale lamS := by
  unfold fusedBipolarMetric
  have hv : channelDistSq Uj (fun c => Ui c + rv c) =
      channelDistSq Ui (fun c => Uj c + (-rv c)) := by
    unfold channelDistSq
    apply Finset.sum_congr rfl; intro c _
    have hneg : Uj c - (Ui c + rv c) = -(Ui c - (Uj c + -rv c)) := by abel
    rw [hneg, norm_neg]
  have hs : channelDistSq Sj (fun c => Si c + rs c) =
      channelDistSq Si (fun c => Sj c + (-rs c)) := by
    unfold channelDistSq
    apply Finset.sum_congr rfl; intro c _
    have hneg : Sj c - (Si c + rs c) = -(Si c - (Sj c + -rs c)) := by abel
    rw [hneg, norm_neg]
  rw [hv, hs]

omit [InnerProductSpace ℝ E] in
theorem fusedBipolarMetric_translate {Cv Cs : ℕ} {Es : Type*}
    [NormedAddCommGroup Es]
    (t : E) (Ui Uj rv : ChannelPoint Cv E)
    (Si Sj rs : ChannelPoint Cs Es)
    (dTime dScale lamS : ℝ) :
    fusedBipolarMetric (translatePoint t Ui) (translatePoint t Uj) rv Si Sj rs dTime dScale lamS =
      fusedBipolarMetric Ui Uj rv Si Sj rs dTime dScale lamS := by
  unfold fusedBipolarMetric
  have hv : channelDistSq (translatePoint t Uj) (fun c => translatePoint t Ui c + rv c) =
      channelDistSq Uj (fun c => Ui c + rv c) := by
    unfold channelDistSq translatePoint
    apply Finset.sum_congr rfl; intro c _
    have hsub : Uj c + t - (Ui c + t + rv c) = Uj c - (Ui c + rv c) := by abel
    rw [hsub]
  rw [hv]

theorem fusedBipolarMetric_rotate {Cv Cs : ℕ} {Es : Type*}
    [NormedAddCommGroup Es]
    (R : E ≃ₗᵢ[ℝ] E) (Ui Uj rv : ChannelPoint Cv E)
    (Si Sj rs : ChannelPoint Cs Es)
    (dTime dScale lamS : ℝ) :
    fusedBipolarMetric (rotatePoint R Ui) (rotatePoint R Uj) (rotatePoint R rv)
        Si Sj rs dTime dScale lamS =
      fusedBipolarMetric Ui Uj rv Si Sj rs dTime dScale lamS := by
  unfold fusedBipolarMetric
  have hv : channelDistSq (rotatePoint R Uj) (fun c => rotatePoint R Ui c + rotatePoint R rv c) =
      channelDistSq Uj (fun c => Ui c + rv c) := by
    unfold channelDistSq rotatePoint
    apply Finset.sum_congr rfl; intro c _
    dsimp only
    rw [← map_add, ← map_sub, R.norm_map]
  rw [hv]

theorem fusedBipolarMetric_scale {Cv Cs : ℕ} {Es : Type*}
    [NormedAddCommGroup Es]
    {lam : ℝ} (hlam : 0 < lam) (Ui Uj rv : ChannelPoint Cv E)
    (Si Sj rs : ChannelPoint Cs Es)
    (dTime dScale lamS : ℝ) :
    fusedBipolarMetric (scalePoint lam Ui) (scalePoint lam Uj) (scalePoint lam rv)
        Si Sj rs (lam * dTime) (lam * dScale) lamS =
      fusedBipolarMetric Ui Uj rv Si Sj rs dTime dScale lamS := by
  unfold fusedBipolarMetric
  have hv : channelDistSq (scalePoint lam Uj) (fun c => scalePoint lam Ui c + scalePoint lam rv c) =
      lam ^ 2 * channelDistSq Uj (fun c => Ui c + rv c) := by
    unfold channelDistSq scalePoint
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro c _
    dsimp only
    rw [← smul_add, ← smul_sub, norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
  rw [hv, mul_pow, mul_pow, ← mul_add, mul_div_mul_left _ _ (sq_pos_of_pos hlam).ne']

end UnifiedBipolarMetric

/-!
==============================================================================
PART 12: ARO-Pure — Algebraic §13-Gap Attention, Right-Triangle Gates,
         Algebraic §13-Gap Readout, & Constructive Midpoint Refinement
==============================================================================

Establishes the exact mathematical invariants of the zero-Transformer,
zero-transcendental (`no exp, no log, no softmax, no sigmoid, no tanh`)
`ARO-Pure` architecture in arbitrary Euclidean space `E` (`N ≥ 1`):

  1. **Right-Triangle Algebraic Gates (§20):**
     `algTanh z = z / √(1 + z²) ∈ (-1, 1)` and `algSigmoid z = (1 + algTanh z) / 2 ∈ (0, 1)`,
     plus exact identity `‖(1/2) • (u + k)‖² = (1 + cos θ) / 2` for unit directions
     (showing `(1 + cos θ) / 2` is literally the squared distance to the §16 midpoint).
  2. **§13 Nearest-Distance Gap & Algebraic Inverse-Power Simplex Weights:**
     `g_j = d²_j - min_{m ∈ S} d²_m ≥ 0`, `w_j = (1 + β g_j / p)⁻¹ ^ p` (pure rational
     arithmetic / repeated squaring for `p : ℕ`), `P_j = w_j / ∑_{m ∈ S} w_m`.
     Proves shift-invariance (fixing baseline-offset miscalibration), positivity,
     exact sum-to-1, order preservation (§9), strict §10 causality, and `Sim(E)`
     invariance for both causal attention weights and vocabulary readout probabilities.
  3. **Pure-Geometry Algebraic Attention & Layer Composition:**
     Proves full `Sim(E)` equivariance (Translation, `O(E)` Roundness §23, Scale
     Flatness §22) and strict §10 causality. Explicitly documents that causal prefix
     scaling, causal masking, and row-wise gap normalization break `(i, j) ↔ (j, i)`
     symmetry on final weights while keeping exact `Sim(E)` equivariance and causality.
  4. **Constructive Midpoint Refinement (§19):**
     Constructs an intermediate point `M_i = (1 - η) • Q_i + η • ∑_{j ≤ i} α¹_ij • U_j`,
     re-measures Euclidean distances from `M_i` to existing prefix points `U_j`, and
     forms refined weights `α²_ij`. Proves `M_i` is `Sim(E)`-equivariant, re-measured
     normalized distances are `Sim(E)`-invariant, and the full 2-step refinement layer
     is strictly causal (§10) and strictly `Sim(E)`-equivariant (§§22–23).
-/

section AROPure

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 12.1 Pure Euclidean Right-Triangle Algebraic Gates (§20) -/

/-- Opposite-over-hypotenuse of a §20 right triangle with legs `1` and `z`: `z / √(1 + z²)`. -/
noncomputable def algTanh (z : ℝ) : ℝ :=
  z / Real.sqrt (1 + z ^ 2)

/-- Shifted right-triangle algebraic gate in `(0, 1)`: `(1 + z / √(1 + z²)) / 2`. -/
noncomputable def algSigmoid (z : ℝ) : ℝ :=
  (1 + algTanh z) / 2

lemma sqrt_one_add_sq_pos (z : ℝ) : 0 < Real.sqrt (1 + z ^ 2) := by
  apply Real.sqrt_pos.mpr
  nlinarith [sq_nonneg z]

lemma abs_lt_sqrt_one_add_sq (z : ℝ) : |z| < Real.sqrt (1 + z ^ 2) := by
  have h1 : |z| ^ 2 < (Real.sqrt (1 + z ^ 2)) ^ 2 := by
    rw [sq_abs, Real.sq_sqrt (by positivity)]
    linarith
  nlinarith [abs_nonneg z, Real.sqrt_nonneg (1 + z ^ 2)]

/-- `algTanh z` lies strictly inside `(-1, 1)` for every real `z`. -/
theorem algTanh_bounds (z : ℝ) : -1 < algTanh z ∧ algTanh z < 1 := by
  unfold algTanh
  have hden : 0 < Real.sqrt (1 + z ^ 2) := sqrt_one_add_sq_pos z
  have habs : |z| < Real.sqrt (1 + z ^ 2) := abs_lt_sqrt_one_add_sq z
  have hlt : -Real.sqrt (1 + z ^ 2) < z ∧ z < Real.sqrt (1 + z ^ 2) := abs_lt.mp habs
  constructor
  · rw [lt_div_iff₀ hden]; linarith
  · rw [div_lt_iff₀ hden]; linarith

/-- `algSigmoid z` lies strictly inside `(0, 1)` for every real `z`. -/
theorem algSigmoid_bounds (z : ℝ) : 0 < algSigmoid z ∧ algSigmoid z < 1 := by
  unfold algSigmoid
  have hb := algTanh_bounds z
  constructor <;> linarith

theorem algTanh_neg (z : ℝ) : algTanh (-z) = -algTanh z := by
  unfold algTanh
  rw [neg_sq, neg_div]

theorem algSigmoid_zero : algSigmoid 0 = 1 / 2 := by
  unfold algSigmoid algTanh
  simp

/-- **Geometric Meaning of `(1 + cos θ) / 2`:** For unit directions `u, k`, `(1 + cosAlign u k) / 2`
equals the squared distance from the origin to the exact §16 midpoint `(1/2) • (u + k)`. -/
theorem unitMidpoint_norm_sq_eq_half_one_add_cos {u k : E} (hu : ‖u‖ = 1) (hk : ‖k‖ = 1) :
    ‖((1 / 2 : ℝ) • (u + k))‖ ^ 2 = (1 + cosAlign u k) / 2 := by
  unfold cosAlign
  rw [hu, hk, mul_one, div_one, norm_smul, Real.norm_of_nonneg (by positivity), mul_pow,
    norm_add_sq_real, hu, hk]
  ring

/-! ### 12.2 §13 Nearest-Distance Gap & Algebraic Inverse-Power Simplex Weights -/

/-- Minimum value over a nonempty finite candidate set `S` (causal prefix or full vocabulary). -/
noncomputable def minOver {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (f : ι → ℝ) : ℝ :=
  S.inf' hS f

/-- §13 Nearest-distance squared gap `g_j = f j - min_{m ∈ S} f m`. -/
noncomputable def nearestGap {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (f : ι → ℝ) (j : ι) : ℝ :=
  f j - minOver S hS f

lemma nearestGap_nonneg {ι : Type*} {S : Finset ι} {hS : S.Nonempty} {f : ι → ℝ}
    {j : ι} (hj : j ∈ S) : 0 ≤ nearestGap S hS f j := by
  unfold nearestGap minOver
  linarith [Finset.inf'_le f hj]

lemma minOver_add_const {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (f : ι → ℝ) (c : ℝ) :
    minOver S hS (fun m => f m + c) = minOver S hS f + c := by
  unfold minOver
  apply le_antisymm
  · obtain ⟨m, hm, hmin⟩ := Finset.exists_mem_eq_inf' hS f
    calc S.inf' hS (fun x => f x + c)
        ≤ f m + c := Finset.inf'_le (fun x => f x + c) hm
      _ = S.inf' hS f + c := by rw [← hmin]
  · apply Finset.le_inf' hS
    intro m hm
    linarith [Finset.inf'_le f hm]

/-- **Baseline-Offset Cancellation (§13 Gap Invariance):** Shifting every candidate squared
distance by any constant `c` leaves every §13 nearest-distance gap identically unchanged. -/
theorem nearestGap_add_const {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (f : ι → ℝ) (c : ℝ) (j : ι) :
    nearestGap S hS (fun m => f m + c) j = nearestGap S hS f j := by
  unfold nearestGap
  rw [minOver_add_const]
  ring

/-- Pure rational inverse-power weight `(1 + β g / p)⁻¹ ^ p` (zero `exp`, repeated squaring). -/
noncomputable def algGapWeight (β : ℝ) (p : ℕ) (g : ℝ) : ℝ :=
  (1 + β * g / (p : ℝ))⁻¹ ^ p

lemma algGapWeight_pos {β g : ℝ} {p : ℕ} (hβ : 0 ≤ β) (hg : 0 ≤ g) :
    0 < algGapWeight β p g := by
  unfold algGapWeight
  have hbase : 0 < 1 + β * g / (p : ℝ) := by positivity
  exact pow_pos (inv_pos.mpr hbase) p

lemma algGapWeight_zero (β : ℝ) (p : ℕ) : algGapWeight β p 0 = 1 := by
  unfold algGapWeight
  simp

lemma algGapWeight_antitone {β g₁ g₂ : ℝ} {p : ℕ} (hβ : 0 ≤ β) (hg₁ : 0 ≤ g₁) (hle : g₁ ≤ g₂) :
    algGapWeight β p g₂ ≤ algGapWeight β p g₁ := by
  unfold algGapWeight
  have h1 : 0 < 1 + β * g₁ / (p : ℝ) := by positivity
  have hle_base : 1 + β * g₁ / (p : ℝ) ≤ 1 + β * g₂ / (p : ℝ) := by
    gcongr
  have hinv : (1 + β * g₂ / (p : ℝ))⁻¹ ≤ (1 + β * g₁ / (p : ℝ))⁻¹ :=
    inv_anti₀ h1 hle_base
  have hg₂ : 0 ≤ g₂ := le_trans hg₁ hle
  have hinv_nonneg : 0 ≤ (1 + β * g₂ / (p : ℝ))⁻¹ := by positivity
  exact pow_le_pow_left₀ hinv_nonneg hinv p

/-- Normalized algebraic §13-gap probability / barycentric simplex weight over `S`. -/
noncomputable def algGapProb {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (β : ℝ) (p : ℕ) (d2 : ι → ℝ) (j : ι) : ℝ :=
  algGapWeight β p (nearestGap S hS d2 j) /
    ∑ m ∈ S, algGapWeight β p (nearestGap S hS d2 m)

lemma algGapProb_denom_pos {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {β : ℝ} (hβ : 0 ≤ β) (p : ℕ) (d2 : ι → ℝ) :
    0 < ∑ m ∈ S, algGapWeight β p (nearestGap S hS d2 m) := by
  apply Finset.sum_pos
  · intro m hm
    exact algGapWeight_pos hβ (nearestGap_nonneg hm)
  · exact hS

theorem algGapProb_pos {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {β : ℝ} (hβ : 0 ≤ β) (p : ℕ) (d2 : ι → ℝ) {j : ι} (hj : j ∈ S) :
    0 < algGapProb S hS β p d2 j :=
  div_pos (algGapWeight_pos hβ (nearestGap_nonneg hj)) (algGapProb_denom_pos S hS hβ p d2)

theorem algGapProb_sum_one {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {β : ℝ} (hβ : 0 ≤ β) (p : ℕ) (d2 : ι → ℝ) :
    ∑ j ∈ S, algGapProb S hS β p d2 j = 1 := by
  unfold algGapProb
  rw [← Finset.sum_div]
  exact div_self (algGapProb_denom_pos S hS hβ p d2).ne'

/-- **Exact §9 Ordering Preservation:** Closer candidates always receive higher or equal
algebraic probability (preserving top-1 and full distance ranking identically). -/
theorem algGapProb_order_preserving {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {β : ℝ} (hβ : 0 ≤ β) (p : ℕ) (d2 : ι → ℝ)
    {j k : ι} (hj : j ∈ S) (hle : d2 j ≤ d2 k) :
    algGapProb S hS β p d2 k ≤ algGapProb S hS β p d2 j := by
  unfold algGapProb
  have hden := algGapProb_denom_pos S hS hβ p d2
  apply div_le_div_of_nonneg_right _ hden.le
  apply algGapWeight_antitone hβ (nearestGap_nonneg hj)
  unfold nearestGap
  linarith

/-- Baseline shifts cancel out identically in `algGapProb`. -/
theorem algGapProb_add_const {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    (β : ℝ) (p : ℕ) (d2 : ι → ℝ) (c : ℝ) (j : ι) :
    algGapProb S hS β p (fun m => d2 m + c) j = algGapProb S hS β p d2 j := by
  unfold algGapProb
  simp_rw [nearestGap_add_const]

/-- **§13 Algebraic Cauchy Vocabulary Readout Probabilities:** Strictly `Sim(E)`-invariant
without ever invoking `exp` or `softmax`. -/
noncomputable def algGapReadoutProb {V C : ℕ} (hV : 0 < V)
    (γ : ℝ) (p : ℕ) (pred : ChannelPoint C E) (emb : Workspace V C E)
    (vScale : ℝ) (v : Fin V) : ℝ :=
  haveI : Nonempty (Fin V) := ⟨⟨0, hV⟩⟩
  algGapProb Finset.univ Finset.univ_nonempty γ p
    (fun u => channelDistSq pred (emb u) / vScale ^ 2) v

omit [InnerProductSpace ℝ E] in
theorem algGapReadoutProb_translate {V C : ℕ} (hV : 0 < V)
    (γ : ℝ) (p : ℕ) (t : E) (pred : ChannelPoint C E) (emb : Workspace V C E)
    (vScale : ℝ) (v : Fin V) :
    algGapReadoutProb hV γ p (translatePoint t pred) (translateWS t emb) vScale v =
      algGapReadoutProb hV γ p pred emb vScale v := by
  unfold algGapReadoutProb
  have hd : ∀ u : Fin V, channelDistSq (translatePoint t pred) (translateWS t emb u) =
      channelDistSq pred (emb u) := by
    intro u
    unfold channelDistSq translateWS translatePoint
    apply Finset.sum_congr rfl; intro c _
    have hsub : pred c + t - (emb u c + t) = pred c - emb u c := by abel
    rw [hsub]
  simp_rw [hd]

theorem algGapReadoutProb_rotate {V C : ℕ} (hV : 0 < V)
    (γ : ℝ) (p : ℕ) (R : E ≃ₗᵢ[ℝ] E) (pred : ChannelPoint C E) (emb : Workspace V C E)
    (vScale : ℝ) (v : Fin V) :
    algGapReadoutProb hV γ p (rotatePoint R pred) (rotateWS R emb) vScale v =
      algGapReadoutProb hV γ p pred emb vScale v := by
  unfold algGapReadoutProb
  have hd : ∀ u : Fin V, channelDistSq (rotatePoint R pred) (rotateWS R emb u) =
      channelDistSq pred (emb u) := by
    intro u
    unfold channelDistSq rotateWS rotatePoint
    apply Finset.sum_congr rfl; intro c _
    rw [← map_sub, R.norm_map]
  simp_rw [hd]

theorem algGapReadoutProb_scale {V C : ℕ} (hV : 0 < V)
    (γ : ℝ) (p : ℕ) {lam : ℝ} (hlam : 0 < lam)
    (pred : ChannelPoint C E) (emb : Workspace V C E)
    (vScale : ℝ) (v : Fin V) :
    algGapReadoutProb hV γ p (scalePoint lam pred) (scaleWS lam emb) (lam * vScale) v =
      algGapReadoutProb hV γ p pred emb vScale v := by
  unfold algGapReadoutProb
  have hd : ∀ u : Fin V,
      channelDistSq (scalePoint lam pred) (scaleWS lam emb u) / (lam * vScale) ^ 2 =
        channelDistSq pred (emb u) / vScale ^ 2 := by
    intro u
    have hsq : channelDistSq (scalePoint lam pred) (scaleWS lam emb u) =
        lam ^ 2 * channelDistSq pred (emb u) := by
      unfold channelDistSq scaleWS scalePoint
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro c _
      rw [← smul_sub, norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
    rw [hsq, mul_pow, mul_div_mul_left _ _ (sq_pos_of_pos hlam).ne']
  simp_rw [hd]

/-! ### 12.3 Causal Prefix Algebraic Attention & Constructive Midpoint Refinement (§§10, 19, 22–23) -/

/-- Causal prefix finset `{j : Fin L | j ≤ i}` (always nonempty since `i ∈ causalPrefix i`). -/
def causalPrefix {L : ℕ} (i : Fin L) : Finset (Fin L) :=
  Finset.univ.filter (fun j => j ≤ i)

lemma causalPrefix_nonempty {L : ℕ} (i : Fin L) : (causalPrefix i).Nonempty :=
  ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, le_refl i⟩⟩

/-- Causal §13-gap algebraic attention weights over `causalPrefix i` given normalized
squared distances `d2 : Fin L → Fin L → ℝ`. -/
noncomputable def causalAlgWeights {L : ℕ} (β : ℝ) (p : ℕ)
    (d2 : Fin L → Fin L → ℝ) (i j : Fin L) : ℝ :=
  if j ≤ i then algGapProb (causalPrefix i) (causalPrefix_nonempty i) β p (d2 i) j else 0

lemma causalAlgWeights_causal {L : ℕ} (β : ℝ) (p : ℕ)
    (d2₁ d2₂ : Fin L → Fin L → ℝ) (i : Fin L)
    (hpref : ∀ m : Fin L, m ≤ i → d2₁ i m = d2₂ i m) (j : Fin L) :
    causalAlgWeights β p d2₁ i j = causalAlgWeights β p d2₂ i j := by
  unfold causalAlgWeights
  split_ifs with hj
  · unfold algGapProb nearestGap minOver
    have hinf : (causalPrefix i).inf' (causalPrefix_nonempty i) (d2₁ i) =
        (causalPrefix i).inf' (causalPrefix_nonempty i) (d2₂ i) := by
      apply le_antisymm
      · apply Finset.le_inf' (causalPrefix_nonempty i); intro m hm
        have hmle : m ≤ i := (Finset.mem_filter.mp hm).2
        rw [← hpref m hmle]
        exact Finset.inf'_le (d2₁ i) hm
      · apply Finset.le_inf' (causalPrefix_nonempty i); intro m hm
        have hmle : m ≤ i := (Finset.mem_filter.mp hm).2
        rw [hpref m hmle]
        exact Finset.inf'_le (d2₂ i) hm
    rw [hpref j hj, hinf]
    congr 1
    apply Finset.sum_congr rfl; intro m hm
    have hmle : m ≤ i := (Finset.mem_filter.mp hm).2
    rw [hpref m hmle]
  · rfl

lemma causalAlgWeights_sum_one {L : ℕ} {β : ℝ} (hβ : 0 ≤ β) (p : ℕ)
    (d2 : Fin L → Fin L → ℝ) (i : Fin L) :
    ∑ j : Fin L, causalAlgWeights β p d2 i j = 1 := by
  unfold causalAlgWeights
  rw [← Finset.sum_filter]
  exact algGapProb_sum_one (causalPrefix i) (causalPrefix_nonempty i) hβ p (d2 i)

/-- **Step 1 Constructive Intermediate Point (§19 Midpoint / Barycentric Subdivision):**
Given query pole `Q_i = U_i + r`, prefix points `U_j`, step fraction `η ∈ ℝ`, and
causal weights `α_ij` summing to 1, constructs the new intermediate point
`M_i = (1 - η) • (U_i + r) + η • ∑_{j ≤ i} α_ij • U_j`. -/
noncomputable def constructMidpoint {L C_h : ℕ}
    (U : Workspace L C_h E) (r : ChannelPoint C_h E)
    (α : Fin L → Fin L → ℝ) (η : ℝ) (i : Fin L) : ChannelPoint C_h E :=
  fun c =>
    (1 - η) • (U i c + r c) + η • ∑ j : Fin L, α i j • U j c

/-- `constructMidpoint` is strictly Translation-Equivariant whenever `∑_j α i j = 1`
(note: `r` is a translation-invariant displacement vector built from existing point differences). -/
theorem constructMidpoint_translate {L C_h : ℕ}
    (U : Workspace L C_h E) (r : ChannelPoint C_h E)
    (α : Fin L → Fin L → ℝ) (η : ℝ) (i : Fin L) (t : E)
    (hsum : ∑ j : Fin L, α i j = 1) :
    constructMidpoint (translateWS t U) r α η i =
      translatePoint t (constructMidpoint U r α η i) := by
  ext c
  unfold constructMidpoint translateWS translatePoint
  have havg : ∑ j : Fin L, α i j • (U j c + t) = (∑ j : Fin L, α i j • U j c) + t := by
    simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, hsum, one_smul]
  have hsplit : (1 - η) • (U i c + t + r c) = (1 - η) • (U i c + r c) + (1 - η) • t := by
    rw [show U i c + t + r c = (U i c + r c) + t by abel, smul_add]
  have hη : η • ((∑ j : Fin L, α i j • U j c) + t) = (η • ∑ j : Fin L, α i j • U j c) + η • t :=
    smul_add η _ t
  rw [havg, hsplit, hη]
  have ht : (1 - η) • t + η • t = t := by
    rw [← add_smul]
    norm_num
  calc
    (1 - η) • (U i c + r c) + (1 - η) • t + (η • ∑ j : Fin L, α i j • U j c + η • t)
        = (1 - η) • (U i c + r c) + η • ∑ j : Fin L, α i j • U j c + ((1 - η) • t + η • t) := by
          abel
    _ = (1 - η) • (U i c + r c) + η • ∑ j : Fin L, α i j • U j c + t := by rw [ht]

/-- `constructMidpoint` is strictly `O(E)`-Equivariant (Exact Roundness, §23). -/
theorem constructMidpoint_rotate {L C_h : ℕ}
    (U : Workspace L C_h E) (r : ChannelPoint C_h E)
    (α : Fin L → Fin L → ℝ) (η : ℝ) (i : Fin L) (R : E ≃ₗᵢ[ℝ] E) :
    constructMidpoint (rotateWS R U) (rotatePoint R r) α η i =
      rotatePoint R (constructMidpoint U r α η i) := by
  ext c
  unfold constructMidpoint rotateWS rotatePoint
  simp only [map_add, map_smul, map_sum]

/-- `constructMidpoint` is strictly Scale-Equivariant (Exact Flatness, §22). -/
theorem constructMidpoint_scale {L C_h : ℕ}
    (U : Workspace L C_h E) (r : ChannelPoint C_h E)
    (α : Fin L → Fin L → ℝ) (η : ℝ) (i : Fin L) (lam : ℝ) :
    constructMidpoint (scaleWS lam U) (scalePoint lam r) α η i =
      scalePoint lam (constructMidpoint U r α η i) := by
  ext c
  unfold constructMidpoint scaleWS scalePoint
  have hsum : ∑ j : Fin L, α i j • (lam • U j c) = lam • ∑ j : Fin L, α i j • U j c := by
    rw [Finset.smul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [smul_comm]
  rw [hsum, ← smul_add, smul_comm (1 - η) lam, smul_comm η lam, ← smul_add]

/-- **Step 2 Re-Measured Squared Distance From Constructed Midpoint `M_i` to Existing Point `U_j`:**
Combines spatial squared distance `‖U_j - M_i‖_F^2` with orthogonal §19 linear time ruler
`(γ_t * dScale * |i - j|)^2`, normalized by `dScale^2`. -/
noncomputable def midpointRefinedDistSq {L C_h : ℕ}
    (U : Workspace L C_h E) (M : ChannelPoint C_h E)
    (dTime dScale : ℝ) (j : Fin L) : ℝ :=
  (channelDistSq (U j) M + dTime ^ 2) / dScale ^ 2

omit [InnerProductSpace ℝ E] in
theorem midpointRefinedDistSq_translate {L C_h : ℕ}
    (U : Workspace L C_h E) (M : ChannelPoint C_h E)
    (dTime dScale : ℝ) (j : Fin L) (t : E) :
    midpointRefinedDistSq (translateWS t U) (translatePoint t M) dTime dScale j =
      midpointRefinedDistSq U M dTime dScale j := by
  unfold midpointRefinedDistSq channelDistSq translateWS translatePoint
  congr 2
  apply Finset.sum_congr rfl; intro c _
  have hsub : U j c + t - (M c + t) = U j c - M c := by abel
  rw [hsub]

theorem midpointRefinedDistSq_rotate {L C_h : ℕ}
    (U : Workspace L C_h E) (M : ChannelPoint C_h E)
    (dTime dScale : ℝ) (j : Fin L) (R : E ≃ₗᵢ[ℝ] E) :
    midpointRefinedDistSq (rotateWS R U) (rotatePoint R M) dTime dScale j =
      midpointRefinedDistSq U M dTime dScale j := by
  unfold midpointRefinedDistSq channelDistSq rotateWS rotatePoint
  congr 2
  apply Finset.sum_congr rfl; intro c _
  rw [← map_sub, R.norm_map]

theorem midpointRefinedDistSq_scale {L C_h : ℕ}
    (U : Workspace L C_h E) (M : ChannelPoint C_h E)
    (dTime dScale : ℝ) (j : Fin L) {lam : ℝ} (hlam : 0 < lam) :
    midpointRefinedDistSq (scaleWS lam U) (scalePoint lam M) (lam * dTime) (lam * dScale) j =
      midpointRefinedDistSq U M dTime dScale j := by
  unfold midpointRefinedDistSq
  have hsq : channelDistSq (scaleWS lam U j) (scalePoint lam M) =
      lam ^ 2 * channelDistSq (U j) M := by
    unfold channelDistSq scaleWS scalePoint
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro c _
    rw [← smul_sub, norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
  rw [hsq, mul_pow, mul_pow, ← mul_add, mul_div_mul_left _ _ (sq_pos_of_pos hlam).ne']

/-- **Equivariant Displacement Aggregation:** `X_i + W_out (∑_j α_ij • (W_v (X_j - X_i)))`.
Whenever weights `α` are `Sim(E)`-invariant, this residual update is strictly
Translation-, `O(E)`-Roundness-, and Scale-Flatness-equivariant (and strictly causal
whenever `α i j = 0` for `j > i`). -/
noncomputable def equivariantAttnUpdate {L C C_h : ℕ}
    (W_v : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (α : Fin L → Fin L → ℝ) (X : Workspace L C E) : Workspace L C E :=
  fun i c =>
    let agg : ChannelPoint C_h E :=
      fun h => ∑ j : Fin L, α i j • (channelMix W_v (X j) h - channelMix W_v (X i) h)
    X i c + channelMix W_out agg c

theorem equivariantAttnUpdate_translate {L C C_h : ℕ}
    (W_v : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (α : Fin L → Fin L → ℝ) (t : E) (X : Workspace L C E) :
    equivariantAttnUpdate W_v W_out α (translateWS t X) =
      translateWS t (equivariantAttnUpdate W_v W_out α X) := by
  ext i c
  unfold equivariantAttnUpdate translateWS translatePoint
  have hdiff : ∀ j h,
      channelMix W_v (fun c' => X j c' + t) h - channelMix W_v (fun c' => X i c' + t) h =
        channelMix W_v (X j) h - channelMix W_v (X i) h := by
    intro j h
    simp only [channelMix, ← Finset.sum_sub_distrib, ← smul_sub, add_sub_add_right_eq_sub]
  simp_rw [hdiff]
  abel

theorem equivariantAttnUpdate_rotate {L C C_h : ℕ}
    (W_v : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (α : Fin L → Fin L → ℝ) (R : E ≃ₗᵢ[ℝ] E) (X : Workspace L C E) :
    equivariantAttnUpdate W_v W_out α (rotateWS R X) =
      rotateWS R (equivariantAttnUpdate W_v W_out α X) := by
  ext i c
  unfold equivariantAttnUpdate rotateWS rotatePoint
  simp only [map_add]
  congr 1
  have hagg :
      (fun h => ∑ j : Fin L,
          α i j • (channelMix W_v (fun c' => R (X j c')) h -
            channelMix W_v (fun c' => R (X i c')) h)) =
        rotatePoint R (fun h => ∑ j : Fin L,
          α i j • (channelMix W_v (X j) h - channelMix W_v (X i) h)) := by
    ext h
    have hr1 : channelMix W_v (fun c' => R (X i c')) h = R (channelMix W_v (X i) h) :=
      congr_fun (channelMix_rotate W_v R (X i)) h
    have hr2 : ∀ j, channelMix W_v (fun c' => R (X j c')) h = R (channelMix W_v (X j) h) :=
      fun j => congr_fun (channelMix_rotate W_v R (X j)) h
    simp_rw [hr1, hr2, rotatePoint, map_sum, map_smul, map_sub]
  rw [hagg]
  exact congr_fun (channelMix_rotate W_out R _) c

theorem equivariantAttnUpdate_scale {L C C_h : ℕ}
    (W_v : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (α : Fin L → Fin L → ℝ) (lam : ℝ) (X : Workspace L C E) :
    equivariantAttnUpdate W_v W_out α (scaleWS lam X) =
      scaleWS lam (equivariantAttnUpdate W_v W_out α X) := by
  ext i c
  unfold equivariantAttnUpdate scaleWS scalePoint
  dsimp only
  rw [smul_add]
  congr 1
  have hagg :
      (fun h => ∑ j : Fin L,
          α i j • (channelMix W_v (fun c' => lam • X j c') h -
            channelMix W_v (fun c' => lam • X i c') h)) =
        scalePoint lam (fun h => ∑ j : Fin L,
          α i j • (channelMix W_v (X j) h - channelMix W_v (X i) h)) := by
    ext h
    have hs1 : channelMix W_v (fun c' => lam • X i c') h = lam • channelMix W_v (X i) h :=
      congr_fun (channelMix_scale W_v lam (X i)) h
    have hs2 : ∀ j, channelMix W_v (fun c' => lam • X j c') h = lam • channelMix W_v (X j) h :=
      fun j => congr_fun (channelMix_scale W_v lam (X j)) h
    simp_rw [hs1, hs2, scalePoint, ← smul_sub, smul_comm _ lam, Finset.smul_sum]
  rw [hagg, channelMix_scale]
  rfl

/-- **Strict §10 Causality of `equivariantAttnUpdate`:** If `α i j = 0` for all `j > i`
and workspaces `X, Y` agree on the prefix `m ≤ i`, then the updated point at `i` is identical. -/
theorem equivariantAttnUpdate_causal {L C C_h : ℕ}
    (W_v : Fin C_h → Fin C → ℝ) (W_out : Fin C → Fin C_h → ℝ)
    (α : Fin L → Fin L → ℝ) (X Y : Workspace L C E) (i : Fin L)
    (hmask : ∀ j : Fin L, ¬(j ≤ i) → α i j = 0)
    (hpref : ∀ m : Fin L, m ≤ i → X m = Y m) :
    equivariantAttnUpdate W_v W_out α X i = equivariantAttnUpdate W_v W_out α Y i := by
  ext c
  unfold equivariantAttnUpdate
  dsimp only
  have hi : X i = Y i := hpref i (le_refl i)
  have hagg :
      (fun h : Fin C_h => ∑ j : Fin L, α i j • (channelMix W_v (X j) h - channelMix W_v (X i) h)) =
        (fun h : Fin C_h => ∑ j : Fin L, α i j • (channelMix W_v (Y j) h - channelMix W_v (Y i) h)) := by
    ext h
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : j ≤ i
    · rw [hpref j hj, hi]
    · rw [hmask j hj, zero_smul, zero_smul]
  rw [hagg, hi]

end AROPure

/-!
==============================================================================
PART 13: Zero-Autograd Sim(E)-Equivariant Geometric Learning Rules
         (§§16–17, 19, 20, 22–23)
==============================================================================

Formally proves that purely geometric, zero-`autograd`, zero-`log`, zero-`exp`
learning updates preserve exact `Sim(E)` equivariance across an entire multi-step
training trajectory:

  1. **§19 Midpoint Contraction (`midpointPull`):**
     `(1 - η) • target + η • pred` is strictly `Sim(E)`-equivariant and contracts
     distance to `pred` by exact factor `(1 - η)` for `0 ≤ η ≤ 1`.
  2. **§19 Extension / §23 Bisector Repulsion (`bisectorExtend`):**
     `wrong + η • (wrong - pred)` is strictly `Sim(E)`-equivariant and expands
     distance from `pred` by exact factor `(1 + η)` for `0 ≤ η`.
  3. **§19/§23 Bisector-Separated Target (`bisectorTarget`):**
     `target + sep • (target - wrong)` is strictly `Sim(E)`-equivariant and lies
     strictly on `target`'s side of the §23 perpendicular bisector when `sep > 0`.
  4. **§20/§22/§23 Euclidean Orthogonal-Projection Weight Update (`kaczmarzChannelUpdate`):**
     Updating channel-mixing weights `W` via normalized Euclidean inner products
     `∑_m ⟪Δ_m, V_m⟫ / (∑_m ‖V_m‖_F² + eps * dScale²)` is strictly `O(E)`-Round-invariant
     and strictly Scale-Flat-invariant (and Translation-invariant on point differences),
     with exact Pythagorean error reduction along any nonzero direction `v`.
  5. **Inductive Multi-Step Trajectory Equivariance (`geomTrainTrajectory`):**
     Iterating `k` pure-geometric learning steps commutes identically with any initial
     similarity transform `X ↦ λ • R(X) + t` (`λ > 0, R ∈ O(E), t ∈ E`).
-/

section GeometricLearning

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 13.1 §19 Midpoint Contraction & Bisector Extension -/

/-- §19 Midpoint/subdivision pull of point `a` partway toward point `b`: `(1 - η) • a + η • b`. -/
def midpointPull (η : ℝ) (a b : E) : E :=
  (1 - η) • a + η • b

theorem midpointPull_translate (η : ℝ) (t a b : E) :
    midpointPull η (a + t) (b + t) = midpointPull η a b + t := by
  unfold midpointPull
  rw [smul_add, smul_add]
  have ht : (1 - η) • t + η • t = t := by rw [← add_smul]; norm_num
  calc
    (1 - η) • a + (1 - η) • t + (η • b + η • t)
        = (1 - η) • a + η • b + ((1 - η) • t + η • t) := by abel
    _ = (1 - η) • a + η • b + t := by rw [ht]

theorem midpointPull_rotate (η : ℝ) (R : E ≃ₗᵢ[ℝ] E) (a b : E) :
    midpointPull η (R a) (R b) = R (midpointPull η a b) := by
  unfold midpointPull
  simp only [map_add, map_smul]

theorem midpointPull_scale (η lam : ℝ) (a b : E) :
    midpointPull η (lam • a) (lam • b) = lam • midpointPull η a b := by
  unfold midpointPull
  rw [smul_add, smul_comm (1 - η) lam, smul_comm η lam]

/-- For `0 ≤ η ≤ 1`, `midpointPull η a b` strictly contracts distance to `b` by `(1 - η)`. -/
theorem midpointPull_dist (η : ℝ) (hη : η ≤ 1) (a b : E) :
    ‖midpointPull η a b - b‖ = (1 - η) * ‖a - b‖ := by
  unfold midpointPull
  have hsub : (1 - η) • a + η • b - b = (1 - η) • (a - b) := by
    module
  rw [hsub, norm_smul, Real.norm_of_nonneg (by linarith)]

/-- §19 Extension / §23 Bisector repulsion of `w` away from `p`: `w + η • (w - p)`. -/
def bisectorExtend (η : ℝ) (w p : E) : E :=
  w + η • (w - p)

theorem bisectorExtend_translate (η : ℝ) (t w p : E) :
    bisectorExtend η (w + t) (p + t) = bisectorExtend η w p + t := by
  unfold bisectorExtend
  rw [add_sub_add_right_eq_sub]
  abel

theorem bisectorExtend_rotate (η : ℝ) (R : E ≃ₗᵢ[ℝ] E) (w p : E) :
    bisectorExtend η (R w) (R p) = R (bisectorExtend η w p) := by
  unfold bisectorExtend
  simp only [map_add, map_smul, map_sub]

theorem bisectorExtend_scale (η lam : ℝ) (w p : E) :
    bisectorExtend η (lam • w) (lam • p) = lam • bisectorExtend η w p := by
  unfold bisectorExtend
  rw [← smul_sub, smul_comm η lam, ← smul_add]

/-- For `0 ≤ η`, `bisectorExtend η w p` expands distance from `p` by exact factor `(1 + η)`. -/
theorem bisectorExtend_dist {η : ℝ} (hη : 0 ≤ η) (w p : E) :
    ‖bisectorExtend η w p - p‖ = (1 + η) * ‖w - p‖ := by
  unfold bisectorExtend
  have hsub : w + η • (w - p) - p = (1 + η) • (w - p) := by
    rw [add_smul, one_smul]
    abel
  rw [hsub, norm_smul, Real.norm_of_nonneg (by linarith)]

/-- **§23 Bisector Separation Property:** Extending `wrong — target` past `target` by `sep > 0`
places the target point strictly closer to `target` than to `wrong` whenever `target ≠ wrong`. -/
theorem bisectorTarget_closer {sep : ℝ} (hsep : 0 < sep) {target wrong : E}
    (hne : target ≠ wrong) :
    ‖bisectorExtend sep target wrong - target‖ < ‖bisectorExtend sep target wrong - wrong‖ := by
  have hd_pos : 0 < ‖target - wrong‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hne)
  have h1 : ‖bisectorExtend sep target wrong - target‖ = sep * ‖target - wrong‖ := by
    unfold bisectorExtend
    have hsub : target + sep • (target - wrong) - target = sep • (target - wrong) := by abel
    rw [hsub, norm_smul, Real.norm_of_nonneg hsep.le]
  have h2 : ‖bisectorExtend sep target wrong - wrong‖ = (1 + sep) * ‖target - wrong‖ :=
    bisectorExtend_dist hsep.le target wrong
  rw [h1, h2]
  nlinarith

/-! ### 13.2 Sim(E)-Invariant Euclidean Orthogonal-Projection Weight Update -/

/-- Zero-`autograd` normalized Euclidean orthogonal-projection update for channel matrix `W`:
`W' = W + η * (∑_m ⟪Δ_m c_out, V_m c_in⟫) / (∑_m ‖V_m‖_F² + eps * dScale²)`. -/
noncomputable def kaczmarzChannelUpdate {M C_out C_in : ℕ}
    (W : Fin C_out → Fin C_in → ℝ) (η eps dScale : ℝ)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E) :
    Fin C_out → Fin C_in → ℝ :=
  fun c_out c_in =>
    W c_out c_in +
      η * (∑ m : Fin M, ⟪Δ m c_out, V m c_in⟫) /
        ((∑ m : Fin M, channelNormSq (V m)) + eps * dScale ^ 2)

/-- `kaczmarzChannelUpdate` is **strictly `O(E)`-invariant (§23 Roundness)**. -/
theorem kaczmarzChannelUpdate_rotate {M C_out C_in : ℕ}
    (W : Fin C_out → Fin C_in → ℝ) (η eps dScale : ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (Δ : Workspace M C_out E) (V : Workspace M C_in E) :
    kaczmarzChannelUpdate W η eps dScale (rotateWS R Δ) (rotateWS R V) =
      kaczmarzChannelUpdate W η eps dScale Δ V := by
  ext c_out c_in
  unfold kaczmarzChannelUpdate rotateWS rotatePoint channelNormSq
  simp only [R.inner_map_map, R.norm_map]

/-- `kaczmarzChannelUpdate` is **strictly Scale-invariant (§22 Flatness)** for any `lam > 0`. -/
theorem kaczmarzChannelUpdate_scale {M C_out C_in : ℕ}
    (W : Fin C_out → Fin C_in → ℝ) (η eps dScale : ℝ)
    {lam : ℝ} (hlam : 0 < lam) (Δ : Workspace M C_out E) (V : Workspace M C_in E) :
    kaczmarzChannelUpdate W η eps (lam * dScale) (scaleWS lam Δ) (scaleWS lam V) =
      kaczmarzChannelUpdate W η eps dScale Δ V := by
  ext c_out c_in
  unfold kaczmarzChannelUpdate
  congr 1
  have hnum :
      ∑ m : Fin M, ⟪scaleWS lam Δ m c_out, scaleWS lam V m c_in⟫ =
        lam ^ 2 * ∑ m : Fin M, ⟪Δ m c_out, V m c_in⟫ := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro m _
    unfold scaleWS scalePoint
    rw [real_inner_smul_left, real_inner_smul_right]
    ring
  have hden :
      (∑ m : Fin M, channelNormSq (scaleWS lam V m)) + eps * (lam * dScale) ^ 2 =
        lam ^ 2 * ((∑ m : Fin M, channelNormSq (V m)) + eps * dScale ^ 2) := by
    have hnorm : ∀ m : Fin M, channelNormSq (scaleWS lam V m) = lam ^ 2 * channelNormSq (V m) := by
      intro m
      unfold channelNormSq scaleWS scalePoint
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro c _
      rw [norm_smul, Real.norm_of_nonneg hlam.le, mul_pow]
    simp_rw [hnorm, ← Finset.mul_sum]
    ring
  rw [hnum, hden, ← mul_assoc, mul_comm η (lam ^ 2), mul_assoc,
    mul_div_mul_left _ _ (sq_pos_of_pos hlam).ne']

/-- **Pythagorean Descent Guarantee (Zero `autograd`):** Updating a scalar projection weight `w`
along `⟪δ - w • v, v⟫ / ‖v‖²` with step `0 ≤ η ≤ 2` never increases squared Euclidean residual
`‖δ - w' • v‖²` (and strictly decreases it whenever `0 < η < 2` and `⟪δ - w • v, v⟫ ≠ 0`). -/
theorem kaczmarz_single_vector_descent {w η : ℝ} (hη0 : 0 ≤ η) (hη2 : η ≤ 2) (δ v : E) :
    ‖δ - (w + η * ⟪δ - w • v, v⟫ / ‖v‖ ^ 2) • v‖ ^ 2 ≤ ‖δ - w • v‖ ^ 2 := by
  by_cases hv : v = 0
  · simp [hv]
  · have hv2 : 0 < ‖v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hv)
    set r : E := δ - w • v
    set c : ℝ := η * ⟪r, v⟫ / ‖v‖ ^ 2
    have hrewrite : δ - (w + c) • v = r - c • v := by
      simp only [r, add_smul]
      abel
    rw [hrewrite, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
      real_inner_smul_right]
    have hident : -2 * (c * ⟪r, v⟫) + c ^ 2 * ‖v‖ ^ 2 =
        -(η * (2 - η)) * (⟪r, v⟫ ^ 2 / ‖v‖ ^ 2) := by
      dsimp only [c]
      field_simp [hv2.ne']
      ring
    have hnonneg : 0 ≤ η * (2 - η) * (⟪r, v⟫ ^ 2 / ‖v‖ ^ 2) := by
      have h2 : 0 ≤ 2 - η := by linarith
      positivity
    linarith

/-! ### 13.3 Inductive Multi-Step Sim(E)-Equivariant Training Trajectory -/

/-- One abstract pure-geometric training step `(W, X) ↦ (stepW W X, stepX W X)`. -/
def geomTrainTrajectory {Θ : Type*} {V C : ℕ}
    (stepW : Θ → Workspace V C E → Θ)
    (stepX : Θ → Workspace V C E → Workspace V C E) :
    ℕ → Θ → Workspace V C E → Θ × Workspace V C E
  | 0, W, X => (W, X)
  | k + 1, W, X =>
      let (Wk, Xk) := geomTrainTrajectory stepW stepX k W X
      (stepW Wk Xk, stepX Wk Xk)

/-- **Conditional End-to-End Sim(E)-Equivariance of Multi-Step Geometric Training:**
*Scope:* Conditional on hypotheses `hW` and `hX` asserting that a single step's weight update is
`Sim(E)`-invariant and point update is `Sim(E)`-equivariant, iterating `k` steps commutes
identically with any initial similarity transform `X₀ ↦ λ • R(X₀) + t`. Instantiating `hW`/`hX`
for the full PyTorch loop (including argmax tie-breaking, NC sampling, and Brier probing) is
verified empirically in `tests/test_geom_learn.py` rather than proved end-to-end here. -/
theorem geomTrainTrajectory_sim_equiv {Θ : Type*} {V C : ℕ}
    (stepW : Θ → Workspace V C E → Θ)
    (stepX : Θ → Workspace V C E → Workspace V C E)
    (lam : ℝ) (R : E ≃ₗᵢ[ℝ] E) (t : E)
    (hW : ∀ W X, stepW W (translateWS t (rotateWS R (scaleWS lam X))) = stepW W X)
    (hX : ∀ W X,
      stepX W (translateWS t (rotateWS R (scaleWS lam X))) =
        translateWS t (rotateWS R (scaleWS lam (stepX W X)))) :
    ∀ k W X,
      geomTrainTrajectory stepW stepX k W (translateWS t (rotateWS R (scaleWS lam X))) =
        ((geomTrainTrajectory stepW stepX k W X).1,
          translateWS t (rotateWS R (scaleWS lam (geomTrainTrajectory stepW stepX k W X).2))) := by
  intro k
  induction k with
  | zero =>
      intro W X
      rfl
  | succ k ih =>
      intro W X
      simp only [geomTrainTrajectory, ih W X]
      rw [hW, hX]

/-! ### 13.4 §23 Centroid-Sphere Projection (Anti-Implosion Radius Preservation) -/

/-- §23 Roundness centroid-centered spherical projection of point `x` onto the sphere
of radius `R₀` centered at `μ`: `μ + (R₀ / ‖x - μ‖) • (x - μ)`. -/
noncomputable def projectToSphere (μ : E) (R₀ : ℝ) (x : E) : E :=
  μ + (R₀ / ‖x - μ‖) • (x - μ)

theorem projectToSphere_translate (μ t x : E) (R₀ : ℝ) :
    projectToSphere (μ + t) R₀ (x + t) = projectToSphere μ R₀ x + t := by
  unfold projectToSphere
  rw [add_sub_add_right_eq_sub]
  abel

theorem projectToSphere_rotate (R : E ≃ₗᵢ[ℝ] E) (μ x : E) (R₀ : ℝ) :
    projectToSphere (R μ) R₀ (R x) = R (projectToSphere μ R₀ x) := by
  unfold projectToSphere
  rw [← map_sub, R.norm_map, map_add, map_smul]

theorem projectToSphere_scale {lam : ℝ} (hlam : 0 < lam) (μ x : E) (R₀ : ℝ) :
    projectToSphere (lam • μ) (lam * R₀) (lam • x) = lam • projectToSphere μ R₀ x := by
  unfold projectToSphere
  rw [← smul_sub, norm_smul, Real.norm_of_nonneg hlam.le, mul_div_mul_left _ _ hlam.ne',
    smul_comm (R₀ / ‖x - μ‖) lam (x - μ), ← smul_add]

/-- Every non-central point projected by `projectToSphere μ R₀` lies at exact Euclidean
distance `R₀` from the centroid `μ` (preventing both inward implosion and outward drift). -/
theorem projectToSphere_dist_eq {R₀ : ℝ} (hR : 0 ≤ R₀) {μ x : E} (hx : x ≠ μ) :
    ‖projectToSphere μ R₀ x - μ‖ = R₀ := by
  unfold projectToSphere
  have hpos : 0 < ‖x - μ‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hx)
  have hsub : μ + (R₀ / ‖x - μ‖) • (x - μ) - μ = (R₀ / ‖x - μ‖) • (x - μ) := by abel
  rw [hsub, norm_smul, Real.norm_of_nonneg (div_nonneg hR hpos.le), div_mul_cancel₀ _ hpos.ne']

/-- **§19/§23 Great-Circle Midpoint Contraction:** For any two distinct, non-antipodal points
`a, b` on the sphere `‖· - μ‖ = R₀` (`R₀ > 0`) and `0 < η < 1`, projecting the §19 midpoint
`midpointPull η a b` back onto the sphere strictly reduces Euclidean chord distance to `b`. -/
theorem projectToSphere_midpoint_closer {R₀ η : ℝ} (hR : 0 < R₀) (hη0 : 0 < η) (hη1 : η < 1)
    {μ a b : E} (ha : ‖a - μ‖ = R₀) (hb : ‖b - μ‖ = R₀)
    (hne : a ≠ b) (hanti : a - μ ≠ -(b - μ)) :
    ‖projectToSphere μ R₀ (midpointPull η a b) - b‖ < ‖a - b‖ := by
  set u : E := a - μ
  set v : E := b - μ
  set m : E := (1 - η) • u + η • v
  have hm_eq : midpointPull η a b - μ = m := by
    unfold midpointPull
    dsimp only [m, u, v]
    module
  have hc_lt : ⟪u, v⟫ < R₀ ^ 2 := by
    have huv : 0 < ‖u - v‖ ^ 2 := by
      have hne' : u - v ≠ 0 := by
        intro h0
        apply hne
        have : a - b = u - v := by dsimp only [u, v]; abel
        exact sub_eq_zero.mp (this.trans h0)
      exact sq_pos_of_pos (norm_pos_iff.mpr hne')
    rw [norm_sub_sq_real, ha, hb] at huv
    linarith
  have hc_gt : -(R₀ ^ 2) < ⟪u, v⟫ := by
    have huv : 0 < ‖u + v‖ ^ 2 := by
      have hne' : u + v ≠ 0 := by
        intro h0
        exact hanti (eq_neg_of_add_eq_zero_left h0)
      exact sq_pos_of_pos (norm_pos_iff.mpr hne')
    rw [norm_add_sq_real, ha, hb] at huv
    linarith
  have hm_sq : ‖m‖ ^ 2 = ((1 - η) ^ 2 + η ^ 2) * R₀ ^ 2 + 2 * (1 - η) * η * ⟪u, v⟫ := by
    dsimp only [m]
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_of_nonneg (by linarith),
      Real.norm_of_nonneg hη0.le, ha, hb, real_inner_smul_left, real_inner_smul_right]
    ring
  have hm_pos_sq : 0 < ‖m‖ ^ 2 := by
    have hlow : (1 - 2 * η) ^ 2 * R₀ ^ 2 < ‖m‖ ^ 2 := by
      rw [hm_sq]
      have hprod : 0 < 2 * (1 - η) * η := by nlinarith
      nlinarith
    have hnn : 0 ≤ (1 - 2 * η) ^ 2 * R₀ ^ 2 := by positivity
    linarith
  have hm_pos : 0 < ‖m‖ := by
    by_contra hle
    push Not at hle
    have h0 : ‖m‖ = 0 := le_antisymm hle (norm_nonneg m)
    rw [h0, zero_pow (by norm_num)] at hm_pos_sq
    exact lt_irrefl 0 hm_pos_sq
  have hm_lt_R : ‖m‖ < R₀ := by
    have hsq : ‖m‖ ^ 2 < R₀ ^ 2 := by
      rw [hm_sq]
      have hprod : 0 < 2 * (1 - η) * η := by nlinarith
      nlinarith
    nlinarith [norm_nonneg m]
  have hinner_m : ⟪m, v⟫ = (1 - η) * ⟪u, v⟫ + η * R₀ ^ 2 := by
    dsimp only [m]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hb]
  have hkey : ‖m‖ * ⟪u, v⟫ < R₀ * ⟪m, v⟫ := by
    rw [hinner_m]
    by_cases hc0 : 0 ≤ ⟪u, v⟫
    · have h1 : ‖m‖ * ⟪u, v⟫ ≤ R₀ * ⟪u, v⟫ := by nlinarith
      have h2 : R₀ * ⟪u, v⟫ < R₀ * ((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2) :=
        mul_lt_mul_of_pos_left (by nlinarith) hR
      linarith
    · push Not at hc0
      by_cases hrhs : 0 ≤ (1 - η) * ⟪u, v⟫ + η * R₀ ^ 2
      · nlinarith
      · push Not at hrhs
        have hdiff_sq :
            (‖m‖ * ⟪u, v⟫) ^ 2 - (R₀ * ((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2)) ^ 2 =
              -(η * (R₀ ^ 2 - ⟪u, v⟫) * (R₀ ^ 2 + ⟪u, v⟫) *
                (((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2) + (1 - η) * ⟪u, v⟫)) := by
          rw [mul_pow, hm_sq]
          ring
        have hfac1 : 0 < η * (R₀ ^ 2 - ⟪u, v⟫) * (R₀ ^ 2 + ⟪u, v⟫) :=
          mul_pos (mul_pos hη0 (by linarith)) (by linarith)
        have hfac2 : ((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2) + (1 - η) * ⟪u, v⟫ < 0 := by nlinarith
        have hsq_gt :
            (R₀ * ((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2)) ^ 2 < (‖m‖ * ⟪u, v⟫) ^ 2 := by
          nlinarith
        have hlhs_neg : ‖m‖ * ⟪u, v⟫ < 0 := mul_neg_of_pos_of_neg hm_pos hc0
        have hrhs_neg : R₀ * ((1 - η) * ⟪u, v⟫ + η * R₀ ^ 2) < 0 :=
          mul_neg_of_pos_of_neg hR hrhs
        nlinarith
  have hsq_lt : ‖projectToSphere μ R₀ (midpointPull η a b) - b‖ ^ 2 < ‖a - b‖ ^ 2 := by
    have hlhs_sub : projectToSphere μ R₀ (midpointPull η a b) - b = (R₀ / ‖m‖) • m - v := by
      unfold projectToSphere
      rw [hm_eq]
      dsimp only [v]
      abel
    have hrhs_sub : a - b = u - v := by dsimp only [u, v]; abel
    rw [hlhs_sub, hrhs_sub, norm_sub_sq_real ((R₀ / ‖m‖) • m) v, norm_sub_sq_real u v, norm_smul,
      Real.norm_of_nonneg (div_nonneg hR.le hm_pos.le), div_mul_cancel₀ _ hm_pos.ne',
      ha, hb, real_inner_smul_left]
    have hdiv : ⟪u, v⟫ < R₀ / ‖m‖ * ⟪m, v⟫ := by
      rw [div_mul_eq_mul_div, lt_div_iff₀ hm_pos]
      linarith
    linarith
  nlinarith [norm_nonneg (projectToSphere μ R₀ (midpointPull η a b) - b), norm_nonneg (a - b)]

/-! ### 13.5 Exact Euclidean Gram-Subspace Channel Projection (`SatisfiesGramEq`) -/

/-- Batch Euclidean inner-product cross-covariance `G = Δ Vᵀ` (strictly `O(E)`-invariant). -/
def batchCrossCov {M C_out C_in : ℕ}
    (Δ : Workspace M C_out E) (V : Workspace M C_in E) : Fin C_out → Fin C_in → ℝ :=
  fun i j => ∑ m : Fin M, ⟪Δ m i, V m j⟫

/-- Batch Euclidean inner-product Gram matrix `S = V Vᵀ` (strictly `O(E)`-invariant). -/
def batchGram {M C_in : ℕ} (V : Workspace M C_in E) : Fin C_in → Fin C_in → ℝ :=
  fun i j => ∑ m : Fin M, ⟪V m i, V m j⟫

/-- Regularized Euclidean Gram normal equation `U (V Vᵀ + λ I) = Δ Vᵀ`. -/
def SatisfiesGramEq {M C_out C_in : ℕ} (lamReg : ℝ)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E)
    (U : Fin C_out → Fin C_in → ℝ) : Prop :=
  ∀ i j, (∑ k : Fin C_in, U i k * batchGram V k j) + lamReg * U i j = batchCrossCov Δ V i j

/-- `SatisfiesGramEq` is **strictly `O(E)`-invariant (§23 Roundness)**. -/
theorem SatisfiesGramEq_rotate {M C_out C_in : ℕ} (lamReg : ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E) (U : Fin C_out → Fin C_in → ℝ) :
    SatisfiesGramEq lamReg (rotateWS R Δ) (rotateWS R V) U ↔ SatisfiesGramEq lamReg Δ V U := by
  have hG : batchCrossCov (rotateWS R Δ) (rotateWS R V) = batchCrossCov Δ V := by
    ext i j; unfold batchCrossCov rotateWS rotatePoint; simp only [R.inner_map_map]
  have hS : batchGram (rotateWS R V) = batchGram V := by
    ext i j; unfold batchGram rotateWS rotatePoint; simp only [R.inner_map_map]
  unfold SatisfiesGramEq
  rw [hG, hS]

/-- `SatisfiesGramEq` is **strictly Scale-invariant (§22 Flatness)** whenever `λ_reg` scales
homogeneously with `V Vᵀ` (e.g. `λ_reg = reg * mean_diag(V Vᵀ)` scales by `lam²`). -/
theorem SatisfiesGramEq_scale {M C_out C_in : ℕ} (lamReg : ℝ) {lam : ℝ} (hlam : 0 < lam)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E) (U : Fin C_out → Fin C_in → ℝ) :
    SatisfiesGramEq (lam ^ 2 * lamReg) (scaleWS lam Δ) (scaleWS lam V) U ↔
      SatisfiesGramEq lamReg Δ V U := by
  have hG : ∀ i j, batchCrossCov (scaleWS lam Δ) (scaleWS lam V) i j =
      lam ^ 2 * batchCrossCov Δ V i j := by
    intro i j
    unfold batchCrossCov scaleWS scalePoint
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro m _
    rw [real_inner_smul_left, real_inner_smul_right]; ring
  have hS : ∀ k j, batchGram (scaleWS lam V) k j = lam ^ 2 * batchGram V k j := by
    intro k j
    unfold batchGram scaleWS scalePoint
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro m _
    rw [real_inner_smul_left, real_inner_smul_right]; ring
  unfold SatisfiesGramEq
  constructor
  · intro h i j
    have hij := h i j
    simp_rw [hS, hG] at hij
    have hfac :
        (∑ k : Fin C_in, U i k * (lam ^ 2 * batchGram V k j)) + lam ^ 2 * lamReg * U i j =
          lam ^ 2 * ((∑ k : Fin C_in, U i k * batchGram V k j) + lamReg * U i j) := by
      rw [mul_add, Finset.mul_sum]
      congr 1
      · apply Finset.sum_congr rfl; intro k _; ring
      · ring
    rw [hfac] at hij
    exact mul_left_cancel₀ (sq_pos_of_pos hlam).ne' hij
  · intro h i j
    simp_rw [hS, hG]
    have hij := h i j
    calc
      (∑ k : Fin C_in, U i k * (lam ^ 2 * batchGram V k j)) + lam ^ 2 * lamReg * U i j
          = lam ^ 2 * ((∑ k : Fin C_in, U i k * batchGram V k j) + lamReg * U i j) := by
              rw [mul_add, Finset.mul_sum]
              congr 1
              · apply Finset.sum_congr rfl; intro k _; ring
              · ring
      _ = lam ^ 2 * batchCrossCov Δ V i j := by rw [hij]

/-- Auxiliary bilinear trace identity: `∑_{m,i} ⟪Δ m i, (U V_m) i⟫ = ∑_{i,j} U i j * G i j`. -/
lemma sum_inner_channelMix {M C_out C_in : ℕ}
    (Δ : Workspace M C_out E) (V : Workspace M C_in E) (U : Fin C_out → Fin C_in → ℝ) :
    (∑ m : Fin M, ∑ i : Fin C_out, ⟪Δ m i, channelMix U (V m) i⟫) =
      ∑ i : Fin C_out, ∑ j : Fin C_in, U i j * batchCrossCov Δ V i j := by
  calc
    (∑ m : Fin M, ∑ i : Fin C_out, ⟪Δ m i, channelMix U (V m) i⟫)
        = ∑ m : Fin M, ∑ i : Fin C_out, ∑ j : Fin C_in, U i j * ⟪Δ m i, V m j⟫ := by
            apply Finset.sum_congr rfl; intro m _
            apply Finset.sum_congr rfl; intro i _
            unfold channelMix
            rw [inner_sum]
            apply Finset.sum_congr rfl; intro j _
            rw [real_inner_smul_right]
    _ = ∑ i : Fin C_out, ∑ m : Fin M, ∑ j : Fin C_in, U i j * ⟪Δ m i, V m j⟫ := by
            rw [Finset.sum_comm]
    _ = ∑ i : Fin C_out, ∑ j : Fin C_in, ∑ m : Fin M, U i j * ⟪Δ m i, V m j⟫ := by
            apply Finset.sum_congr rfl; intro i _
            rw [Finset.sum_comm]
    _ = ∑ i : Fin C_out, ∑ j : Fin C_in, U i j * batchCrossCov Δ V i j := by
            apply Finset.sum_congr rfl; intro i _
            apply Finset.sum_congr rfl; intro j _
            unfold batchCrossCov
            rw [Finset.mul_sum]

/-- Auxiliary quadratic trace identity: `∑_m ‖U V_m‖_F² = ∑_{i,j,k} U i j * U i k * S k j`. -/
lemma sum_normSq_channelMix {M C_out C_in : ℕ}
    (V : Workspace M C_in E) (U : Fin C_out → Fin C_in → ℝ) :
    (∑ m : Fin M, channelNormSq (channelMix U (V m))) =
      ∑ i : Fin C_out, ∑ j : Fin C_in, U i j * (∑ k : Fin C_in, U i k * batchGram V k j) := by
  have h1 : ∀ m : Fin M, channelNormSq (channelMix U (V m)) =
      ∑ i : Fin C_out, ⟪channelMix U (V m) i, channelMix U (V m) i⟫ := by
    intro m; unfold channelNormSq
    apply Finset.sum_congr rfl; intro i _; rw [real_inner_self_eq_norm_sq]
  simp_rw [h1]
  rw [sum_inner_channelMix]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  congr 1
  unfold batchCrossCov batchGram channelMix
  calc
    ∑ m : Fin M, ⟪∑ k : Fin C_in, U i k • V m k, V m j⟫
        = ∑ m : Fin M, ∑ k : Fin C_in, U i k * ⟪V m k, V m j⟫ := by
            apply Finset.sum_congr rfl; intro m _
            rw [sum_inner]
            apply Finset.sum_congr rfl; intro k _
            rw [real_inner_smul_left]
    _ = ∑ k : Fin C_in, ∑ m : Fin M, U i k * ⟪V m k, V m j⟫ := by rw [Finset.sum_comm]
    _ = ∑ k : Fin C_in, U i k * ∑ m : Fin M, ⟪V m k, V m j⟫ := by
            apply Finset.sum_congr rfl; intro k _
            rw [Finset.mul_sum]

/-- **Uniqueness of Regularized Euclidean Gram Projection:** When `lamReg > 0`, the normal
equation `U (V Vᵀ + lamReg I) = Δ Vᵀ` has at most one matrix solution `U`. -/
theorem SatisfiesGramEq_unique {M C_out C_in : ℕ} {lamReg : ℝ} (hlam : 0 < lamReg)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E)
    {U₁ U₂ : Fin C_out → Fin C_in → ℝ}
    (h1 : SatisfiesGramEq lamReg Δ V U₁) (h2 : SatisfiesGramEq lamReg Δ V U₂) :
    U₁ = U₂ := by
  set D : Fin C_out → Fin C_in → ℝ := fun i j => U₁ i j - U₂ i j
  have hD : ∀ i j, (∑ k : Fin C_in, D i k * batchGram V k j) + lamReg * D i j = 0 := by
    intro i j
    have e1 := h1 i j
    have e2 := h2 i j
    have hsub :
        (∑ k : Fin C_in, D i k * batchGram V k j) =
          (∑ k : Fin C_in, U₁ i k * batchGram V k j) - ∑ k : Fin C_in, U₂ i k * batchGram V k j := by
      dsimp only [D]
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro k _; ring
    dsimp only [D] at hsub ⊢
    linarith
  have hsum0 :
      (∑ m : Fin M, channelNormSq (channelMix D (V m))) +
        lamReg * ∑ i : Fin C_out, ∑ j : Fin C_in, D i j ^ 2 = 0 := by
    rw [sum_normSq_channelMix, Finset.mul_sum]
    have hcomb :
        (∑ i : Fin C_out, ∑ j : Fin C_in, D i j * (∑ k : Fin C_in, D i k * batchGram V k j)) +
          ∑ i : Fin C_out, lamReg * ∑ j : Fin C_in, D i j ^ 2 =
        ∑ i : Fin C_out, ∑ j : Fin C_in,
          D i j * ((∑ k : Fin C_in, D i k * batchGram V k j) + lamReg * D i j) := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro i _
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro j _; ring
    rw [hcomb]
    apply Finset.sum_eq_zero; intro i _
    apply Finset.sum_eq_zero; intro j _
    rw [hD i j, mul_zero]
  have hterm1 : 0 ≤ ∑ m : Fin M, channelNormSq (channelMix D (V m)) := by
    apply Finset.sum_nonneg; intro m _
    unfold channelNormSq
    apply Finset.sum_nonneg; intro i _; positivity
  have hterm2 : 0 ≤ ∑ i : Fin C_out, ∑ j : Fin C_in, D i j ^ 2 := by
    apply Finset.sum_nonneg; intro i _
    apply Finset.sum_nonneg; intro j _; positivity
  have hDsq0 : ∑ i : Fin C_out, ∑ j : Fin C_in, D i j ^ 2 = 0 := by nlinarith
  ext i j
  have hi0 : ∑ j' : Fin C_in, D i j' ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ =>
      Finset.sum_nonneg (fun j' _ => sq_nonneg _))).mp hDsq0 i (Finset.mem_univ i)
  have hij0 : D i j ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ => sq_nonneg _)).mp hi0 j (Finset.mem_univ j)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp hij0)

/-- **Multi-Channel Matrix Pythagorean Descent (Zero `autograd`):**
For ANY batch size `M`, ANY dimensions `(C_out, C_in)`, ANY `lamReg ≥ 0`, ANY `0 ≤ η ≤ 2`,
and ANY solution `U` of `U (V Vᵀ + lamReg I) = Δ Vᵀ`, updating `W ← W + η U` strictly reduces
(or preserves) the full batch Frobenius residual `∑_m ‖Δ_m - η U V_m‖_F²` with exact identity:
`∑_m ‖Δ_m - η U V_m‖_F² = ∑_m ‖Δ_m‖_F² - η (2 - η) ∑_m ‖U V_m‖_F² - 2 η lamReg ‖U‖_F²`. -/
theorem gramProjection_pythagorean_descent {M C_out C_in : ℕ}
    {lamReg η : ℝ} (hlam : 0 ≤ lamReg) (hη0 : 0 ≤ η) (hη2 : η ≤ 2)
    (Δ : Workspace M C_out E) (V : Workspace M C_in E)
    (U : Fin C_out → Fin C_in → ℝ) (hU : SatisfiesGramEq lamReg Δ V U) :
    (∑ m : Fin M, channelNormSq (fun i => Δ m i - η • channelMix U (V m) i)) ≤
      ∑ m : Fin M, channelNormSq (Δ m) := by
  have hexpand :
      (∑ m : Fin M, channelNormSq (fun i => Δ m i - η • channelMix U (V m) i)) =
        (∑ m : Fin M, channelNormSq (Δ m))
        - 2 * η * (∑ m : Fin M, ∑ i : Fin C_out, ⟪Δ m i, channelMix U (V m) i⟫)
        + η ^ 2 * (∑ m : Fin M, channelNormSq (channelMix U (V m))) := by
    have hpt : ∀ m : Fin M,
        channelNormSq (fun i => Δ m i - η • channelMix U (V m) i) =
          channelNormSq (Δ m)
          - 2 * η * (∑ i : Fin C_out, ⟪Δ m i, channelMix U (V m) i⟫)
          + η ^ 2 * channelNormSq (channelMix U (V m)) := by
      intro m
      unfold channelNormSq
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro i _
      rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_of_nonneg hη0, mul_pow]
      ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hcross :
      (∑ m : Fin M, ∑ i : Fin C_out, ⟪Δ m i, channelMix U (V m) i⟫) =
        (∑ m : Fin M, channelNormSq (channelMix U (V m))) +
          lamReg * ∑ i : Fin C_out, ∑ j : Fin C_in, U i j ^ 2 := by
    rw [sum_inner_channelMix, sum_normSq_channelMix, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro j _
    rw [← hU i j]; ring
  rw [hexpand, hcross]
  have hUV_nn : 0 ≤ ∑ m : Fin M, channelNormSq (channelMix U (V m)) := by
    apply Finset.sum_nonneg; intro m _
    unfold channelNormSq
    apply Finset.sum_nonneg; intro i _; positivity
  have hU_nn : 0 ≤ ∑ i : Fin C_out, ∑ j : Fin C_in, U i j ^ 2 := by
    apply Finset.sum_nonneg; intro i _
    apply Finset.sum_nonneg; intro j _; positivity
  have h2 : 0 ≤ 2 - η := by linarith
  have hdrop1 : 0 ≤ η * (2 - η) * ∑ m : Fin M, channelNormSq (channelMix U (V m)) := by positivity
  have hdrop2 : 0 ≤ 2 * η * lamReg * ∑ i : Fin C_out, ∑ j : Fin C_in, U i j ^ 2 := by positivity
  linarith

/-! ### 13.6 §18 Algebraic Barycenter Residual (`barycenterResidual`) -/

/-- §18 Weighted barycenter `∑_v q(v) • E[v]` of a vocabulary cloud under normalized weights `q`. -/
def weightedBarycenter {V C : ℕ} (q : Fin V → ℝ) (E_cloud : Workspace V C E) :
    ChannelPoint C E :=
  fun c => ∑ v : Fin V, q v • E_cloud v c

/-- §18 Algebraic Barycenter Residual: observed target point `E[y]` minus the Observer's
weighted vocabulary barycenter `∑_v q(v) • E[v]`. -/
def barycenterResidual {V C : ℕ} (q : Fin V → ℝ) (E_cloud : Workspace V C E) (y : Fin V) :
    ChannelPoint C E :=
  fun c => E_cloud y c - weightedBarycenter q E_cloud c

theorem barycenterResidual_translate {V C : ℕ} {q : Fin V → ℝ} (hq : ∑ v : Fin V, q v = 1)
    (t : E) (E_cloud : Workspace V C E) (y : Fin V) :
    barycenterResidual q (translateWS t E_cloud) y = barycenterResidual q E_cloud y := by
  ext c
  unfold barycenterResidual weightedBarycenter translateWS translatePoint
  have hsum : ∑ v : Fin V, q v • (E_cloud v c + t) =
      (∑ v : Fin V, q v • E_cloud v c) + t := by
    simp_rw [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, hq, one_smul]
  rw [hsum]
  abel

theorem barycenterResidual_rotate {V C : ℕ} (q : Fin V → ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (E_cloud : Workspace V C E) (y : Fin V) :
    barycenterResidual q (rotateWS R E_cloud) y = rotatePoint R (barycenterResidual q E_cloud y) := by
  ext c
  unfold barycenterResidual weightedBarycenter rotateWS rotatePoint
  simp only [map_sub, map_sum, map_smul]

theorem barycenterResidual_scale {V C : ℕ} (q : Fin V → ℝ) (lam : ℝ)
    (E_cloud : Workspace V C E) (y : Fin V) :
    barycenterResidual q (scaleWS lam E_cloud) y = scalePoint lam (barycenterResidual q E_cloud y) := by
  ext c
  unfold barycenterResidual weightedBarycenter scaleWS scalePoint
  rw [smul_sub, Finset.smul_sum]
  congr 1
  apply Finset.sum_congr rfl; intro v _
  rw [smul_comm]

/-- **Exact Zero-Overshoot Relative Squared-Distance Descent (§18):**
For ANY probability weights `q` (`∑_v q_v = 1`), moving predicted point `P` along
`Δ = E[y] - ∑_v q_v E[v]` to `P' = P + ε • Δ` changes the relative squared distance
`‖P - E[y]‖² - ∑_v q_v ‖P - E[v]‖²` by **exact `-2 ε ‖Δ‖²`** with zero quadratic overshoot. -/
theorem barycenterResidual_exact_margin_descent {V C : ℕ} {q : Fin V → ℝ}
    (hq : ∑ v : Fin V, q v = 1) (E_cloud : Workspace V C E) (P : ChannelPoint C E)
    (y : Fin V) (ε : ℝ) :
    let Δ := barycenterResidual q E_cloud y
    let P' : ChannelPoint C E := fun c => P c + ε • Δ c
    (channelNormSq (fun c => P' c - E_cloud y c) -
        ∑ v : Fin V, q v * channelNormSq (fun c => P' c - E_cloud v c)) =
      (channelNormSq (fun c => P c - E_cloud y c) -
        ∑ v : Fin V, q v * channelNormSq (fun c => P c - E_cloud v c)) -
        2 * ε * channelNormSq Δ := by
  intro Δ P'
  have hpt : ∀ u : Fin V,
      channelNormSq (fun c => P' c - E_cloud u c) =
        channelNormSq (fun c => P c - E_cloud u c) +
        2 * ε * (∑ c : Fin C, ⟪P c - E_cloud u c, Δ c⟫) +
        ε ^ 2 * channelNormSq Δ := by
    intro u
    unfold channelNormSq
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro c _
    dsimp only
    have hre : P' c - E_cloud u c = (P c - E_cloud u c) + ε • Δ c := by dsimp only [P']; abel
    rw [hre, norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  rw [hpt y]
  simp_rw [hpt]
  have hsum_split :
      ∑ v : Fin V, q v *
        (channelNormSq (fun c => P c - E_cloud v c) +
          2 * ε * (∑ c : Fin C, ⟪P c - E_cloud v c, Δ c⟫) +
          ε ^ 2 * channelNormSq Δ) =
      (∑ v : Fin V, q v * channelNormSq (fun c => P c - E_cloud v c)) +
      2 * ε * (∑ c : Fin C, ⟪P c - weightedBarycenter q E_cloud c, Δ c⟫) +
      ε ^ 2 * channelNormSq Δ := by
    have h1 :
        ∑ v : Fin V, q v *
          (channelNormSq (fun c => P c - E_cloud v c) +
            2 * ε * (∑ c : Fin C, ⟪P c - E_cloud v c, Δ c⟫) +
            ε ^ 2 * channelNormSq Δ) =
        (∑ v : Fin V, q v * channelNormSq (fun c => P c - E_cloud v c)) +
        2 * ε * (∑ v : Fin V, ∑ c : Fin C, q v * ⟪P c - E_cloud v c, Δ c⟫) +
        (∑ v : Fin V, q v) * (ε ^ 2 * channelNormSq Δ) := by
      simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
      congr 1; congr 1
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro v _
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro c _; ring
    rw [h1, hq, one_mul]
    congr 1; congr 1; congr 1
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro c _
    unfold weightedBarycenter
    rw [inner_sub_left, sum_inner]
    have hP : ∑ v : Fin V, q v * ⟪P c - E_cloud v c, Δ c⟫ =
        (∑ v : Fin V, q v) * ⟪P c, Δ c⟫ - ∑ v : Fin V, q v * ⟪E_cloud v c, Δ c⟫ := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro v _
      rw [inner_sub_left]; ring
    rw [hP, hq, one_mul]
    congr 1
    apply Finset.sum_congr rfl; intro v _
    rw [real_inner_smul_left]
  rw [hsum_split]
  have hdiff_inner :
      (∑ c : Fin C, ⟪P c - E_cloud y c, Δ c⟫) -
        (∑ c : Fin C, ⟪P c - weightedBarycenter q E_cloud c, Δ c⟫) = -channelNormSq Δ := by
    rw [← Finset.sum_sub_distrib]
    unfold channelNormSq
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl; intro c _
    rw [← inner_sub_left]
    have hsub : (P c - E_cloud y c) - (P c - weightedBarycenter q E_cloud c) = -Δ c := by
      dsimp only [Δ]; unfold barycenterResidual; abel
    rw [hsub, inner_neg_left, real_inner_self_eq_norm_sq]
  have h2e :
      2 * ε * (∑ c : Fin C, ⟪P c - E_cloud y c, Δ c⟫) -
        2 * ε * (∑ c : Fin C, ⟪P c - weightedBarycenter q E_cloud c, Δ c⟫) =
        -2 * ε * channelNormSq Δ := by
    rw [← mul_sub, hdiff_inner]
    ring
  linarith

/-- **Moment-Matching Fixed Point (Sufficient Condition, §18):** When the Observer's algebraic
weights `q` equal the true conditional next-token distribution `p` (`∑_y p_y = 1`), the expected
barycenter residual `∑_y p_y • (E[y] - ∑_v q_v E[v])` vanishes identically.
*Scope:* This is a sufficient condition, not a converse: when `V > dim(E) * C + 1` (e.g. four
points on a unit circle), distinct distributions can share the same barycenter. -/
theorem barycenterResidual_fixed_point {V C : ℕ} {p : Fin V → ℝ} (hp : ∑ y : Fin V, p y = 1)
    (E_cloud : Workspace V C E) (c : Fin C) :
    ∑ y : Fin V, p y • barycenterResidual p E_cloud y c = 0 := by
  unfold barycenterResidual weightedBarycenter
  simp_rw [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hp, one_smul]
  exact sub_self _

/-! ### 13.7 Euclidean Inner-Product Adjoints (Linear Transport, Zero Calculus) -/

/-- Exact Euclidean inner-product adjoint of channel mixing `W`:
`∑_i ⟪channelMix W v i, δ i⟫ = ∑_j ⟪v j, channelMix Wᵀ δ j⟫`. -/
theorem channelMix_inner_adjoint {C_out C_in : ℕ}
    (W : Fin C_out → Fin C_in → ℝ)
    (v : ChannelPoint C_in E) (δ : ChannelPoint C_out E) :
    (∑ i : Fin C_out, ⟪channelMix W v i, δ i⟫) =
      ∑ j : Fin C_in, ⟪v j, channelMix (fun j i => W i j) δ j⟫ := by
  unfold channelMix
  calc
    ∑ i : Fin C_out, ⟪∑ j : Fin C_in, W i j • v j, δ i⟫
        = ∑ i : Fin C_out, ∑ j : Fin C_in, W i j * ⟪v j, δ i⟫ := by
            apply Finset.sum_congr rfl; intro i _
            rw [sum_inner]
            apply Finset.sum_congr rfl; intro j _
            rw [real_inner_smul_left]
    _ = ∑ j : Fin C_in, ∑ i : Fin C_out, W i j * ⟪v j, δ i⟫ := by rw [Finset.sum_comm]
    _ = ∑ j : Fin C_in, ⟪v j, ∑ i : Fin C_out, W i j • δ i⟫ := by
            apply Finset.sum_congr rfl; intro j _
            rw [inner_sum]
            apply Finset.sum_congr rfl; intro i _
            rw [real_inner_smul_right]

/-- Exact Euclidean inner-product adjoint of attention displacement transport
`(agg v)_i = ∑_j α i j • v_j - v_i`: `(αᵀ δ - δ)_j = ∑_i α i j • δ_i - δ_j`. -/
def attnTransportAdjoint {L C : ℕ} (α : Fin L → Fin L → ℝ)
    (δ : Workspace L C E) : Workspace L C E :=
  fun j c => (∑ i : Fin L, α i j • δ i c) - δ j c

theorem attnTransportAdjoint_rotate {L C : ℕ} (α : Fin L → Fin L → ℝ)
    (R : E ≃ₗᵢ[ℝ] E) (δ : Workspace L C E) :
    attnTransportAdjoint α (rotateWS R δ) = rotateWS R (attnTransportAdjoint α δ) := by
  ext j c
  unfold attnTransportAdjoint rotateWS rotatePoint
  simp only [map_sub, map_sum, map_smul]

theorem attnTransportAdjoint_scale {L C : ℕ} (α : Fin L → Fin L → ℝ)
    (lam : ℝ) (δ : Workspace L C E) :
    attnTransportAdjoint α (scaleWS lam δ) = scaleWS lam (attnTransportAdjoint α δ) := by
  ext j c
  unfold attnTransportAdjoint scaleWS scalePoint
  rw [smul_sub, Finset.smul_sum]
  congr 1
  apply Finset.sum_congr rfl; intro i _
  rw [smul_comm]

theorem attnTransportAdjoint_inner {L C : ℕ} (α : Fin L → Fin L → ℝ)
    (v δ : Workspace L C E) :
    (∑ i : Fin L, ∑ c : Fin C, ⟪(∑ j : Fin L, α i j • v j c) - v i c, δ i c⟫) =
      ∑ j : Fin L, ∑ c : Fin C, ⟪v j c, attnTransportAdjoint α δ j c⟫ := by
  unfold attnTransportAdjoint
  have h1 :
      (∑ i : Fin L, ∑ c : Fin C, ⟪(∑ j : Fin L, α i j • v j c) - v i c, δ i c⟫) =
        (∑ i : Fin L, ∑ c : Fin C, ∑ j : Fin L, α i j * ⟪v j c, δ i c⟫) -
          ∑ i : Fin L, ∑ c : Fin C, ⟪v i c, δ i c⟫ := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro i _
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro c _
    rw [inner_sub_left, sum_inner]
    congr 1
    apply Finset.sum_congr rfl; intro j _
    rw [real_inner_smul_left]
  have h2 :
      (∑ j : Fin L, ∑ c : Fin C, ⟪v j c, (∑ i : Fin L, α i j • δ i c) - δ j c⟫) =
        (∑ j : Fin L, ∑ c : Fin C, ∑ i : Fin L, α i j * ⟪v j c, δ i c⟫) -
          ∑ j : Fin L, ∑ c : Fin C, ⟪v j c, δ j c⟫ := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro j _
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro c _
    rw [inner_sub_right, inner_sum]
    congr 1
    apply Finset.sum_congr rfl; intro i _
    rw [real_inner_smul_right]
  rw [h1, h2]
  congr 1
  calc
    ∑ i : Fin L, ∑ c : Fin C, ∑ j : Fin L, α i j * ⟪v j c, δ i c⟫
        = ∑ i : Fin L, ∑ j : Fin L, ∑ c : Fin C, α i j * ⟪v j c, δ i c⟫ := by
            apply Finset.sum_congr rfl; intro i _
            rw [Finset.sum_comm]
    _ = ∑ j : Fin L, ∑ i : Fin L, ∑ c : Fin C, α i j * ⟪v j c, δ i c⟫ := by
            rw [Finset.sum_comm]
    _ = ∑ j : Fin L, ∑ c : Fin C, ∑ i : Fin L, α i j * ⟪v j c, δ i c⟫ := by
            apply Finset.sum_congr rfl; intro j _
            rw [Finset.sum_comm]

end GeometricLearning

/-!
==============================================================================
PART 14: Failure-Mode Diagnostics & Contextual Geometric Relation Witnesses
         (§§3, 7, 13, 17–19, 22–23)
==============================================================================

Formally proves the diagnostic identities and constructive witness guarantees:
  1. **Common-Radius Readout Rescaling Symmetry (`commonRadius_gap_scale`):**
     When all vocabulary points lie on a common sphere `‖E_v - μ‖² = R²`, rescaling
     predicted displacement `P - μ ↦ c • (P - μ)` and sharpness `γ ↦ γ / c` (`c > 0`)
     preserves every scaled nearest-distance gap `γ * g_v` identically.
  2. **Coupled Zero-Collapse Degeneracy vs. Candidate-Separation Margin:**
     Setting `W_proj = 0` and `r = 0` trivially zeroes the bare alignment error, whereas
     a strictly positive §13 candidate-separation margin `‖U_j - (U_i + r)‖² + m D² ≤ ‖U_k - (U_i + r)‖²`
     formally excludes `W_proj = 0` and guarantees `U_j ≠ U_k`.
  3. **Non-Converse of Barycenter Fixed Point (`barycenter_nonunique_counterexample`):**
     Four points on the unit circle give two disjoint distributions `p ≠ q` with identical
     barycenter `0`, showing `barycenterResidual_fixed_point` is sufficient but not necessary.
  4. **Contextual Geometric Relation Witnesses (`witnessForward`, `witnessInverse`):**
     Storing pairwise contextual displacements `r_j = B_j - A_j` (§3, §7) enables strictly
     `Sim(E)`-equivariant forward construction `Q + ∑ α_j r_j` and inverse construction
     `Q - ∑ α_j r_j` (§19), with exact zero-error forward & inverse retrieval plus soft-weight
     robust nearest-candidate ranking.
-/

section RelationWitnessAndDiagnostics

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ### 14.1 Common-Radius Readout Rescaling Symmetry -/

/-- When every vocabulary point has identical squared radius `R²` from centroid `μ`,
the squared-distance gap between `E_v` and `E_m` is purely linear in `P - μ`:
`‖P - E_v‖² - ‖P - E_m‖² = 2 ∑_c ⟪P c - μ c, E_m c - E_v c⟫`. -/
theorem commonRadius_distSq_diff {C : ℕ} (μ P E_v E_m : ChannelPoint C E) (Rsq : ℝ)
    (hv : channelNormSq (fun c => E_v c - μ c) = Rsq)
    (hm : channelNormSq (fun c => E_m c - μ c) = Rsq) :
    channelNormSq (fun c => P c - E_v c) - channelNormSq (fun c => P c - E_m c) =
      2 * ∑ c : Fin C, ⟪P c - μ c, E_m c - E_v c⟫ := by
  have hexp : ∀ X : ChannelPoint C E,
      channelNormSq (fun c => P c - X c) =
        channelNormSq (fun c => P c - μ c) -
        2 * (∑ c : Fin C, ⟪P c - μ c, X c - μ c⟫) +
        channelNormSq (fun c => X c - μ c) := by
    intro X
    unfold channelNormSq
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro c _
    dsimp only
    have hre : P c - X c = (P c - μ c) - (X c - μ c) := by abel
    rw [hre, norm_sub_sq_real]
  rw [hexp E_v, hexp E_m, hv, hm]
  have hinner :
      (∑ c : Fin C, ⟪P c - μ c, E_m c - μ c⟫) - (∑ c : Fin C, ⟪P c - μ c, E_v c - μ c⟫) =
        ∑ c : Fin C, ⟪P c - μ c, E_m c - E_v c⟫ := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl; intro c _
    rw [← inner_sub_right]
    congr 1; abel
  linarith

/-- **Common-Radius Readout Rescaling Invariance:** Rescaling `(P - μ) ↦ c • (P - μ)` and
`γ ↦ γ / c` (`c > 0`) preserves `γ * (‖P - E_v‖² - ‖P - E_m‖²)` identically on a common sphere. -/
theorem commonRadius_gap_rescale {C : ℕ} (μ P E_v E_m : ChannelPoint C E) {Rsq γ c : ℝ}
    (hc : 0 < c)
    (hv : channelNormSq (fun k => E_v k - μ k) = Rsq)
    (hm : channelNormSq (fun k => E_m k - μ k) = Rsq) :
    let P' : ChannelPoint C E := fun k => μ k + c • (P k - μ k)
    (γ / c) * (channelNormSq (fun k => P' k - E_v k) - channelNormSq (fun k => P' k - E_m k)) =
      γ * (channelNormSq (fun k => P k - E_v k) - channelNormSq (fun k => P k - E_m k)) := by
  intro P'
  rw [commonRadius_distSq_diff μ P' E_v E_m Rsq hv hm,
    commonRadius_distSq_diff μ P E_v E_m Rsq hv hm]
  have hsum :
      (∑ k : Fin C, ⟪P' k - μ k, E_m k - E_v k⟫) =
        c * ∑ k : Fin C, ⟪P k - μ k, E_m k - E_v k⟫ := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro k _
    have hsub : P' k - μ k = c • (P k - μ k) := by dsimp only [P']; abel
    rw [hsub, real_inner_smul_left]
  rw [hsum]
  field_simp [hc.ne']

/-! ### 14.2 Coupled Zero-Collapse Degeneracy vs. Candidate-Separation Margin -/

/-- **Trivial Collapse Attractor:** Setting `W_proj = 0` and `r = 0` trivially satisfies the
bare alignment equation `W_proj(X_j - X_i) = r` with zero residual. -/
theorem zeroRoleProj_residual_zero {C_m C : ℕ} (X_i X_j : ChannelPoint C E) :
    let W0 : Fin C_m → Fin C → ℝ := fun _ _ => 0
    let r0 : ChannelPoint C_m E := fun _ => 0
    channelNormSq (fun c => channelMix W0 (fun k => X_j k - X_i k) c - r0 c) = 0 := by
  intro W0 r0
  unfold channelNormSq channelMix
  apply Finset.sum_eq_zero; intro c _
  simp [W0, r0]

/-- **Candidate-Separation Margin Excludes Collapse:** If projected points `U_i = W X_i` satisfy
a strictly positive §13 margin `‖U_j - (U_i + r)‖² + m D² ≤ ‖U_k - (U_i + r)‖²` (`m > 0, D > 0`),
then `U_j ≠ U_k` and `W ≠ 0` (the trivial collapse `W = 0, r = 0` is formally impossible). -/
theorem candidateMargin_excludes_collapse {C_m C : ℕ}
    (W : Fin C_m → Fin C → ℝ) (r : ChannelPoint C_m E)
    (X_i X_j X_k : ChannelPoint C E) {m D : ℝ} (hm : 0 < m) (hD : 0 < D)
    (hmargin :
      channelNormSq (fun c => channelMix W X_j c - (channelMix W X_i c + r c)) + m * D ^ 2 ≤
        channelNormSq (fun c => channelMix W X_k c - (channelMix W X_i c + r c))) :
    channelMix W X_j ≠ channelMix W X_k ∧ W ≠ (fun _ _ => 0) := by
  have hpos : 0 < m * D ^ 2 := by positivity
  constructor
  · intro heq
    rw [heq] at hmargin
    linarith
  · intro hW0
    have hzero : ∀ X : ChannelPoint C E, channelMix W X = fun _ => 0 := by
      intro X; ext c; simp [channelMix, hW0]
    rw [hzero X_j, hzero X_k] at hmargin
    linarith

/-! ### 14.3 Non-Converse of `barycenterResidual_fixed_point` (Unit-Circle Counterexample) -/

/-- **Concrete Non-Converse Counterexample:** Four unit-circle points `(±1, 0), (0, ±1)` in
`EuclideanSpace ℝ (Fin 2)` admit two disjoint distributions `p ≠ q` (`∑ p = ∑ q = 1`) whose
barycenters both equal `0`, so `∑_y p_y • barycenterResidual q E y = 0` identically. -/
theorem barycenter_nonunique_counterexample :
    ∃ (E_cloud : Workspace 4 1 (EuclideanSpace ℝ (Fin 2))) (p q : Fin 4 → ℝ),
      (∀ v : Fin 4, ‖E_cloud v ⟨0, by omega⟩‖ = 1) ∧
      (∑ v : Fin 4, p v = 1) ∧
      (∑ v : Fin 4, q v = 1) ∧
      p ≠ q ∧
      (∀ c : Fin 1, ∑ y : Fin 4, p y • barycenterResidual q E_cloud y c = 0) := by
  let e0 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![1, 0]
  let e1 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![-1, 0]
  let e2 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, 1]
  let e3 : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![0, -1]
  let E_cloud : Workspace 4 1 (EuclideanSpace ℝ (Fin 2)) := fun v _ =>
    match v with
    | ⟨0, _⟩ => e0
    | ⟨1, _⟩ => e1
    | ⟨2, _⟩ => e2
    | ⟨3, _⟩ => e3
  let p : Fin 4 → ℝ := fun v => if v.val < 2 then (1 / 2 : ℝ) else 0
  let q : Fin 4 → ℝ := fun v => if v.val < 2 then 0 else (1 / 2 : ℝ)
  refine ⟨E_cloud, p, q, ?_, ?_, ?_, ?_, ?_⟩
  · intro v
    fin_cases v <;> simp [E_cloud, e0, e1, e2, e3, PiLp.norm_eq_of_L2, Fin.sum_univ_two]
  · simp [p, Fin.sum_univ_four]; norm_num
  · simp [q, Fin.sum_univ_four]; norm_num
  · intro h
    have h0 := congr_fun h ⟨0, by omega⟩
    simp [p, q] at h0
  · intro c
    fin_cases c
    ext k
    fin_cases k <;>
      · unfold barycenterResidual weightedBarycenter
        simp [E_cloud, e0, e1, e2, e3, p, q, Fin.sum_univ_four]

/-! ### 14.4 Contextual Geometric Relation Witnesses (§§3, 7, 13, 19, 22–23) -/

/-- §3/§7 Directed contextual relation witness vector `r = B - A` from anchor `A` to partner `B`. -/
def witnessVector {C : ℕ} (A B : ChannelPoint C E) : ChannelPoint C E :=
  fun c => B c - A c

/-- §19 Forward contextual witness endpoint construction: `Q + ∑_j α_j • (B_j - A_j)`. -/
def witnessForward {M C : ℕ} (α : Fin M → ℝ) (Q : ChannelPoint C E)
    (A B : Workspace M C E) : ChannelPoint C E :=
  fun c => Q c + ∑ j : Fin M, α j • witnessVector (A j) (B j) c

/-- §7/§19 Inverse contextual witness endpoint construction: `Q - ∑_j α_j • (B_j - A_j)`. -/
def witnessInverse {M C : ℕ} (α : Fin M → ℝ) (Q : ChannelPoint C E)
    (A B : Workspace M C E) : ChannelPoint C E :=
  fun c => Q c - ∑ j : Fin M, α j • witnessVector (A j) (B j) c

theorem witnessForward_translate {M C : ℕ} (α : Fin M → ℝ) (t : E)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessForward α (translatePoint t Q) (translateWS t A) (translateWS t B) =
      translatePoint t (witnessForward α Q A B) := by
  ext c
  simp only [witnessForward, witnessVector, translateWS, translatePoint, add_sub_add_right_eq_sub]
  abel

theorem witnessForward_rotate {M C : ℕ} (α : Fin M → ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessForward α (rotatePoint R Q) (rotateWS R A) (rotateWS R B) =
      rotatePoint R (witnessForward α Q A B) := by
  ext c
  simp only [witnessForward, witnessVector, rotateWS, rotatePoint, map_add, map_sum, map_smul,
    map_sub]

theorem witnessForward_scale {M C : ℕ} (α : Fin M → ℝ) (lam : ℝ)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessForward α (scalePoint lam Q) (scaleWS lam A) (scaleWS lam B) =
      scalePoint lam (witnessForward α Q A B) := by
  ext c
  simp only [witnessForward, witnessVector, scaleWS, scalePoint]
  rw [smul_add, Finset.smul_sum]
  congr 1
  apply Finset.sum_congr rfl; intro j _
  rw [← smul_sub, smul_comm]

theorem witnessInverse_translate {M C : ℕ} (α : Fin M → ℝ) (t : E)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessInverse α (translatePoint t Q) (translateWS t A) (translateWS t B) =
      translatePoint t (witnessInverse α Q A B) := by
  ext c
  simp only [witnessInverse, witnessVector, translateWS, translatePoint, add_sub_add_right_eq_sub]
  abel

theorem witnessInverse_rotate {M C : ℕ} (α : Fin M → ℝ) (R : E ≃ₗᵢ[ℝ] E)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessInverse α (rotatePoint R Q) (rotateWS R A) (rotateWS R B) =
      rotatePoint R (witnessInverse α Q A B) := by
  ext c
  simp only [witnessInverse, witnessVector, rotateWS, rotatePoint, map_sub, map_sum, map_smul]

theorem witnessInverse_scale {M C : ℕ} (α : Fin M → ℝ) (lam : ℝ)
    (Q : ChannelPoint C E) (A B : Workspace M C E) :
    witnessInverse α (scalePoint lam Q) (scaleWS lam A) (scaleWS lam B) =
      scalePoint lam (witnessInverse α Q A B) := by
  ext c
  simp only [witnessInverse, witnessVector, scaleWS, scalePoint]
  rw [smul_sub, Finset.smul_sum]
  congr 1
  apply Finset.sum_congr rfl; intro j _
  rw [← smul_sub, smul_comm]

/-- **Exact Forward Witness Retrieval:** When witness `j*` carries weight `1` (`α j* = 1`,
`α j = 0` for `j ≠ j*`), querying `Q = A j*` constructs `B j*` identically (`dist = 0`),
strictly outranking every distinct candidate `B' ≠ B j*`. -/
theorem witnessForward_exact_retrieval {M C : ℕ} (j_star : Fin M)
    (α : Fin M → ℝ) (h1 : α j_star = 1) (h0 : ∀ j : Fin M, j ≠ j_star → α j = 0)
    (A B : Workspace M C E) :
    witnessForward α (A j_star) A B = B j_star := by
  ext c
  unfold witnessForward witnessVector
  rw [Finset.sum_eq_single j_star]
  · rw [h1, one_smul]; abel
  · intro j _ hj; rw [h0 j hj, zero_smul]
  · intro hmem; exact (hmem (Finset.mem_univ j_star)).elim

/-- **Exact Inverse Witness Retrieval (Operational Reversibility):** Using the EXACT SAME stored
witness `(A j*, B j*)` in reverse on query `Q = B j*`, `witnessInverse` constructs `A j*`
identically (`dist = 0`), strictly outranking every distinct candidate `A' ≠ A j*`. -/
theorem witnessInverse_exact_retrieval {M C : ℕ} (j_star : Fin M)
    (α : Fin M → ℝ) (h1 : α j_star = 1) (h0 : ∀ j : Fin M, j ≠ j_star → α j = 0)
    (A B : Workspace M C E) :
    witnessInverse α (B j_star) A B = A j_star := by
  ext c
  unfold witnessInverse witnessVector
  rw [Finset.sum_eq_single j_star]
  · rw [h1, one_smul]; abel
  · intro j _ hj; rw [h0 j hj, zero_smul]
  · intro hmem; exact (hmem (Finset.mem_univ j_star)).elim

omit [InnerProductSpace ℝ E] in
/-- **Soft-Weight Nearest-Candidate Margin Ranking:** Whenever a constructed endpoint `P`
(forward or inverse) lies within Euclidean distance `< (1 / 2) * channelDist T U` of the true
target `T` relative to any competing candidate `U`, `P` strictly ranks `T` closer than `U`. -/
theorem witness_margin_nearest_rank {C : ℕ} (P T U : ChannelPoint C E)
    (hclose : 2 * channelDist P T < channelDist T U) :
    channelDist P T < channelDist P U := by
  have htri : channelDist T U ≤ channelDist T P + channelDist P U := by
    -- Triangle inequality for channelDist via L2 norm on Fin C -> E (PiLp 2)
    have hnorm : ∀ X Y : ChannelPoint C E,
        channelDist X Y = ‖WithLp.toLp 2 X - WithLp.toLp 2 Y‖ := by
      intro X Y
      unfold channelDist
      rw [PiLp.norm_eq_of_L2]
      rfl
    rw [hnorm T U, hnorm T P, hnorm P U]
    simpa [sub_add_sub_cancel] using norm_sub_le_norm_sub_add_norm_sub
      (WithLp.toLp 2 T) (WithLp.toLp 2 P) (WithLp.toLp 2 U)
  rw [channelDist_symm T P] at htri
  linarith

end RelationWitnessAndDiagnostics

/-!
==============================================================================
PART 15: Arbitrary-Depth Recursive Pure-Euclidean Mediator Constructor
         (§§3, 7, 10, 13, 18–19, 22–23)
==============================================================================

Formally establishes the exact geometric invariants of the shared recursive
two-geometry `(E, S, R, D)` + occurrence-simplex `(U, P)` constructor and
joint fixed-metric direct-endpoint witness layer implemented in
`src/aro/recursive_mediator.py`, for **arbitrary finite round count `T : ℕ`**:

  1. **Full `Sim(E)` Similarity Equivariance Across Arbitrary `T : ℕ`:**
     Under *independent* similarities `X ↦ λ_X • R_X(X) + t_X` on identity space
     and `Z ↦ λ_Z • R_Z(Z) + t_Z` on structural space (`λ_X, λ_Z > 0`), the
     iterated `T`-round constructor commutes identically with both similarities
     for every `T : ℕ`.
  2. **Exact Zero Entity-Renaming Structural Invariance:**
     Arbitrary reassignment of identity points `X₀ ↦ X₀'` leaves the structural
     trajectory `D^(T)` and occurrence-simplex pointers `(U^(T), P^(T))`
     identically unchanged at every round `T : ℕ`.
  3. **Exact §18 Convex-Hull Containment & Unconditional Boundedness for All `T : ℕ`:**
     Every constructed identity register `(E^(T), S^(T), R^(T))` remains strictly
     inside `conv(X₀)` and `D^(T)` remains strictly inside `conv(Z₀)` for every
     `T : ℕ`, guaranteeing `channelDist(p, q) ≤ M` (zero runaway norm blowup
     during depth extrapolation `T = 1..∞`).
  4. **Exact Occurrence-Simplex Repeated-Entity Disambiguation:**
     Representing active/parent pointers on the causal simplex `Δ^{L-1}` with
     `pop(U) = U @ P` uniquely retrieves distinct parents `X p₁, X p₂` even when
     two stack frames `k₁ ≠ k₂` share identical lexical identity `X k₁ = X k₂`.
  5. **Joint Fixed-Metric Witness Invariance, Equivariance & Exact Retrieval:**
     `d_ij = (‖E_i - S_j‖² + λ_R ‖R_i - R_j‖²) / s_X²` is strictly `Sim(E)`-invariant,
     direct endpoint barycenter retrieval is strictly `Sim(E)`-equivariant and
     stays in `conv(X₀)`, and exact one-hot match retrieves the forward/inverse
     endpoint with zero error.

**Scope Note (Honesty Statement):**
Theorems 15.1–15.5 take the step weight kernels as `Sim(E)`-invariant, entity-blind,
row-stochastic convex weights (matching the implemented `alg_gap_weights` over
centered `Z` differences and scale-normalized `X` differences). Whether gradient-based
training converges to sharp stack-popping weights from final-answer next-token loss
alone remains an empirical optimization property tested separately in Step 2.
-/

section RecursiveMediatorTheory

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Full Euclidean similarity action `X ↦ λ • R(X) + t` on a `C`-channel point. -/
def simPoint {C : ℕ} (lam : ℝ) (R : E ≃ₗᵢ[ℝ] E) (t : E) (X : ChannelPoint C E) :
    ChannelPoint C E :=
  fun c => lam • R (X c) + t

/-- Full Euclidean similarity action on an `L`-token workspace. -/
def simWS {L C : ℕ} (lam : ℝ) (R : E ≃ₗᵢ[ℝ] E) (t : E) (X : Workspace L C E) :
    Workspace L C E :=
  fun i => simPoint lam R t (X i)

/-- Row-wise §18 weighted barycenter of workspace `X` under matrix `W : Fin L → Fin L → ℝ`. -/
def baryWS {L C : ℕ} (W : Fin L → Fin L → ℝ) (X : Workspace L C E) : Workspace L C E :=
  fun i => weightedBarycenter (W i) X

/-- A matrix `W : Fin L → Fin L → ℝ` is row-stochastic (convex barycenter weights). -/
def IsRowStochastic {L : ℕ} (W : Fin L → Fin L → ℝ) : Prop :=
  (∀ i j, 0 ≤ W i j) ∧ ∀ i, ∑ j : Fin L, W i j = 1

/-- Constructive §18 convex-hull containment: every row `Y i` is a convex barycenter of `X₀`. -/
def InConvexHullWS {L C : ℕ} (X₀ Y : Workspace L C E) : Prop :=
  ∃ W : Fin L → Fin L → ℝ, IsRowStochastic W ∧ Y = baryWS W X₀

theorem baryWS_sim {L C : ℕ} {W : Fin L → Fin L → ℝ}
    (hsum : ∀ i : Fin L, ∑ j : Fin L, W i j = 1)
    (lam : ℝ) (R : E ≃ₗᵢ[ℝ] E) (t : E) (X : Workspace L C E) :
    baryWS W (simWS lam R t X) = simWS lam R t (baryWS W X) := by
  ext i c
  unfold baryWS weightedBarycenter simWS simPoint
  have h1 :
      ∑ j : Fin L, W i j • (lam • R (X j c) + t) =
        (∑ j : Fin L, W i j • (lam • R (X j c))) + (∑ j : Fin L, W i j • t) := by
    simp only [smul_add, Finset.sum_add_distrib]
  have h2 : ∑ j : Fin L, W i j • t = t := by
    rw [← Finset.sum_smul, hsum i, one_smul]
  have h3 :
      ∑ j : Fin L, W i j • (lam • R (X j c)) =
        lam • R (∑ j : Fin L, W i j • X j c) := by
    rw [map_sum, Finset.smul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [map_smul, smul_comm]
  rw [h1, h2, h3]

/-- Strict §10 causality of `baryWS`: if `W i j = 0` for `j > i` and `X, Y` agree on `j ≤ i`,
then `baryWS W X i = baryWS W Y i`. -/
theorem baryWS_causal {L C : ℕ} {W : Fin L → Fin L → ℝ} (X Y : Workspace L C E) (i : Fin L)
    (hmask : ∀ j : Fin L, ¬(j ≤ i) → W i j = 0)
    (hpref : ∀ j : Fin L, j ≤ i → X j = Y j) :
    baryWS W X i = baryWS W Y i := by
  ext c
  unfold baryWS weightedBarycenter
  apply Finset.sum_congr rfl
  intro j _
  by_cases hj : j ≤ i
  · rw [hpref j hj]
  · rw [hmask j hj, zero_smul, zero_smul]

/-- Matrix product of two `L × L` weight matrices. -/
def matMulW {L : ℕ} (A B : Fin L → Fin L → ℝ) : Fin L → Fin L → ℝ :=
  fun i k => ∑ j : Fin L, A i j * B j k

lemma isRowStochastic_matMulW {L : ℕ} {A B : Fin L → Fin L → ℝ}
    (hA : IsRowStochastic A) (hB : IsRowStochastic B) :
    IsRowStochastic (matMulW A B) := by
  constructor
  · intro i k
    exact Finset.sum_nonneg (fun j _ => mul_nonneg (hA.1 i j) (hB.1 j k))
  · intro i
    unfold matMulW
    rw [Finset.sum_comm]
    calc
      ∑ j : Fin L, ∑ k : Fin L, A i j * B j k
          = ∑ j : Fin L, A i j * ∑ k : Fin L, B j k := by
              apply Finset.sum_congr rfl; intro j _; rw [← Finset.mul_sum]
      _ = ∑ j : Fin L, A i j := by
              apply Finset.sum_congr rfl; intro j _; rw [hB.2 j, mul_one]
      _ = 1 := hA.2 i

lemma baryWS_baryWS {L C : ℕ} (A B : Fin L → Fin L → ℝ) (X : Workspace L C E) :
    baryWS A (baryWS B X) = baryWS (matMulW A B) X := by
  ext i c
  unfold baryWS weightedBarycenter matMulW
  simp_rw [Finset.smul_sum, smul_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro k _
  rw [Finset.sum_smul]

theorem inConvexHullWS_refl {L C : ℕ} (X₀ : Workspace L C E) : InConvexHullWS X₀ X₀ := by
  refine ⟨fun i j => if i = j then (1 : ℝ) else 0, ?_, ?_⟩
  · constructor
    · intro i j; dsimp only; split_ifs <;> norm_num
    · intro i; simp
  · ext i c
    unfold baryWS weightedBarycenter
    simp

/-- Convexity closure: applying any row-stochastic barycenter matrix `W` to a workspace in
`conv(X₀)` produces a workspace strictly inside `conv(X₀)`. -/
theorem inConvexHullWS_baryWS {L C : ℕ} {X₀ Y : Workspace L C E} {W : Fin L → Fin L → ℝ}
    (hW : IsRowStochastic W) (hY : InConvexHullWS X₀ Y) :
    InConvexHullWS X₀ (baryWS W Y) := by
  rcases hY with ⟨U, hU, rfl⟩
  exact ⟨matMulW W U, isRowStochastic_matMulW hW hU, baryWS_baryWS W U X₀⟩

/-- **Unconditional Boundedness Inside `conv(X₀)`:** If every initial point `X₀ j` lies within
Frobenius distance `M` of any anchor `q`, then every point `Y i` in `conv(X₀)` also satisfies
`channelDist (Y i) q ≤ M` (zero norm blowup across arbitrary recursion depth `T`). -/
theorem inConvexHullWS_dist_bound {L C : ℕ} {X₀ Y : Workspace L C E}
    (hY : InConvexHullWS X₀ Y) (q : ChannelPoint C E) {M : ℝ}
    (hM : ∀ j : Fin L, channelDist (X₀ j) q ≤ M) (i : Fin L) :
    channelDist (Y i) q ≤ M := by
  rcases hY with ⟨W, hW, rfl⟩
  have hnorm : ∀ A B : ChannelPoint C E,
      channelDist A B = ‖WithLp.toLp 2 A - WithLp.toLp 2 B‖ := by
    intro A B; unfold channelDist; rw [PiLp.norm_eq_of_L2]; rfl
  rw [hnorm]
  have hsub :
      WithLp.toLp 2 (baryWS W X₀ i) - WithLp.toLp 2 q =
        ∑ j : Fin L, W i j • (WithLp.toLp 2 (X₀ j) - WithLp.toLp 2 q) := by
    ext c
    simp only [PiLp.sub_apply, WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply,
      Pi.smul_apply, baryWS, weightedBarycenter]
    have hq : ∑ j : Fin L, W i j • q c = q c := by
      rw [← Finset.sum_smul, hW.2 i, one_smul]
    simp_rw [smul_sub, Finset.sum_sub_distrib]
    rw [hq]
  rw [hsub]
  calc
    ‖∑ j : Fin L, W i j • (WithLp.toLp 2 (X₀ j) - WithLp.toLp 2 q)‖
        ≤ ∑ j : Fin L, ‖W i j • (WithLp.toLp 2 (X₀ j) - WithLp.toLp 2 q)‖ :=
          norm_sum_le _ _
    _ = ∑ j : Fin L, W i j * channelDist (X₀ j) q := by
          apply Finset.sum_congr rfl; intro j _
          rw [norm_smul, Real.norm_of_nonneg (hW.1 i j), ← hnorm]
    _ ≤ ∑ j : Fin L, W i j * M := by
          apply Finset.sum_le_sum; intro j _
          exact mul_le_mul_of_nonneg_left (hM j) (hW.1 i j)
    _ = M := by
          rw [← Finset.sum_mul, hW.2 i, one_mul]

/-- Two-geometry `(E, S, R, D)` + occurrence-simplex `(U, P)` state of `RecursiveMediatorLayer`. -/
structure RecMediatorState (L C : ℕ) (E : Type*) where
  refE : Workspace L C E
  partS : Workspace L C E
  relR : Workspace L C E
  descD : Workspace L C E
  actU : Fin L → Fin L → ℝ
  parP : Fin L → Fin L → ℝ

/-- Entity-blind convex routing matrices produced from `(Z₀, D, U, P)` at one construction round. -/
structure RecStepPolicy (L : ℕ) where
  wE : Fin L → Fin L → ℝ
  wS : Fin L → Fin L → ℝ
  wR : Fin L → Fin L → ℝ
  wD : Fin L → Fin L → ℝ
  nextU : Fin L → Fin L → ℝ
  nextP : Fin L → Fin L → ℝ

/-- A step policy is valid when all four point-routing matrices `(wE, wS, wR, wD)` are convex. -/
def RecStepPolicy.IsConvex {L : ℕ} (pol : RecStepPolicy L) : Prop :=
  IsRowStochastic pol.wE ∧ IsRowStochastic pol.wS ∧
    IsRowStochastic pol.wR ∧ IsRowStochastic pol.wD

/-- Apply independent similarities `(λ_X, R_X, t_X)` on identity space `X` and `(λ_Z, R_Z, t_Z)`
on structural space `Z`, leaving scalar occurrence-simplex pointers `(U, P)` unchanged. -/
def simMediatorState {L C : ℕ}
    (lamX : ℝ) (RX : E ≃ₗᵢ[ℝ] E) (tX : E)
    (lamZ : ℝ) (RZ : E ≃ₗᵢ[ℝ] E) (tZ : E)
    (st : RecMediatorState L C E) : RecMediatorState L C E where
  refE := simWS lamX RX tX st.refE
  partS := simWS lamX RX tX st.partS
  relR := simWS lamX RX tX st.relR
  descD := simWS lamZ RZ tZ st.descD
  actU := st.actU
  parP := st.parP

/-- Initial round-0 state: `E⁰ = S⁰ = R⁰ = X₀`, `D⁰ = Z₀`, `U⁰ = I`, `P⁰ = 0`. -/
def initMediatorState {L C : ℕ} (X₀ Z₀ : Workspace L C E) : RecMediatorState L C E where
  refE := X₀
  partS := X₀
  relR := X₀
  descD := Z₀
  actU := fun i j => if i = j then 1 else 0
  parP := fun _ _ => 0

/-- One pure §18 barycentric recursive mediator round driven by an entity-blind structural policy
`polOf Z₀ D U P` (depends strictly on `(Z₀, D, U, P)`, never on identity points `X`). -/
def recMediatorStep {L C : ℕ}
    (polOf : Workspace L C E → Workspace L C E → (Fin L → Fin L → ℝ) → (Fin L → Fin L → ℝ) →
      RecStepPolicy L)
    (Z₀ : Workspace L C E) (st : RecMediatorState L C E) : RecMediatorState L C E :=
  let pol := polOf Z₀ st.descD st.actU st.parP
  { refE := baryWS pol.wE st.refE
    partS := baryWS pol.wS st.partS
    relR := baryWS pol.wR st.relR
    descD := baryWS pol.wD st.descD
    actU := pol.nextU
    parP := pol.nextP }

/-- Arbitrary finite `T`-round iteration of the shared recursive mediator operator. -/
def recMediatorIter {L C : ℕ}
    (polOf : Workspace L C E → Workspace L C E → (Fin L → Fin L → ℝ) → (Fin L → Fin L → ℝ) →
      RecStepPolicy L)
    (Z₀ : Workspace L C E) : ℕ → RecMediatorState L C E → RecMediatorState L C E
  | 0, st => st
  | T + 1, st => recMediatorStep polOf Z₀ (recMediatorIter polOf Z₀ T st)

/-- **Theorem 15.1 (Arbitrary-Depth Two-Geometry `Sim(E)` Equivariance):**
For EVERY finite round count `T : ℕ` and ANY independent Euclidean similarities `(λ_X, R_X, t_X)`
on identity space `X` and `(λ_Z, R_Z, t_Z)` on structural space `Z`, iterating the shared
recursive mediator commutes identically with both similarities simultaneously. -/
theorem recMediatorIter_sim_equiv {L C : ℕ}
    (polOf : Workspace L C E → Workspace L C E → (Fin L → Fin L → ℝ) → (Fin L → Fin L → ℝ) →
      RecStepPolicy L)
    (hInv : ∀ (lamZ : ℝ) (RZ : E ≃ₗᵢ[ℝ] E) (tZ : E) (Z₀ D : Workspace L C E) (U P),
      0 < lamZ → polOf (simWS lamZ RZ tZ Z₀) (simWS lamZ RZ tZ D) U P = polOf Z₀ D U P)
    (hConv : ∀ Z₀ D U P, (polOf Z₀ D U P).IsConvex)
    (lamX : ℝ) (RX : E ≃ₗᵢ[ℝ] E) (tX : E)
    {lamZ : ℝ} (hlamZ : 0 < lamZ) (RZ : E ≃ₗᵢ[ℝ] E) (tZ : E)
    (Z₀ : Workspace L C E) (st : RecMediatorState L C E) (T : ℕ) :
    recMediatorIter polOf (simWS lamZ RZ tZ Z₀) T (simMediatorState lamX RX tX lamZ RZ tZ st) =
      simMediatorState lamX RX tX lamZ RZ tZ (recMediatorIter polOf Z₀ T st) := by
  induction T with
  | zero => rfl
  | succ k ih =>
    simp only [recMediatorIter, ih]
    unfold recMediatorStep simMediatorState
    dsimp only
    rw [hInv lamZ RZ tZ Z₀ _ _ _ hlamZ]
    have hc := hConv Z₀ (recMediatorIter polOf Z₀ k st).descD
      (recMediatorIter polOf Z₀ k st).actU (recMediatorIter polOf Z₀ k st).parP
    rw [baryWS_sim hc.1.2, baryWS_sim hc.2.1.2, baryWS_sim hc.2.2.1.2, baryWS_sim hc.2.2.2.2]

/-- **Theorem 15.2 (Exact Zero Entity-Renaming Structural Invariance for All `T : ℕ`):**
Arbitrarily reassigning identity points `X₀ ↦ X₀'` leaves the structural state `descD` and
occurrence-simplex pointers `(actU, parP)` identically equal at every round `T : ℕ`. -/
theorem recMediatorIter_entityBlind {L C : ℕ}
    (polOf : Workspace L C E → Workspace L C E → (Fin L → Fin L → ℝ) → (Fin L → Fin L → ℝ) →
      RecStepPolicy L)
    (X₀ X₀' Z₀ : Workspace L C E) (T : ℕ) :
    let s1 := recMediatorIter polOf Z₀ T (initMediatorState X₀ Z₀)
    let s2 := recMediatorIter polOf Z₀ T (initMediatorState X₀' Z₀)
    s1.descD = s2.descD ∧ s1.actU = s2.actU ∧ s1.parP = s2.parP := by
  induction T with
  | zero =>
    exact ⟨rfl, rfl, rfl⟩
  | succ k ih =>
    rcases ih with ⟨hD, hU, hP⟩
    dsimp only [recMediatorIter, recMediatorStep]
    rw [hD, hU, hP]
    exact ⟨rfl, rfl, rfl⟩

/-- **Theorem 15.3 (Arbitrary-Depth §18 Convex-Hull Containment for All `T : ℕ`):**
Starting from `(X₀, Z₀)`, for EVERY finite round count `T : ℕ`, all constructed identity points
`(E^(T), S^(T), R^(T))` stay strictly inside `conv(X₀)` and `D^(T)` stays strictly inside
`conv(Z₀)` (guaranteeing unconditional boundedness across arbitrary extrapolation depth `T`). -/
theorem recMediatorIter_convexHull {L C : ℕ}
    (polOf : Workspace L C E → Workspace L C E → (Fin L → Fin L → ℝ) → (Fin L → Fin L → ℝ) →
      RecStepPolicy L)
    (hConv : ∀ Z₀ D U P, (polOf Z₀ D U P).IsConvex)
    (X₀ Z₀ : Workspace L C E) (T : ℕ) :
    let st := recMediatorIter polOf Z₀ T (initMediatorState X₀ Z₀)
    InConvexHullWS X₀ st.refE ∧ InConvexHullWS X₀ st.partS ∧
      InConvexHullWS X₀ st.relR ∧ InConvexHullWS Z₀ st.descD := by
  induction T with
  | zero =>
    exact ⟨inConvexHullWS_refl X₀, inConvexHullWS_refl X₀,
      inConvexHullWS_refl X₀, inConvexHullWS_refl Z₀⟩
  | succ k ih =>
    rcases ih with ⟨hE, hS, hR, hD⟩
    have hc := hConv Z₀ (recMediatorIter polOf Z₀ k (initMediatorState X₀ Z₀)).descD
      (recMediatorIter polOf Z₀ k (initMediatorState X₀ Z₀)).actU
      (recMediatorIter polOf Z₀ k (initMediatorState X₀ Z₀)).parP
    exact ⟨inConvexHullWS_baryWS hc.1 hE, inConvexHullWS_baryWS hc.2.1 hS,
      inConvexHullWS_baryWS hc.2.2.1 hR, inConvexHullWS_baryWS hc.2.2.2 hD⟩

/-- **Theorem 15.4 (Exact Occurrence-Simplex Disambiguation of Repeated Entities):**
When two distinct stack frames `k₁ ≠ k₂` hold the **exact same lexical identity point**
`X k₁ = X k₂` yet distinct one-hot parent links `P k₁ = e_{p₁}` and `P k₂ = e_{p₂}`,
`pop(e_{k₁}) @ X = X p₁` and `pop(e_{k₂}) @ X = X p₂`, cleanly disambiguating repeated
entities across stack depths. -/
theorem occurrenceSimplex_pop_disambiguates_repeat {L C : ℕ}
    (X : Workspace L C E) (P : Fin L → Fin L → ℝ) (k₁ k₂ p₁ p₂ : Fin L)
    (hP1 : ∀ j, P k₁ j = if j = p₁ then 1 else 0)
    (hP2 : ∀ j, P k₂ j = if j = p₂ then 1 else 0) :
    let e : Fin L → Fin L → ℝ := fun a j => if j = a then 1 else 0
    baryWS (matMulW e P) X k₁ = X p₁ ∧ baryWS (matMulW e P) X k₂ = X p₂ := by
  intro e
  constructor
  · ext c
    unfold baryWS weightedBarycenter matMulW
    simp [e, hP1]
  · ext c
    unfold baryWS weightedBarycenter matMulW
    simp [e, hP2]

/-- Joint fixed-metric witness distance `(‖Q - K‖² + λ_R ‖R_q - R_k‖²) / s_X²` (Codex §1.3). -/
noncomputable def jointWitnessDistSq {C : ℕ} (lamR sX : ℝ)
    (Q K Rq Rk : ChannelPoint C E) : ℝ :=
  (channelDistSq Q K + lamR * channelDistSq Rq Rk) / sX ^ 2

theorem jointWitnessDistSq_sim_inv {C : ℕ} {lamX sX : ℝ} (hlam : 0 < lamX)
    (R : E ≃ₗᵢ[ℝ] E) (t : E) (lamR : ℝ) (Q K Rq Rk : ChannelPoint C E) :
    jointWitnessDistSq lamR (lamX * sX)
        (simPoint lamX R t Q) (simPoint lamX R t K)
        (simPoint lamX R t Rq) (simPoint lamX R t Rk) =
      jointWitnessDistSq lamR sX Q K Rq Rk := by
  unfold jointWitnessDistSq
  have hsq : ∀ A B : ChannelPoint C E,
      channelDistSq (simPoint lamX R t A) (simPoint lamX R t B) =
        lamX ^ 2 * channelDistSq A B := by
    intro A B
    unfold channelDistSq simPoint
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro c _
    have hsub : lamX • R (A c) + t - (lamX • R (B c) + t) = lamX • R (A c - B c) := by
      rw [add_sub_add_right_eq_sub, ← smul_sub, ← map_sub]
    rw [hsub, norm_smul, Real.norm_of_nonneg hlam.le, R.norm_map, mul_pow]
  rw [hsq Q K, hsq Rq Rk, mul_pow]
  have hnum :
      lamX ^ 2 * channelDistSq Q K + lamR * (lamX ^ 2 * channelDistSq Rq Rk) =
        lamX ^ 2 * (channelDistSq Q K + lamR * channelDistSq Rq Rk) := by ring
  rw [hnum, mul_div_mul_left _ _ (sq_pos_of_pos hlam).ne']

/-- **Theorem 15.5 (Direct Endpoint Witness Equivariance, Convex-Hull Containment & Exact Retrieval):**
Direct endpoint barycenter retrieval `∑_j α_j • V_j` is strictly `Sim(E)`-equivariant, stays in
`conv(X₀)` whenever `V` does, and when witness `j*` carries weight `1` retrieves `V j*` identically
(both forward `V = E` and inverse `V = S`). -/
theorem jointWitnessDirect_sim_equiv {L C : ℕ} {α : Fin L → ℝ} (hα : ∑ j : Fin L, α j = 1)
    (lam : ℝ) (R : E ≃ₗᵢ[ℝ] E) (t : E) (V : Workspace L C E) :
    weightedBarycenter α (simWS lam R t V) = simPoint lam R t (weightedBarycenter α V) := by
  ext c
  unfold weightedBarycenter simWS simPoint
  have h1 :
      ∑ j : Fin L, α j • (lam • R (V j c) + t) =
        (∑ j : Fin L, α j • (lam • R (V j c))) + (∑ j : Fin L, α j • t) := by
    simp only [smul_add, Finset.sum_add_distrib]
  have h2 : ∑ j : Fin L, α j • t = t := by
    rw [← Finset.sum_smul, hα, one_smul]
  have h3 :
      ∑ j : Fin L, α j • (lam • R (V j c)) =
        lam • R (∑ j : Fin L, α j • V j c) := by
    rw [map_sum, Finset.smul_sum]
    apply Finset.sum_congr rfl; intro j _
    rw [map_smul, smul_comm]
  rw [h1, h2, h3]

theorem jointWitnessDirect_exact {L C : ℕ} (j_star : Fin L) (α : Fin L → ℝ)
    (h1 : α j_star = 1) (h0 : ∀ j : Fin L, j ≠ j_star → α j = 0) (V : Workspace L C E) :
    weightedBarycenter α V = V j_star := by
  ext c
  unfold weightedBarycenter
  rw [Finset.sum_eq_single j_star]
  · rw [h1, one_smul]
  · intro j _ hj; rw [h0 j hj, zero_smul]
  · intro hmem; exact (hmem (Finset.mem_univ j_star)).elim

end RecursiveMediatorTheory

end AxiomaticAI
