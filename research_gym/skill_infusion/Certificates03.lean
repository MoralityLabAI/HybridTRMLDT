import Std

/- Loop Gym 03 formal obligations (additive extension of Certificates.lean so
   Loop Gym 02's recorded SHA-256 receipts remain intact).

   Caveat: The host binds these finite statements to the input Horn graph,
   FP32/FP64 measurements, and checkpoint digests. The Lean kernel verifies
   the Horn derivation, countermodel closure, abstract visit-schedule
   invariance, and quantized margin/bound arithmetic — never the FP32/FP64
   execution of PyTorch or NumPy itself. -/
namespace Infusion03

abbrev Rule := Nat × List Nat
abbrev Rules := List Rule

inductive Derives (rs : Rules) : Nat → Prop where
  | applyRule (r : Rule) (hr : r ∈ rs)
      (hs : ∀ p ∈ r.2, Derives rs p) : Derives rs r.1

def closed (rs : Rules) (w : List Nat) : Bool :=
  rs.all fun r => !(r.2.all fun p => w.contains p) || w.contains r.1

-- Any closed set of atoms contains every conclusion reachable by Horn proofs.
theorem sound {rs : Rules} {w : List Nat} (hc : closed rs w = true)
    {p : Nat} (hp : Derives rs p) : p ∈ w := by
  induction hp with
  | applyRule r hr _ ih =>
    have h := List.all_eq_true.mp hc r hr
    have prem : (r.2.all fun p => w.contains p) = true := by
      simpa [List.all_eq_true] using ih
    rw [prem] at h
    simpa using h

-- Signal 1: Refute one action by a missing premise in a closed countermodel.
theorem reject {rs : Rules} {w : List Nat} {r : Rule}
    (hc : closed rs w = true) (blocked : (r.2.all fun p => w.contains p) = false) :
    ¬ (∀ p ∈ r.2, Derives rs p) := by
  intro all
  have h : (r.2.all fun p => w.contains p) = true := by
    apply List.all_eq_true.mpr
    intro p hp
    simpa using sound hc (all p hp)
  rw [blocked] at h
  contradiction

-- Final RLT replacement and mediation check (from Certificates.lean).
def update {S : Type} (mix : Nat → S → S → S) (remaining : Nat) (old proposed : S) : S :=
  if remaining = 1 then proposed else mix remaining old proposed

theorem clamped {S : Type} (mix : Nat → S → S → S) (read : S → Int)
    (a b last : S) : read (update mix 1 a last) = read (update mix 1 b last) := rfl

-- Signal 2: Quantized mechanistic intervention contrast (units of 1e-4).
def excess (b p s : Int) : Bool := decide ((s - b).natAbs + 14 ≤ (p - b).natAbs)

def Robust (b p s : Int) : Prop :=
  ∀ x y z : Int, (x - b).natAbs ≤ 1 → (y - p).natAbs ≤ 1 → (z - s).natAbs ≤ 1 →
    (z - x).natAbs + 10 ≤ (y - x).natAbs

theorem robust {b p s : Int} (ok : excess b p s = true) : Robust b p s := by
  simp [excess] at ok
  unfold Robust
  omega

theorem changedLast {S : Type} (mix : Nat → S → S → S) (read : S → Int)
    (a b u v : S) (s : Int)
    (h : Robust (read (update mix 1 a u)) (read (update mix 1 b v)) s) : u ≠ v := by
  intro eq
  subst v
  rw [clamped mix read a b u] at h
  specialize h (read (update mix 1 b u)) (read (update mix 1 b u)) s
  simp at h

-- Perturbation bound for a single difference under ±1 unit quantization error.
theorem natAbs_sub_perturb (a b a' b' : Int)
    (ha : (a' - a).natAbs ≤ 1) (hb : (b' - b).natAbs ≤ 1) :
    (a' - b').natAbs ≤ (a - b).natAbs + 2 ∧ (a - b).natAbs ≤ (a' - b').natAbs + 2 := by
  omega

-- Late-visit contrast strictly dominates early-visit contrast even under ±1 unit rounding.
def lateDominates (bE pE sE bL pL sL : Int) : Bool :=
  decide ((pE - bE).natAbs + (sL - bL).natAbs + 9 ≤ (pL - bL).natAbs + (sE - bE).natAbs)

def LateContrast (bE pE sE bL pL sL : Int) : Prop :=
  ∀ xE yE zE xL yL zL : Int,
    (xE - bE).natAbs ≤ 1 → (yE - pE).natAbs ≤ 1 → (zE - sE).natAbs ≤ 1 →
    (xL - bL).natAbs ≤ 1 → (yL - pL).natAbs ≤ 1 → (zL - sL).natAbs ≤ 1 →
    (yE - xE).natAbs + (zL - xL).natAbs < (yL - xL).natAbs + (zE - xE).natAbs

theorem late_contrast {bE pE sE bL pL sL : Int}
    (ok : lateDominates bE pE sE bL pL sL = true) : LateContrast bE pE sE bL pL sL := by
  simp [lateDominates] at ok
  intro xE yE zE xL yL zL hxE hyE hzE hxL hyL hzL
  have h1 := (natAbs_sub_perturb pE bE yE xE hyE hxE).1
  have h2 := (natAbs_sub_perturb sL bL zL xL hzL hxL).1
  have h3 := (natAbs_sub_perturb pL bL yL xL hyL hxL).2
  have h4 := (natAbs_sub_perturb sE bE zE xE hzE hxE).2
  omega

-- Signal 3: Counterfactual temporary-edit rescue strictly exceeds norm-matched random sham.
-- Conditional on host measurements coming from a deterministic scorer `eval`.
def rescueMarginOk (cfGain shamGain : Int) : Bool :=
  decide (shamGain + 14 ≤ cfGain)

def RescueContrast (cfGain shamGain : Int) : Prop :=
  ∀ x y : Int, (x - cfGain).natAbs ≤ 1 → (y - shamGain).natAbs ≤ 1 →
    y + 12 ≤ x

theorem rescue_robust {cfGain shamGain : Int}
    (ok : rescueMarginOk cfGain shamGain = true) : RescueContrast cfGain shamGain := by
  simp [rescueMarginOk] at ok
  unfold RescueContrast
  omega

theorem rescue_directional {D : Type} (eval : D → Int) (dTarget dSham : D)
    (h : RescueContrast (eval dTarget) (eval dSham)) : dTarget ≠ dSham := by
  intro eq
  subst eq
  have h0 := h (eval dTarget) (eval dTarget) (by simp) (by simp)
  omega

-- Signal 4a: Visit-decoupled late_only schedule leaves early prefix t ≤ split invariant.
def rollout {S W : Type} (stepFn : Nat → W → S → S) (sched : Nat → W) (s0 : S) : Nat → S
  | 0 => s0
  | t + 1 => stepFn t (sched t) (rollout stepFn sched s0 t)

def lateSchedule {W : Type} (split : Nat) (wBase wAdapted : W) (t : Nat) : W :=
  if t < split then wBase else wAdapted

theorem earlyVisitsUnchanged {S W : Type} (stepFn : Nat → W → S → S)
    (split : Nat) (wBase wAdapted : W) (s0 : S) :
    ∀ t : Nat, t ≤ split →
      rollout stepFn (lateSchedule split wBase wAdapted) s0 t =
      rollout stepFn (fun _ => wBase) s0 t := by
  intro t ht
  induction t with
  | zero => rfl
  | succ k ih =>
    have hk : k < split := Nat.lt_of_succ_le ht
    have hle : k ≤ split := Nat.le_of_lt hk
    simp [rollout, lateSchedule, hk, ih hle]

-- Signal 4b: Bounded retention leak receipt (scaled integer upper bound).
-- Conditional on host float64 SVD keep_leak computation.
def RetentionBound (leakScaled boundScaled : Nat) : Prop :=
  leakScaled ≤ boundScaled

theorem retention_ok {leakScaled boundScaled : Nat}
    (h : decide (leakScaled ≤ boundScaled) = true) :
    RetentionBound leakScaled boundScaled := by
  simpa [RetentionBound] using h

end Infusion03
