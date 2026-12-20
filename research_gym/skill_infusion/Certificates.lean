import Std

/- The host binds these statements to the input graph, probe and checkpoint.
   The kernel checks the finite statements, not the provenance of FP32 runs. -/
namespace Infusion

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

-- Refute one action by a missing premise, never the goal itself.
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

-- A final RLT update replaces the carry. With a fixed last proposal the
-- readout is independent of earlier state, for any state and readout type.
def update {S : Type} (mix : Nat → S → S → S) (remaining : Nat) (old proposed : S) : S :=
  if remaining = 1 then proposed else mix remaining old proposed

theorem clamped {S : Type} (mix : Nat → S → S → S) (read : S → Int)
    (a b last : S) : read (update mix 1 a last) = read (update mix 1 b last) := rfl

-- Quantized logit units are 1e-4. The three readings may each move by one unit.
def excess (b p s : Int) : Bool := decide ((s - b).natAbs + 14 ≤ (p - b).natAbs)

def Robust (b p s : Int) : Prop :=
  ∀ x y z : Int, (x - b).natAbs ≤ 1 → (y - p).natAbs ≤ 1 → (z - s).natAbs ≤ 1 →
    (z - x).natAbs + 10 ≤ (y - x).natAbs

theorem robust {b p s : Int} (ok : excess b p s = true) : Robust b p s := by
  simp [excess] at ok
  unfold Robust
  omega

-- If the records really are readouts of this last update, the last
-- proposals must differ. This does not identify a unique earlier pathway.
theorem changedLast {S : Type} (mix : Nat → S → S → S) (read : S → Int)
    (a b u v : S) (s : Int)
    (h : Robust (read (update mix 1 a u)) (read (update mix 1 b v)) s) : u ≠ v := by
  intro eq
  subst v
  rw [clamped mix read a b u] at h
  specialize h (read (update mix 1 b u)) (read (update mix 1 b u)) s
  simp at h

end Infusion
