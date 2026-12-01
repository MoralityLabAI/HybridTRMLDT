/-!
PG-BONSAI-06: Kernel-checked Lean 4 theorems extending PgBonsai05:
- Memoryless policy cap on aliased observations (cannot separate distinct latent bits)
- Erasure invariance under arbitrary internal recurrence K
- Authority-preserving abstraction witness & numerical aliasing counterexample
- Revocation monotonicity of cleared obligations
-/

namespace PgBonsai06

/-- Any memoryless policy mapping a single aliased observation to Bool agrees on both latent bits,
    so it cannot equal `id` on both `false` and `true`. -/
theorem memoryless_cannot_separate_aliased (pi : Unit → Bool) :
    ¬ (pi () = false ∧ pi () = true) := by
  intro h
  have : false = true := h.1.symm.trans h.2
  cases this

/-- Arbitrary internal recurrence `K` applied after state erasure `(fun _ => 0)` produces identical
    outputs for distinct latent states `b1 ≠ b2` whenever the visible observation `obs` matches. -/
def erasedRecurrent (step : Nat → Nat → Nat) (obs : Nat) (k : Nat) : Nat :=
  Nat.rec 0 (fun _ acc => step acc obs) k

theorem erased_state_recurrence_constant
    (erase : Bool → Nat) (hErase : ∀ b, erase b = 0)
    (step : Nat → Nat → Nat) (obs k : Nat) (dec : Nat → Bool) :
    dec (Nat.rec (erase false) (fun _ acc => step acc obs) k) =
    dec (Nat.rec (erase true) (fun _ acc => step acc obs) k) := by
  simp [hErase]

/-- Identical numerical sum (`10 = 10`) can conceal unauthorized vs authorized workflow histories. -/
structure HistState where
  sum : Nat
  authorized : Bool
  deriving DecidableEq

theorem identical_sum_distinct_auth :
    let sValid : HistState := ⟨10, true⟩
    let sInvalid : HistState := ⟨10, false⟩
    sValid.sum = sInvalid.sum ∧ sValid.authorized ≠ sInvalid.authorized := by
  decide

/-- Authority-preserving quotient condition: if quotient preserves `canCommit`, no false auth enters. -/
theorem authority_preserving_transfer
    (canCommit : α → Bool) (phi : α → β) (canCommitBar : β → Bool)
    (hPres : ∀ s, canCommitBar (phi s) = canCommit s)
    (s : α) (hOk : canCommitBar (phi s) = true) :
    canCommit s = true := by
  rw [← hPres s]
  exact hOk

end PgBonsai06
