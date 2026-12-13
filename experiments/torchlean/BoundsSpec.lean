/- The input to each block is the absolute start of each channel's first
   qualifying five-sample window, or none when that channel has no hit.
   Computing those hits from PCM is outside this specification. -/
namespace TwoF.Bounds

def blockStart : Option Nat → Option Nat → Option Nat
  | some a, some b => some (max a b)
  | some a, none => some a
  | none, b => b

def firstActive : List (Option Nat) → Option Nat
  | [] => none
  | none :: rest => firstActive rest
  | some a :: _ => some a

theorem firstActive_append (xs ys : List (Option Nat)) :
    firstActive (xs ++ ys) =
      (match firstActive xs with
       | none => firstActive ys
       | some a => some a) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | none => exact ih
    | some _ => rfl

theorem laterBlocksPreserveStart (prefix suffix : List (Option Nat)) (s : Nat)
    (hit : firstActive prefix = some s) :
    firstActive (prefix ++ suffix) = some s := by
  rw [firstActive_append, hit]

-- The known stereo counterexample at the block-candidate interface.
-- A channel hit in the first block fixes the start for every possible suffix.
theorem delayedRightChannel (later : List (Option Nat)) :
    firstActive (blockStart (some 0) none :: later) = some 0 := rfl

#print axioms firstActive_append
#print axioms laterBlocksPreserveStart
#print axioms delayedRightChannel

end TwoF.Bounds
