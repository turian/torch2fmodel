import Std

/-! Forward onset in the historical 2,048-sample block search. Inputs to
`onset` are the first qualifying *complete* window starts per channel. A block
advances 2,044 samples and a window spans five. The Rust and Torch loops, the
PCM magnitude predicate and the historical short-file sentinel are outside
this arithmetic model. -/
namespace McGillBlock

def block (start : Nat) : Nat := start / 2044

/-- Every in-file complete window belongs to precisely its quotient block.
The three conditions at left say the window lies within the block and file. -/
theorem complete_window_in_block (length b i : Nat) :
    (2044 * b ≤ i ∧ i + 5 ≤ 2044 * b + 2048 ∧ i + 5 ≤ length) ↔
      (i + 5 ≤ length ∧ block i = b) := by
  unfold block
  omega

private def combine (f : Nat → Nat → Nat) : Option Nat → Option Nat → Option Nat
  | some x, some y => some (f x y)
  | some x, none => some x
  | none, y => y

private def fromBoth (left right : Nat) : Nat :=
  if block left = block right then max left right else min left right

def onset := combine fromBoth

def paperOnset := combine min

private def member (b : Nat) : Option Nat → Option Nat
  | none => none
  | some i => if block i = b then some i else none

/-- Independent description: select the earliest active block, discard each
channel whose first hit is outside it, and take the latest remaining start. -/
def byWinningBlock (left right : Option Nat) : Option Nat := do
  let b ← combine min (left.map block) (right.map block)
  combine max (member b left) (member b right)

def First (p : Nat → Prop) : Option Nat → Prop
  | none => ∀ j, ¬ p j
  | some i => p i ∧ ∀ j, p j → i ≤ j

/-- The channel's global first hit determines its first hit in the winning
block. The precondition excludes a block later than its first hit: that
earlier hit would already have ended the search. -/
theorem first_in_block (p : Nat → Prop) (hit : Option Nat) (b : Nat)
    (first : First p hit) (early : ∀ i, hit = some i → b ≤ block i) :
    First (fun j => block j = b ∧ p j) (member b hit) := by
  cases hit with
  | none => exact fun j h => first j h.2
  | some i =>
    by_cases same : block i = b
    · simp only [member, if_pos same, First]
      exact ⟨⟨same, first.1⟩, fun j h => first.2 j h.2⟩
    · simp only [member, if_neg same, First]
      intro j h
      have ordered := first.2 j h.2
      have before := early i rfl
      have inBlock := h.1
      unfold block at same before inBlock
      omega

theorem onset_eq_byWinningBlock (left right : Option Nat) :
    onset left right = byWinningBlock left right := by
  cases left with
  | none =>
    cases right <;> simp [onset, byWinningBlock, combine, member]
  | some l =>
    cases right with
    | none => simp [onset, byWinningBlock, combine, member]
    | some r =>
      by_cases same : block l = block r
      · simp [onset, fromBoth, byWinningBlock, combine, member, same]
      · by_cases order : block l < block r
        · have le : l ≤ r := by unfold block at order; omega
          simp [onset, fromBoth, byWinningBlock, combine, member, same, Ne.symm same,
            Nat.min_eq_left (Nat.le_of_lt order), Nat.min_eq_left le]
        · have before : block r ≤ block l := by omega
          have le : r ≤ l := by unfold block at order same; omega
          simp [onset, fromBoth, byWinningBlock, combine, member, same, Ne.symm same,
            Nat.min_eq_right before, Nat.min_eq_right le]

private theorem both_delay (l r : Nat) :
    min l r ≤ fromBoth l r ∧ fromBoth l r ≤ min l r + 2043 := by
  unfold fromBoth
  split
  next same => unfold block at same; omega
  next => omega

/-- For any present onset, the historical choice can lag the first complete
hit by at most one block's width in admissible start positions minus one. -/
theorem onset_delay (left right : Option Nat) (historical paper : Nat)
    (h : onset left right = some historical) (p : paperOnset left right = some paper) :
    paper ≤ historical ∧ historical ≤ paper + 2043 := by
  cases left with
  | none =>
    cases right <;> simp_all [onset, paperOnset, combine]
  | some l =>
    cases right with
    | none => simp_all [onset, paperOnset, combine]
    | some r =>
      change some (fromBoth l r) = some historical at h
      change some (min l r) = some paper at p
      rw [← Option.some.inj h, ← Option.some.inj p]
      exact both_delay l r

example : onset (some 2044) (some 4087) = some 4087 ∧
    paperOnset (some 2044) (some 4087) = some 2044 ∧ 4087 - 2044 = 2043 ∧
    onset (some 2044) (some 4088) = some 2044 := by decide +kernel

#print axioms complete_window_in_block
#print axioms first_in_block
#print axioms onset_eq_byWinningBlock
#print axioms onset_delay

end McGillBlock
