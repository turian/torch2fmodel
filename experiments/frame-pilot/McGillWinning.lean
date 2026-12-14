import McGillBlock

namespace McGillBlock

/-- The later available per-channel start in one block. -/
def latest := combine max

theorem first_exists (p : Nat → Prop) : ∃ a, First p a := by
  classical
  by_cases found : ∃ j, p j
  · obtain ⟨n, good⟩ := found
    suffices ∀ m : Nat, (∃ j, j ≤ m ∧ p j) → ∃ a, First p a from
      this n ⟨n, Nat.le_refl _, good⟩
    intro m
    induction m with
    | zero =>
      rintro ⟨j, hj, pj⟩
      have eq : j = 0 := by omega
      subst j
      exact ⟨some 0, pj, fun k _ => Nat.zero_le k⟩
    | succ m ih =>
      intro existsHit
      by_cases earlier : ∃ k, k ≤ m ∧ p k
      · exact ih earlier
      · obtain ⟨j, bound, pj⟩ := existsHit
        refine ⟨some j, pj, fun k pk => ?_⟩
        by_cases le : j ≤ k
        · exact le
        · exact (earlier ⟨k, by omega, pk⟩).elim
  · exact ⟨none, fun j pj => found ⟨j, pj⟩⟩

private theorem first_unique {p : Nat → Prop} {x y : Option Nat}
    (hx : First p x) (hy : First p y) : x = y := by
  cases x with
  | none =>
    cases y with
    | none => rfl
    | some j => exact (hx j hy.1).elim
  | some i =>
    cases y with
    | none => exact (hy i hx.1).elim
    | some j => exact congrArg some (Nat.le_antisymm (hx.2 j hy.1) (hy.2 i hx.1))

private theorem earliest_active (left right : Option Nat) (b : Nat)
    (lowerL : ∀ i, left = some i → b ≤ block i)
    (lowerR : ∀ i, right = some i → b ≤ block i)
    (active : member b left ≠ none ∨ member b right ≠ none) :
    combine min (left.map block) (right.map block) = some b := by
  cases left with
  | none =>
    cases right with
    | none => simp [member] at active
    | some r =>
      by_cases atR : block r = b
      · simp [combine, atR]
      · simp [member, atR] at active
  | some l =>
    cases right with
    | none =>
      by_cases atL : block l = b
      · simp [combine, atL]
      · simp [member, atL] at active
    | some r =>
      by_cases atL : block l = b
      · simp [combine, atL, Nat.min_eq_left (lowerR r rfl)]
      · by_cases atR : block r = b
        · simp [combine, atR, Nat.min_eq_right (lowerL l rfl)]
        · simp [member, atL, atR] at active

/-- A scan with no qualifying start before its aligned current block, at
least one hit in it, and the first qualifying position of each channel
within it yields the whole-file McGill block choice. All positions count
complete-window starts in zero-based original-time sample coordinates. -/
theorem onset_of_winning (L R : Nat → Prop) (firstL firstR localL localR : Option Nat)
    (b : Nat) (fl : First L firstL) (fr : First R firstR) (aligned : b % 2044 = 0)
    (prior : ∀ j, j < b → ¬ (L j ∨ R j))
    (ll : First (fun j => block j = block b ∧ L j) localL)
    (lr : First (fun j => block j = block b ∧ R j) localR)
    (hit : localL ≠ none ∨ localR ≠ none) :
    onset firstL firstR = latest localL localR := by
  have cut (j : Nat) : block j < block b ↔ j < b := by unfold block; omega
  have lower (j : Nat) (qual : L j ∨ R j) : block b ≤ block j := by
    by_cases le : block b ≤ block j
    · exact le
    · exact (prior j ((cut j).mp (by omega)) qual).elim
  have lowerL (i : Nat) (eq : firstL = some i) : block b ≤ block i := by
    rw [eq] at fl
    exact lower i (.inl fl.1)
  have lowerR (i : Nat) (eq : firstR = some i) : block b ≤ block i := by
    rw [eq] at fr
    exact lower i (.inr fr.1)
  have leftEq := first_unique ll (first_in_block L firstL (block b) fl lowerL)
  have rightEq := first_unique lr (first_in_block R firstR (block b) fr lowerR)
  rw [leftEq, rightEq] at hit ⊢
  exact (onset_eq_byWinningBlock firstL firstR).trans
    (congrArg (fun w : Option Nat => w.bind fun k => latest (member k firstL) (member k firstR))
      (earliest_active firstL firstR (block b) lowerL lowerR hit))

#print axioms first_exists
#print axioms onset_of_winning

end McGillBlock
