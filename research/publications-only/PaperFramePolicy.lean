import PaperBounds

/-! Post-review companion to the frozen boundary reading. Physical frame starts
are signed sample coordinates. A caller supplies the available candidate starts
before applying the optional reference-data boundary criterion. -/
namespace PaperFramePolicy

abbrev Bounds := Option (Nat × Nat)

/-- The candidate `[s, s + 2048)` intersects the inclusive data interval `[lo, hi]`.
    The caller supplies a nonempty interval. All positions are in sample instants. -/
def overlaps (lo hi : Nat) (s : Int) : Bool :=
  decide (s ≤ (hi : Int) ∧ (lo : Int) < s + 2048)

def keep (enabled : Bool) (b : Bounds) (s : Int) : Bool :=
  if enabled then
    match b with
    | none => false
    | some (lo, hi) => overlaps lo hi s
  else true

def selectFrames (enabled : Bool) (b : Bounds) (available : List Int) : List Int :=
  available.filter (keep enabled b)

theorem disabled_keeps_candidates (b : Bounds) (available : List Int) :
    selectFrames false b available = available := by simp [selectFrames, keep]

theorem enabled_without_bounds (available : List Int) :
    selectFrames true none available = [] := by simp [selectFrames, keep]

/-- On every nonnegative start the enabled gate agrees with the frozen module. -/
theorem enabled_agrees (b : Bounds) (s : Nat) :
    keep true b (s : Int) = PaperBounds.keep b s := by
  cases b with
  | none => rfl
  | some p =>
    obtain ⟨lo, hi⟩ := p
    change decide ((s : Int) ≤ (hi : Int) ∧ (lo : Int) < (s : Int) + 2048) =
      decide (s ≤ hi ∧ lo < s + 2048)
    by_cases hit : s ≤ hi ∧ lo < s + 2048
    · have signedHit : (s : Int) ≤ (hi : Int) ∧ (lo : Int) < (s : Int) + 2048 := by omega
      simp only [hit, signedHit]
    · have signedMiss : ¬ ((s : Int) ≤ (hi : Int) ∧ (lo : Int) < (s : Int) + 2048) := by omega
      simp only [hit, signedMiss]

theorem silentReference (available : List Int) :
    let b := PaperBounds.bounds (List.replicate 5 (PaperBounds.zero, PaperBounds.zero))
    b = none ∧ selectFrames false b available = available ∧ selectFrames true b available = [] := by
  have h : PaperBounds.bounds (List.replicate 5 (PaperBounds.zero, PaperBounds.zero)) = none :=
    by decide
  refine ⟨h, disabled_keeps_candidates _ _, ?_⟩
  rw [h]
  exact enabled_without_bounds available

/-- A finite caller-supplied grid uses a signed origin and a 1024-sample hop. -/
def grid (origin : Int) (count : Nat) : List Int :=
  (List.range count).map (fun n => origin + (1024 * n : Nat))

def completeFrame (length : Nat) (s : Int) : Bool :=
  decide (0 ≤ s ∧ s + 2048 ≤ (length : Int))

def containsRealSample (length : Nat) (s : Int) : Bool :=
  decide (0 < length ∧ s < (length : Int) ∧ 0 < s + 2048)

/-- The same supplied inclusive bound supports three finite-file conventions. -/
theorem threeGrids :
    let b : Bounds := some (0, 2047)
    selectFrames true b ((grid 0 3).filter (completeFrame 2048)) = [0] ∧
    selectFrames true b ((grid 0 3).filter (containsRealSample 2048)) = [0, 1024] ∧
    selectFrames true b ((grid (-1024) 4).filter (containsRealSample 2048)) = [-1024, 0, 1024] :=
  by decide

theorem signedEdge : keep true (some (0, 0)) (-2048) = false ∧
    keep true (some (0, 0)) (-2047) = true := by decide

#print axioms disabled_keeps_candidates
#print axioms enabled_without_bounds
#print axioms enabled_agrees
#print axioms silentReference
#print axioms threeGrids
#print axioms signedEdge

end PaperFramePolicy
