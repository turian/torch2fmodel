import PaperBounds

/-! Consequences of the frozen five-sample interpretation of Kabal §5.1. -/
namespace PaperBounds

/-- Both channels are sampled at each instant in a complete in-file window. -/
def qualifies (r : Reference) (k : Nat) : Prop :=
  k + 5 ≤ r.length ∧ stereoHit ((r.drop k).take 5) = true

/-- Search candidate starts from the end of the file toward the beginning. -/
private def backward (p : Nat → Bool) : Nat → Option Nat
  | 0 => none
  | n + 1 => if p n = true then some n else backward p n

private theorem backward_eq_last (p : Nat → Bool) (n : Nat) :
    backward p n = ((List.range n).filter p).getLast? := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases hp : p n <;> simp [backward, hp, List.range_succ, List.filter_append, ih]

private theorem backward_some_iff (p : Nat → Bool) (n k : Nat) :
    backward p n = some k ↔
      k < n ∧ p k = true ∧ ∀ j, j < n → p j = true → j ≤ k := by
  induction n with
  | zero => simp [backward]
  | succ n ih =>
    unfold backward
    split
    next hit =>
      constructor
      · intro h
        have eq := Option.some.inj h
        subst k
        exact ⟨by omega, hit, fun j _ _ => by omega⟩
      · rintro ⟨inside, _, last⟩
        have lower := last n (by omega) hit
        congr 1 <;> omega
    next hit =>
      rw [ih]
      constructor
      · rintro ⟨inside, good, last⟩
        refine ⟨by omega, good, ?_⟩
        intro j hj yes
        have ne : j ≠ n := fun eq => hit (eq ▸ yes)
        exact last j (by omega) yes
      · rintro ⟨inside, good, last⟩
        have ne : k ≠ n := fun eq => hit (eq ▸ good)
        exact ⟨by omega, good, fun j hj yes => last j (by omega) yes⟩

private theorem high_eq_last (r : Reference) :
    (bounds r).map Prod.snd = (starts r).getLast?.map (fun k => k+4) := by
  unfold bounds
  cases hs : starts r with
  | nil => rfl
  | cons x xs =>
    cases last : (x :: xs).getLast? with
    | none => simp at last
    | some y => simp [last]

/-- The inclusive upper coordinate is four beyond precisely the greatest qualifying start. -/
theorem high_iff_greatest (r : Reference) (k : Nat) :
    (bounds r).map Prod.snd = some (k+4) ↔ qualifies r k ∧ ∀ j, qualifies r j → j ≤ k := by
  rw [high_eq_last, starts, ← backward_eq_last, Option.map_eq_some_iff]
  constructor
  · rintro ⟨last, h, offset⟩
    have eq : last = k := by omega
    subst last
    obtain ⟨inside, good, greatest⟩ := (backward_some_iff _ _ _).mp h
    exact ⟨⟨by omega, good⟩, fun j ⟨full, hit⟩ => greatest j (by omega) hit⟩
  · rintro ⟨⟨full, hit⟩, greatest⟩
    exact ⟨k, (backward_some_iff _ _ _).mpr
      ⟨by omega, hit, fun j inside good => greatest j ⟨by omega, good⟩⟩, rfl⟩

theorem absent_iff_no_window (r : Reference) :
    bounds r = none ↔ ∀ j, ¬qualifies r j := by
  have mem (j : Nat) : j ∈ starts r ↔ qualifies r j := by
    simp only [starts, List.mem_filter, List.mem_range, qualifies]
    constructor <;> rintro ⟨inside, hit⟩ <;> exact ⟨by omega, hit⟩
  have empty : bounds r = none ↔ starts r = [] := by
    unfold bounds
    cases hs : starts r with
    | nil => simp
    | cons x xs =>
      cases last : (x :: xs).getLast? with
      | none => simp at last
      | some y => simp [last]
  rw [empty, List.eq_nil_iff_forall_not_mem]
  simp only [mem]

/-- Impulses on alternate channels enclose silence. The first window's far edge,
    the last loud sample, and the final qualifying window's far edge all differ. -/
private def separated : Reference :=
  [(pos201, zero)] ++ List.replicate 8 (zero, zero) ++ [(zero, pos201)] ++
    List.replicate 4 (zero, zero)

example : bounds separated = some (0, 13) ∧ qualifies separated 9 ∧
    (bounds separated).map Prod.snd ≠ some 4 ∧
    (bounds separated).map Prod.snd ≠ some 9 := by
  unfold qualifies
  decide +kernel

#print axioms high_iff_greatest
#print axioms absent_iff_no_window

end PaperBounds
