import Representation

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

/-- A least qualifying range index is literally the head of the ordered, filtered range. -/
private theorem head_filter (p : Nat → Bool) (k : Nat) (hit : p k = true)
    (earlier : ∀ j, j < k → p j = false) (n : Nat) (inside : k < n) :
    ((List.range n).filter p).head? = some k := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.filter_append]
    by_cases old : k < n
    · have was := ih old
      cases h : (List.range n).filter p <;> simp_all
    · have atEnd : k = n := by omega
      subst k
      have empty : (List.range n).filter p = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro j member
        obtain ⟨r, yes⟩ := List.mem_filter.mp member
        simp [earlier j (List.mem_range.mp r)] at yes
      simp [empty, hit]

private theorem lower_eq_head (r : PaperBounds.Reference) :
    (PaperBounds.bounds r).map Prod.fst = (PaperBounds.starts r).head? := by
  unfold PaperBounds.bounds
  cases hs : PaperBounds.starts r with
  | nil => rfl
  | cons x tail =>
    cases last : (x :: tail).getLast? with
    | none => simp at last
    | some y => simp [last]

def PaperResult (ref : PaperBounds.Reference) : Option pcm_start.Start → Prop
  | none => PaperBounds.bounds ref = none
  | some s => (PaperBounds.bounds ref).map Prod.fst = some s.sample.val ∧
      s.frame.val = Frame.earliest s.sample.val

/-- The actual public Rust scanner returns exactly the low endpoint of the frozen paper bound. -/
theorem public_agrees (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_start left right ⦃ out =>
      Window.Success (PaperResult (reference left right)) out ⦄ := by
  have same : left.val.length = right.val.length :=
    congrArg (fun x : Usize => x.val) aligned
  apply WP.spec_mono (Window.public_aligned left right aligned)
  intro out post
  cases out with
  | Err _ => exact post.elim
  | Ok answer =>
    cases answer with
    | none =>
      change ∀ i, Window.stereoHits left right i = false at post
      have empty : PaperBounds.starts (reference left right) = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro i h
        have yes := (mem_starts_iff left right same i).mp h
        simp [post i] at yes
      change PaperBounds.bounds (reference left right) = none
      simp [PaperBounds.bounds, empty]
    | some s =>
      obtain ⟨hit, before, frame⟩ := post
      refine ⟨?_, frame⟩
      rw [lower_eq_head]
      let r := reference left right
      have mem : s.sample.val ∈ PaperBounds.starts r := (mem_starts_iff left right same _).mpr hit
      obtain ⟨rng, pHit⟩ := List.mem_filter.mp mem
      have inRange := List.mem_range.mp rng
      apply head_filter _ _ pHit _ _ inRange
      intro j lt
      cases val : PaperBounds.stereoHit ((r.drop j).take 5) with
      | false => rfl
      | true =>
        have member : j ∈ PaperBounds.starts r :=
          List.mem_filter.mpr ⟨List.mem_range.mpr (by omega), val⟩
        have bad := (mem_starts_iff left right same j).mp member
        simp [before j lt] at bad

#print axioms public_agrees

end FirstSlice.PaperRepresentation
