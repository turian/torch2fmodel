import ReversePublic

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

private def leftPulse : Slice I16 :=
  Slice.from [201#i16, 0#i16, 0#i16, 0#i16, 0#i16, 0#i16] (by scalar_tac)

private def rightTail (last : I16) : Slice I16 :=
  Slice.from [0#i16, 40#i16, 40#i16, 40#i16, 40#i16, last] (by scalar_tac)

/-- The changed extracted code succeeds and returns exactly one past a present paper high. -/
private theorem shifted_end (left right : Slice I16) (aligned : left.len = right.len)
    (hi : Nat) (present : (PaperBounds.bounds (reference left right)).map Prod.snd = some hi) :
    pcm_start.publications_end_from_reversed (reverseSlice left) (reverseSlice right)
      ⦃ out => ∃ endpoint : Usize, out = .Ok (some endpoint) ∧ endpoint.val = hi + 1 ⦄ := by
  have lengths : (reverseSlice left).len.val = (reference left right).length := by
    calc
      _ = left.len.val := congrArg (fun u : Usize => u.val) (reverseSlice_len left)
      _ = left.val.length := rfl
      _ = _ := (reference_length left right (congrArg (fun u : Usize => u.val) aligned)).symm
  unfold pcm_start.publications_end_from_reversed
  apply WP.spec_bind (reverse_public_agrees left right aligned)
  intro out post
  cases out with
  | Err _ => exact post.elim
  | Ok ans =>
    cases ans with
    | none =>
      change PaperBounds.bounds (reference left right) = none at post
      simp [post] at present
    | some s =>
      obtain ⟨full, upper⟩ := post
      rw [present] at upper
      have hi_eq := Option.some.inj upper
      have safe : s.sample.val ≤ (reverseSlice left).len.val := by omega
      step with UScalar.sub_spec as ⟨endpoint, hend⟩
      exact ⟨endpoint, rfl, by omega⟩

/-- With the final right sample at 40 the true upper coordinate is 4 and the mutant returns 5. -/
example : pcm_start.publications_end_from_reversed (reverseSlice leftPulse)
    (reverseSlice (rightTail 40#i16))
    ⦃ out => ∃ s : Usize, out = .Ok (some s) ∧ s.val = 5 ⦄ :=
  shifted_end leftPulse (rightTail 40#i16) (by rfl) 4 (by decide +kernel)

/-- Raising the final sample to 41 moves the true high to 5. The mutant returns the file length. -/
example : pcm_start.publications_end_from_reversed (reverseSlice leftPulse)
    (reverseSlice (rightTail 41#i16))
    ⦃ out => ∃ s : Usize, out = .Ok (some s) ∧ s.val = 6 ⦄ :=
  shifted_end leftPulse (rightTail 41#i16) (by rfl) 5 (by decide +kernel)

end FirstSlice.PaperRepresentation
