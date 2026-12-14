import ReversePublic

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

def EndResult (r : PaperBounds.Reference) :
    core.result.Result (Option Usize) pcm_start.LengthMismatch → Prop
  | .Err _ => False
  | .Ok answer => (PaperBounds.bounds r).map Prod.snd = answer.map (fun s => s.val)

/-- The checked Rust subtractions recover the inclusive original-time upper
endpoint. The caller supplies the two reversed slices; byte decoding and
reversal of a runtime buffer are outside the extracted function. -/
theorem public_end_agrees (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_end_from_reversed (reverseSlice left) (reverseSlice right)
      ⦃ out => EndResult (reference left right) out ⦄ := by
  have length_eq : (reverseSlice left).len.val = (reference left right).length := by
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
      simp [EndResult, post]
    | some s =>
      obtain ⟨full, upper⟩ := post
      have safe : s.sample.val + 5 ≤ (reverseSlice left).len.val := by omega
      step with UScalar.sub_spec as ⟨last, hlast⟩
      step with UScalar.sub_spec as ⟨endpoint, hend⟩
      have returned : endpoint.val = (reference left right).length - 1 - s.sample.val := by
        omega
      simpa [EndResult, returned] using upper

#print axioms public_end_agrees

end FirstSlice.PaperRepresentation
