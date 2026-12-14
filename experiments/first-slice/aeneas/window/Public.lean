import Complete
import Boundary
import Mathlib.Data.Nat.Find

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Window

private theorem lenValue (s : Slice I16) : s.len.val = s.val.length := rfl

private theorem aligned_length (left right : Slice I16) (aligned : left.len = right.len) :
    left.val.length = right.val.length := by
  simpa only [lenValue] using congrArg (fun u : Usize => u.val) aligned

def Success (P : Option pcm_start.Start → Prop) :
    core.result.Result (Option pcm_start.Start) pcm_start.LengthMismatch → Prop
  | .Ok ans => P ans
  | .Err _ => False

private theorem public_of_loop (left right : Slice I16) (aligned : left.len = right.len)
    (P : Option pcm_start.Start → Prop)
    (run : pcm_start.publications_start_loop left right 0#usize ⦃ ans => P ans ⦄) :
    pcm_start.publications_start left right ⦃ r => Success P r ⦄ := by
  have action : pcm_start.publications_start left right = (do
    let onset ← pcm_start.publications_start_loop left right 0#usize
    ok (.Ok onset)) := by simp [pcm_start.publications_start, aligned]
  rw [action]
  apply WP.spec_bind run
  intro ans post
  simpa [Success] using post

private theorem skip_miss (left right : Slice I16) (i : Usize)
    (equalLen : left.val.length = right.val.length) (full : i.val + 5 ≤ left.val.length)
    (miss : stereoHits left right i.val = false) :
    pcm_start.publications_start_loop.body left right i ⦃ r =>
      match r with
      | .cont j => j.val = i.val + 1
      | .done _ => False ⦄ := by
  apply WP.spec_mono (complete_body left right i full (by omega))
  intro flow result
  have skipped : SkipAt i flow := by simpa [miss] using result
  cases flow with
  | cont j => exact skipped
  | done _ => exact skipped.elim

def AtSample (k : Nat) : Option pcm_start.Start → Prop
  | some s => s.sample.val = k ∧ s.frame.val = Frame.earliest k
  | none => False

/-- Every aligned pair with an earliest mathematical hit returns that sample and frame. -/
theorem public_first (left right : Slice I16) (aligned : left.len = right.len) (k : Nat)
    (hit : stereoHits left right k = true)
    (earlier : ∀ j : Nat, j < k → stereoHits left right j = false) :
    pcm_start.publications_start left right ⦃ r => Success (AtSample k) r ⦄ := by
  have equalLen := aligned_length left right aligned
  have full : k + 5 ≤ left.val.length := by
    by_contra h
    have hR : ¬ k + 5 ≤ right.val.length := by omega
    simp [stereoHits, hits, h, hR] at hit
  apply public_of_loop left right aligned
  apply Borrowed.scan_to left right 0#usize k (AtSample k) (by simp)
  · intro i _ prior
    exact skip_miss left right i equalLen (by omega) (earlier i.val prior)
  · intro i atStop
    apply WP.spec_mono (complete_body left right i (by omega) (by omega))
    intro flow result
    have found : HitAt i flow := by simpa [atStop, hit] using result
    cases flow with
    | cont j => exact found.elim
    | done ans =>
      cases ans with
      | none => exact found.elim
      | some s =>
        obtain ⟨same, frame⟩ := found
        exact ⟨by rw [same, atStop], by simpa only [atStop] using frame⟩

/-- When every mathematical window misses, the public function returns success with no onset. -/
theorem public_none (left right : Slice I16) (aligned : left.len = right.len)
    (misses : ∀ j : Nat, stereoHits left right j = false) :
    pcm_start.publications_start left right ⦃ r => Success (· = none) r ⦄ := by
  have equalLen := aligned_length left right aligned
  apply public_of_loop left right aligned
  apply Borrowed.scan_to left right 0#usize (left.val.length - 4) (· = none) (by simp)
  · intro i _ prior
    exact skip_miss left right i equalLen (by omega) (misses i.val)
  · intro i atStop
    apply WP.spec_mono (Borrowed.short_tail_body left right i
      (by rw [lenValue]; omega) (by rw [lenValue]; omega))
    rintro _ rfl
    rfl

def CorrectStart (left right : Slice I16) : Option pcm_start.Start → Prop
  | none => ∀ j : Nat, stereoHits left right j = false
  | some s => stereoHits left right s.sample.val = true ∧
      (∀ j : Nat, j < s.sample.val → stereoHits left right j = false) ∧
      s.frame.val = Frame.earliest s.sample.val

/-- Every aligned pair returns a successful no-hit result or its first qualifying sample and frame. -/
theorem public_aligned (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_start left right ⦃ r => Success (CorrectStart left right) r ⦄ := by
  by_cases anyHit : ∃ k : Nat, stereoHits left right k = true
  · let k := Nat.find anyHit
    have hit : stereoHits left right k = true := Nat.find_spec anyHit
    have earlier : ∀ j : Nat, j < k → stereoHits left right j = false := by
      intro j before
      cases eq : stereoHits left right j with
      | false => rfl
      | true => exact (Nat.find_min anyHit before eq).elim
    apply WP.spec_mono (public_first left right aligned k hit earlier)
    intro out post
    cases out with
    | Err _ => exact post.elim
    | Ok ans =>
      cases ans with
      | none => exact post.elim
      | some s =>
        obtain ⟨idx, frame⟩ := post
        change stereoHits left right s.sample.val = true ∧
          (∀ j : Nat, j < s.sample.val → stereoHits left right j = false) ∧
          s.frame.val = Frame.earliest s.sample.val
        rw [idx]
        exact ⟨hit, earlier, frame⟩
  · have misses (j : Nat) : stereoHits left right j = false := by
      cases eq : stereoHits left right j with
      | false => rfl
      | true => exact (anyHit ⟨j, eq⟩).elim
    apply WP.spec_mono (public_none left right aligned misses)
    intro out post
    cases out with
    | Err _ => exact post.elim
    | Ok ans =>
      change ans = none at post
      subst ans
      exact misses

#print axioms public_aligned
#print axioms public_first
#print axioms public_none

end FirstSlice.Window
