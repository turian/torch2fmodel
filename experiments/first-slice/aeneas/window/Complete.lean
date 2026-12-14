import Window
import Frame

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Window

def stereoHits (left right : Slice I16) (i : Nat) : Bool := hits left i || hits right i

def HitAt (i : Usize) : ControlFlow Usize (Option pcm_start.Start) → Prop
  | .done (some s) => s.sample = i ∧ s.frame.val = Frame.earliest i.val
  | _ => False

def SkipAt (i : Usize) : ControlFlow Usize (Option pcm_start.Start) → Prop
  | .cont j => j.val = i.val + 1
  | _ => False

/-- The duplicated return expression of the generated Rust left/right hit branches. -/
private def frameAction (i : Usize) : Result (ControlFlow Usize (Option pcm_start.Start)) := do
  let hop ← i / pcm_start.HOP
  if hop = 0#usize then ok (.done (some ⟨i, 0#usize⟩))
  else
    let frame ← hop - 1#usize
    ok (.done (some ⟨i, frame⟩))

private theorem frameAction_spec (i : Usize) : frameAction i ⦃ r => HitAt i r ⦄ := by
  unfold frameAction pcm_start.HOP
  step*
  all_goals simp_all [HitAt, Frame.earliest] <;> scalar_tac

theorem complete_body (left right : Slice I16) (i : Usize)
    (leftFull : i.val + 5 ≤ left.val.length) (rightFull : i.val + 5 ≤ right.val.length) :
    pcm_start.publications_start_loop.body left right i ⦃ r =>
      if stereoHits left right i.val then HitAt i r else SkipAt i r ⦄ := by
  have len : left.len.val = left.val.length := by first | rfl | simp
  have bound := left.property
  unfold pcm_start.publications_start_loop.body pcm_start.WINDOW stereoHits
  step with UScalar.sub_spec as ⟨rem, hrem⟩
  split
  · apply WP.spec_bind (full_window_hit_refines left i leftFull)
    rintro _ rfl
    cases hL : hits left i.val with
    | true => exact frameAction_spec i
    | false =>
      apply WP.spec_bind (full_window_hit_refines right i rightFull)
      rintro _ rfl
      cases hR : hits right i.val with
      | true => exact frameAction_spec i
      | false =>
        step*
        all_goals simp_all [SkipAt] <;> scalar_tac
  · exfalso
    scalar_tac

#print axioms complete_body

end FirstSlice.Window
