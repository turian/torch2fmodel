import PcmStart

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Borrowed

/-- Input lengths govern the public error, independently of samples on either channel. -/
theorem unequal_lengths (left right : Slice I16) (h : left.len ≠ right.len) :
    pcm_start.publications_start left right = .ok (.Err ()) := by
  simp [pcm_start.publications_start, h]

/-- From any valid cursor with fewer than five samples remaining, the generated body exits. -/
theorem short_tail_body (left right : Slice I16) (i : Usize)
    (valid : i.val ≤ left.len.val) (short : left.len.val - i.val < 5) :
    pcm_start.publications_start_loop.body left right i ⦃ r => r = .done none ⦄ := by
  unfold pcm_start.publications_start_loop.body pcm_start.WINDOW
  step with UScalar.sub_spec as ⟨rem, hrem⟩
  split
  · exfalso
    scalar_tac
  · simp

/-- The loop computation itself terminates on every such short suffix. -/
theorem short_tail_loop (left right : Slice I16) (i : Usize)
    (valid : i.val ≤ left.len.val) (short : left.len.val - i.val < 5) :
    pcm_start.publications_start_loop left right i ⦃ r => r = none ⦄ := by
  unfold pcm_start.publications_start_loop loop
  apply WP.spec_bind (short_tail_body left right i valid short)
  rintro _ rfl
  simp

/-- Aligned pairs of any zero to four samples return the successful no-onset result. -/
theorem short_channels (left right : Slice I16) (aligned : left.len = right.len)
    (short : left.len.val < 5) :
    pcm_start.publications_start left right ⦃ r => r = .Ok none ⦄ := by
  simp only [pcm_start.publications_start, aligned, bne_self, Bool.false_eq_true, if_false]
  apply WP.spec_bind (short_tail_loop left right 0#usize (by scalar_tac) (by scalar_tac))
  rintro _ rfl
  simp

#print axioms unequal_lengths
#print axioms short_tail_body
#print axioms short_tail_loop
#print axioms short_channels

end FirstSlice.Borrowed
