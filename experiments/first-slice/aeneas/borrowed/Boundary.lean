import PcmStart

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Borrowed

/-- Input lengths govern the public error, independently of samples on either channel. -/
theorem unequal_lengths (left right : Slice I16) (h : left.len ≠ right.len) :
    pcm_start.publications_start left right = .ok (.Err ()) := by
  simp [pcm_start.publications_start, h]

/-- With fewer than five samples, the initial loop body exits without reading a channel. -/
theorem short_initial_body (left right : Slice I16) (h : left.len.val < 5) :
    pcm_start.publications_start_loop.body left right 0#usize = .ok (.done none) := by
  unfold pcm_start.publications_start_loop.body pcm_start.WINDOW
  step* <;> simp_all <;> scalar_tac +split

#print axioms unequal_lengths
#print axioms short_initial_body

end FirstSlice.Borrowed
