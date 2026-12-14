import PcmStart

open Aeneas Aeneas.Std Result

namespace FirstSlice.Borrowed

/-- This changed result witnesses the Rust mutation on its entire affected domain. -/
theorem mutant_accepts_unequal (left right : Slice I16) (h : left.len ≠ right.len) :
    pcm_start.publications_start left right = .ok (.Ok none) := by
  simp [pcm_start.publications_start, h]

end FirstSlice.Borrowed
