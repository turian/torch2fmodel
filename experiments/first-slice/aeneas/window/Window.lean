import WindowSpec
import GateRefinement

open Aeneas Aeneas.Std Result

namespace FirstSlice.Window

attribute [local step] Extracted.five_sample_hit_refines

/-- A complete mathematical window suffices for every Rust read and checked offset to succeed. -/
theorem full_window_hit_refines (ch : Slice I16) (i : Usize)
    (complete : i.val + 5 ≤ ch.val.length) :
    pcm_start.full_window_hit ch i ⦃ r => r = hits ch i.val ⦄ := by
  have bound := ch.property
  unfold pcm_start.full_window_hit hits
  simp only [if_pos complete]
  step*
  simp_all

#print axioms full_window_hit_refines

/-- The original extracted helper reports the relative fifth sample at cursor one. -/
theorem original_witness : pcm_start.full_window_hit witness 1#usize ⦃ r => r = true ⦄ := by
  have run := full_window_hit_refines witness 1#usize (by simp [witness])
  simpa [witness_qualifies] using run

end FirstSlice.Window
