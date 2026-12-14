import WindowSpec
import GateRefinement

open Aeneas Aeneas.Std Result
open FirstSlice

attribute [local step] Extracted.five_sample_hit_refines

/-- The regenerated absolute-index helper misses the actual reference hit at cursor one. -/
example : pcm_start.full_window_hit Window.witness 1#usize ⦃ r => r = false ⦄ := by
  unfold pcm_start.full_window_hit Window.witness
  step*
  simp_all [PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum]
