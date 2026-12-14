import WindowSpec
import GateRefinement

open Aeneas Aeneas.Std Result
open FirstSlice

attribute [local step] Extracted.five_sample_hit_refines

/-- The freshly extracted mutant reads four relative samples and the absolute element four. -/
private theorem changed_window (ch : Slice I16) (i : Usize) (full : i.val + 5 ≤ ch.val.length) :
    pcm_start.full_window_hit ch i ⦃ r =>
      r = PcmBounds.fiveSampleHit (ch.val[i.val]'(by omega)).val
        (ch.val[i.val + 1]'(by omega)).val (ch.val[i.val + 2]'(by omega)).val
        (ch.val[i.val + 3]'(by omega)).val (ch.val[4]'(by omega)).val ⦄ := by
  have bound := ch.property
  unfold pcm_start.full_window_hit
  step*

/-- The regenerated absolute-index helper misses the actual reference hit at cursor one. -/
example : pcm_start.full_window_hit Window.witness 1#usize ⦃ r => r = false ⦄ := by
  have run := changed_window Window.witness 1#usize (by simp [Window.witness])
  simpa [Window.witness, PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum] using run
