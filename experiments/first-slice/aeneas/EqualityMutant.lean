import PcmStart

open Aeneas Aeneas.Std Result

/-- The regenerated non-strict gate accepts five 40-count samples. -/
example : pcm_start.five_sample_hit 40#i16 40#i16 40#i16 40#i16 40#i16
    ⦃ hit => hit = true ⦄ := by
  unfold pcm_start.five_sample_hit pcm_start.pcm_magnitude pcm_start.THRESHOLD
  step* <;> scalar_tac
