import MagnitudeRefinement
import PcmBounds

open Aeneas Aeneas.Std Result

namespace FirstSlice.Extracted

/-- For every five Rust i16 arguments the extracted computation succeeds and
returns exactly the Bool used by the independent publications scanner. -/
theorem five_sample_hit_refines (a b c d e : I16) :
    pcm_start.five_sample_hit a b c d e ⦃ hit =>
      hit = PcmBounds.fiveSampleHit a.val b.val c.val d.val e.val ⦄ := by
  unfold pcm_start.five_sample_hit pcm_start.THRESHOLD PcmBounds.fiveSampleHit PcmBounds.fiveMagnitudeSum
  step*

#print axioms pcm_magnitude_refines
#print axioms five_sample_hit_refines

end FirstSlice.Extracted
