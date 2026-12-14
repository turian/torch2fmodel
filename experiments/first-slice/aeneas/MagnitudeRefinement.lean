import PcmStart

open Aeneas Aeneas.Std Result

namespace FirstSlice.Extracted

/-- Successful widening and negation return the exact unbounded PCM magnitude. -/
@[step]
theorem pcm_magnitude_refines (sample : I16) :
    pcm_start.pcm_magnitude sample ⦃ r =>
      r.val = (sample.val.natAbs : Int) ∧ 0 ≤ r.val ∧ r.val ≤ 32768 ⦄ := by
  have lower : -32768 ≤ sample.val := by scalar_tac
  have upper : sample.val ≤ 32767 := by scalar_tac
  have castValue : (IScalar.cast .I32 sample).val = sample.val :=
    IScalar.val_mod_pow_greater_numBits .I32 sample (by decide)
  unfold pcm_start.pcm_magnitude
  step*
  simp_all
  scalar_tac +split

end FirstSlice.Extracted
