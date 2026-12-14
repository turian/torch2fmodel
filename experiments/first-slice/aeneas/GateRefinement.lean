import PcmStart
import PcmBounds

open Aeneas Aeneas.Std Result

namespace FirstSlice.Extracted

private theorem natAbs_as_signed (x : Int) :
    (x.natAbs : Int) = if x < 0 then -x else x := by
  cases x <;> simp [Int.natAbs]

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
  step* <;> simp_all [natAbs_as_signed] <;> scalar_tac +split

/-- For every five Rust i16 arguments the extracted computation succeeds and
returns exactly the Bool used by the independent publications scanner. -/
theorem five_sample_hit_refines (a b c d e : I16) :
    pcm_start.five_sample_hit a b c d e ⦃ hit =>
      hit = PcmBounds.fiveSampleHit a.val b.val c.val d.val e.val ⦄ := by
  unfold pcm_start.five_sample_hit pcm_start.THRESHOLD PcmBounds.fiveSampleHit PcmBounds.fiveMagnitudeSum
  step* <;> simp_all <;> first | scalar_tac | omega

#print axioms pcm_magnitude_refines
#print axioms five_sample_hit_refines

end FirstSlice.Extracted
