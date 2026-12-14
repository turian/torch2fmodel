import Aeneas
import PcmBounds

open Aeneas Aeneas.Std

namespace FirstSlice.Window

/-- Interpret complete windows by mathematical list indices and unbounded PCM counts. -/
def hits (ch : Slice I16) (i : Nat) : Bool :=
  if h : i + 5 ≤ ch.val.length then
    PcmBounds.fiveSampleHit (ch.val[i]'(by omega)).val (ch.val[i + 1]'(by omega)).val
      (ch.val[i + 2]'(by omega)).val (ch.val[i + 3]'(by omega)).val (ch.val[i + 4]'(by omega)).val
  else false

/-- The fifth relative sample is audible while absolute position four is silent. -/
def witness : Slice I16 := Slice.from [0#i16, 0#i16, 0#i16, 0#i16, 0#i16, 201#i16] (by scalar_tac)

theorem witness_qualifies : hits witness 1 = true := by
  simp [hits, witness, PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum]

end FirstSlice.Window
