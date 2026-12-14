import Public
import PaperBounds

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

/-- Change signed PCM amplitude to the offset-binary coordinate used by PaperBounds. -/
def encode (x : I16) : PaperBounds.PCM16 :=
  ⟨(x.val + 32768).toNat, by
    have hi : x.val ≤ 32767 := by scalar_tac
    omega⟩

theorem decode_encode (x : I16) : Int.ofNat (encode x).val - 32768 = x.val := by
  have lo : -32768 ≤ x.val := by scalar_tac
  have cast : Int.ofNat (x.val + 32768).toNat = x.val + 32768 :=
    Int.toNat_of_nonneg (by omega)
  change Int.ofNat (x.val + 32768).toNat - 32768 = x.val
  rw [cast]
  omega

@[simp] theorem magnitude_encode (x : I16) : PaperBounds.magnitude (encode x) = x.val.natAbs :=
  congrArg Int.natAbs (decode_encode x)

/-- Zip corresponding sample instants. All comparisons with the public scanner require alignment. -/
def reference (left right : Slice I16) : PaperBounds.Reference :=
  List.zipWith (fun l r => (encode l, encode r)) left.val right.val

theorem reference_length (left right : Slice I16) (aligned : left.val.length = right.val.length) :
    (reference left right).length = left.val.length := by
  simp [reference, aligned]

private theorem take_five {α : Type} (xs : List α) (i : Nat) (full : i + 5 ≤ xs.length) :
    (xs.drop i).take 5 =
      [xs[i]'(by omega), xs[i+1]'(by omega), xs[i+2]'(by omega),
       xs[i+3]'(by omega), xs[i+4]'(by omega)] := by
  rw [List.drop_eq_getElem_cons (l := xs) (i := i) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+1) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+2) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+3) (by omega),
    List.drop_eq_getElem_cons (l := xs) (i := i+4) (by omega)]
  rfl

/-- For every complete window, the frozen pairs-of-samples rule equals the planar gate. -/
theorem window_agrees (left right : Slice I16) (i : Nat)
    (hl : i+5 ≤ left.val.length) (hr : i+5 ≤ right.val.length) :
    PaperBounds.stereoHit (((reference left right).drop i).take 5) =
      Window.stereoHits left right i := by
  rw [reference, List.drop_zipWith, List.take_zipWith, take_five left.val i hl,
    take_five right.val i hr]
  simp [PaperBounds.stereoHit, PaperBounds.channelHit, PaperBounds.channelSum,
    Window.stereoHits, Window.hits, PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum,
    hl, hr, List.zipWith, Nat.add_assoc]

/-- The published finite search discards tails even when their individual samples are loud. -/
theorem mem_starts_iff (left right : Slice I16) (aligned : left.val.length = right.val.length)
    (i : Nat) : i ∈ PaperBounds.starts (reference left right) ↔ Window.stereoHits left right i = true := by
  have len := reference_length left right aligned
  by_cases full : i+5 ≤ left.val.length
  · have inRange : i < (reference left right).length - 4 := by omega
    simp [PaperBounds.starts, inRange, window_agrees left right i full (by omega)]
  · have outOfRange : ¬i < (reference left right).length - 4 := by omega
    have tail : ¬i+5 ≤ right.val.length := by omega
    simp [PaperBounds.starts, outOfRange, Window.stereoHits, Window.hits, full, tail]

/-- The frozen list of qualifying positions is unaffected by swapping both planar channels. -/
theorem starts_exchange (left right : Slice I16) (aligned : left.val.length = right.val.length) :
    PaperBounds.starts (reference left right) = PaperBounds.starts (reference right left) := by
  have ll := reference_length left right aligned
  have lr := reference_length right left aligned.symm
  unfold PaperBounds.starts
  rw [ll, lr, ← aligned]
  apply List.filter_congr
  intro i member
  have hin : i < left.val.length - 4 := List.mem_range.mp member
  rw [window_agrees left right i (by omega) (by omega),
    window_agrees right left i (by omega) (by omega)]
  exact Bool.or_comm _ _

-- Both signed extremes and zero use their unambiguous offset-binary values.
example : ((encode core.num.I16.MIN).val, (encode 0#i16).val, (encode core.num.I16.MAX).val) =
    (0, 32768, 65535) := by decide +kernel

private def silent : Slice I16 := Slice.from [0#i16, 0#i16, 0#i16, 0#i16, 0#i16] (by scalar_tac)
private def rightPulse : Slice I16 := Slice.from [0#i16, 0#i16, 0#i16, 0#i16, 201#i16] (by scalar_tac)

theorem right_only_controls :
    (PaperBounds.starts (reference silent rightPulse),
     PaperBounds.starts (reference rightPulse silent),
     PaperBounds.starts (reference silent silent)) = ([0], [0], []) := by decide +kernel

#print axioms decode_encode
#print axioms window_agrees
#print axioms mem_starts_iff
#print axioms starts_exchange
#print axioms right_only_controls

end FirstSlice.PaperRepresentation
