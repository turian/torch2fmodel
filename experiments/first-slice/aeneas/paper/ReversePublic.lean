import PaperPublic
import UpperEndpoint

open Aeneas Aeneas.Std Result

namespace FirstSlice.PaperRepresentation

/-- Model of the caller's time reversal, with channel identities preserved. -/
def reverseSlice (s : Slice I16) : Slice I16 :=
  Slice.from s.val.reverse (by simpa only [List.length_reverse] using s.property)

@[simp] theorem reverseSlice_val (s : Slice I16) : (reverseSlice s).val = s.val.reverse :=
  Slice.from_val _ _

@[simp] theorem reverseSlice_len (s : Slice I16) : (reverseSlice s).len = s.len := by
  apply (UScalar.eq_equiv_bv_eq _ _).mpr
  apply BitVec.eq_of_toNat_eq
  change (reverseSlice s).len.val = s.len.val
  simp only [Slice.len_val, Slice.length, reverseSlice_val, List.length_reverse]

private theorem fiveSampleHit_reverse (a b c d e : Int) :
    PcmBounds.fiveSampleHit e d c b a = PcmBounds.fiveSampleHit a b c d e := by
  simp only [PcmBounds.fiveSampleHit, PcmBounds.fiveMagnitudeSum, Nat.add_assoc,
    Nat.add_comm, Nat.add_left_comm]

set_option maxHeartbeats 2000000 in
/-- Reflection reorders the five absolute values without changing their sum. -/
private theorem mirror_channel (ch : Slice I16) (i k : Nat)
    (indices : i + k + 5 = ch.val.length) :
    Window.hits (reverseSlice ch) k = Window.hits ch i := by
  have fi : i + 5 ≤ ch.val.length := by omega
  have fk : k + 5 ≤ ch.val.length := by omega
  have e0 : ch.val.length - 1 - k = i + 4 := by omega
  have e1 : ch.val.length - 1 - (k+1) = i + 3 := by omega
  have e2 : ch.val.length - 1 - (k+2) = i + 2 := by omega
  have e3 : ch.val.length - 1 - (k+3) = i + 1 := by omega
  have e4 : ch.val.length - 1 - (k+4) = i := by omega
  simp only [Window.hits, reverseSlice_val, List.length_reverse, fi, fk, ↓reduceDIte,
    List.getElem_reverse, e0, e1, e2, e3, e4]
  exact fiveSampleHit_reverse _ _ _ _ _

private theorem mirror_stereo (left right : Slice I16) (same : left.val.length = right.val.length)
    (i k : Nat) (indices : i + k + 5 = left.val.length) :
    Window.stereoHits (reverseSlice left) (reverseSlice right) k = Window.stereoHits left right i := by
  unfold Window.stereoHits
  rw [mirror_channel left i k indices, mirror_channel right i k (indices.trans same)]

private theorem qualifies_iff_stereo (l r : Slice I16) (same : l.val.length = r.val.length) (i : Nat) :
    PaperBounds.qualifies (reference l r) i ↔ Window.stereoHits l r i = true := by
  rw [← mem_starts_iff l r same i, PaperBounds.starts, List.mem_filter, List.mem_range]
  unfold PaperBounds.qualifies
  constructor <;> rintro ⟨full, hit⟩ <;> exact ⟨by omega, hit⟩

/-- The scanner returns a start in *reverse* time. A complete found window ends at
    N-1-sample in the original timeline. Absence propagates to the original bound. -/
def ReverseResult (ref : PaperBounds.Reference) : Option pcm_start.Start → Prop
  | none => PaperBounds.bounds ref = none
  | some s => s.sample.val + 5 ≤ ref.length ∧
      (PaperBounds.bounds ref).map Prod.snd = some (ref.length - 1 - s.sample.val)

theorem reverse_public_agrees (left right : Slice I16) (aligned : left.len = right.len) :
    pcm_start.publications_start (reverseSlice left) (reverseSlice right) ⦃ out =>
      Window.Success (ReverseResult (reference left right)) out ⦄ := by
  have same : left.val.length = right.val.length := congrArg (fun x : Usize => x.val) aligned
  have revAligned : (reverseSlice left).len = (reverseSlice right).len := by simpa only [reverseSlice_len] using aligned
  have len := reference_length left right same
  apply WP.spec_mono (Window.public_aligned _ _ revAligned)
  intro out spec
  cases out with
  | Err _ => exact spec.elim
  | Ok ans =>
    cases ans with
    | none =>
      change ∀ j, Window.stereoHits (reverseSlice left) (reverseSlice right) j = false at spec
      apply (PaperBounds.absent_iff_no_window _).mpr
      intro i qual
      have good := (qualifies_iff_stereo left right same i).mp qual
      have full := qual.1
      let k := left.val.length - i - 5
      have coords : i + k + 5 = left.val.length := by dsimp [k]; omega
      have mirrored := mirror_stereo left right same i k coords
      rw [spec k, good] at mirrored
      contradiction
    | some s =>
      obtain ⟨hit, before, _⟩ := spec
      let k := s.sample.val
      have full : k + 5 ≤ left.val.length := by
        by_contra h
        have hr : ¬ k + 5 ≤ right.val.length := by omega
        change Window.stereoHits (reverseSlice left) (reverseSlice right) k = true at hit
        simp [Window.stereoHits, Window.hits, h, hr] at hit
      let i := left.val.length - k - 5
      have coords : i + k + 5 = left.val.length := by dsimp [i]; omega
      have originalHit := (mirror_stereo left right same i k coords).symm.trans hit
      change k + 5 ≤ (reference left right).length ∧ _
      refine ⟨by omega, ?_⟩
      have high := (PaperBounds.high_iff_greatest (reference left right) i).mpr (by
        refine ⟨(qualifies_iff_stereo left right same i).mpr originalHit, ?_⟩
        intro j q
        by_contra h
        have fits := q.1
        let m := left.val.length - j - 5
        have jm : j + m + 5 = left.val.length := by dsimp [m]; omega
        have prior : m < k := by omega
        have yes := (mirror_stereo left right same j m jm).trans ((qualifies_iff_stereo left right same j).mp q)
        have no := before m prior
        simp [yes] at no)
      change (PaperBounds.bounds (reference left right)).map Prod.snd =
        some ((reference left right).length - 1 - k)
      simpa only [show (reference left right).length - 1 - k = i + 4 by omega] using high

#print axioms reverse_public_agrees
end FirstSlice.PaperRepresentation
