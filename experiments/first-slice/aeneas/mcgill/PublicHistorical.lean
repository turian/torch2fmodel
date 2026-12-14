import Outer
import ShortTail
import McGillWinning

open Aeneas Aeneas.Std Result

namespace FirstSlice.Historical

def Qualifies (ch : Slice I16) (i : Nat) : Prop :=
  i + 5 ≤ ch.val.length ∧ Window.hits ch i = true

private theorem channel_gate (ch : Slice I16) (long : 5 ≤ ch.val.length) : ChannelGate ch := by
  intro b e valid within edge quiet
  by_cases full : b.val + 5 ≤ e.val
  · exact complete_channel_first ch b e full within
  · have last : e.val = ch.val.length := by omega
    have missed : Window.hits ch (e.val - 5) = false :=
      quiet (e.val - 5) (by omega) (by omega)
    apply WP.spec_mono (covered_short_none ch b e last (by omega) valid (by omega) missed)
    rintro _ rfl
    intro j ha hb
    omega

private theorem local_first (ch : Slice I16) (b : Usize) (a : Option Usize)
    (aligned : b.val % 2044 = 0)
    (localHit : FirstIn ch b.val (min (b.val + 2048) ch.val.length) a) :
    McGillBlock.First (fun j => McGillBlock.block j = McGillBlock.block b.val ∧ Qualifies ch j)
      (Values a) := by
  have grid : 2044 * McGillBlock.block b.val = b.val := by unfold McGillBlock.block; omega
  have sameBlock (j : Nat) :
      (b.val ≤ j ∧ j + 5 ≤ min (b.val + 2048) ch.val.length) ↔
      (McGillBlock.block j = McGillBlock.block b.val ∧ j + 5 ≤ ch.val.length) := by
    have rel := McGillBlock.complete_window_in_block ch.val.length (McGillBlock.block b.val) j
    rw [grid] at rel
    omega
  cases a with
  | none =>
    intro j hj
    obtain ⟨lo, hi⟩ := (sameBlock j).mpr ⟨hj.1, hj.2.1⟩
    exact Bool.noConfusion ((localHit j lo hi).symm.trans hj.2.2)
  | some k =>
    obtain ⟨lo, hi, yes, prior⟩ := localHit
    obtain ⟨same, full⟩ := (sameBlock k.val).mp ⟨lo, hi⟩
    refine ⟨⟨same, full, yes⟩, ?_⟩
    intro j hj
    by_contra! before
    have low := ((sameBlock j).mpr ⟨hj.1, hj.2.1⟩).1
    exact Bool.noConfusion ((prior j low before).symm.trans hj.2.2)

def Observed : pcm_start.McGillStart → Option Nat
  | .ZeroSentinel => none
  | .Hit s _ _ _ => some s.sample.val

/-- For equal-length decoded channels with at least five samples, the historical
Rust result matches the independent selection from the channels' first complete
qualifying windows. The output tag distinguishes a hit at zero from absence. -/
theorem public_onset (l r : Slice I16) (aligned : l.len = r.len) (long : 5 ≤ l.val.length)
    (firstL firstR : Option Nat)
    (fl : McGillBlock.First (Qualifies l) firstL) (fr : McGillBlock.First (Qualifies r) firstR) :
    pcm_start.mcgill_start l r ⦃ out => match out with
      | .Err _ => False
      | .Ok x => BlockReport l r x ∧ Observed x = McGillBlock.onset firstL firstR ⦄ := by
  have equal : r.val.length = l.val.length := (congrArg (fun k : Usize => k.val) aligned).symm
  apply WP.spec_mono (public_blocks l r aligned (channel_gate l long) (channel_gate r (by omega)))
  intro out report
  cases out with
  | Err _ => exact report.elim
  | Ok x =>
    refine ⟨report, ?_⟩
    cases x with
    | ZeroSentinel =>
      obtain ⟨ql, qr⟩ := report
      have absent (ch : Slice I16) (f : Option Nat) (first : McGillBlock.First (Qualifies ch) f)
          (quiet : QuietBefore ch ch.val.length) : f = none := by
        cases f with
        | none => rfl
        | some i =>
          have good : Qualifies ch i := first.1
          have missed := quiet i (by have := good.1; omega) good.1
          exact Bool.noConfusion (missed.symm.trans good.2)
      rw [absent l firstL fl ql, absent r firstR fr qr]
      rfl
    | Hit s b al ar =>
      obtain ⟨⟨grid, _, ql, qr⟩, _, hL, hR, picked, _⟩ := report
      have earlier : ∀ j, j < b.val → ¬(Qualifies l j ∨ Qualifies r j) := by
        intro j before active
        rcases active with h | h
        · exact Bool.noConfusion ((ql j before h.1).symm.trans h.2)
        · exact Bool.noConfusion ((qr j before h.1).symm.trans h.2)
      have present : Values al ≠ none ∨ Values ar ≠ none := by
        cases al <;> cases ar <;> simp_all [Later, Values]
      have h := McGillBlock.onset_of_winning (Qualifies l) (Qualifies r) firstL firstR
        (Values al) (Values ar) b.val fl fr grid earlier (local_first l b al grid hL)
        (local_first r b ar grid (by simpa only [equal] using hR)) present
      have last : McGillBlock.latest (Values al) (Values ar) = Later al ar := by
        cases al <;> cases ar <;> rfl
      exact (h.trans (last.trans picked)).symm

/-- There are always mathematical first-hit options. For a present onset, the
returned sample is at most 2,043 instants later than the earliest channel. -/
theorem public_refines (l r : Slice I16) (aligned : l.len = r.len) (long : 5 ≤ l.val.length) :
    pcm_start.mcgill_start l r ⦃ out => match out with
      | .Err _ => False
      | .Ok x => ∃ firstL firstR, McGillBlock.First (Qualifies l) firstL ∧
          McGillBlock.First (Qualifies r) firstR ∧ BlockReport l r x ∧
          Observed x = McGillBlock.onset firstL firstR ∧
          ∀ k p, Observed x = some k → McGillBlock.paperOnset firstL firstR = some p →
            p ≤ k ∧ k ≤ p + 2043 ⦄ := by
  obtain ⟨a, ha⟩ := McGillBlock.first_exists (Qualifies l)
  obtain ⟨b, hb⟩ := McGillBlock.first_exists (Qualifies r)
  apply WP.spec_mono (public_onset l r aligned long a b ha hb)
  intro out h
  cases out with
  | Err _ => exact h.elim
  | Ok x =>
    obtain ⟨block, same⟩ := h
    exact ⟨a, b, ha, hb, block, same, fun k p actual earliest =>
      McGillBlock.onset_delay a b k p (same.symm.trans actual) earliest⟩

#print axioms public_refines
#print axioms public_onset

end FirstSlice.Historical
