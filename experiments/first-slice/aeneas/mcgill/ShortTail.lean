import Window
import MagnitudeRefinement

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Historical

private def magAt (ch : Slice I16) (i : Nat) : Nat :=
  if h : i < ch.val.length then (ch.val[i]'h).val.natAbs else 0

/-- Sum the last k magnitudes ending just before stop. Dropping the current
    sample from the unpaid sum supplies exactly one loop iteration's budget. -/
private def tailSum (ch : Slice I16) (stop : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => magAt ch (stop - (k + 1)) + tailSum ch stop k

private theorem tailSum_mono (ch : Slice I16) (stop : Nat) {k n : Nat} (le : k ≤ n) :
    tailSum ch stop k ≤ tailSum ch stop n := by
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (Nat.le_add_left _ _)

private theorem budget_of_miss (ch : Slice I16) (stop : Nat)
    (length : 5 ≤ stop) (inside : stop ≤ ch.val.length)
    (miss : Window.hits ch (stop - 5) = false) : tailSum ch stop 5 ≤ 200 := by
  let k := stop - 5
  have full : k + 5 ≤ ch.val.length := by dsimp [k]; omega
  change Window.hits ch k = false at miss
  unfold Window.hits at miss
  rw [dite_eq_left full] at miss
  unfold PcmBounds.fiveSampleHit at miss
  have bound := of_decide_eq_false miss
  unfold PcmBounds.fiveMagnitudeSum at bound
  have eq0 : stop - 5 = k := rfl
  have eq1 : stop - 4 = k + 1 := by dsimp [k]; omega
  have eq2 : stop - 3 = k + 2 := by dsimp [k]; omega
  have eq3 : stop - 2 = k + 3 := by dsimp [k]; omega
  have eq4 : stop - 1 = k + 4 := by dsimp [k]; omega
  simp (disch := omega) only [tailSum, eq0, eq1, eq2, eq3, eq4, magAt, dite_eq_left,
    Nat.add_zero]
  omega

/-- In a file containing a complete window, a final short block lies within
    the file's last five samples. If their full-window gate missed, the actual
    extracted Rust partial-sum branch also succeeds and returns no hit. -/
theorem covered_short_none (ch : Slice I16) (begin stop : Usize)
    (endLen : stop.val = ch.val.length) (length : 5 ≤ stop.val)
    (valid : begin.val ≤ stop.val) (short : stop.val < begin.val + 5)
    (miss : Window.hits ch (stop.val - 5) = false) :
    pcm_start.mcgill_channel_start ch begin stop ⦃ ans => ans = none ⦄ := by
  have total := budget_of_miss ch stop.val length endLen.le miss
  have initial := tailSum_mono ch stop.val (show stop.val - begin.val ≤ 5 by omega)
  let inv (s : Usize × I32) : Prop :=
    s.1.val ≤ stop.val ∧ 0 ≤ s.2.val ∧
    s.2.val + (tailSum ch stop.val (stop.val - s.1.val) : Int) ≤ 200
  have loop_ok : pcm_start.mcgill_channel_start_loop0 ch stop begin 0#i32
      ⦃ sum => sum.val ≤ 200 ⦄ := by
    unfold pcm_start.mcgill_channel_start_loop0
    apply loop.spec_decr_nat (fun s : Usize × I32 => stop.val - s.1.val) inv
      (fun sum : I32 => sum.val ≤ 200)
    · rintro ⟨i, sum⟩ ⟨limit, nonneg, budget⟩
      change sum.val + (tailSum ch stop.val (stop.val - i.val) : Int) ≤ 200 at budget
      change i.val ≤ stop.val at limit
      change 0 ≤ sum.val at nonneg
      change pcm_start.mcgill_channel_start_loop0.body ch stop i sum ⦃ _ => _ ⦄
      unfold pcm_start.mcgill_channel_start_loop0.body
      by_cases active : i < stop
      · rw [ite_eq_left active]
        have before : i.val < stop.val := active
        have fits : i.val < ch.val.length := by omega
        let rest := stop.val - (i.val + 1)
        have minus : stop.val - i.val = rest + 1 := by dsimp [rest]; omega
        have here : stop.val - (rest + 1) = i.val := by omega
        rw [minus, tailSum, here, magAt, dite_eq_left fits] at budget
        apply WP.spec_bind (Slice.index_usize_spec ch i fits)
        rintro _ rfl
        apply WP.spec_bind (Extracted.pcm_magnitude_refines (ch.val[i.val]'fits))
        rintro mag ⟨magEq, magNonneg, _⟩
        have small : sum.val + mag.val ≤ 200 := by omega
        apply WP.spec_bind (IScalar.add_spec (x := sum) (y := mag) (by scalar_tac) (by scalar_tac))
        rintro sum' sumEq
        apply WP.spec_bind (UScalar.add_spec (x := i) (y := 1#usize) (by scalar_tac))
        rintro next nextEq
        have one : (1#usize).val = 1 := by scalar_tac
        rw [one] at nextEq
        have advance : inv (next, sum') ∧ stop.val - next.val < stop.val - i.val := by
          have remaining : stop.val - next.val = rest := by dsimp [rest]; omega
          change (next.val ≤ stop.val ∧ 0 ≤ sum'.val ∧
            sum'.val + (tailSum ch stop.val (stop.val - next.val) : Int) ≤ 200) ∧ _
          rw [remaining]
          omega
        simpa using advance
      · rw [ite_eq_right active]
        have done_ : i.val = stop.val := by scalar_tac
        simp [done_, tailSum] at budget
        simpa using budget
    · change begin.val ≤ stop.val ∧ 0 ≤ (0 : Int) ∧
          (0 : Int) + (tailSum ch stop.val (stop.val - begin.val) : Int) ≤ 200
      omega
  unfold pcm_start.mcgill_channel_start pcm_start.WINDOW
  step with UScalar.sub_spec as ⟨remaining, remEq⟩
  split
  · apply WP.spec_bind loop_ok
    intro sum bounded
    unfold pcm_start.THRESHOLD
    split
    · exfalso; scalar_tac
    · simp
  · exfalso; scalar_tac

#print axioms covered_short_none

end FirstSlice.Historical
