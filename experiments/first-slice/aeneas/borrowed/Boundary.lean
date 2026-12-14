import PcmStart

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Borrowed

/-- Input lengths govern the public error, independently of samples on either channel. -/
theorem unequal_lengths (left right : Slice I16) (h : left.len ≠ right.len) :
    pcm_start.publications_start left right = .ok (.Err ()) := by
  simp [pcm_start.publications_start, h]

/-- From any valid cursor with fewer than five samples remaining, the generated body exits. -/
theorem short_tail_body (left right : Slice I16) (i : Usize)
    (valid : i.val ≤ left.len.val) (short : left.len.val - i.val < 5) :
    pcm_start.publications_start_loop.body left right i ⦃ r => r = .done none ⦄ := by
  unfold pcm_start.publications_start_loop.body pcm_start.WINDOW
  step with UScalar.sub_spec as ⟨rem, hrem⟩
  split
  · exfalso
    scalar_tac
  · simp

/-- The loop computation itself terminates on every such short suffix. -/
theorem short_tail_loop (left right : Slice I16) (i : Usize)
    (valid : i.val ≤ left.len.val) (short : left.len.val - i.val < 5) :
    pcm_start.publications_start_loop left right i ⦃ r => r = none ⦄ := by
  unfold pcm_start.publications_start_loop loop
  apply WP.spec_bind (short_tail_body left right i valid short)
  rintro _ rfl
  simp

/-- Aligned pairs of any zero to four samples return the successful no-onset result. -/
theorem short_channels (left right : Slice I16) (aligned : left.len = right.len)
    (short : left.len.val < 5) :
    pcm_start.publications_start left right ⦃ r => r = .Ok none ⦄ := by
  have action : pcm_start.publications_start left right = (do
    let onset ← pcm_start.publications_start_loop left right 0#usize
    ok (.Ok onset)) := by simp [pcm_start.publications_start, aligned]
  rw [action]
  apply WP.spec_bind (short_tail_loop left right 0#usize (by scalar_tac) (by scalar_tac))
  rintro _ rfl
  simp

/-- A general postcondition lets the exit report its own checked frame scalar. -/
theorem scan_to (left right : Slice I16) (start : Usize) (stop : Nat)
    (P : Option pcm_start.Start → Prop) (within : start.val ≤ stop)
    (skips : ∀ i : Usize, start.val ≤ i.val → i.val < stop →
      pcm_start.publications_start_loop.body left right i ⦃ r =>
        match r with
        | .cont j => j.val = i.val + 1
        | .done _ => False ⦄)
    (exits : ∀ i : Usize, i.val = stop →
      pcm_start.publications_start_loop.body left right i ⦃ r =>
        match r with | .done ans => P ans | .cont _ => False ⦄) :
    pcm_start.publications_start_loop left right start ⦃ ans => P ans ⦄ := by
  unfold pcm_start.publications_start_loop
  apply loop.spec_decr_nat (fun i : Usize => stop - i.val)
    (fun i => start.val ≤ i.val ∧ i.val ≤ stop) P
  · intro i hi
    by_cases before : i.val < stop
    · apply WP.spec_mono (skips i hi.1 before)
      intro flow result
      cases flow with
      | done ans => exact result.elim
      | cont j =>
        change j.val = i.val + 1 at result
        change (start.val ≤ j.val ∧ j.val ≤ stop) ∧ stop - j.val < stop - i.val
        omega
    · apply WP.spec_mono (exits i (by omega))
      intro flow result
      cases flow with
      | done ans => exact result
      | cont j => exact result.elim
  · exact ⟨Nat.le_refl _, within⟩

/-- Sufficiency of a finite sequence of one-sample skips followed by an exit.
The premises are about the actual extracted loop body on the supplied channels. -/
theorem scanned_prefix (left right : Slice I16) (start : Usize) (stop : Nat)
    (answer : Option pcm_start.Start) (within : start.val ≤ stop)
    (skips : ∀ i : Usize, start.val ≤ i.val → i.val < stop →
      pcm_start.publications_start_loop.body left right i ⦃ r =>
        match r with
        | .cont j => j.val = i.val + 1
        | .done _ => False ⦄)
    (exits : ∀ i : Usize, i.val = stop →
      pcm_start.publications_start_loop.body left right i ⦃ r => r = .done answer ⦄) :
    pcm_start.publications_start_loop left right start ⦃ r => r = answer ⦄ := by
  apply scan_to left right start stop (· = answer) within skips
  intro i atStop
  apply WP.spec_mono (exits i atStop)
  rintro _ rfl
  rfl

#print axioms unequal_lengths
#print axioms short_tail_body
#print axioms short_tail_loop
#print axioms short_channels
#print axioms scanned_prefix

end FirstSlice.Borrowed
