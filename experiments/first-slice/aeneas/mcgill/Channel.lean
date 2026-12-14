import ChannelSpec
import Window

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Historical

/-- The complete-window branch in the extracted historical Rust helper terminates
and returns the least qualifying start in the supplied range or reports no hit. -/
theorem complete_channel_first (ch : Slice I16) (start stop : Usize)
    (full : start.val + 5 ≤ stop.val) (within : stop.val ≤ ch.val.length) :
    pcm_start.mcgill_channel_start ch start stop ⦃ answer => FirstIn ch start.val stop.val answer ⦄ := by
  unfold pcm_start.mcgill_channel_start pcm_start.WINDOW
  step with UScalar.sub_spec as ⟨remaining, remEq⟩
  split
  · exfalso
    scalar_tac
  · unfold pcm_start.mcgill_channel_start_loop1
    let inv (i : Usize) := start.val ≤ i.val ∧ i.val ≤ stop.val ∧
      ∀ j, start.val ≤ j → j < i.val → Window.hits ch j = false
    apply loop.spec_decr_nat (fun i : Usize => stop.val - i.val) inv
      (FirstIn ch start.val stop.val)
    · intro i hi
      obtain ⟨lower, upper, prior⟩ := hi
      unfold pcm_start.mcgill_channel_start_loop1.body pcm_start.WINDOW
      step with UScalar.sub_spec as ⟨tail, tailEq⟩
      split
      · have fits : i.val + 5 ≤ stop.val := by scalar_tac
        apply WP.spec_bind (Window.full_window_hit_refines ch i (by omega))
        rintro _ rfl
        cases h : Window.hits ch i.val with
        | true =>
          simp [FirstIn, lower, fits, h]
          exact prior
        | false =>
          rw [ite_eq_right (by decide : ¬(false = true))]
          step with UScalar.add_spec as ⟨next, nextEq⟩
          have advance : inv next ∧ stop.val - next.val < stop.val - i.val := by
            refine ⟨⟨by omega, by omega, ?_⟩, by omega⟩
            intro j lo lt
            by_cases same : j = i.val
            · simpa [same] using h
            · exact prior j lo (by omega)
          simpa using advance
      · have short : stop.val < i.val + 5 := by scalar_tac
        have noHit : FirstIn ch start.val stop.val none := by
          intro j lo fits
          exact prior j lo (by omega)
        simpa using noHit
    · exact ⟨by omega, by omega, fun _ lo lt => by omega⟩

#print axioms complete_channel_first

end FirstSlice.Historical
