import ChannelSpec
import PcmStart

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Historical

/-- After changing the actual Rust loop guard to strict >, the last possible
window is skipped even though its mathematical five-sample gate is true. -/
theorem drops_last_window :
    pcm_start.mcgill_channel_start Window.witness 1#usize 6#usize ⦃ answer =>
      answer = none ∧ ¬FirstIn Window.witness 1 6 answer ⦄ := by
  have violates : ¬FirstIn Window.witness 1 6 none := by
    intro noHit
    have skipped := noHit 1 (by decide) (by decide)
    rw [Window.witness_qualifies] at skipped
    contradiction
  have exits : pcm_start.mcgill_channel_start_loop1.body Window.witness 6#usize 1#usize
      ⦃ flow => flow = .done none ⦄ := by
    unfold pcm_start.mcgill_channel_start_loop1.body pcm_start.WINDOW
    step with UScalar.sub_spec as ⟨tail, ht⟩
    split
    · exfalso
      scalar_tac
    · simp
  unfold pcm_start.mcgill_channel_start pcm_start.WINDOW
  step with UScalar.sub_spec as ⟨n, hn⟩
  split
  · exfalso
    scalar_tac
  · unfold pcm_start.mcgill_channel_start_loop1 loop
    apply WP.spec_bind exits
    rintro _ rfl
    simp [violates]

#print axioms drops_last_window

end FirstSlice.Historical
