import Std

namespace FirstSlice.Frame

/-- Frame `n` on the zero-origin grid spans `[1024*n, 1024*n + 2048)`. -/
def Covers (n i : Nat) : Prop := 1024 * n ≤ i ∧ i < 1024 * n + 2048

instance (n i : Nat) : Decidable (Covers n i) := by unfold Covers; infer_instance

/-- Zero-origin frame index. Natural subtraction saturates at zero. -/
def earliest (i : Nat) : Nat := i / 1024 - 1

theorem earliest_covers (i : Nat) : Covers (earliest i) i := by
  unfold Covers earliest
  constructor <;> omega

theorem earliest_le_of_covers {n i : Nat} (h : Covers n i) : earliest i ≤ n := by
  unfold Covers at h
  unfold earliest
  omega

theorem at1023 : earliest 1023 = 0 ∧ Covers 0 1023 ∧ ¬ Covers 1 1023 := by decide
theorem at1024 : earliest 1024 = 0 ∧ Covers 0 1024 ∧ Covers 1 1024 := by decide
theorem at2047 : earliest 2047 = 0 ∧ Covers 0 2047 ∧ Covers 1 2047 := by decide
theorem at2048 : earliest 2048 = 1 ∧ ¬ Covers 0 2048 ∧ Covers 1 2048 := by decide

#print axioms earliest_covers
#print axioms earliest_le_of_covers

end FirstSlice.Frame
