import WindowSpec

open Aeneas Aeneas.Std

namespace FirstSlice.Historical

/-- Candidates are absolute starts of five samples wholly within [start, stop). -/
def FirstIn (ch : Slice I16) (start stop : Nat) : Option Usize → Prop
  | none => ∀ j, start ≤ j → j + 5 ≤ stop → Window.hits ch j = false
  | some k => start ≤ k.val ∧ k.val + 5 ≤ stop ∧ Window.hits ch k.val = true ∧
      ∀ j, start ≤ j → j < k.val → Window.hits ch j = false

end FirstSlice.Historical
