import Channel

open Aeneas Aeneas.Std Result ControlFlow

namespace FirstSlice.Historical

abbrev Values (x : Option Usize) : Option Nat := x.map (fun k => k.val)

def Later : Option Usize → Option Usize → Option Nat
  | some l, some r => some (max l.val r.val)
  | some l, none => some l.val
  | none, r => Values r

def QuietBefore (ch : Slice I16) (b : Nat) : Prop :=
  ∀ j, j < b → j + 5 ≤ ch.val.length → Window.hits ch j = false

def Cursor (l r : Slice I16) (b : Usize) : Prop :=
  b.val % 2044 = 0 ∧ b.val ≤ l.val.length ∧ QuietBefore l b.val ∧ QuietBefore r b.val

def BlockReport (l r : Slice I16) : pcm_start.McGillStart → Prop
  | .ZeroSentinel => QuietBefore l l.val.length ∧ QuietBefore r r.val.length
  | .Hit s b al ar =>
    Cursor l r b ∧ b.val < l.val.length ∧
    FirstIn l b.val (min (b.val + 2048) l.val.length) al ∧
    FirstIn r b.val (min (b.val + 2048) l.val.length) ar ∧
    Later al ar = some s.sample.val ∧ s.frame.val = s.sample.val / 1024

private def choose (al ar : Option Usize) : Result (Option Usize) :=
  match al with
  | none => match ar with | none => ok none | some _ => ok ar
  | some x => do
    let s ← match ar with
      | none => ok x
      | some y => if x > y then ok x else ok y
    ok (some s)

private theorem choose_spec (al ar : Option Usize) :
    choose al ar ⦃ s => Values s = Later al ar ⦄ := by
  cases al with
  | none => cases ar <;> simp [choose, Later, Values]
  | some x =>
    cases ar with
    | none => simp [choose, Later, Values]
    | some y =>
      dsimp only [choose]
      split
      · have le : y.val ≤ x.val := by scalar_tac
        simp [Later, Values, Nat.max_eq_left le]
      · have le : x.val ≤ y.val := by scalar_tac
        simp [Later, Values, Nat.max_eq_right le]

private theorem block_end (l : Slice I16) (b remaining : Usize)
    (valid : b.val ≤ l.val.length) (remEq : remaining.val = l.val.length - b.val) :
    (if remaining > pcm_start.BLOCK then b + pcm_start.BLOCK else ok l.len)
      ⦃ e => e.val = min (b.val + 2048) l.val.length ⦄ := by
  have size := l.property
  have lenEq : l.len.val = l.val.length := rfl
  unfold pcm_start.BLOCK
  split
  · have fits : b.val + 2048 ≤ l.val.length := by scalar_tac
    step*
  · have last : l.val.length ≤ b.val + 2048 := by scalar_tac
    simp [Nat.min_eq_right last, lenEq]

private theorem later_none {al ar : Option Usize} (h : Later al ar = none) :
    al = none ∧ ar = none := by
  cases al <;> cases ar <;> simp_all [Later, Values]

private theorem extend_quiet (ch : Slice I16) (b n : Nat)
    (old : QuietBefore ch b) (miss : FirstIn ch b (min (b + 2048) ch.val.length) none)
    (span : n ≤ b + 2044) : QuietBefore ch n := by
  intro j lt full
  by_cases prior : j < b
  · exact old j prior full
  · exact miss j (by omega) (by omega)

/-- The range oracle is discharged for each input channel by the complete and short-tail lemmas. -/
def ChannelGate (ch : Slice I16) : Prop :=
  ∀ (b e : Usize), b.val ≤ e.val → e.val ≤ ch.val.length →
    (e.val = min (b.val + 2048) ch.val.length) → QuietBefore ch b.val →
    pcm_start.mcgill_channel_start ch b e ⦃ a => FirstIn ch b.val e.val a ⦄

theorem public_blocks (l r : Slice I16) (aligned : l.len = r.len)
    (leftGate : ChannelGate l) (rightGate : ChannelGate r) :
    pcm_start.mcgill_start l r ⦃ out =>
      match out with | .Err _ => False | .Ok x => BlockReport l r x ⦄ := by
  have lenL : l.len.val = l.val.length := rfl
  have equal : r.val.length = l.val.length := (congrArg (fun k : Usize => k.val) aligned).symm
  have size := l.property
  have outer : pcm_start.mcgill_start_loop l r 0#usize ⦃ ans => BlockReport l r ans ⦄ := by
    unfold pcm_start.mcgill_start_loop
    apply loop.spec_decr_nat (fun b : Usize => l.val.length - b.val) (Cursor l r)
      (BlockReport l r)
    · intro b cursor
      obtain ⟨grid, valid, beforeL, beforeR⟩ := cursor
      dsimp only [pcm_start.mcgill_start_loop.body]
      split
      · have inside : b.val < l.val.length := by scalar_tac
        step with UScalar.sub_spec as ⟨remaining, remEq⟩
        apply WP.spec_bind (block_end l b remaining valid (by omega))
        intro e edge
        apply WP.spec_bind (leftGate b e (by omega) (by omega) edge beforeL)
        intro al hL
        apply WP.spec_bind (rightGate b e (by omega) (by omega) (by omega) beforeR)
        intro ar hR
        apply WP.spec_bind (choose_spec al ar)
        intro sample selected
        cases sample with
        | none =>
          obtain ⟨rfl, rfl⟩ := later_none selected.symm
          have missL : FirstIn l b.val (min (b.val + 2048) l.val.length) none := edge ▸ hL
          have missR : FirstIn r b.val (min (b.val + 2048) r.val.length) none := by
            simpa only [equal, ←edge] using hR
          have stride : pcm_start.STRIDE ⦃ k => k.val = 2044 ⦄ := by
            unfold pcm_start.STRIDE pcm_start.WINDOW pcm_start.BLOCK
            step*
          apply WP.spec_bind stride
          intro strideVal strideEq
          split
          · have span : l.val.length ≤ b.val + 2044 := by scalar_tac
            have lastL := extend_quiet l _ _ beforeL missL span
            have lastR := extend_quiet r _ r.val.length beforeR missR (by omega)
            simpa [BlockReport] using And.intro lastL lastR
          · have more : b.val + 2044 < l.val.length := by scalar_tac
            step with UScalar.add_spec as ⟨next, nextEq⟩
            have nextL := extend_quiet l _ next.val beforeL missL (by omega)
            have nextR := extend_quiet r _ next.val beforeR missR (by omega)
            have advance : Cursor l r next ∧ l.val.length - next.val < l.val.length - b.val :=
              ⟨⟨by omega, by omega, nextL, nextR⟩, by omega⟩
            simpa using advance
        | some s =>
          unfold pcm_start.HOP
          have hop : s / 1024#usize ⦃ q => q.val = s.val / 1024 ⦄ := by
            step* <;> scalar_tac
          apply WP.spec_bind hop
          intro frame frameEq
          have result : BlockReport l r (.Hit ⟨s, frame⟩ b al ar) :=
            ⟨⟨grid, valid, beforeL, beforeR⟩, inside, edge ▸ hL, edge ▸ hR, selected.symm, frameEq⟩
          simpa using result
      · have atEnd : b.val = l.val.length := by scalar_tac
        have lastL : QuietBefore l l.val.length := atEnd ▸ beforeL
        have lastR : QuietBefore r r.val.length := by simpa only [equal, ←atEnd] using beforeR
        simpa [BlockReport] using And.intro lastL lastR
    · exact ⟨by decide, by simp, fun j lt => by simp at lt, fun j lt => by simp at lt⟩
  have action : pcm_start.mcgill_start l r = (do
    let ans ← pcm_start.mcgill_start_loop l r 0#usize
    ok (.Ok ans)) := by simp [pcm_start.mcgill_start, aligned]
  rw [action]
  apply WP.spec_bind outer
  intro x hx
  simpa using hx

#print axioms public_blocks

end FirstSlice.Historical
