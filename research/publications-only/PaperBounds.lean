import Std

/- Publications-only candidate, 2026-12-14. No local compilation or kernel check.
   A coordinate is a sample instant shared by the stereo channels.
   Fin 65536 is an offset-binary mathematical representation of signed PCM16.
   A byte decoder must preserve the signed value before converting to this representation. -/
namespace PaperBounds

abbrev PCM16 := Fin 65536
abbrev Stereo := PCM16 × PCM16
abbrev Reference := List Stereo

def magnitude (s : PCM16) : Nat :=
  (Int.ofNat s.val - 32768).natAbs

def channelSum (window : Reference) (ch : Stereo → PCM16) : Nat :=
  (window.map (fun x => magnitude (ch x))).sum

def channelHit (window : Reference) (ch : Stereo → PCM16) : Bool :=
  decide (200 < channelSum window ch)

def stereoHit (window : Reference) : Bool :=
  channelHit window Prod.fst || channelHit window Prod.snd

/-- In-file windows only. For length below five, saturated Nat subtraction yields no starts. -/
def starts (r : Reference) : List Nat :=
  (List.range (r.length - 4)).filter (fun i => stereoHit ((r.drop i).take 5))

/-- Kabal §5.1 interpretation. Some (lo,hi) uses inclusive sample coordinates.
    none denotes an absent bound. It does not define a score. -/
def bounds (r : Reference) : Option (Nat × Nat) := do
  let hits := starts r
  let first ← hits.head?
  let last ← hits.getLast?
  return (first, last + 4)

/-- A candidate frame of width 2048 starting at s intersects [lo,hi].
    Caller supplies an existing, nonempty data interval and the candidate frame set. -/
def overlaps (lo hi s : Nat) : Bool :=
  decide (s ≤ hi ∧ lo < s + 2048)

def keep (b : Option (Nat × Nat)) (s : Nat) : Bool :=
  match b with
  | none => false
  | some (lo, hi) => overlaps lo hi s

theorem noBoundsNoFrames (s : Nat) : keep none s = false := rfl

theorem boundsUseOnlyRef (r : Reference) (t₁ t₂ : Reference) :
    (fun (_ : Reference) => bounds r) t₁ = (fun (_ : Reference) => bounds r) t₂ := rfl

def zero : PCM16 := ⟨32768, by decide⟩
def neg40 : PCM16 := ⟨32728, by decide⟩
def neg41 : PCM16 := ⟨32727, by decide⟩
def pos201 : PCM16 := ⟨32969, by decide⟩
def minValue : PCM16 := ⟨0, by decide⟩

example : magnitude minValue = 32768 := by decide
example : bounds (List.replicate 4 (pos201, zero)) = none := by decide
example : bounds (List.replicate 5 (neg40, neg40)) = none := by decide
example : bounds ((zero, neg41) :: List.replicate 4 (zero, neg40))
    = some (0, 4) := by decide
example : bounds (List.replicate 4 (zero, zero) ++ [(pos201, zero)]
                    ++ List.replicate 4 (zero, zero)) = some (0, 8) := by decide
example : keep (some (2048, 2056)) 0 = false := by decide
example : keep (some (2048, 2056)) 1024 = true := by decide
example : keep (some (2048, 2056)) 2048 = true := by decide
example : keep (some (2048, 2056)) 3072 = false := by decide

end PaperBounds
