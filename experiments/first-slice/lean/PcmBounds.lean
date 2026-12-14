import Std

/-!
The reference is a finite sequence of aligned, decoded stereo PCM16 samples.
Each pair represents one sample instant at 48 kHz. We use the complete,
unpadded windows and inclusive endpoints of `research/publications-only/spec.md`,
§ “Reference samples and frame coordinates”. The gate uses one channel at a
time. The sample exchange theorems quantify over every such reference,
including short and silent recordings.
-/
namespace FirstSlice.PcmBounds

abbrev Stereo := Int16 × Int16
abbrev Reference := List Stereo

/-- Widen before taking the absolute value so that −32768 has magnitude 32768. -/
def magnitude (x : Int16) : Nat := x.toInt.natAbs

/-- Exact mathematical sum in PCM counts, independent of a fixed-width accumulator. -/
def fiveMagnitudeSum (a b c d e : Int) : Nat :=
  a.natAbs + b.natAbs + c.natAbs + d.natAbs + e.natAbs

/-- Aeneas integers and decoded samples can both use this unbounded-integer contract. -/
def fiveSampleHit (a b c d e : Int) : Bool :=
  decide (200 < fiveMagnitudeSum a b c d e)

private theorem pcm16MagnitudeBound (x : Int) (lo : -32768 ≤ x) (hi : x ≤ 32767) :
    x.natAbs ≤ 32768 := by
  cases x <;> simp_all [Int.natAbs] <;> omega

/-- Even five copies of the signed minimum are safe to accumulate in signed 32 bits. -/
theorem fiveMagnitudeSum_le (a b c d e : Int)
    (ha : -32768 ≤ a ∧ a ≤ 32767) (hb : -32768 ≤ b ∧ b ≤ 32767)
    (hc : -32768 ≤ c ∧ c ≤ 32767) (hd : -32768 ≤ d ∧ d ≤ 32767)
    (he : -32768 ≤ e ∧ e ≤ 32767) :
    fiveMagnitudeSum a b c d e ≤ 163840 := by
  have := pcm16MagnitudeBound a ha.1 ha.2
  have := pcm16MagnitudeBound b hb.1 hb.2
  have := pcm16MagnitudeBound c hc.1 hc.2
  have := pcm16MagnitudeBound d hd.1 hd.2
  have := pcm16MagnitudeBound e he.1 he.2
  unfold fiveMagnitudeSum
  omega

/-- Test the first five samples of one channel. A partial window has no hit. -/
def channelHit (ch : Stereo → Int16) : Reference → Bool
  | a :: b :: c :: d :: e :: _ =>
    fiveSampleHit (ch a).toInt (ch b).toInt (ch c).toInt (ch d).toInt (ch e).toInt
  | _ => false

def qualifies (suffix : Reference) : Bool :=
  channelHit Prod.fst suffix || channelHit Prod.snd suffix

/-- Enumerate all qualifying window starts in order, counting from `index`. -/
def scan (index : Nat) : Reference → List Nat
  | [] => []
  | sample :: tail =>
    let rest := scan (index + 1) tail
    if qualifies (sample :: tail) then index :: rest else rest

def starts (r : Reference) : List Nat := scan 0 r

def endpoints (hits : List Nat) : Option (Nat × Nat) := do
  let first ← hits.head?
  let last ← hits.getLast?
  return (first, last + 4)

def bounds (r : Reference) : Option (Nat × Nat) := endpoints (starts r)

def exchange (s : Stereo) : Stereo := (s.2, s.1)

theorem channelHit_exchange (ch : Stereo → Int16) : ∀ suffix : Reference,
    channelHit ch (suffix.map exchange) = channelHit (fun s => ch (exchange s)) suffix
  | [] => rfl
  | [_] => rfl
  | [_, _] => rfl
  | [_, _, _] => rfl
  | [_, _, _, _] => rfl
  | _ :: _ :: _ :: _ :: _ :: _ => rfl

theorem qualifies_exchange (suffix : Reference) :
    qualifies (suffix.map exchange) = qualifies suffix := by
  unfold qualifies
  simp only [channelHit_exchange]
  exact Bool.or_comm _ _

theorem scan_exchange (r : Reference) (index : Nat) :
    scan index (r.map exchange) = scan index r := by
  induction r generalizing index with
  | nil => rfl
  | cons sample tail ih =>
    change (if qualifies ((sample :: tail).map exchange) then
              index :: scan (index + 1) (tail.map exchange)
            else scan (index + 1) (tail.map exchange)) =
           (if qualifies (sample :: tail) then index :: scan (index + 1) tail
            else scan (index + 1) tail)
    rw [qualifies_exchange, ih]

theorem starts_exchange (r : Reference) : starts (r.map exchange) = starts r :=
  scan_exchange r 0

theorem bounds_exchange (r : Reference) : bounds (r.map exchange) = bounds r :=
  congrArg endpoints (starts_exchange r)

theorem signedMinimum : magnitude (-32768) = 32768 := by decide

/-- Both individual sums equal 200. Pooling channels or admitting equality would accept. -/
theorem thresholdEquality : bounds (List.replicate 5 (-40, -40)) = none := by decide

/-- The right channel alone exceeds 200 by one unit. -/
theorem rightChannelHit : bounds ((0, -41) :: List.replicate 4 (0, -40)) = some (0, 4) := by
  decide

theorem incompleteWindow : bounds (List.replicate 4 (0, -32768)) = none := by decide

/-- At index 6 the impulse lies in five complete windows, starting at indices 2 through 6. -/
def impulse : Reference := List.replicate 6 (0, 0) ++ [(0, -201)] ++ List.replicate 6 (0, 0)

theorem impulseStarts : starts impulse = [2, 3, 4, 5, 6] := by decide
theorem impulseBounds : bounds impulse = some (2, 10) := by decide

#print axioms qualifies_exchange
#print axioms starts_exchange
#print axioms bounds_exchange
#print axioms fiveMagnitudeSum_le
#print axioms signedMinimum
#print axioms thresholdEquality
#print axioms rightChannelHit
#print axioms incompleteWindow
#print axioms impulseStarts
#print axioms impulseBounds

end FirstSlice.PcmBounds
