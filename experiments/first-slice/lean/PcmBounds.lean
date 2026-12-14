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

/-- The window at `i` qualifies, and every earlier window in the reference fails.
This predicate can be applied to the output of any scanner on the same PCM. -/
def FirstWindow (r : Reference) (i : Nat) : Prop :=
  qualifies (r.drop i) = true ∧ ∀ j, j < i → qualifies (r.drop j) = false

private theorem firstWindow_zero (r : Reference) :
    FirstWindow r 0 ↔ qualifies r = true := by
  simp [FirstWindow]

private theorem firstWindow_succ (x : Stereo) (xs : Reference) (i : Nat) :
    FirstWindow (x :: xs) (i + 1) ↔
      qualifies (x :: xs) = false ∧ FirstWindow xs i := by
  constructor
  · rintro ⟨hit, earlier⟩
    exact ⟨earlier 0 (Nat.zero_lt_succ i), hit,
      fun j hj => earlier (j + 1) (Nat.succ_lt_succ hj)⟩
  · rintro ⟨skip, hit, earlier⟩
    refine ⟨hit, ?_⟩
    intro j hj
    cases j with
    | zero => exact skip
    | succ j => exact earlier j (Nat.lt_of_succ_lt_succ hj)

private theorem scan_head_lower (r : Reference) (base k : Nat)
    (found : (scan base r).head? = some k) : base ≤ k := by
  induction r generalizing base with
  | nil => simp [scan] at found
  | cons x xs ih =>
    cases h : qualifies (x :: xs) with
    | false =>
      have next : (scan (base + 1) xs).head? = some k := by
        simpa [scan, h] using found
      exact Nat.le_trans (Nat.le_succ base) (ih (base + 1) next)
    | true =>
      have eqn : base = k := by simpa [scan, h] using found
      omega

private theorem scan_head_firstWindow (r : Reference) (base i : Nat) :
    (scan base r).head? = some (base + i) ↔ FirstWindow r i := by
  induction r generalizing base i with
  | nil => simp [scan, FirstWindow, qualifies, channelHit]
  | cons x xs ih =>
    cases h : qualifies (x :: xs) with
    | false =>
      cases i with
      | zero =>
        rw [firstWindow_zero]
        constructor
        · intro found
          have next : (scan (base + 1) xs).head? = some base := by
            simpa [scan, h] using found
          have lower := scan_head_lower xs (base + 1) base next
          omega
        · intro hit
          simp [h] at hit
      | succ i =>
        have step : (scan base (x :: xs)).head? = (scan (base + 1) xs).head? := by
          simp [scan, h]
        have shift : base + (i + 1) = (base + 1) + i := by omega
        rw [step, shift, ih, firstWindow_succ]
        simp [h]
    | true =>
      cases i with
      | zero => simp [scan, h, firstWindow_zero]
      | succ i =>
        rw [firstWindow_succ]
        constructor
        · intro found
          simp [scan, h] at found
        · rintro ⟨skip, _⟩
          simp [h] at skip

/-- The first result characterizes the earliest qualifying complete window on any
finite reference, including lists with multiple disjoint runs of activity. -/
theorem starts_head_some_iff (r : Reference) (i : Nat) :
    (starts r).head? = some i ↔ FirstWindow r i := by
  simpa [starts] using scan_head_firstWindow r 0 i

private theorem all_miss_cons (x : Stereo) (xs : Reference) :
    (∀ i, qualifies ((x :: xs).drop i) = false) ↔
      qualifies (x :: xs) = false ∧ ∀ i, qualifies (xs.drop i) = false := by
  constructor
  · intro misses
    exact ⟨misses 0, fun i => misses (i + 1)⟩
  · rintro ⟨skip, misses⟩ i
    cases i with
    | zero => exact skip
    | succ i => exact misses i

private theorem scan_head_none (r : Reference) (base : Nat) :
    (scan base r).head? = none ↔ ∀ i, qualifies (r.drop i) = false := by
  induction r generalizing base with
  | nil => simp [scan, qualifies, channelHit]
  | cons x xs ih =>
    rw [all_miss_cons]
    cases h : qualifies (x :: xs) <;> simp [scan, h, ih]

/-- A silent or too-short reference has the same meaning as any other reference
on which no channel has a qualifying window. -/
theorem starts_head_none_iff (r : Reference) :
    (starts r).head? = none ↔ ∀ i, qualifies (r.drop i) = false :=
  scan_head_none r 0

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

/-- After at least four silent samples, the first complete window containing a
left-channel 201 ends at that sample. The later samples can be arbitrary. -/
private theorem firstWindow_before201 (n : Nat) (tail : Reference) :
    FirstWindow (List.replicate (n + 4) (0, 0) ++ ((201, 0) :: tail)) n := by
  induction n with
  | zero =>
    apply (firstWindow_zero _).2
    rfl
  | succ n ih =>
    rw [show n + 1 + 4 = (n + 4) + 1 by omega, List.replicate_succ,
      List.cons_append, firstWindow_succ]
    refine ⟨?_, ih⟩
    change qualifies ((0, 0) :: (List.replicate n.succ.succ.succ.succ (0, 0) ++
      ((201, 0) :: tail))) = false
    rw [List.replicate_succ, List.replicate_succ, List.replicate_succ, List.replicate_succ] <;> rfl

private def silentHopTail : Reference := List.replicate 1019 (0, 0)

private def beforeLoud (silent : Nat) (tail : Reference) : Reference :=
  List.replicate silent (0, 0) ++ ((201, 0) :: tail)

/-- A 2048-sample reference with 201 at 1024–1028 first qualifies four samples before 1024. -/
theorem five201At1024 :
    (starts (beforeLoud 1024 (List.replicate 4 (201, 0) ++ silentHopTail))).head? = some 1020 :=
  (starts_head_some_iff _ _).2
    (firstWindow_before201 1020 (List.replicate 4 (201, 0) ++ silentHopTail))

/-- Moving the first 201 to 1028 puts the first qualifying window exactly at the hop. -/
theorem single201At1028 :
    (starts (beforeLoud 1028 silentHopTail)).head? = some 1024 :=
  (starts_head_some_iff _ _).2 (firstWindow_before201 1024 silentHopTail)

#print axioms qualifies_exchange
#print axioms starts_exchange
#print axioms bounds_exchange
#print axioms fiveMagnitudeSum_le
#print axioms starts_head_some_iff
#print axioms starts_head_none_iff
#print axioms signedMinimum
#print axioms thresholdEquality
#print axioms rightChannelHit
#print axioms incompleteWindow
#print axioms impulseStarts
#print axioms impulseBounds
#print axioms five201At1024
#print axioms single201At1028

end FirstSlice.PcmBounds
