import Std

/-! Paper specification for two PEAQ Basic MOVs and the April 2020 score.
The algebraic definitions are polymorphic. Real interpretations must have the
usual ordered-field operations and the indicated real functions. Rat supplies
an executable exact instance for rational reduction-interface data. -/

namespace PaperFeatures

class EmbedRat (α : Type) where
  ofRat : Rat → α

instance : EmbedRat Rat := ⟨id⟩

abbrev Bands (α : Type) := Fin 109 → α

structure Stereo (α : Type) where
  left : α
  right : α
  deriving Repr, DecidableEq

structure Signals (α : Type) where
  ref : α
  test : α

/-- Mathematical arguments, with no default floating-point implementation. -/
structure EarFunctions (α : Type) where
  exp : α → α
  threeTenthsPower : α → α

structure BandMemory (α : Type) where
  filtered : α
  previousPower : α
  derivativeAverage : α
  powerAverage : α

abbrev EarMemory (α : Type) := Stereo (Signals (Bands (BandMemory α)))

structure WithExcitation (α : Type) where
  memory : BandMemory α
  excitation : α
  modulation : α

section Arithmetic

variable {α : Type} [EmbedRat α] [Add α] [Mul α] [Sub α] [Div α]
  [LT α] [DecidableLT α]

local notation "scalar" => (EmbedRat.ofRat : Rat → α)

private def larger (a b : α) : α := if a < b then b else a

private def absVal (a : α) : α := if a < scalar 0 then scalar 0 - a else a

def zeroBand : BandMemory α := ⟨scalar 0, scalar 0, scalar 0, scalar 0⟩

def zeroEar : EarMemory α :=
  let pair : Signals (Bands (BandMemory α)) := ⟨fun _ => zeroBand, fun _ => zeroBand⟩
  ⟨pair, pair⟩

private def lowPass (a previous current : α) : α :=
  a * previous + (scalar 1 - a) * current

/-- ITU eqs. 21, 24, 44 and 56. Caller supplies a positive centre frequency.
4 / 187.5 = 1024 / 48000 exactly. tau100 is in seconds. -/
private def decay (f : EarFunctions α) (centreHz tau100 : α) : α :=
  let tau := scalar (8/1000) + scalar 100 / centreHz * (tau100 - scalar (8/1000))
  f.exp (scalar (-1024/48000) / tau)

/-- ITU eqs. 22–23 and 54–57 after evaluating the coefficients and E2^0.3.
Inputs are nonnegative energies/powers, 0 ≤ aSpread,aMod < 1, and a reachable
(or zero) incoming state. The previous filtered value is Ef, not max(Ef,E2). -/
def updateBand (s : BandMemory α) (aSpread aMod e2 power : α) : WithExcitation α :=
  let filtered := lowPass aSpread s.filtered e2
  let derivative := scalar (48000/1024) * absVal (power - s.previousPower)
  let derivativeAverage := lowPass aMod s.derivativeAverage derivative
  let powerAverage := lowPass aMod s.powerAverage power
  let modulation := derivativeAverage / (scalar 1 + powerAverage / scalar (3/10))
  ⟨⟨filtered, power, derivativeAverage, powerAverage⟩, larger filtered e2, modulation⟩

inductive FirstSpreadIndex where
  | zeroPredecessor
  | zeroFilteredAtFirstIndex
  deriving Repr, DecidableEq

/-- Eq. 22 and the printed Ef[k,0]=0 use different index conventions in
possible zero-origin translations. Only the initial spread update varies here.
The modulation recurrence uses the same zero predecessor in both cases. -/
def firstBand (indexing : FirstSpreadIndex) (aSpread aMod e2 power : α) : WithExcitation α :=
  let v := updateBand zeroBand aSpread aMod e2 power
  match indexing with
  | .zeroPredecessor => v
  | .zeroFilteredAtFirstIndex =>
    let s := { v.memory with filtered := scalar 0 }
    { v with memory := s, excitation := larger (scalar 0) e2 }

/-- Full update from unsmeared excitation in one band and one signal stream. -/
def updateFromE2 (f : EarFunctions α) (centreHz e2 : α)
    (s : BandMemory α) : Option (WithExcitation α) :=
  if scalar 0 < centreHz then
    if e2 < scalar 0 then none else
      some (updateBand s (decay f centreHz (scalar (30/1000)))
        (decay f centreHz (scalar (50/1000))) e2 (f.threeTenthsPower e2))
  else none

/-- Lift a single-band transition over four independent memory banks. -/
def fourStreams {σ ι ο : Type} (update : Fin 109 → σ → ι → ο)
    (hist : Stereo (Signals (Bands σ))) (input : Stereo (Signals (Bands ι))) :
    Stereo (Signals (Bands ο)) :=
  let step := fun (s : Bands σ) (v : Bands ι) (k : Fin 109) => update k (s k) (v k)
  let pair := fun (s : Signals (Bands σ)) (v : Signals (Bands ι)) =>
    (⟨step s.ref v.ref, step s.test v.test⟩ : Signals (Bands ο))
  ⟨pair hist.left input.left, pair hist.right input.right⟩

/-- One band's inputs to eqs. 63–65. thresholdPower is E_Thres^0.3. -/
structure ModBand (α : Type) where
  referenceMod : α
  testMod : α
  referencePowerAverage : α
  thresholdPower : α

/-- Eq. 65 uses the reference smoothed power from eq. 55, not the
modulation derivative, the test power, or the time-spread excitation. -/
def modBandFromStates (f : EarFunctions α) (threshold : α)
    (v : Signals (WithExcitation α)) : Option (ModBand α) :=
  if threshold < scalar 0 then none else
    some ⟨v.ref.modulation, v.test.modulation, v.ref.memory.powerAverage,
      f.threeTenthsPower threshold⟩

structure Weighted (α : Type) where
  value : α
  weight : α
  deriving Repr, DecidableEq

/-- The zero difference at equality follows from the absolute numerator.
Table 10 has offset=negWt=1 and levWt=100 for AvgModDiff1B. -/
def frameModulation (bands : Bands (ModBand α)) : Option (Weighted α) := do
  let terms ← (List.ofFn bands).mapM fun b => do
    let weightDen := b.referencePowerAverage + scalar 100 * b.thresholdPower
    if b.referenceMod < scalar 0 || b.testMod < scalar 0 ||
        b.referencePowerAverage < scalar 0 || b.thresholdPower < scalar 0 then none
    else if scalar 0 < weightDen then
      some ((absVal (b.testMod - b.referenceMod) / (scalar 1 + b.referenceMod)),
        b.referencePowerAverage / weightDen)
    else none
  let x := terms.foldl (fun total b => total + b.1) (scalar 0)
  let w := terms.foldl (fun total b => total + b.2) (scalar 0)
  return ⟨scalar (100/109) * x, w⟩

/-- Eq. 90 for one channel on the already eligible frames. -/
def channelMean (frames : List (Weighted α)) : Option α :=
  let w := frames.foldl (fun total f => total + f.weight) (scalar 0)
  if scalar 0 < w then
    let wx := frames.foldl (fun total f => total + f.weight * f.value) (scalar 0)
    some (wx / w)
  else none

def avgModDiff1B (frames : List (Stereo (Weighted α))) : Option α := do
  let l ← channelMean (frames.map fun f => f.left)
  let r ← channelMean (frames.map fun f => f.right)
  return (l + r) / scalar 2

/-- Per-band p and q are supplied by the channel-local model (eqs. 73–78). -/
structure Detection (α : Type) where
  probability : α
  steps : α
  deriving Repr, DecidableEq

def poolBand (b : Stereo (Detection α)) : Detection α :=
  ⟨larger b.left.probability b.right.probability, larger b.left.steps b.right.steps⟩

/-- Eqs. 79–82. Carries the product of the probabilities of escaping detection. -/
def poolBands (bands : List (Stereo (Detection α))) : Detection α :=
  let pq := bands.foldl (fun (acc : α × α) b =>
    let z := poolBand b
    (acc.1 * (scalar 1 - z.probability), acc.2 + z.steps)) (scalar 1, scalar 0)
  ⟨scalar 1 - pq.1, pq.2⟩

def frameDetection (bands : Bands (Stereo (Detection α))) : Detection α :=
  poolBands (List.ofFn bands)

inductive NumeratorScope where
  | detectedFrames   -- interpretation in frozen English attributed to Kabal eq. 131
  | allValidFrames   -- ITU p. 64
  deriving Repr, DecidableEq

/-- A symbolic logarithm retains the exact value when it is irrational.
The positive-argument constructor is produced by adb only on its valid domain. -/
inductive AdbValue (α : Type) where
  | number (x : α)
  | log10 (argument : α)
  deriving Repr, DecidableEq

/-- Inputs are valid binaural frame summaries (0 ≤ P ≤ 1, Q ≥ 0).
An out-of-domain negative accumulated numerator with hits has no rule. -/
def adb (scope : NumeratorScope) (frames : List (Detection α)) : Option (AdbValue α) :=
  let hits := frames.filter fun f => decide (scalar (1/2) < f.probability)
  if hits.isEmpty then some (.number (scalar 0)) else
    let contributing := match scope with
      | .detectedFrames => hits
      | .allValidFrames => frames
    let q := contributing.foldl (fun total f => total + f.steps) (scalar 0)
    if scalar 0 < q then some (.log10 (q / scalar (hits.length : Rat)))
    else if q < scalar 0 then none
    else some (.number (scalar (-1/2)))

/-- April 2020, before limiting. x = AvgModDiff1B and d = ADBB. -/
def rawScore (x d : α) : α :=
  let t := scalar (-282/10000) * x - scalar (8628/10000)
  scalar (561345/10000) / (scalar 1 + t * t) - scalar (271451/10000) * d + scalar (863515/10000)

def clip100 (x : α) : α :=
  if x < scalar 0 then scalar 0 else if scalar 100 < x then scalar 100 else x

def calibrated (log10 : α → α) (x : α) (d : AdbValue α) : α :=
  let value := match d with
    | .number y => y
    | .log10 y => log10 y
  clip100 (rawScore x value)

end Arithmetic

inductive Origin where
  | fileStart
  | firstRetained
  deriving Repr, DecidableEq

def originFrame (o : Origin) (first : Nat) : Nat :=
  match o with
  | .fileStart => 0
  | .firstRetained => first

/-- Integer test on frame starts for the 0.5 s exclusion at 48 kHz. -/
def modulationEligible (clockOrigin frame : Nat) : Bool :=
  decide (clockOrigin * 1024 + 24000 ≤ frame * 1024)

structure Timed (α : Type) where
  index : Nat
  modulationEligible : Bool
  observation : α

/-- Contiguous retained span in absolute hop indices. 'incoming' is the
predecessor state at the chosen update origin. Feed pre-boundary or initial
delay frames through 'advance' whether or not their observations are averaged. -/
def scan {σ ι ο : Type} (history clock : Origin) (first count : Nat)
    (incoming : σ) (input : Nat → ι) (advance : σ → ι → σ × ο) : List (Timed ο) :=
  if count = 0 then [] else
    let start := originFrame history first
    let clockStart := originFrame clock first
    let result := (List.range (first + count - start)).foldl (fun (acc : σ × List (Timed ο)) i =>
      let n := start + i
      let (s, y) := advance acc.1 (input n)
      let rows := if n < first then acc.2 else ⟨n, modulationEligible clockStart n, y⟩ :: acc.2
      (s, rows)) (incoming, [])
    result.2.reverse

structure Frame (α : Type) where
  modulation : Option (Stereo (Weighted α))
  detection : Detection α

def frameFromBands {α : Type} [EmbedRat α] [Add α] [Mul α] [Sub α] [Div α]
    [LT α] [DecidableLT α] (modBands : Stereo (Bands (ModBand α)))
    (detBands : Bands (Stereo (Detection α))) : Frame α :=
  let observations := do
    let l ← frameModulation modBands.left
    let r ← frameModulation modBands.right
    return (⟨l, r⟩ : Stereo (Weighted α))
  ⟨observations, frameDetection detBands⟩

/-- ADB consumes every retained frame. Modulation first selects the eligible
frames, then requires both channel observations on each selected frame. -/
def reduce {α : Type} [EmbedRat α] [Add α] [Mul α] [Sub α] [Div α]
    [LT α] [DecidableLT α] (scope : NumeratorScope) (frames : List (Timed (Frame α))) :
    Option α × Option (AdbValue α) :=
  let eligible := frames.filter fun f => f.modulationEligible
  let weighted := eligible.mapM fun f => f.observation.modulation
  (weighted.bind avgModDiff1B, adb scope (frames.map fun f => f.observation.detection))

/-! Rational-interface evaluation of the exact logarithm, with *interval*
output, not a rounded rational asserted equal to log10. -/
structure Interval where
  lo : Rat
  hi : Rat
  deriving Repr, DecidableEq

/-- For x ≥ 1, bound ln(x) via 2 Σ t^(2j+1)/(2j+1), t = (x-1)/(x+1).
The tail is bounded by its geometric majorant. At least one term is used. -/
private def lnBoundsGEOne (x : Rat) (extraTerms : Nat) : Interval :=
  let t := (x - 1) / (x + 1)
  let n := extraTerms + 1
  let lower := (List.range n).foldl (fun total j =>
    total + 2 * t ^ (2 * j + 1) / ((2 * j + 1 : Nat) : Rat)) 0
  let m := 2 * n + 1
  let tail := 2 * t ^ m / ((m : Rat) * (1 - t * t))
  ⟨lower, lower + tail⟩

def log10Bounds (argument : Rat) (extraTerms : Nat) : Option Interval :=
  if argument ≤ 0 then none else
    let invert := decide (argument < 1)
    let positive := lnBoundsGEOne (if invert then 1 / argument else argument) extraTerms
    let base := lnBoundsGEOne 10 extraTerms
    let low := positive.lo / base.hi
    let high := positive.hi / base.lo
    if invert then some ⟨-high, -low⟩ else some ⟨low, high⟩

/-- Raw and clipped enclosures. The coefficient of ADB is negative, so the
upper ADB endpoint gives the lower score endpoint. -/
def scoreBounds (x : Rat) (d : AdbValue Rat) (extraTerms : Nat) : Option (Interval × Interval) := do
  let r ← match d with
    | .number v => some (⟨v, v⟩ : Interval)
    | .log10 a => log10Bounds a extraTerms
  let raw : Interval := ⟨rawScore x r.hi, rawScore x r.lo⟩
  return (raw, ⟨clip100 raw.lo, clip100 raw.hi⟩)

def scoreRetainedBounds (scope : NumeratorScope) (frames : List (Timed (Frame Rat)))
    (extraTerms : Nat) : Option (Interval × Interval) := do
  let (mx, md) := reduce scope frames
  let x ← mx
  let d ← md
  scoreBounds x d extraTerms

section Witnesses

example : avgModDiff1B
    ([⟨⟨2,1⟩,⟨8,9⟩⟩, ⟨⟨2,1⟩,⟨8,9⟩⟩] : List (Stereo (Weighted Rat))) = some 5 := by decide +kernel

example : avgModDiff1B ([⟨⟨2,0⟩,⟨8,9⟩⟩] : List (Stereo (Weighted Rat))) = none := by decide +kernel

example : poolBands ([⟨⟨2/5,0⟩,⟨0,3⟩⟩, ⟨⟨0,2⟩,⟨2/5,1⟩⟩] : List (Stereo (Detection Rat))) =
    ⟨16/25,5⟩ := by decide +kernel

example : adb .detectedFrames ([⟨1/2,9⟩] : List (Detection Rat)) = some (.number 0) := by decide +kernel

example : adb .detectedFrames ([⟨3/5,0⟩] : List (Detection Rat)) = some (.number (-1/2)) := by decide +kernel

example : adb .detectedFrames ([⟨3/5,2⟩, ⟨2/5,1⟩] : List (Detection Rat)) =
    some (.log10 2) := by decide +kernel

example : adb .allValidFrames ([⟨3/5,2⟩, ⟨2/5,1⟩] : List (Detection Rat)) =
    some (.log10 3) := by decide +kernel

example : (modulationEligible 0 40, modulationEligible 40 63, modulationEligible 40 64) =
    (true, false, true) := by decide +kernel

example : reduce .allValidFrames ([] : List (Timed (Frame Rat))) =
    (none, some (.number 0)) := by decide +kernel

example : reduce .detectedFrames ([⟨0, false, ⟨none, ⟨3/5,0⟩⟩⟩] : List (Timed (Frame Rat))) =
    (none, some (.number (-1/2))) := by decide +kernel

/-- The two switches vary independently with otherwise identical inputs.
A counter makes the number of performed history updates observable. -/
private def historyWitness (history clock : Origin) : List (Nat × Bool) :=
  let rows := scan history clock 40 1 (0 : Nat) (fun _ => (1 : Nat))
    (fun s v => (s + v, s + v))
  rows.map fun row => (row.observation, row.modulationEligible)

example : historyWitness .fileStart .fileStart = [(41, true)] := by decide +kernel
example : historyWitness .fileStart .firstRetained = [(41, false)] := by decide +kernel
example : historyWitness .firstRetained .fileStart = [(1, true)] := by decide +kernel
example : historyWitness .firstRetained .firstRetained = [(1, false)] := by decide +kernel

example : ((firstBand .zeroPredecessor (1/2 : Rat) (1/2) 1 1).memory.filtered,
    (firstBand .zeroFilteredAtFirstIndex (1/2 : Rat) (1/2) 1 1).memory.filtered) =
    (1/2, 0) := by decide +kernel

example : rawScore (686/141 : Rat) 1 = 1745473/20000 := by decide +kernel

example : clip100 (rawScore (0 : Rat) 0) = 100 := by decide +kernel

example : clip100 (rawScore (0 : Rat) 9) = 0 := by decide +kernel

end Witnesses
end PaperFeatures
