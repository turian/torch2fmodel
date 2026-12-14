import Std

/-!
# Time processing and FFT in ITU-R BS.1387-1 (2001)

Annex 2, §2.1.2 and §2.1.3, printed pp. 35–36, equations (1)–(6).
The first paragraph on p. 35 gives the sampling rate for the tone constructor.

This is a specification over an explicit scalar interpretation. For the published
mathematical meaning, supply real arithmetic and real elementary functions. The
structure carries operations only. The finite index proofs and structural
properties below do not assume a concrete transcendental evaluator.
-/

namespace PaperSpectrum

universe u

abbrev Waveform (R : Type u) := Nat → R
abbrev FrameOffset := Fin 2048
/-- One full period of DFT lines, a representation choice for equation (4). -/
abbrev FrequencyBin := Fin 2048

/-- Equation (1), p. 35. -/
def sampleIndex (n : Nat) (k : FrameOffset) : Nat := 1024 * n + k.val

def frameSample {R : Type u} (x : Waveform R) (n : Nat) (k : FrameOffset) : R :=
  x (sampleIndex n k)

def firstHalf (r : Fin 1024) : FrameOffset :=
  ⟨r.val, Nat.lt_trans r.isLt (by decide)⟩

def secondHalf (r : Fin 1024) : FrameOffset :=
  ⟨1024 + r.val, by have h := r.isLt; omega⟩

theorem adjacentFrameOverlap (n : Nat) (r : Fin 1024) :
    sampleIndex n (secondHalf r) = sampleIndex (n + 1) (firstHalf r) := by
  simp [sampleIndex, secondHalf, firstHalf, Nat.mul_succ, Nat.add_assoc]

theorem adjacentFrameSample {R : Type u} (x : Waveform R) (n : Nat) (r : Fin 1024) :
    frameSample x n (secondHalf r) = frameSample x (n + 1) (firstHalf r) :=
  congrArg x (adjacentFrameOverlap n r)

example : sampleIndex 0 1024 = sampleIndex 1 0 := by decide
example : sampleIndex 9 2047 = 11263 := by decide

/-- Optional complete-frame adapter for a finite file. Equation (1) supplies
the indices, while choosing to omit partial frames is an interface convention. -/
def completeFrameCount (length : Nat) : Nat :=
  if length < 2048 then 0 else (length - 2048) / 1024 + 1

example : completeFrameCount 2047 = 0 := by decide
example : completeFrameCount 2048 = 1 := by decide
example : completeFrameCount 3071 = 1 := by decide
example : completeFrameCount 3072 = 2 := by decide
example : completeFrameCount 11264 = 10 := by decide

/-- A sine or cosine takes a numerator and a positive denominator in turns.
The caller also supplies the scalar square root and base-ten exponential.
No floating-point type, complex FFT routine, or precalibrated factor is built in. -/
structure ScalarOps (R : Type u) where
  ofNat : Nat → R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  div : R → R → R
  neg : R → R
  sqrt : R → R
  exp10 : R → R
  cosTurns : Nat → Nat → R
  sinTurns : Nat → Nat → R
  max : R → R → R

structure Coefficient (R : Type u) where
  re : R
  im : R

variable {R : Type u}

/-- Equation (2), p. 35. The argument reduction by full turns makes
the two Hann endpoints use exactly the same cosine argument. -/
def hann (a : ScalarOps R) (k : FrameOffset) : R :=
  let prefactor := a.mul (a.div (a.ofNat 1) (a.ofNat 2))
                         (a.sqrt (a.div (a.ofNat 8) (a.ofNat 3)))
  a.mul prefactor (a.sub (a.ofNat 1) (a.cosTurns (k.val % 2047) 2047))

theorem hannEndpoints (a : ScalarOps R) : hann a 0 = hann a 2047 := rfl

theorem hannAt512 (a : ScalarOps R) :
    hann a 512 =
      a.mul (a.mul (a.div (a.ofNat 1) (a.ofNat 2))
                   (a.sqrt (a.div (a.ofNat 8) (a.ofNat 3))))
            (a.sub (a.ofNat 1) (a.cosTurns 512 2047)) := rfl

/-- Equation (3), p. 35. -/
def windowedSample (a : ScalarOps R) (x : Waveform R) (n : Nat) (k : FrameOffset) : R :=
  a.mul (hann a k) (frameSample x n k)

/-- Equation (4), p. 35. The forward exponential uses a negative imaginary part. -/
def forwardKernel (a : ScalarOps R) (b : FrequencyBin) (k : FrameOffset) : Coefficient R :=
  let p := (b.val * k.val) % 2048
  ⟨a.cosTurns p 2048, a.neg (a.sinTurns p 2048)⟩

theorem forwardQuarterTurn (a : ScalarOps R) :
    forwardKernel a 1 512 = ⟨a.cosTurns 512 2048, a.neg (a.sinTurns 512 2048)⟩ := rfl

def timesCoefficient (a : ScalarOps R) (s : R) (z : Coefficient R) : Coefficient R :=
  ⟨a.mul s z.re, a.mul s z.im⟩

/-- The unnormalized sum in equation (4), accumulated in increasing sample order. -/
def frameSum (a : ScalarOps R) (x : Waveform R) (n : Nat) (b : FrequencyBin) :
    Coefficient R :=
  (List.finRange 2048).foldl (fun acc k =>
    let term := timesCoefficient a (windowedSample a x n k) (forwardKernel a b k)
    ⟨a.add acc.re term.re, a.add acc.im term.im⟩)
    (⟨a.ofNat 0, a.ofNat 0⟩ : Coefficient R)

/-- Raw complex coefficient F_f in equation (4), p. 35. -/
def rawSpectrum (a : ScalarOps R) (x : Waveform R) (n : Nat) (b : FrequencyBin) :
    Coefficient R :=
  timesCoefficient a (a.div (a.ofNat 1) (a.ofNat 2048)) (frameSum a x n b)

theorem rawImaginaryNormalization (a : ScalarOps R) (x : Waveform R)
    (n : Nat) (b : FrequencyBin) :
    (rawSpectrum a x n b).im =
      a.mul (a.div (a.ofNat 1) (a.ofNat 2048)) (frameSum a x n b).im := rfl

/-- Equation (5), p. 36, accompanying text. The peak is in the input's
digital units. The chosen initial phase is zero. 1019.5 / 48000 = 2039 / 96000. -/
def calibrationSine (a : ScalarOps R) (fullScalePeak : R) : Waveform R :=
  fun j => a.mul fullScalePeak (a.sinTurns ((2039 * j) % 96000) 96000)

def magnitude (a : ScalarOps R) (z : Coefficient R) : R :=
  a.sqrt (a.add (a.mul z.re z.re) (a.mul z.im z.im))

/-- Norm from the paragraph after equation (6) on p. 36. A full-period bin
representation is used. Zero is the initial lower bound on real moduli. -/
def maxMagnitudeTen (a : ScalarOps R) (tone : Waveform R) : R :=
  (List.range 10).foldl (fun peak n =>
    (List.finRange 2048).foldl (fun peakAtBin b =>
      a.max peakAtBin (magnitude a (rawSpectrum a tone n b))) peak)
    (a.ofNat 0)

/-- Equation (5), p. 36. Interpreting this division requires a positive
calibration norm, as furnished by the nonzero full-scale tone. -/
def playbackFactor (a : ScalarOps R) (lp norm : R) : R :=
  a.div (a.exp10 (a.div lp (a.ofNat 20))) norm

/-- Apply the recommended fallback from p. 36 when the playback level is unknown. -/
def recommendedLevel (a : ScalarOps R) (known : Option R) : R :=
  known.getD (a.ofNat 92)

/-- Equation (6), p. 36. The factor can be reused across all frames and lines. -/
def calibratedSpectrum (a : ScalarOps R) (fac : R) (x : Waveform R)
    (n : Nat) (b : FrequencyBin) : Coefficient R :=
  timesCoefficient a fac (rawSpectrum a x n b)

/-- The full path with the zero-phase calibration convention, equations (1)–(6). -/
def fromWaveform (a : ScalarOps R) (knownLp : Option R) (fullScalePeak : R)
    (x : Waveform R) : Nat → FrequencyBin → Coefficient R :=
  let norm := maxMagnitudeTen a (calibrationSine a fullScalePeak)
  let fac := playbackFactor a (recommendedLevel a knownLp) norm
  calibratedSpectrum a fac x

end PaperSpectrum
