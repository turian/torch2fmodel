import Std

/-! Signed frequencies in ticks of 1/4000 Hz. The numerator of a unit-power
coefficient is an intersection length. Its common denominator is the width of
one FFT bin. The floor in PQgroupCB is applied after grouping. -/
namespace BandGeometry

def intersectionTicks (binLo binHi bandLo bandHi : Int) : Int :=
  max 0 (min binHi bandHi - max binLo bandLo)

def binWidth : Int := 93750

def binNumerator (k : Nat) (bandLo bandHi : Int) : Int :=
  let center := (k : Int) * binWidth
  intersectionTicks (center - 46875) (center + 46875) bandLo bandHi

/-- Division by the positive bin width gives a coefficient between zero and one. -/
theorem numerator_bounds (k : Nat) (lo hi : Int) :
    0 ≤ binNumerator k lo hi ∧ binNumerator k lo hi ≤ binWidth := by
  have centered (c : Int) :
      0 ≤ intersectionTicks (c - 46875) (c + 46875) lo hi ∧
      intersectionTicks (c - 46875) (c + 46875) lo hi ≤ 93750 := by
    unfold intersectionTicks
    omega
  exact centered ((k : Int) * binWidth)

/-- Touching endpoints also have zero intersection length. -/
theorem disjoint_zero (l r a b : Int) (apart : b ≤ l ∨ r ≤ a) :
    intersectionTicks l r a b = 0 := by
  unfold intersectionTicks
  omega

/-- Subdivide an ordered band at an interior or endpoint cut. The bin may
extend outside the band, lie inside it, or miss it entirely. -/
theorem shared_edge (l r a cut b : Int) (left : a ≤ cut) (right : cut ≤ b) :
    intersectionTicks l r a cut + intersectionTicks l r cut b =
      intersectionTicks l r a b := by
  unfold intersectionTicks
  omega

/-- Render exact numerators in the same order as the four native-replay rows.
Frequencies in the historical and alternate table are integer millihertz. -/
private def edgeRow (bin band : Nat) (lo hi newLo newHi : Int) : String :=
  let native := binNumerator bin (4 * lo) (4 * hi)
  let printed := binNumerator bin (4 * newLo) (4 * newHi)
  s!"{bin}\t{band}\t{native}\t{printed}\n"

def edgeRows : String :=
  edgeRow 40 28 893091 933113 893091 933119 ++
  edgeRow 164 66 3853817 3995399 3853348 3995399 ++
  edgeRow 197 70 4452890 4643482 4452890 4616482 ++
  edgeRow 198 70 4452890 4643482 4452890 4616482

/-- Closed kernel check of the exact numerators consumed by the numerical replay. -/
theorem edge_witnesses : edgeRows = (include_str "band-edges.tsv") := by
  decide +kernel

#print axioms numerator_bounds
#print axioms disjoint_zero
#print axioms shared_edge
#print axioms edge_witnesses

end BandGeometry
