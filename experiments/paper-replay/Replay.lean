import PaperFramePolicy

/-- Convert the little-endian two's-complement sample to offset binary. -/
private def sample (data : ByteArray) (i : Nat) : PaperBounds.PCM16 :=
  let raw := data[i]!.toNat + 256 * data[i+1]!.toNat
  ⟨(raw + 32768) % 65536, Nat.mod_lt _ (by decide)⟩

def main (paths : List String) : IO Unit := do
  for path in paths do
    let data ← IO.FS.readBinFile path
    if data.size % 4 != 0 then throw (IO.userError "partial stereo pair")
    let n := data.size / 4
    let pcm := (List.range n).map fun j => (sample data (4*j), sample data (4*j+2))
    let b := PaperBounds.bounds pcm
    let candidates := (-1024 : Int) :: PaperFramePolicy.grid 0 ((n+1023)/1024)
    let enabled := PaperFramePolicy.selectFrames true b candidates
    let disabled := PaperFramePolicy.selectFrames false b candidates
    let bText := match b with
      | none => "null"
      | some (lo, hi) => s!"[{lo},{hi}]"
    IO.println s!"[{bText},{enabled},{disabled}]"
