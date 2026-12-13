import TorchLean.NN.IR.Builder
import TorchLean.NN.IR.Artifact
import TorchLean.NN.PyTorch.Export.IR

open Lean TorchLean

/-- Preserve the captured nodes, numbering and outputs in the emitter's homogeneous graph.
The positive control passes its constants as inputs. Refuse any unavailable conversion. -/
def fromArtifact (artifact : IR.Artifact) : Except String IR.Graph := do
  let nodes ← artifact.nodes.mapM fun s => do
    if s.typed.scalar.isSome && s.typed.scalar != some IR.DType.float64 then
      throw "probe adapter: non-binary64 scalar"
    let .node n := s.typed.step | throw "probe adapter: step is not a homogeneous graph node"
    if s.words.isSome then throw "probe adapter: constant payload is unsupported"
    pure n
  let g : IR.Graph := ⟨nodes, artifact.outputs⟩
  g.check
  pure g

/-- A well-shaped, unnormalized 2048-point real FFT graph from the public IR builder. -/
def directRfft : Except String IR.Graph := do
  let b : IR.Graph.Builder := {}
  let (b, x) := b.input 0 (.value [2048])
  let (b, ys) := b.op (Op.rfft (s := [2048]) ⟨0, by decide⟩ 2048 (by decide)) [x]
  b.build ys.toArray

def main (args : List String) : IO UInt32 := do
  let [source, target] := args | throw <| IO.userError "expected capture.json (or rfft) and output.py"
  let graph ← if source == "rfft" then IO.ofExcept directRfft else do
    let doc ← IO.ofExcept (Json.parse (← IO.FS.readFile source))
    let artifact ← IO.ofExcept (doc.getObjVal? "artifact" >>= IR.Artifact.ofJson)
    IO.ofExcept (fromArtifact artifact)
  IO.println "GRAPH_CHECKED"
  match PyTorch.emit ⟨graph, {}, #[], #[]⟩
      { className := "Probe", dtypeExpr := "torch.float64", includeTrainingSkeleton := false, nativeKernels := true } with
  | .ok code => IO.FS.writeFile target code; pure 0
  | .error msg => IO.eprintln msg; pure 2
