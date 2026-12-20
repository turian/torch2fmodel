"""Multi-GPU correctness audit tests and fast CPU AST lint tripwires for torch2fmodel.

Implements PR-CI static tripwires (< 1 s on CPU) and multi-GPU runtime checks
for https://github.com/turian/torch2fmodel/issues/442.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

import torch2fmodel as twof

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _has_distinct_multi_gpu() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False
    u0 = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
    u1 = str(getattr(torch.cuda.get_device_properties(1), "uuid", ""))
    return bool(u0 and u1 and u0 != u1)


MULTI_GPU = _has_distinct_multi_gpu()


# ---------------------------------------------------------------------------
# Reusable AST lint helpers (also exercised by planted failing fixtures below)
# ---------------------------------------------------------------------------


def _call_attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_device_guard_expr(expr: ast.AST) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    chain = _call_attr_chain(expr.func)
    if chain == ["torch", "cuda", "device"] or chain == ["cuda", "device"]:
        return True
    if chain and chain[-1] == "_cuda_device_guard":
        return True
    return False


def lint_bare_capture_queries(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for any is_current_stream_capturing() outside a CUDA device guard."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.guard_depth = 0

        def visit_With(self, node: ast.With) -> None:
            guarded = any(_is_device_guard_expr(item.context_expr) for item in node.items)
            for item in node.items:
                self.visit(item.context_expr)
            if guarded:
                self.guard_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                if guarded:
                    self.guard_depth -= 1

        def visit_Call(self, node: ast.Call) -> None:
            chain = _call_attr_chain(node.func)
            if chain and chain[-1] == "is_current_stream_capturing" and self.guard_depth == 0:
                violations.append(f"{filename}:{node.lineno}: bare is_current_stream_capturing()")
            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


def lint_unindexed_cuda_literals(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for unindexed 'cuda' device literals or .cuda() calls."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _is_cuda_str(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value == "cuda"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _call_attr_chain(node.func)
        # Ban tensor.cuda() / module.cuda().
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            violations.append(f"{filename}:{node.lineno}: .cuda() call")
            continue
        # Ban torch.device("cuda") without an explicit index argument.
        if chain == ["torch", "device"] or chain == ["device"]:
            if len(node.args) == 1 and _is_cuda_str(node.args[0]) and not any(
                kw.arg == "index" for kw in node.keywords
            ):
                violations.append(f"{filename}:{node.lineno}: unindexed torch.device('cuda')")
            elif any(kw.arg == "type" and _is_cuda_str(kw.value) for kw in node.keywords) and not any(
                kw.arg == "index" for kw in node.keywords
            ):
                violations.append(f"{filename}:{node.lineno}: unindexed torch.device(type='cuda')")
        # Ban .to("cuda") positional literal.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            if node.args and _is_cuda_str(node.args[0]):
                violations.append(f"{filename}:{node.lineno}: unindexed .to('cuda')")
        # Ban device="cuda" keyword literal on any call.
        for kw in node.keywords:
            if kw.arg == "device" and _is_cuda_str(kw.value):
                violations.append(f"{filename}:{node.lineno}: unindexed device='cuda'")

    return violations


def lint_raw_set_device_or_stream(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for raw set_device() or set_stream() calls."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _call_attr_chain(node.func)
        if chain and chain[-1] in ("set_device", "set_stream"):
            violations.append(f"{filename}:{node.lineno}: raw {chain[-1]}() call")
    return violations


def _is_lru_cache_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    chain = _call_attr_chain(target)
    return bool(chain and chain[-1] == "lru_cache")


def _device_param_index(fn: ast.FunctionDef) -> int | None:
    for idx, arg in enumerate(fn.args.args):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if arg.arg == "device" or "device" in ann:
            return idx
    return None


def lint_unnormalized_device_lru_cache(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for @lru_cache or _CudaTableCache device caches used without normalization."""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    cached_device_fns: dict[str, int] = {}
    cuda_table_caches: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if not any(_is_lru_cache_decorator(d) for d in node.decorator_list):
                continue
            dev_idx = _device_param_index(node)
            if dev_idx is None:
                continue
            cached_device_fns[node.name] = dev_idx
            if not node.name.startswith("_"):
                violations.append(
                    f"{filename}:{node.lineno}: public @lru_cache function {node.name!r} takes raw device"
                )
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            chain = _call_attr_chain(node.value.func)
            if chain and chain[-1] == "_CudaTableCache":
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        cuda_table_caches.add(target.id)
                        if not target.id.startswith("_"):
                            violations.append(
                                f"{filename}:{node.lineno}: public _CudaTableCache {target.id!r}"
                            )

    if not cached_device_fns and not cuda_table_caches:
        return violations

    # Every call site to a device-keyed cache helper in the module must pass
    # a variable produced by _normalize_device(...) in the enclosing function.
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        normalized_vars: set[str] = set()
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assign) and isinstance(inner.value, ast.Call):
                chain = _call_attr_chain(inner.value.func)
                if chain and chain[-1] == "_normalize_device":
                    for target in inner.targets:
                        if isinstance(target, ast.Name):
                            normalized_vars.add(target.id)
            elif isinstance(inner, ast.AnnAssign) and isinstance(inner.value, ast.Call):
                chain = _call_attr_chain(inner.value.func)
                if chain and chain[-1] == "_normalize_device" and isinstance(inner.target, ast.Name):
                    normalized_vars.add(inner.target.id)

        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            chain = _call_attr_chain(inner.func)
            if len(chain) == 1 and chain[0] in cached_device_fns:
                fn_name = chain[0]
                dev_idx = cached_device_fns[fn_name]
                dev_expr: ast.AST | None = None
                if dev_idx < len(inner.args):
                    dev_expr = inner.args[dev_idx]
                else:
                    for kw in inner.keywords:
                        if kw.arg == "device":
                            dev_expr = kw.value
                            break
                if not (isinstance(dev_expr, ast.Name) and dev_expr.id in normalized_vars):
                    violations.append(
                        f"{filename}:{inner.lineno}: call to @lru_cache {fn_name}() passes "
                        f"un-normalized device {ast.unparse(dev_expr) if dev_expr else '<missing>'!r}"
                    )
            elif (
                (len(chain) == 1 and chain[0] in cuda_table_caches)
                or (
                    len(chain) == 2
                    and chain[0] in cuda_table_caches
                    and chain[1] == "transfer_capturing"
                )
            ):
                dev_expr = inner.args[-1] if inner.args else None
                if not (isinstance(dev_expr, ast.Name) and dev_expr.id in normalized_vars):
                    violations.append(
                        f"{filename}:{inner.lineno}: call to _CudaTableCache {'.'.join(chain)}() passes "
                        f"un-normalized device {ast.unparse(dev_expr) if dev_expr else '<missing>'!r}"
                    )

    return violations


class MultiGpuAstLintTests(unittest.TestCase):
    """Fast (< 1 s) CPU AST tripwires + planted failing fixture controls."""

    def _package_sources(self) -> list[tuple[str, str]]:
        pkg_dir = Path(twof.__file__).resolve().parent
        paths = sorted(pkg_dir.glob("*.py"))
        self.assertGreater(len(paths), 5, "Expected torch2fmodel package modules")
        return [(p.name, p.read_text(encoding="utf-8")) for p in paths]

    def test_no_bare_is_current_stream_capturing_in_package(self):
        violations: list[str] = []
        for name, src in self._package_sources():
            violations.extend(lint_bare_capture_queries(src, name))
        self.assertEqual(violations, [], f"Bare capture queries found: {violations}")

        # Planted failing control.
        bad = (
            "import torch\n"
            "def f(target):\n"
            "    if torch.cuda.is_current_stream_capturing():\n"
            "        return 1\n"
        )
        caught = lint_bare_capture_queries(bad, "planted_bare_capture.py")
        self.assertEqual(len(caught), 1, f"Planted bare capture control failed: {caught}")

    def test_no_unindexed_cuda_literals_in_package(self):
        violations: list[str] = []
        for name, src in self._package_sources():
            violations.extend(lint_unindexed_cuda_literals(src, name))
        self.assertEqual(violations, [], f"Unindexed 'cuda' literals found: {violations}")

        # Planted failing controls (one per forbidden pattern).
        bad_cases = [
            "import torch\nd = torch.device('cuda')\n",
            "import torch\nx = torch.zeros(4, device='cuda')\n",
            "def f(x): return x.to('cuda')\n",
            "def f(x): return x.cuda()\n",
        ]
        for idx, snippet in enumerate(bad_cases):
            caught = lint_unindexed_cuda_literals(snippet, f"planted_cuda_{idx}.py")
            self.assertGreaterEqual(len(caught), 1, f"Planted unindexed-cuda control {idx} failed")

        # Sanity positive control: indexed torch.device("cuda", idx) and type checks are allowed.
        good = (
            "import torch\n"
            "def f(d):\n"
            "    if d.type == 'cuda' and d.type in ('cpu', 'cuda'):\n"
            "        return torch.device('cuda', 0)\n"
        )
        self.assertEqual(lint_unindexed_cuda_literals(good, "good.py"), [])

    def test_no_raw_set_device_or_set_stream_in_package(self):
        violations: list[str] = []
        for name, src in self._package_sources():
            violations.extend(lint_raw_set_device_or_stream(src, name))
        self.assertEqual(violations, [], f"Raw set_device/set_stream calls found: {violations}")

        # Planted failing controls.
        for snippet in (
            "import torch\ntorch.cuda.set_device(1)\n",
            "import torch\ntorch.cuda.set_stream(s)\n",
        ):
            caught = lint_raw_set_device_or_stream(snippet, "planted_raw_set.py")
            self.assertEqual(len(caught), 1, f"Planted raw set_device/set_stream control failed: {snippet}")

    def test_no_unnormalized_device_lru_cache_in_package(self):
        violations: list[str] = []
        for name, src in self._package_sources():
            violations.extend(lint_unnormalized_device_lru_cache(src, name))
        self.assertEqual(violations, [], f"Un-normalized @lru_cache device helpers found: {violations}")

        # Planted failing control 1: public @lru_cache taking device.
        bad_public = (
            "from functools import lru_cache\n"
            "import torch\n"
            "@lru_cache(maxsize=8)\n"
            "def cached_table(device: torch.device):\n"
            "    return device\n"
        )
        self.assertTrue(lint_unnormalized_device_lru_cache(bad_public, "planted_pub_cache.py"))

        # Planted failing control 2: private @lru_cache called without _normalize_device().
        bad_call = (
            "from functools import lru_cache\n"
            "import torch\n"
            "@lru_cache(maxsize=8)\n"
            "def _cached_table_cuda(device: torch.device):\n"
            "    return device\n"
            "def get_table(device):\n"
            "    return _cached_table_cuda(device)\n"
        )
        self.assertTrue(lint_unnormalized_device_lru_cache(bad_call, "planted_unnorm_call.py"))


@unittest.skipUnless(MULTI_GPU, "requires >= 2 distinct CUDA devices")
class MultiGpuAuditRuntimeTests(unittest.TestCase):
    """Run the permanent P0 multi-GPU audit cells when >= 2 distinct GPUs are present."""

    @classmethod
    def _load_audit_module(cls):
        tools_path = Path(__file__).resolve().parents[1] / "tools" / "multigpu_audit.py"
        if not tools_path.is_file():
            raise unittest.SkipTest(f"tools/multigpu_audit.py not present at {tools_path}")
        spec = importlib.util.spec_from_file_location("torch2fmodel_multigpu_audit", tools_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_device_context_differential_sweep(self):
        mod = self._load_audit_module()
        res = mod.run_p0_1()
        self.assertGreaterEqual(res["schedules_checked"], 112)
        self.assertEqual(res["other_gpu_alloc_violations"], [])
        self.assertTrue(res["d4_checked"])

    def test_live_multigpu_graph_capture(self):
        mod = self._load_audit_module()
        res = mod.run_p0_3()
        c1 = res["cuda1_capturing_current0"]
        self.assertTrue(c1["process_cold"]["ok"])
        self.assertEqual(c1["process_cold"]["cache_state_before"], "process-cold")
        self.assertEqual(set(c1["process_cold"]["rejected"]), set(mod._table_calls(torch.device("cuda", 1))))
        self.assertEqual(c1["process_cold"]["marker"], 1)
        replay = res["replay_after_eviction"]
        self.assertEqual([(row["mode"], row["entries"]) for row in replay], [("clear", 0), ("fifo", 16)])
        for row in replay:
            self.assertEqual(row["observed"], list(range(109, 0, -1)))
            self.assertEqual(row["borrowed"], [7] * 109)
            self.assertEqual(row["restored"], row["observed"])
        self.assertTrue(c1["fully_warm"]["ok"])
        self.assertEqual(c1["fully_warm"]["cache_state_before"], "fully warm")
        self.assertTrue(c1["warm_pinned_cold_cuda"]["ok"])
        self.assertEqual(c1["warm_pinned_cold_cuda"]["cache_state_before"], "warm-pinned / cold-CUDA")

        c0 = res["cuda0_capturing_eager_cuda1"]
        self.assertTrue(c0["fully_warm"]["ok"])
        self.assertEqual(c0["fully_warm"]["cache_state_before"], "fully warm")
        self.assertTrue(c0["warm_pinned_cold_cuda_relaxed"]["ok"])
        self.assertEqual(c0["warm_pinned_cold_cuda_relaxed"]["cache_state_before"], "warm-pinned / cold-CUDA")
        self.assertTrue(c0["warm_pinned_cold_cuda_cross_thread"]["ok"])
        self.assertEqual(c0["warm_pinned_cold_cuda_cross_thread"]["cache_state_before"], "warm-pinned / cold-CUDA")

    def test_mixed_device_validation_order(self):
        mod = self._load_audit_module()
        res = mod.run_p0_4()
        self.assertEqual(res["functional_ops_launched_before_error"], [])
        self.assertTrue(res["context_clean_after"])

    def test_side_stream_barrier_mid_epoch_and_cvd(self):
        mod = self._load_audit_module()
        res = mod.run_p0_5_orchestrated()
        self.assertTrue(res["uuids_swapped"])
        signature = res["unsync_cache_mutant_signature"]
        self.assertIn(signature["detection_kind"], ("python_check", "cuda_fault"))
        self.assertEqual(signature["stage"], "side_stream_cold_check")
        self.assertNotEqual(signature["returncode"], 0)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_two_rank_nccl_ddp_smoke(self):
        tools_path = Path(__file__).resolve().parents[1] / "tools" / "multigpu_audit.py"
        if not tools_path.is_file():
            raise unittest.SkipTest(f"tools/multigpu_audit.py not present at {tools_path}")
        proc = subprocess.run(
            [sys.executable, "-u", str(tools_path), "_cell", "P0.6"],
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("CELL_RESULT "):
                parsed = json.loads(line.removeprefix("CELL_RESULT "))
        self.assertIsNotNone(parsed, f"Missing CELL_RESULT in P0.6 output:\n{proc.stdout}\n{proc.stderr}")
        self.assertGreater(parsed["unweighted_mean_control"]["gap_from_weighted"], 1.0)


if __name__ == "__main__":
    unittest.main()
