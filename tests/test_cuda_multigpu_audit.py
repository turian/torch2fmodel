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


def _dotted_name(node: ast.AST) -> str | None:
    chain = _call_attr_chain(node)
    return ".".join(chain) if chain else None


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Map each absolutely imported local name to the name it was imported as."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname})
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
    return aliases


def _parse(source: str, filename: str) -> ast.Module:
    """Parse with every imported alias spelled out as the name it was imported as."""
    tree = ast.parse(source, filename=filename)
    aliases = _import_aliases(tree)

    class _Resolve(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if not isinstance(node.ctx, ast.Load) or node.id not in aliases:
                return node
            head, *rest = aliases[node.id].split(".")
            expr: ast.expr = ast.copy_location(ast.Name(head, ast.Load()), node)
            for attr in rest:
                expr = ast.copy_location(ast.Attribute(expr, attr, ast.Load()), node)
            return expr

    return _Resolve().visit(tree)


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
    tree = _parse(source, filename)
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.guard_depth = 0

        def visit_FunctionDef(self, node: ast.AST) -> None:
            # A nested function can run after the enclosing device guard has exited.
            depth, self.guard_depth = self.guard_depth, 0
            self.generic_visit(node)
            self.guard_depth = depth

        visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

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


def lint_implicit_current_device(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for reliance on the current device or a literal device index."""
    tree = _parse(source, filename)
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.guard_depth = 0
            self.function: str | None = None

        def visit_FunctionDef(self, node: ast.AST) -> None:
            state = self.guard_depth, self.function
            self.guard_depth, self.function = 0, getattr(node, "name", None)
            self.generic_visit(node)
            self.guard_depth, self.function = state

        visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

        def visit_With(self, node: ast.With) -> None:
            entering = any(_is_device_guard_expr(item.context_expr) for item in node.items)
            for item in node.items:
                self.visit(item)
            self.guard_depth += entering
            for stmt in node.body:
                self.visit(stmt)
            self.guard_depth -= entering

        def visit_Call(self, node: ast.Call) -> None:
            name = _dotted_name(node.func)
            keywords = {kw.arg: kw.value for kw in node.keywords}
            no_device = not node.args and "device" not in keywords
            message = None
            if name == "torch.cuda.current_device" and self.function != "_normalize_device":
                message = "current_device() outside _normalize_device()"
            elif (
                name in ("torch.cuda.current_stream", "torch.cuda.Stream")
                and no_device
                and self.guard_depth == 0
            ):
                message = f"{name}() without a device outside a device guard"
            elif name == "torch.cuda.device":
                index = node.args[0] if node.args else keywords.get("device")
                if isinstance(index, ast.Constant) and isinstance(index.value, int):
                    message = f"torch.cuda.device({index.value}) pins one GPU"
            if message is not None:
                violations.append(f"{filename}:{node.lineno}: {message}")
            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations


def lint_unindexed_cuda_literals(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for unindexed 'cuda' device literals or .cuda() calls."""
    tree = _parse(source, filename)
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
    tree = _parse(source, filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _call_attr_chain(node.func)
        if chain and chain[-1] in ("set_device", "set_stream"):
            violations.append(f"{filename}:{node.lineno}: raw {chain[-1]}() call")
    return violations


def _device_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    found: set[str] = set()
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        # Unparsed, so that unions, Optional[...] and string annotations count too.
        annotation = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if "device" in arg.arg or "device" in annotation.lower():
            found.add(arg.arg)
    return found


_CACHE_NAMES = ("lru_cache", "functools.lru_cache", "cache", "functools.cache")


def _is_cache_decorator(node: ast.AST) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return _dotted_name(target) in _CACHE_NAMES


def _unwrap_cache_call(node: ast.AST) -> str | None:
    """Return target function name if node is cache(fn) or lru_cache(...)(fn)."""
    if not isinstance(node, ast.Call) or len(node.args) != 1:
        return None
    if not _is_cache_decorator(node.func):
        return None
    target = _dotted_name(node.args[0])
    return None if target is None else target.rsplit(".", 1)[-1]


def _is_normalize_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (_dotted_name(node.func) or "").rsplit(".", 1)[-1] == "_normalize_device"


def _held(node: ast.AST, names: dict[str, str | None]) -> str | None:
    """Say whether an expression holds a raw or a normalized device, or a key made from one."""
    if _is_normalize_call(node):
        return "normalized"
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):  # device.type and device.index are not devices.
        return None
    parts = [node.body, node.orelse] if isinstance(node, ast.IfExp) else ast.iter_child_nodes(node)
    kinds = [_held(part, names) for part in parts]
    if "raw" in kinds:
        return "raw"
    clean = "normalized" in kinds if isinstance(node, ast.Tuple) else isinstance(node, ast.IfExp) and None not in kinds
    return "normalized" if clean else None


def _held_names(fn: ast.FunctionDef | ast.AsyncFunctionDef, lineno: int) -> dict[str, str | None]:
    """Follow a function up to this line, and say which names then hold a raw or a normalized device."""
    def either(a: dict, b: dict) -> dict:
        pairs = {name: (a.get(name), b.get(name)) for name in a | b}
        return {name: "raw" if "raw" in pair else pair[0] and pair[1] for name, pair in pairs.items()}

    def follow(body: list[ast.stmt], names: dict) -> dict:
        for node in body:
            if node.lineno >= lineno:
                break
            # In the order that they can run.
            blocks = [getattr(node, "body", []), *(part.body for field in ("handlers", "cases")
                                                   for part in getattr(node, field, ()))]
            blocks += [getattr(node, field, []) for field in ("orelse", "finalbody")]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.end_lineno < lineno:
                    continue
                if not isinstance(node, ast.ClassDef):
                    names = names | dict.fromkeys(_device_params(node), "raw")
            if node.end_lineno >= lineno:
                for block in blocks:
                    if block and block[0].lineno <= lineno <= block[-1].end_lineno:
                        return follow(block, names)
                    if not isinstance(node, (ast.If, ast.Match)):  # An earlier block may have run before this one.
                        names = either(names, follow(block, names))
                return names
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                stored = [n.id for t in targets for n in ast.walk(t)
                          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
                kind = _held(node.value, names)
                names = names | {n: kind or ("raw" if n in _device_params(fn) else None) for n in stored}
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                names = follow(node.body, names)
            elif isinstance(node, ast.If):
                # A device that has an index is normalized already.
                test = ast.unparse(node.test)
                indexed = {name: "normalized" for name in names if test == f"{name}.index is None"}
                names = either(follow(node.body, names), follow(node.orelse, names | indexed))
            else:
                for block in blocks:
                    names = either(names, follow(block, names))
        return names

    return follow(fn.body, dict.fromkeys(_device_params(fn), "raw"))


def _device_index(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    params = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
    params = params[params[:1] in (["self"], ["cls"]):]  # A call of a method does not pass these.
    devices = _device_params(fn)
    return next((i for i, name in enumerate(params) if name in devices), len(params))


def _passes_normalized(call: ast.Call, index: int, fn: ast.AST | None) -> bool:
    """Whether a call to a private cache passes a normalized device."""
    passed = call.args[index:index + 1] or [kw.value for kw in call.keywords if kw.arg == "device"]
    names = {} if fn is None else _held_names(fn, call.lineno)
    return bool(passed) and _held(passed[0], names) == "normalized"


def _raw_device_key_line(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int | None:
    """Return the first line where a dict cache is keyed by an un-normalized device parameter."""
    lines = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript):
            table, key = node.value, node.slice
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault", "pop")
        ):
            table, key = node.func.value, node.args[0]
        else:
            continue
        name = (_dotted_name(table) or "").lower()
        if ("cache" in name or "locks" in name) and _held(key, _held_names(fn, node.lineno)) == "raw":
            lines.append(node.lineno)
    return min(lines, default=None)


def lint_unnormalized_device_lru_cache(source: str, filename: str = "<memory>") -> list[str]:
    """Return violations for @lru_cache or _CudaTableCache device caches used without normalization."""
    tree = _parse(source, filename)
    violations: list[str] = []

    # Every definition, since methods and functions often share a name.
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    cached_nodes: set[ast.AST] = set()
    cached_device_fns: dict[str, int] = {}  # name -> position of the device argument
    cuda_table_caches: set[str] = set()

    def report(lineno: int, message: str) -> None:
        violations.append(f"{filename}:{lineno}: {message}")

    for fn in fns:
        name = fn.name
        if _device_params(fn) and any(_is_cache_decorator(d) for d in fn.decorator_list):
            cached_nodes.add(fn)
            cached_device_fns[name] = _device_index(fn)
            if not name.startswith("_"):
                report(fn.lineno, f"public cached function {name!r} takes raw device")
        lineno = _raw_device_key_line(fn)
        if lineno is not None:
            cached_nodes.add(fn)
            cached_device_fns[name] = _device_index(fn)
            if not name.startswith("_"):
                report(lineno, f"{name!r} keys a dict cache by an un-normalized torch.device")

    stored: dict[ast.AST, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and (target := _dotted_name(targets[0])) is not None:
                stored[node.value] = target.rsplit(".", 1)[-1]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = stored.get(node, "")
        chain = _call_attr_chain(node.func)
        if chain and chain[-1] == "_CudaTableCache" and name:
            cuda_table_caches.add(name)
            if not name.startswith("_"):
                report(node.lineno, f"public _CudaTableCache {name!r}")
        wrapped = _unwrap_cache_call(node)
        takes_device = [f for f in fns if f.name == wrapped and _device_params(f)]
        if not takes_device:
            continue
        if name.startswith("_"):
            cached_device_fns[name] = _device_index(takes_device[0])
        else:
            report(node.lineno, f"public or unnamed cache wraps device-taking {wrapped!r}")

    # Every call site to a device-keyed cache helper in the module must pass a
    # variable that _normalize_device(...) produced earlier in the enclosing function.
    for node in fns:
        if node in cached_nodes:  # its callers must normalize instead
            continue
        for inner in ast.walk(node):
            if not isinstance(inner, ast.Call):
                continue
            chain = _call_attr_chain(inner.func)
            if chain and chain[-1] in cached_device_fns:
                if not _passes_normalized(inner, cached_device_fns[chain[-1]], node):
                    violations.append(
                        f"{filename}:{inner.lineno}: call to device cache {chain[-1]}() passes "
                        f"an un-normalized device: {ast.unparse(inner)}"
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
                if dev_expr is None or _held(dev_expr, _held_names(node, inner.lineno)) != "normalized":
                    violations.append(
                        f"{filename}:{inner.lineno}: call to _CudaTableCache {'.'.join(chain)}() passes "
                        f"un-normalized device {ast.unparse(dev_expr) if dev_expr else '<missing>'!r}"
                    )

    return violations


_BARE = "bare-capture-query"
_CUDA = "unindexed-cuda-literal"
_SETTER = "raw-device-or-stream-setter"
_CURRENT = "implicit-current-device"
_CACHE = "unnormalized-device-cache"


_WIDENED_CONTROLS = (
        ([_CUDA] * 2, "def f(x):\n    return x.cuda(), x.cuda(non_blocking=True)\n"),
        ([_CUDA], "import torch\nd = torch.device(type='cuda')\n"),
        ([], "import torch\nd = torch.device(type='cuda', index=1)\n"),
        ([_SETTER], "from torch.cuda import set_device as pick\npick(1)\n"),
        ([_SETTER], "from torch.cuda import set_stream as use\ndef f(s):\n    use(s)\n"),
        ([_BARE], "from torch.cuda import is_current_stream_capturing as busy\nbusy()\n"),
        ([_CURRENT] * 3, "import torch as t\nt.cuda.current_device()\n"
                         "t.cuda.current_stream()\nt.cuda.Stream()\n"),
        ([], "import torch\ndef _normalize_device(d):\n    return torch.cuda.current_device()\n"),
        ([], "import torch\ndef f(d):\n    torch.cuda.current_stream(d)\n"
             "    torch.cuda.Stream(device=d)\n"
             "    with torch.cuda.device(d):\n        torch.cuda.Stream()\n"),
        ([_CURRENT], "from torch import cuda as c\nwith c.device(0):\n    pass\n"),
        ([_BARE] * 2, "import torch\ndef f(d):\n    with torch.cuda.device(d):\n"
                      "        def later():\n"
                      "            return torch.cuda.is_current_stream_capturing()\n"
                      "        return later, lambda: torch.cuda.is_current_stream_capturing()\n"),
        ([_CACHE], "from functools import lru_cache as memo\n@memo(maxsize=2)\n"
                   "def f(device):\n    return device\n"),
        ([_CACHE] * 3, "import functools\ndef _probe(device):\n    return device\n"
                       "class A:\n    public = functools.cache(_probe)\n"
                       "def f():\n    return functools.lru_cache(maxsize=1)(_probe)\n"
                       "if True:\n    exported = functools.cache(_probe)\n"),
        ([_CACHE], "import functools\ndef _probe(device):\n    return device\n"
                   "class A:\n    def __init__(self):\n"
                   "        self._cached = functools.cache(_probe)\n"
                   "    def f(self, device):\n        return self._cached(device)\n"),
        # Annotations that are not a plain dotted name.
        *(
            ([_CACHE], "from functools import lru_cache\n@lru_cache\n"
                       f"def table(target: {annotation}):\n    return target\n")
            for annotation in ("torch.device | None", "Optional[torch.device]", "'torch.device'")
        ),
        # A later definition of the same name must not hide an earlier one.
        ([_CACHE], "from functools import lru_cache\n@lru_cache\ndef _table(device):\n"
                   "    return device\ndef use(device):\n    return _table(device)\n"
                   "class A:\n    def use(self):\n        return 1\n"),
        ([_CACHE], "from functools import lru_cache\n@lru_cache\ndef table(device):\n"
                   "    return device\nclass A:\n    def table(self):\n        return 1\n"),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[device] = 1\n"
                   "class A:\n    def probe(self):\n        return 1\n"),
        ([_CACHE], "import functools\ndef _probe(device):\n    return device\n"
                   "public = functools.cache(_probe)\n"
                   "class A:\n    def _probe(self):\n        return 1\n"),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[device] = 1\n"),
        # Normalizing into another name leaves the raw device as the key.
        ([_CACHE], "_cache = {}\ndef probe(device):\n    fixed = _normalize_device(device)\n"
                   "    _cache[device] = 1\n    return fixed\n"),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    key = (device, 1)\n"
                   "    device = _normalize_device(device)\n    _cache[key] = device\n"),
        ([], "_cache = {}\ndef probe(device):\n    device = _normalize_device(device)\n"
             "    key = (device, 1)\n    _cache[key] = 1\n"),
        ([_CACHE], "_cache = {}\ndef probe(device, raw_device):\n    device = _normalize_device(device)\n"
                   "    device = raw_device\n    _cache[device] = 1\n"),
        # So does passing the raw device to a private cache, or normalizing it too late.
        ([_CACHE], "_cache = {}\ndef _probe(size, device):\n    return _cache.get(device)\n"
                   "def f(device):\n    fixed = _normalize_device(device)\n    return _probe(fixed, device)\n"),
        ([_CACHE], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                   "def f(device):\n    found = _probe(device)\n    device = _normalize_device(device)\n"
                   "    return found, device\n"),
        ([_CACHE], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
                   "def f(device, other):\n    fixed = _normalize_device(other)\n"
                   "    key = (fixed, device)\n    return _probe(key)\n"),
        ([], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
             "def f(device):\n    fixed = _normalize_device(device)\n    key = (fixed, 1)\n"
             "    return _probe(key)\n"),
        ([_CACHE], "_cache = {}\ndef probe(device, walk):\n    key = (device, walk)\n"
                   "    return _cache.get(key)\n"),
        ([_CACHE], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                   "def f(device):\n    return _probe(device)\n"),
        ([], "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
             "def f(device):\n    device = _normalize_device(device)\n    return _probe(device)\n"),
        # A raw device hides in a key under another name, in a call or in a nested tuple.
        *(
            ([_CACHE], "_cache = {}\ndef _probe(key: tuple[torch.device, int]):\n    return _cache.get(key)\n"
                       "def f(device):\n    fixed = _normalize_device(device)\n    other = device\n"
                       f"    key = (fixed, {hidden})\n    return _probe(key)\n")
            for hidden in ("other", "str(device)", "(device, 1)")
        ),
        # A device may be normalized in every branch, but not in one of two.
        *(
            (rules, "_cache = {}\ndef _probe(device):\n    return _cache.get(device)\n"
                    f"def f(device, flag):\n    if {test}:\n        device = _normalize_device(device)\n{other}"
                    "    return _probe(device)\n")
            for rules, test, other in (
                ([_CACHE], "flag", ""),
                ([], "flag", "    else:\n        device = _normalize_device(flag)\n"),
                ([], "device.index is None", ""),
                ([_CACHE], "device.index is not None", ""),
            )
        ),
        # The ways to pass a device to a private cache.
        *(
            (rules, "_cache = {}\nclass A:\n"
                    f"    def _probe(self, {parameters}):\n        return _cache.get(device)\n"
                    "    def f(self, device):\n        fixed: torch.device = _normalize_device(device)\n"
                    f"        return self._probe({passed}), fixed\n")
            for rules, parameters, passed in (
                ([], "device", "_normalize_device(device)"), ([], "device", "fixed"), ([_CACHE], "device", "device"),
                ([], "device, /", "fixed"), ([_CACHE], "device, /", "device"), ([_CACHE], "device, /", ""),
                ([], "size, device", "1, device=fixed"), ([_CACHE], "size, device", "1, device=device"),
            )
        ),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    _cache[str(device)] = 1\n"),
        # A store into another table reads the key and does not assign it.
        ([_CACHE], "_cache = {}\n_hits = {}\ndef probe(device, n):\n    key = (device, n)\n"
                   "    _hits[key] = 1\n    return _cache.get(key)\n"),
        ([], "_cache = {}\ndef probe(device):\n    device = _normalize_device(device)\n"
             "    _cache[device] = 1\n    return _cache[device]\n"),
        # A block sees the names of the blocks that ran before it.
        *(([_CACHE], f"_cache = {{}}\ndef probe(device, n):\n    {first}\n        key = (device, n)\n{later}\n"
                     "        return _cache.get(key)\n")
          for first, later in (("try:", "    except ValueError:\n        pass\n    else:"),
                               ("try:", "    except ValueError:"), ("try:", "    finally:"),
                               ("for _ in range(n):", "    else:"))),
        ([_CACHE], "_cache = {}\ndef probe(device):\n    key: tuple = (device, 1)\n    _cache[key] = 1\n"),
        # The last argument of a table cache is its device.
        *(
            (rules, "_table = _CudaTableCache(_make)\ndef f(size, device):\n"
                    f"    fixed = _normalize_device(device)\n    return {call}, fixed\n")
            for rules, call in (
                ([], "_table(size, fixed)"), ([], "_table.transfer_capturing(size, fixed)"),
                ([], "_table(size, _normalize_device(device))"),
                ([_CACHE], "_table(size, device)"), ([_CACHE], "_table.transfer_capturing(size, device)"),
                ([_CACHE], "_table(fixed, size)"), ([_CACHE], "_table()"),
            )
        ),
)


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

    def test_no_implicit_current_device_in_package(self):
        violations: list[str] = []
        for name, src in self._package_sources():
            violations.extend(lint_implicit_current_device(src, name))
        self.assertEqual(violations, [], f"Current-device reliance found: {violations}")

    def test_widened_planted_controls(self):
        lints = {
            _BARE: lint_bare_capture_queries,
            _CUDA: lint_unindexed_cuda_literals,
            _SETTER: lint_raw_set_device_or_stream,
            _CURRENT: lint_implicit_current_device,
            _CACHE: lint_unnormalized_device_lru_cache,
        }
        for rules, source in _WIDENED_CONTROLS:
            # Each case names the lint that must fire and how often; a clean case runs all.
            for rule, lint in lints.items():
                if rules and rule != rules[0]:
                    continue
                with self.subTest(rule=rule, source=source):
                    self.assertEqual(len(lint(source, "planted.py")), rules.count(rule))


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
