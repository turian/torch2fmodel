"""Line protocol, IEEE-754 hex codec, and persistent Octave worker IPC guardrails.

Pure standard-library module so offline protocol and lifecycle tests can run in
fast PR CI without GNU Octave, Modal, PyTorch, or Hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import selectors
import struct
import subprocess
import tempfile
import time
from typing import Callable, Mapping, Sequence


# Exact pinned GNU Octave version required from the persistent worker handshake.
EXPECTED_OCTAVE_VERSION: str = "8.4.0"
EXPECTED_FFTW = ("1", "estimate")  # threads and planner that worker.m pins

# Warning IDs empirically proven to fire as warnings on GNU Octave 8.4.0 and
# abort when promoted via warning('error', id).
PROVEN_WARNING_IDS: tuple[str, ...] = ("Octave:neg-dim-as-zero",)

# Candidate warning IDs audited on GNU Octave 8.4.0 and dropped:
# - Octave:divide-by-zero: obsolete in Octave 8.4.0 (1/0 never warns or aborts).
# - Octave:invalid-resize: already an unconditional hard error in Octave 8.4.0
#   even under warning('off', 'Octave:invalid-resize'), not a promotable warning.
DROPPED_WARNING_IDS: tuple[str, ...] = (
    "Octave:divide-by-zero",
    "Octave:invalid-resize",
)

DEFAULT_TIMEOUT_SECONDS: float = 120.0
DEFAULT_READY_TIMEOUT_SECONDS: float = 30.0
DEFAULT_MAX_STDERR_BYTES: int = 1024 * 1024
DEFAULT_MAX_STDOUT_LINE_BYTES: int = 64 * 1024
DEFAULT_STDERR_POLL_INTERVAL_SECONDS: float = 0.1
DEFAULT_STDERR_TAIL_BYTES: int = 4096

_HEX16_RE = re.compile(r"[0-9a-fA-F]{16}")
_CONTROL_RE = re.compile(r"[\t\r\n\x00]")


class WorkerError(RuntimeError):
    """Base error for persistent Octave worker failures."""


class ProtocolError(WorkerError):
    """Raised when the worker violates the line protocol or echoes a wrong request ID."""


class WorkerTimeoutError(WorkerError):
    """Raised when the worker fails to reply within the per-request deadline."""


class StderrLimitError(WorkerError):
    """Raised when worker stderr exceeds max_stderr_bytes while a request is in flight."""


class WorkerEvalError(WorkerError):
    """Raised when the worker returns an explicit ERR reply for an evaluation."""

    def __init__(self, req_id: str, error_id: str, message: str, stderr_tail: str = ""):
        self.req_id = req_id
        self.error_id = error_id
        self.worker_message = message
        self.stderr_tail = stderr_tail
        detail = f"Worker evaluation failed ({req_id}, {error_id}): {message}"
        if stderr_tail:
            detail += f" | stderr tail: {stderr_tail}"
        super().__init__(detail)


class StateLeakageError(RuntimeError):
    """Raised when forward/reverse order permutation reveals worker state leakage."""

    def __init__(self, message: str, witness: dict):
        super().__init__(message)
        self.witness = witness


@dataclass(frozen=True)
class WorkerResponse:
    kind: str
    req_id: str
    adb_hex: str | None = None
    mod_hex: str | None = None
    error_id: str | None = None
    error_message: str | None = None
    raw_line: str = ""


@dataclass(frozen=True)
class McGillResult:
    req_id: str
    adb_hex: str
    mod_hex: str
    adb: float
    avg_mod_diff_1b: float
    raw_score: float
    clipped_score: float


def validate_field(value: str, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    if _CONTROL_RE.search(value):
        raise ValueError(f"{name} contains forbidden control or delimiter character: {value!r}")
    return value


def hex_to_float64(hex_word: str) -> float:
    """Decode a 16-character big-endian IEEE-754 binary64 hex word (Octave num2hex)."""
    if not isinstance(hex_word, str) or not _HEX16_RE.fullmatch(hex_word):
        raise ProtocolError(f"Expected 16-char IEEE-754 hex word, got {hex_word!r}")
    return struct.unpack(">d", bytes.fromhex(hex_word))[0]


def float64_to_hex(value: float) -> str:
    """Encode a Python float as a lowercase 16-char big-endian IEEE-754 binary64 hex word."""
    return struct.pack(">d", float(value)).hex()


def compute_2f_scores(avg_mod_diff_1b: float, adb: float) -> tuple[float, float]:
    """Compute AudioLabs April 2020 2f raw and [0, 100]-clipped scores from McGill MOVs."""
    raw = 56.1345 / (1.0 + (-0.0282 * avg_mod_diff_1b - 0.8628) ** 2) - 27.1451 * adb + 86.3515
    if math.isnan(raw):
        return raw, raw
    return raw, min(100.0, max(0.0, raw))


def format_request(command: str, req_id: str, *fields: str) -> str:
    cmd = validate_field(command, "command")
    rid = validate_field(req_id, "req_id")
    validated = [validate_field(f, f"field[{i}]") for i, f in enumerate(fields)]
    return "\t".join([cmd, rid, *validated]) + "\n"


def parse_ready_line(
    line: str,
    *,
    expected_version: str = EXPECTED_OCTAVE_VERSION,
) -> str:
    stripped = line.rstrip("\r\n")
    parts = stripped.split("\t")
    if len(parts) != 4 or parts[0] != "READY" or not parts[1]:
        raise ProtocolError(f"Expected READY\\t<version>\\t<threads>\\t<planner>, got {stripped!r}")
    version = parts[1]
    if not expected_version or version != expected_version:
        raise ProtocolError(
            f"Unexpected GNU Octave version: expected {expected_version!r}, got {version!r}"
        )
    if tuple(parts[2:]) != EXPECTED_FFTW:
        raise ProtocolError(f"Unexpected FFTW threads and planner: expected {EXPECTED_FFTW}, got {tuple(parts[2:])}")
    return version


def parse_response_line(line: str, expected_req_id: str) -> WorkerResponse:
    stripped = line.rstrip("\r\n")
    parts = stripped.split("\t")
    if len(parts) < 2:
        raise ProtocolError(f"Malformed worker reply: {stripped!r}")
    kind, req_id = parts[0], parts[1]
    if req_id != expected_req_id:
        raise ProtocolError(
            f"Request ID mismatch: expected {expected_req_id!r}, got {req_id!r} in {stripped!r}"
        )
    if kind == "OK":
        if len(parts) != 4:
            raise ProtocolError(f"Malformed OK reply (expected 4 tab fields): {stripped!r}")
        adb_hex = parts[2].lower()
        mod_hex = parts[3].lower()
        # Validate hex format eagerly so malformed words raise ProtocolError.
        hex_to_float64(adb_hex)
        hex_to_float64(mod_hex)
        return WorkerResponse(kind="OK", req_id=req_id, adb_hex=adb_hex, mod_hex=mod_hex, raw_line=stripped)
    if kind == "ERR":
        if len(parts) < 4:
            raise ProtocolError(f"Malformed ERR reply (expected 4 tab fields): {stripped!r}")
        return WorkerResponse(
            kind="ERR",
            req_id=req_id,
            error_id=parts[2],
            error_message="\t".join(parts[3:]),
            raw_line=stripped,
        )
    if kind in ("PONG", "BYE"):
        if len(parts) != 2:
            raise ProtocolError(f"Malformed {kind} reply: {stripped!r}")
        return WorkerResponse(kind=kind, req_id=req_id, raw_line=stripped)
    raise ProtocolError(f"Unknown reply kind {kind!r}: {stripped!r}")


def read_bounded_tail(path: Path | None, max_bytes: int = DEFAULT_STDERR_TAIL_BYTES) -> str:
    """Read at most the trailing max_bytes of a file without loading large logs."""
    if path is None or not path.exists():
        return ""
    size = path.stat().st_size
    if size == 0:
        return ""
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
        data = fh.read(max_bytes)
    return data.decode("utf-8", errors="replace").strip()


def build_octave_command(worker_script: Path, shims_dir: Path, octave_bin: str = "octave-cli") -> list[str]:
    """Construct the command line for the persistent GNU Octave worker."""
    return [
        octave_bin,
        "--quiet",
        "--no-gui",
        "--norc",
        "--path",
        str(shims_dir),
        str(worker_script),
    ]


class PersistentOctaveWorker:
    """Manages a persistent Octave worker with file-backed stderr and restart-on-error."""

    def __init__(
        self,
        cmd: Sequence[str],
        cwd: Path,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        ready_timeout: float = DEFAULT_READY_TIMEOUT_SECONDS,
        max_stderr_bytes: int = DEFAULT_MAX_STDERR_BYTES,
        max_stdout_line_bytes: int = DEFAULT_MAX_STDOUT_LINE_BYTES,
        stderr_poll_interval: float = DEFAULT_STDERR_POLL_INTERVAL_SECONDS,
        expected_octave_version: str = EXPECTED_OCTAVE_VERSION,
        env: Mapping[str, str] | None = None,
    ):
        self.cmd = list(cmd)
        self.cwd = Path(cwd)
        self.timeout = float(timeout)
        self.ready_timeout = float(ready_timeout)
        self.max_stderr_bytes = int(max_stderr_bytes)
        self.max_stdout_line_bytes = int(max_stdout_line_bytes)
        self.stderr_poll_interval = float(stderr_poll_interval)
        if self.timeout <= 0 or self.ready_timeout <= 0:
            raise ValueError("timeout and ready_timeout must be positive")
        if self.max_stderr_bytes <= 0 or self.max_stdout_line_bytes <= 0:
            raise ValueError("max_stderr_bytes and max_stdout_line_bytes must be positive")
        if self.stderr_poll_interval <= 0:
            raise ValueError("stderr_poll_interval must be positive")
        self.expected_octave_version = expected_octave_version
        self.env = dict(env) if env is not None else None

        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._stderr_path: Path | None = None
        self._stderr_fh = None
        self._stdout_buf = bytearray()
        self._req_seq = 0

        self.octave_version: str | None = None
        self.eval_count: int = 0
        self.restart_count: int = 0
        self.restart_reasons: list[str] = []
        self.unexpected_restart_count: int = 0
        self.unexpected_restart_reasons: list[str] = []
        self.stderr_bytes_peak: int = 0
        self.stderr_bytes_total: int = 0
        self.last_stderr_tail: str = ""

    def __enter__(self) -> PersistentOctaveWorker:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def stderr_path(self) -> Path | None:
        return self._stderr_path

    def _next_req_id(self) -> str:
        self._req_seq += 1
        return f"req-{self._req_seq:06d}"

    def _record_stderr_metrics(self) -> int:
        if self._stderr_path is None or not self._stderr_path.exists():
            return 0
        size = self._stderr_path.stat().st_size
        if size > self.stderr_bytes_peak:
            self.stderr_bytes_peak = size
        return size

    def _check_inflight_stderr(self) -> None:
        size = self._record_stderr_metrics()
        if size >= self.max_stderr_bytes:
            tail = read_bounded_tail(self._stderr_path)
            raise StderrLimitError(
                f"Worker stderr exceeded {self.max_stderr_bytes} bytes in-flight "
                f"({size} bytes); stderr tail: {tail!r}"
            )

    def start(self) -> None:
        if os.name != "posix":
            raise WorkerError("Persistent Octave worker requires POSIX pipe selectors")
        if self.is_running:
            return
        self._cleanup_process(graceful=False)
        try:
            self._stderr_tmp_dir = tempfile.TemporaryDirectory(prefix="octave-worker-stderr-")
            self._stderr_path = Path(self._stderr_tmp_dir.name) / "stderr.log"
            # Redirect stderr strictly to a file (never subprocess.PIPE) to avoid 64 KB pipe deadlocks.
            self._stderr_fh = self._stderr_path.open("wb")
            self._stdout_buf = bytearray()
            self._proc = subprocess.Popen(
                self.cmd,
                cwd=str(self.cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_fh,
                bufsize=0,
                env=self.env,
            )
            if self._proc.stdin is None or self._proc.stdout is None:
                raise WorkerError("Worker pipes were not initialized")
            os.set_blocking(self._proc.stdin.fileno(), False)
            ready = self._read_line(self.ready_timeout)
            self.octave_version = parse_ready_line(
                ready,
                expected_version=self.expected_octave_version,
            )
        except Exception:
            tail = read_bounded_tail(self._stderr_path)
            self.last_stderr_tail = tail
            self._cleanup_process(graceful=False)
            raise

    def _write_pipe_with_deadline(
        self,
        fd: int,
        payload: bytes,
        deadline: float,
        *,
        check_stderr: bool = True,
        timeout_label: float | None = None,
    ) -> None:
        view = memoryview(payload)
        written = 0
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_WRITE)
        try:
            while written < len(view):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    label = self.timeout if timeout_label is None else timeout_label
                    raise WorkerTimeoutError(
                        f"Worker timed out writing request after {label:.1f}s"
                    )
                wait = min(remaining, self.stderr_poll_interval) if check_stderr else remaining
                events = sel.select(timeout=wait)
                if not events:
                    if check_stderr:
                        self._check_inflight_stderr()
                    continue
                try:
                    n = os.write(fd, view[written:])
                except BlockingIOError:
                    if check_stderr:
                        self._check_inflight_stderr()
                    continue
                if n == 0:
                    raise OSError("Short zero-byte write to worker stdin pipe")
                written += n
        finally:
            sel.close()

    def _cleanup_process(self, *, graceful: bool) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if graceful and proc.poll() is None and proc.stdin is not None:
                try:
                    req_id = self._next_req_id()
                    quit_payload = format_request("QUIT", req_id).encode("utf-8")
                    self._write_pipe_with_deadline(
                        proc.stdin.fileno(),
                        quit_payload,
                        time.monotonic() + 1.0,
                        check_stderr=False,
                        timeout_label=1.0,
                    )
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.flush()
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None
        if self._stderr_path is not None and self._stderr_path.exists():
            size = self._stderr_path.stat().st_size
            self.stderr_bytes_total += size
            if size > self.stderr_bytes_peak:
                self.stderr_bytes_peak = size
            self.last_stderr_tail = read_bounded_tail(self._stderr_path)
        if self._stderr_tmp_dir is not None:
            self._stderr_tmp_dir.cleanup()
            self._stderr_tmp_dir = None
        self._stderr_path = None
        self._stdout_buf = bytearray()

    def close(self) -> None:
        self._cleanup_process(graceful=True)

    def restart(self, reason: str, *, unexpected: bool = True) -> None:
        self.restart_count += 1
        self.restart_reasons.append(reason)
        if unexpected:
            self.unexpected_restart_count += 1
            self.unexpected_restart_reasons.append(reason)
        self._cleanup_process(graceful=False)
        self.start()

    def _take_line(self) -> str | None:
        newline_idx = self._stdout_buf.find(b"\n")
        if newline_idx != -1:
            if newline_idx + 1 > self.max_stdout_line_bytes:
                self._stdout_buf.clear()
                raise ProtocolError(
                    f"Worker stdout line exceeded {self.max_stdout_line_bytes} bytes"
                )
            self._check_inflight_stderr()
            line = bytes(self._stdout_buf[: newline_idx + 1])
            del self._stdout_buf[: newline_idx + 1]
            return line.decode("utf-8", errors="replace")
        if len(self._stdout_buf) > self.max_stdout_line_bytes:
            self._stdout_buf.clear()
            raise ProtocolError(
                f"Worker stdout buffer exceeded {self.max_stdout_line_bytes} bytes without newline"
            )

        return None

    def _read_line(self, timeout: float | None = None, *, deadline: float | None = None) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise WorkerError("Worker process is not running")
        if (line := self._take_line()) is not None:
            return line

        timeout_label = self.timeout if timeout is None else timeout
        if deadline is None:
            deadline = time.monotonic() + timeout_label

        fd = self._proc.stdout.fileno()
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerTimeoutError(f"Worker timed out after {timeout_label:.1f}s")
                wait = min(remaining, self.stderr_poll_interval)
                events = sel.select(timeout=wait)
                if not events:
                    self._check_inflight_stderr()
                    continue
                read_size = min(4096, max(1, self.max_stdout_line_bytes + 1 - len(self._stdout_buf)))
                chunk = os.read(fd, read_size)
                if not chunk:
                    rc = self._proc.poll()
                    tail = read_bounded_tail(self._stderr_path)
                    if self._stdout_buf:
                        partial_len = len(self._stdout_buf)
                        preview = bytes(self._stdout_buf[:256]).decode("utf-8", errors="replace")
                        self._stdout_buf.clear()
                        raise ProtocolError(
                            f"Worker closed stdout with unterminated line "
                            f"({partial_len} bytes, preview={preview!r}, rc={rc}); "
                            f"stderr tail: {tail!r}"
                        )
                    raise ProtocolError(
                        f"Worker closed stdout unexpectedly (rc={rc}); stderr tail: {tail!r}"
                    )
                self._stdout_buf.extend(chunk)
                if (line := self._take_line()) is not None:
                    return line
                self._check_inflight_stderr()
        finally:
            sel.close()

    def _send_and_receive(self, command: str, *fields: str) -> WorkerResponse:
        if not self.is_running:
            if self._proc is not None:
                self.restart("process-exited")
            else:
                self.start()
        assert self._proc is not None and self._proc.stdin is not None
        req_id = self._next_req_id()
        payload = format_request(command, req_id, *fields).encode("utf-8")
        deadline = time.monotonic() + self.timeout
        try:
            self._write_pipe_with_deadline(
                self._proc.stdin.fileno(),
                payload,
                deadline,
                check_stderr=True,
                timeout_label=self.timeout,
            )
            line = self._read_line(self.timeout, deadline=deadline)
            response = parse_response_line(line, req_id)
        except (OSError, WorkerTimeoutError, ProtocolError, StderrLimitError) as exc:
            reason = (
                f"stderr-cap-inflight:{self._record_stderr_metrics()}"
                if isinstance(exc, StderrLimitError)
                else type(exc).__name__
            )
            self.restart(reason)
            raise

        stderr_size = self._record_stderr_metrics()
        if response.kind == "ERR":
            tail = read_bounded_tail(self._stderr_path)
            self.restart(f"eval-error:{response.error_id}")
            raise WorkerEvalError(
                req_id=req_id,
                error_id=response.error_id or "octave:error",
                message=response.error_message or "",
                stderr_tail=tail,
            )
        if stderr_size >= self.max_stderr_bytes:
            self.restart(f"stderr-cap:{stderr_size}", unexpected=False)
        return response

    def ping(self) -> None:
        resp = self._send_and_receive("PING")
        if resp.kind != "PONG":
            self.restart(f"unexpected-ping-reply:{resp.kind}")
            raise ProtocolError(f"Expected PONG, got {resp.kind}")

    def eval_pair(self, ref_wav: Path, test_wav: Path) -> McGillResult:
        resp = self._send_and_receive("EVAL", str(ref_wav), str(test_wav))
        if resp.kind != "OK" or resp.adb_hex is None or resp.mod_hex is None:
            self.restart(f"unexpected-eval-reply:{resp.kind}")
            raise ProtocolError(f"Expected OK reply, got {resp.kind}")
        self.eval_count += 1
        adb = hex_to_float64(resp.adb_hex)
        mod = hex_to_float64(resp.mod_hex)
        raw, clipped = compute_2f_scores(mod, adb)
        return McGillResult(
            req_id=resp.req_id,
            adb_hex=resp.adb_hex,
            mod_hex=resp.mod_hex,
            adb=adb,
            avg_mod_diff_1b=mod,
            raw_score=raw,
            clipped_score=clipped,
        )


def check_order_permutation_invariance(
    worker: PersistentOctaveWorker,
    fresh_eval: Callable[[Path, Path], McGillResult],
    pairs: Sequence[tuple[str, Path, Path]],
) -> dict:
    """Verify bit-exact agreement across forward order, fresh replay, and reverse order.

    Raises StateLeakageError on any IEEE-754 hex mismatch between forward persistent,
    fresh one-shot, and reverse persistent execution.
    """
    if not pairs:
        raise ValueError("Expected at least one pair for order-permutation invariance check")

    restarts_before = worker.restart_count
    fresh_results: dict[str, McGillResult] = {}
    forward_results: dict[str, McGillResult] = {}
    reverse_results: dict[str, McGillResult] = {}

    for label, ref_wav, test_wav in pairs:
        fresh_results[label] = fresh_eval(ref_wav, test_wav)

    for label, ref_wav, test_wav in pairs:
        res = worker.eval_pair(ref_wav, test_wav)
        forward_results[label] = res
        fresh = fresh_results[label]
        if (res.adb_hex, res.mod_hex) != (fresh.adb_hex, fresh.mod_hex):
            witness = {
                "phase": "forward_vs_fresh",
                "label": label,
                "fresh_adb_hex": fresh.adb_hex,
                "forward_adb_hex": res.adb_hex,
                "fresh_mod_hex": fresh.mod_hex,
                "forward_mod_hex": res.mod_hex,
                "adb_abs_diff": abs(res.adb - fresh.adb),
                "mod_abs_diff": abs(res.avg_mod_diff_1b - fresh.avg_mod_diff_1b),
            }
            raise StateLeakageError(
                f"Persistent worker differed from fresh process on {label}: {witness}",
                witness=witness,
            )

    for label, ref_wav, test_wav in reversed(pairs):
        res = worker.eval_pair(ref_wav, test_wav)
        reverse_results[label] = res
        fwd = forward_results[label]
        if (res.adb_hex, res.mod_hex) != (fwd.adb_hex, fwd.mod_hex):
            witness = {
                "phase": "reverse_vs_forward",
                "label": label,
                "forward_adb_hex": fwd.adb_hex,
                "reverse_adb_hex": res.adb_hex,
                "forward_mod_hex": fwd.mod_hex,
                "reverse_mod_hex": res.mod_hex,
                "adb_abs_diff": abs(res.adb - fwd.adb),
                "mod_abs_diff": abs(res.avg_mod_diff_1b - fwd.avg_mod_diff_1b),
            }
            raise StateLeakageError(
                f"Order-permutation state leakage detected on {label}: {witness}",
                witness=witness,
            )

    if worker.restart_count != restarts_before:
        raise StateLeakageError(
            "Worker restarted during clean order-permutation check; leakage test invalid",
            witness={"restarts_before": restarts_before, "restarts_after": worker.restart_count},
        )

    return {
        "cases": len(pairs),
        "forward_exact_matches": len(pairs),
        "reverse_exact_matches": len(pairs),
        "max_adb_diff": 0.0,
        "max_mod_diff": 0.0,
        "restarts_during_sweep": 0,
    }
