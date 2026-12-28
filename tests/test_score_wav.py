"""Fail-closed RIFF/WAVE container checks for examples/score_wav.py."""
from array import array
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import errno
from io import StringIO
import os
from pathlib import Path
import runpy
import stat
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import torch
from torch2fmodel.waveform import score as waveform_score


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/score_wav.py"
score_wav = runpy.run_path(str(EXAMPLE))


def _chunk(chunk_id, payload):
    pad = b"\x00" if len(payload) % 2 == 1 else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


def _pcm16_bytes(samples):
    buf = array("h", samples)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _build_wav(
    data,
    *,
    channels=2,
    sample_rate=48000,
    format_tag=1,
    bits_per_sample=16,
    block_align=None,
    byte_rate=None,
    fmt_extra=b"",
    extra_before=(),
    extra_after=(),
    fact_samples=None,
):
    bytes_per_sample = bits_per_sample // 8
    if block_align is None:
        block_align = channels * bytes_per_sample
    if byte_rate is None:
        byte_rate = sample_rate * block_align
    fmt_payload = (
        struct.pack(
            "<HHIIHH",
            format_tag,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
        )
        + fmt_extra
    )
    body = bytearray()
    for chunk_id, payload in extra_before:
        body.extend(_chunk(chunk_id, payload))
    body.extend(_chunk(b"fmt ", fmt_payload))
    if fact_samples is not None:
        body.extend(_chunk(b"fact", struct.pack("<I", fact_samples)))
    body.extend(_chunk(b"data", data))
    for chunk_id, payload in extra_after:
        body.extend(_chunk(chunk_id, payload))
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + bytes(body)


def _extensible(*, size=22, valid_bits=16, mask=3, subformat=1):
    guid = struct.pack("<I", subformat) + bytes.fromhex("00001000800000aa00389b71")
    return struct.pack("<HHI", size, valid_bits, mask) + guid


def _corrupt_witnesses():
    """Build the corrupt WAV witnesses from https://github.com/turian/torch2fmodel/issues/411
    plus truncated_data."""
    valid_stereo = _build_wav(
        _pcm16_bytes([-32768, 0, 16384, -16384, 32767, -1, 1, 0]),
        channels=2,
        sample_rate=48000,
    )

    riff_sentinel = bytearray(valid_stereo)
    riff_sentinel[4:8] = struct.pack("<I", 0xFFFFFFFF)

    trailing_garbage = valid_stereo + b"TRAILING"

    odd_bytes_pcm16 = _build_wav(b"\x01\x02\x03\x04\x05", channels=2, sample_rate=48000)

    header_only_0samples = _build_wav(b"", channels=2, sample_rate=48000)

    truncated_data = bytearray(valid_stereo)
    data_pos = truncated_data.index(b"data")
    truncated_data[data_pos + 4 : data_pos + 8] = struct.pack("<I", 192000)

    return {
        "riff_sentinel_u32max": (bytes(riff_sentinel), r"0xFFFFFFFF sentinel"),
        "trailing_garbage": (trailing_garbage, r"RIFF size mismatch"),
        "odd_bytes_pcm16": (odd_bytes_pcm16, r"incomplete PCM16 frame"),
        "header_only_0samples": (header_only_0samples, r"empty WAV data"),
        "truncated_data": (bytes(truncated_data), r"truncated data chunk"),
    }


def _unprotected_wave_read_pcm(path):
    """Historical stdlib wave.open loader kept only as a planted-mistake control."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        if (
            wav.getframerate() != 48000
            or channels not in (1, 2)
            or wav.getsampwidth() != 2
            or wav.getcomptype() != "NONE"
        ):
            raise ValueError(f"{path}: expected 48 kHz mono or stereo PCM16")
        samples = array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
        if len(samples) != channels * wav.getnframes():
            raise ValueError(f"{path}: truncated audio")
    if sys.byteorder != "little":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.int16).reshape(-1, channels).T


def _fake_stat(mode, size):
    return os.stat_result((mode, 0, 0, 1, 0, 0, size, 0, 0, 0))


class ScoreWavGuard(unittest.TestCase):
    def test_clean_mono_and_stereo_round_trip(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)

            mono_samples = [-32768, -1234, 0, 1234, 32767]
            mono_path = root / "mono.wav"
            mono_path.write_bytes(_build_wav(_pcm16_bytes(mono_samples), channels=1))
            mono = score_wav["read_pcm"](str(mono_path))
            self.assertEqual(mono.dtype, torch.int16)
            self.assertEqual(mono.shape, (1, 5))
            self.assertEqual(mono.tolist(), [mono_samples])

            # Stereo PCM16 with odd-sized metadata chunks (valid 0x00 RIFF pad bytes),
            # 18-byte PCM fmt chunk (cbSize=0), and matching fact chunk.
            stereo_interleaved = [-32768, 32767, 1000, -1000, 0, 1, -1, 2048]
            stereo_path = root / "stereo_padded.wav"
            stereo_path.write_bytes(
                _build_wav(
                    _pcm16_bytes(stereo_interleaved),
                    channels=2,
                    fmt_extra=b"\x00\x00",
                    extra_before=[(b"JUNK", b"odd")],
                    extra_after=[(b"PAD ", b"xyz")],
                    fact_samples=4,
                )
            )
            stereo = score_wav["read_pcm"](stereo_path)
            self.assertEqual(stereo.dtype, torch.int16)
            self.assertEqual(stereo.shape, (2, 4))
            self.assertEqual(
                stereo.tolist(),
                [[-32768, 1000, 0, -1], [32767, -1000, 1, 2048]],
            )

            stdout, stderr = StringIO(), StringIO()
            with (
                patch.object(sys, "argv", ["score_wav.py", str(stereo_path), str(stereo_path)]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                score_wav["main"]()
            self.assertIn("Clipped 100.000", stdout.getvalue())
            self.assertIn("no retained frames", stderr.getvalue())

    def test_extensible_pcm16_matches_plain_pcm16(self):
        samples = [-32768, 32767, 1000, -1000]
        data = _pcm16_bytes(samples)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "input.wav"
            # Matching, absent, surplus and too few speaker positions all leave the samples alone.
            for channels, mask in ((1, 4), (1, 0), (2, 3), (2, 0), (2, 0x3F), (2, 4)):
                with self.subTest(channels=channels, mask=mask):
                    path.write_bytes(_build_wav(data, channels=channels))
                    plain = score_wav["read_pcm"](path)
                    self.assertEqual(plain.T.flatten().tolist(), samples)
                    path.write_bytes(_build_wav(
                        data, channels=channels, format_tag=0xFFFE, fmt_extra=_extensible(mask=mask)
                    ))
                    extensible = score_wav["read_pcm"](path)
                    self.assertEqual(extensible.dtype, plain.dtype)
                    self.assertTrue(torch.equal(extensible, plain))

    def test_other_extensible_variants_are_rejected(self):
        pcm16 = r"expected uncompressed mono or stereo PCM16"
        header = r"invalid extensible fmt chunk"
        valid_bits = r"valid bits differ"
        cases = [
            ("float_subformat", _extensible(subformat=3), 16, pcm16),
            ("wrong_guid_tail", _extensible()[:-1] + b"\x00", 16, pcm16),
            ("valid_bits_12", _extensible(valid_bits=12), 16, valid_bits),
            ("valid_bits_0", _extensible(valid_bits=0), 16, valid_bits),
            ("valid_bits_24_in_16", _extensible(valid_bits=24), 16, valid_bits),
            ("valid_bits_16_in_24", _extensible(), 24, valid_bits),
            ("pcm24", _extensible(valid_bits=24), 24, pcm16),
            ("cbsize_0", _extensible(size=0), 16, header),
            ("cbsize_24", _extensible(size=24), 16, header),
            ("no_extension", b"", 16, header),
            ("fmt_42_bytes", _extensible() + b"\x00\x00", 16, header),
        ]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "input.wav"
            for name, extra, bits, pattern in cases:
                with self.subTest(case=name):
                    path.write_bytes(_build_wav(
                        bytes(12), bits_per_sample=bits, format_tag=0xFFFE, fmt_extra=extra
                    ))
                    with self.assertRaisesRegex(ValueError, pattern):
                        score_wav["read_pcm"](path)
            # An extensible header must pass the same checks as a plain one.
            for name, fields, pattern in (
                ("sample_rate", {"sample_rate": 44100}, r"expected 48000 Hz"),
                ("channels", {"channels": 3}, pcm16),
                ("block_align", {"block_align": 2, "byte_rate": 192000}, r"inconsistent fmt block_align"),
                ("byte_rate", {"byte_rate": 12345}, r"inconsistent fmt byte_rate"),
            ):
                with self.subTest(case=name):
                    path.write_bytes(_build_wav(
                        bytes(12), format_tag=0xFFFE, fmt_extra=_extensible(), **fields
                    ))
                    with self.assertRaisesRegex(ValueError, pattern):
                        score_wav["read_pcm"](path)

    def test_corrupt_witnesses_fail_closed_in_read_pcm_and_cli(self):
        witnesses = _corrupt_witnesses()
        valid_bytes = _build_wav(_pcm16_bytes([1000, -1000] * 4), channels=2)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            valid_path = root / "valid.wav"
            valid_path.write_bytes(valid_bytes)

            for name, (payload, pattern) in witnesses.items():
                bad_path = root / f"{name}.wav"
                bad_path.write_bytes(payload)
                with self.subTest(witness=name, entry="read_pcm"):
                    with self.assertRaisesRegex(ValueError, pattern):
                        score_wav["read_pcm"](str(bad_path))
                with self.subTest(witness=name, entry="cli_both"):
                    with (
                        patch.object(sys, "argv", ["score_wav.py", str(bad_path), str(bad_path)]),
                        redirect_stdout(StringIO()),
                        redirect_stderr(StringIO()),
                        self.assertRaisesRegex(ValueError, pattern),
                    ):
                        score_wav["main"]()
                with self.subTest(witness=name, entry="cli_estimate"):
                    with (
                        patch.object(sys, "argv", ["score_wav.py", str(valid_path), str(bad_path)]),
                        redirect_stdout(StringIO()),
                        redirect_stderr(StringIO()),
                        self.assertRaisesRegex(ValueError, pattern),
                    ):
                        score_wav["main"]()

            # Exercise the script __main__ entrypoint directly without spawning a subprocess.
            sentinel_path = root / "riff_sentinel_u32max.wav"
            with (
                patch.object(sys, "argv", [str(EXAMPLE), str(sentinel_path), str(sentinel_path)]),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
                self.assertRaisesRegex(ValueError, r"0xFFFFFFFF sentinel"),
            ):
                runpy.run_path(str(EXAMPLE), run_name="__main__")

    def test_additional_malformed_and_unsupported_containers_fail_closed(self):
        valid = _build_wav(_pcm16_bytes([1000, -1000, 2000, -2000]), channels=2)
        data_pos = valid.index(b"data")

        data_sentinel = bytearray(valid)
        data_sentinel[data_pos + 4 : data_pos + 8] = struct.pack("<I", 0xFFFFFFFF)

        truncated_outer = valid[:-2]

        bad_riff = b"NOPE" + valid[4:]
        bad_wave = valid[:8] + b"AVI " + valid[12:]

        nonzero_pad = bytearray(
            _build_wav(_pcm16_bytes([1, 2]), channels=1, extra_before=[(b"JUNK", b"odd")])
        )
        junk_pos = nonzero_pad.index(b"JUNK")
        nonzero_pad[junk_pos + 8 + 3] = 0x01

        missing_pad_body = (
            _chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16))
            + _chunk(b"data", _pcm16_bytes([1, 2]))
            + b"PAD "
            + struct.pack("<I", 3)
            + b"xyz"
        )
        missing_pad = b"RIFF" + struct.pack("<I", 4 + len(missing_pad_body)) + b"WAVE" + missing_pad_body

        data_before_fmt_body = _chunk(b"data", _pcm16_bytes([1, 2])) + _chunk(
            b"fmt ", struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
        )
        data_before_fmt = (
            b"RIFF" + struct.pack("<I", 4 + len(data_before_fmt_body)) + b"WAVE" + data_before_fmt_body
        )

        duplicate_data = _build_wav(
            _pcm16_bytes([1, 2]),
            channels=1,
            extra_after=[(b"data", _pcm16_bytes([3, 4]))],
        )

        duplicate_fact_same = _build_wav(
            _pcm16_bytes([1, 2]),
            channels=1,
            fact_samples=2,
            extra_after=[(b"fact", struct.pack("<I", 2))],
        )

        duplicate_fact_bad_then_good = _build_wav(
            _pcm16_bytes([1, 2]),
            channels=1,
            fact_samples=99,
            extra_after=[(b"fact", struct.pack("<I", 2))],
        )

        mono_fmt = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
        stereo_fmt = struct.pack("<HHIIHH", 1, 2, 48000, 192000, 4, 16)
        mono_data = _pcm16_bytes([1, 2])

        def container(body):
            return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body

        duplicate_fmt = _build_wav(mono_data, channels=1, extra_before=[(b"fmt ", mono_fmt)])
        conflicting_fmt_after_data = _build_wav(
            mono_data, channels=1, extra_after=[(b"fmt ", stereo_fmt)]
        )
        short_fmt = container(_chunk(b"fmt ", mono_fmt[:14]) + _chunk(b"data", mono_data))
        short_fact = container(
            _chunk(b"fmt ", mono_fmt) + _chunk(b"fact", b"\x02\x00") + _chunk(b"data", mono_data)
        )
        partial_chunk_header = container(
            _chunk(b"fmt ", mono_fmt) + _chunk(b"data", mono_data) + b"JUNK"
        )
        # A chunk header is eight bytes long.
        seven_bytes_left = container(
            _chunk(b"fmt ", mono_fmt) + _chunk(b"data", mono_data) + b"JUNK" + bytes(3)
        )

        cases = [
            ("duplicate_fmt", duplicate_fmt, r"duplicate fmt chunk"),
            ("conflicting_fmt_after_data", conflicting_fmt_after_data, r"duplicate fmt chunk"),
            ("format_tag_3_with_16_bits", _build_wav(mono_data, channels=1, format_tag=3), r"expected uncompressed mono or stereo PCM16"),
            ("fmt_20_bytes", _build_wav(mono_data, channels=1, fmt_extra=bytes(4)), r"invalid fmt chunk size 20"),
            ("plain_fmt_40_bytes", _build_wav(mono_data, channels=1, fmt_extra=_extensible()), r"invalid fmt chunk size 40"),
            ("fmt_14_bytes", short_fmt, r"invalid fmt chunk size 14"),
            ("fact_2_bytes", short_fact, r"truncated fact chunk"),
            ("missing_fmt", container(b""), r"missing fmt chunk"),
            ("missing_data", container(_chunk(b"fmt ", mono_fmt)), r"missing data chunk"),
            ("partial_chunk_header", partial_chunk_header, r"truncated chunk header"),
            ("seven_bytes_left", seven_bytes_left, r"truncated chunk header"),
            ("empty_chunk_after_riff_size", valid + _chunk(b"JUNK", b""), r"RIFF size mismatch"),
            ("empty_0byte", b"", r"empty WAV file"),
            ("truncated_header", b"RIFF\x00\x00", r"truncated RIFF/WAVE header"),
            ("corrupt_riff_magic", bad_riff, r"invalid RIFF header"),
            ("corrupt_wave_header", bad_wave, r"invalid WAVE header"),
            ("data_sentinel_u32max", bytes(data_sentinel), r"0xFFFFFFFF sentinel"),
            ("truncated_file_outer", truncated_outer, r"RIFF size mismatch"),
            ("even_partial_frame_stereo", _build_wav(b"\x00" * 6, channels=2), r"incomplete PCM16 frame"),
            ("nonzero_pad_byte", bytes(nonzero_pad), r"non-zero RIFF pad byte"),
            ("missing_pad_byte", missing_pad, r"missing RIFF pad byte"),
            ("data_before_fmt", data_before_fmt, r"data chunk appeared before fmt"),
            ("duplicate_data", duplicate_data, r"duplicate data chunk"),
            ("duplicate_fact_same", duplicate_fact_same, r"duplicate fact chunk"),
            ("duplicate_fact_bad_then_good", duplicate_fact_bad_then_good, r"duplicate fact chunk"),
            ("unsupported_sr_44100", _build_wav(_pcm16_bytes([0, 0]), channels=1, sample_rate=44100), r"expected 48000 Hz"),
            ("unsupported_ch_3", _build_wav(_pcm16_bytes([0, 0, 0]), channels=3), r"expected uncompressed mono or stereo PCM16"),
            ("unsupported_pcm24", _build_wav(b"\x00" * 6, channels=1, bits_per_sample=24), r"expected uncompressed mono or stereo PCM16"),
            ("unsupported_float32", _build_wav(b"\x00" * 8, channels=1, format_tag=3, bits_per_sample=32), r"expected uncompressed mono or stereo PCM16"),
            ("nonzero_cbsize", _build_wav(_pcm16_bytes([0, 0]), channels=1, fmt_extra=b"\x02\x00"), r"non-zero cbSize"),
            ("inconsistent_block_align", _build_wav(_pcm16_bytes([0, 0]), channels=1, block_align=4, byte_rate=96000), r"inconsistent fmt block_align"),
            ("inconsistent_byte_rate", _build_wav(_pcm16_bytes([0, 0]), channels=1, byte_rate=12345), r"inconsistent fmt byte_rate"),
            ("fact_mismatch", _build_wav(_pcm16_bytes([0, 0]), channels=1, fact_samples=99), r"fact chunk declares 99 frames"),
            ("fact_too_low", _build_wav(_pcm16_bytes([0, 0]), channels=1, fact_samples=1), r"fact chunk declares 1 frames"),
        ]

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, payload, pattern in cases:
                path = root / f"{name}.wav"
                path.write_bytes(payload)
                with self.subTest(case=name):
                    with self.assertRaisesRegex(ValueError, pattern):
                        score_wav["read_pcm"](str(path))

    def test_planted_mistake_stdlib_wave_open_accepts_corrupt_witnesses(self):
        """Show that wave.open accepts witnesses from https://github.com/turian/torch2fmodel/issues/411.

        This control relies on the standard library staying lenient. If a later Python rejects
        one of these files, the control fails although our reader is still correct.
        """
        witnesses = _corrupt_witnesses()
        silently_accepted_by_wave = (
            "riff_sentinel_u32max",
            "trailing_garbage",
            "odd_bytes_pcm16",
            "header_only_0samples",
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in silently_accepted_by_wave:
                payload, pattern = witnesses[name]
                path = root / f"{name}.wav"
                path.write_bytes(payload)
                with self.subTest(witness=name):
                    pcm = _unprotected_wave_read_pcm(path)
                    with torch.no_grad():
                        result = waveform_score(pcm, pcm)
                    self.assertEqual(result.clipped.item(), 100.0)
                    with self.assertRaisesRegex(ValueError, pattern):
                        score_wav["read_pcm"](str(path))

    def test_non_regular_and_symlinked_wav_inputs_fail_closed(self):
        valid_bytes = _build_wav(_pcm16_bytes([1000, -1000] * 4), channels=2)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            valid_path = root / "valid.wav"
            valid_path.write_bytes(valid_bytes)

            with self.subTest(case="directory_lstat"):
                with self.assertRaisesRegex(ValueError, r"regular WAV file"):
                    score_wav["read_pcm"](root)

            with self.subTest(case="non_regular_fstat"):
                with (
                    patch.object(
                        score_wav["os"],
                        "fstat",
                        return_value=_fake_stat(stat.S_IFIFO | 0o600, len(valid_bytes)),
                    ),
                    patch.object(
                        score_wav["os"],
                        "fdopen",
                        side_effect=AssertionError("os.fdopen should not run on non-regular fd"),
                    ),
                    self.assertRaisesRegex(ValueError, r"regular WAV file"),
                ):
                    score_wav["read_pcm"](valid_path)

            with self.subTest(case="mocked_eloop_and_flags"):
                seen_flags = []

                def _raise_eloop(_path, flags):
                    seen_flags.append(flags)
                    raise OSError(errno.ELOOP, "Too many levels of symbolic links")

                with (
                    patch.object(score_wav["os"], "open", side_effect=_raise_eloop),
                    self.assertRaisesRegex(ValueError, r"symlinked WAV input"),
                ):
                    score_wav["read_pcm"](valid_path)
                self.assertEqual(len(seen_flags), 1)
                if hasattr(os, "O_NOFOLLOW"):
                    self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
                if hasattr(os, "O_NONBLOCK"):
                    self.assertTrue(seen_flags[0] & os.O_NONBLOCK)

            with self.subTest(case="mocked_eisdir"):
                def _raise_eisdir(_path, _flags):
                    raise OSError(errno.EISDIR, "Is a directory")

                with (
                    patch.object(score_wav["os"], "open", side_effect=_raise_eisdir),
                    self.assertRaisesRegex(ValueError, r"regular WAV file"),
                ):
                    score_wav["read_pcm"](valid_path)

            with self.subTest(case="unexpected_oserror_propagates"):
                def _raise_eacces(_path, _flags):
                    raise OSError(errno.EACCES, "Permission denied")

                with (
                    patch.object(score_wav["os"], "open", side_effect=_raise_eacces),
                    self.assertRaises(OSError) as ctx,
                ):
                    score_wav["read_pcm"](valid_path)
                self.assertEqual(ctx.exception.errno, errno.EACCES)

            link_path = root / "link.wav"
            dangling_path = root / "dangling.wav"
            try:
                link_path.symlink_to(valid_path)
                dangling_path.symlink_to(root / "nonexistent.wav")
            except (OSError, NotImplementedError):
                if sys.platform == "win32":
                    self.skipTest("symlinks require elevated privileges on Windows")
                raise

            for label, target in (
                ("symlink_path", link_path),
                ("symlink_str", str(link_path)),
                ("dangling_symlink", dangling_path),
            ):
                with self.subTest(case=label):
                    with self.assertRaisesRegex(ValueError, r"symlinked WAV input"):
                        score_wav["read_pcm"](target)

            with self.subTest(case="cli_symlink"):
                with (
                    patch.object(sys, "argv", ["score_wav.py", str(valid_path), str(link_path)]),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                    self.assertRaisesRegex(ValueError, r"symlinked WAV input"),
                ):
                    score_wav["main"]()

    def test_file_size_limit_guards_fail_closed(self):
        max_bytes = score_wav["_MAX_FILE_BYTES"]
        self.assertEqual(max_bytes, 512 * 1024 * 1024)
        valid_bytes = _build_wav(_pcm16_bytes([1000, -1000] * 4), channels=2)
        reader_globals = score_wav["_read_regular_bytes"].__globals__

        with tempfile.TemporaryDirectory() as work:
            valid_path = Path(work) / "valid.wav"
            valid_path.write_bytes(valid_bytes)

            with self.subTest(case="lstat_size_cap"):
                with (
                    patch.object(
                        score_wav["os"],
                        "lstat",
                        return_value=_fake_stat(stat.S_IFREG | 0o644, max_bytes + 1),
                    ),
                    patch.object(
                        score_wav["os"],
                        "open",
                        side_effect=AssertionError("os.open should not run after lstat size cap"),
                    ),
                    self.assertRaisesRegex(
                        ValueError,
                        rf"WAV file size {max_bytes + 1} exceeds maximum {max_bytes}",
                    ),
                ):
                    score_wav["read_pcm"](valid_path)

            with self.subTest(case="fstat_size_cap"):
                with (
                    patch.object(
                        score_wav["os"],
                        "fstat",
                        return_value=_fake_stat(stat.S_IFREG | 0o644, max_bytes + 1),
                    ),
                    patch.object(
                        score_wav["os"],
                        "fdopen",
                        side_effect=AssertionError("os.fdopen should not run after fstat size cap"),
                    ),
                    self.assertRaisesRegex(
                        ValueError,
                        rf"WAV file size {max_bytes + 1} exceeds maximum {max_bytes}",
                    ),
                ):
                    score_wav["read_pcm"](valid_path)

            with self.subTest(case="exact_boundary_accepted"):
                with patch.dict(reader_globals, {"_MAX_FILE_BYTES": len(valid_bytes)}):
                    decoded = score_wav["read_pcm"](valid_path)
                self.assertEqual(decoded.shape, (2, 4))
                self.assertEqual(decoded.dtype, torch.int16)

            with self.subTest(case="after_read_size_cap"):
                small_limit = 16
                self.assertGreater(len(valid_bytes), small_limit + 1)
                small_stat = _fake_stat(stat.S_IFREG | 0o644, small_limit)
                with (
                    patch.dict(reader_globals, {"_MAX_FILE_BYTES": small_limit}),
                    patch.object(score_wav["os"], "lstat", return_value=small_stat),
                    patch.object(score_wav["os"], "fstat", return_value=small_stat),
                    self.assertRaisesRegex(
                        ValueError,
                        rf"WAV file size exceeds maximum {small_limit}",
                    ),
                ):
                    score_wav["read_pcm"](valid_path)

    def test_bounded_read_and_close_on_success_and_rejection(self):
        reader = score_wav["_read_regular_bytes"]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "input.wav"
            data = _build_wav(_pcm16_bytes([1000, -1000] * 4))
            path.write_bytes(data)
            limit = len(data)
            fdopen = os.fdopen

            @contextmanager
            def observe(fd, *args, **kwargs):
                with fdopen(fd, *args, **kwargs) as stream:
                    read.side_effect = stream.read
                    yield Mock(read=read)

            for overflow in (False, True):
                with self.subTest(overflow=overflow):
                    # Keep the actual read, including one extra byte if the file grew.
                    path.write_bytes(data + (b"x" if overflow else b""))
                    read = Mock()
                    size_check = _fake_stat(stat.S_IFREG | 0o600, limit)
                    with (
                        patch.dict(reader.__globals__, {"_MAX_FILE_BYTES": limit}),
                        patch.object(os, "lstat", return_value=size_check),
                        patch.object(os, "fstat", return_value=size_check),
                        patch.object(os, "fdopen", side_effect=observe) as opened,
                        patch.object(os, "close", wraps=os.close) as closed,
                    ):
                        if overflow:
                            with self.assertRaisesRegex(ValueError, "exceeds maximum"):
                                reader(path)
                        else:
                            self.assertEqual(reader(path), data)
                    read.assert_called_once_with(limit + 1)
                    fd = opened.call_args.args[0]
                    closed.assert_called_once_with(fd)
                    with self.assertRaises(OSError):
                        os.fstat(fd)

    def test_planted_mistake_unprotected_open_follows_symlink(self):
        """Prove _read_regular_bytes is load-bearing by showing plain open follows a symlink."""
        valid_bytes = _build_wav(_pcm16_bytes([-32768, 32767, 1000, -1000]), channels=2)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            valid_path = root / "valid.wav"
            valid_path.write_bytes(valid_bytes)
            link_path = root / "link.wav"
            try:
                link_path.symlink_to(valid_path)
            except (OSError, NotImplementedError):
                if sys.platform == "win32":
                    self.skipTest("symlinks require elevated privileges on Windows")
                raise

            # Historical read_pcm used unbounded open(path, "rb").read(), which follows symlinks.
            with open(link_path, "rb") as stream:
                raw = stream.read()
            self.assertEqual(raw, valid_bytes)
            expected = score_wav["read_pcm"](valid_path)
            read_pcm = score_wav["read_pcm"]
            with patch.dict(read_pcm.__globals__, {"_read_regular_bytes": Path.read_bytes}):
                torch.testing.assert_close(read_pcm(link_path), expected, rtol=0, atol=0)

            with self.assertRaisesRegex(ValueError, r"symlinked WAV input"):
                score_wav["read_pcm"](link_path)


if __name__ == "__main__":
    unittest.main()
