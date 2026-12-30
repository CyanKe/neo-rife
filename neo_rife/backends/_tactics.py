"""Zero-compile Micro-Autotuner and persistent tactic cache for NeoRIFE CudaFusedBackend v4.

Selects the hardware-optimal precompiled kernel variant per unique ``(op, shape)``
across any NVIDIA ``sm_80+`` GPU (RTX 30/40/50, L4, A100, H100, RTX PRO 6000 G4, ...)
using ``cudaEvent`` micro-benchmarks (~30-80 ms total on first run, 0 ms cached).

Strictly zero ``torch``, zero ``cupy``, zero ``tensorrt``, and zero runtime compilation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Callable

__all__ = [
    "TACTIC_SCHEMA_VERSION",
    "resolve_autotune_mode",
    "resolve_tactics_cache_path",
    "fatbin_fingerprint",
    "make_device_key",
    "TacticCache",
    "benchmark_candidates",
]

TACTIC_SCHEMA_VERSION = 4


def resolve_autotune_mode(autotune: bool | str | None = None) -> str:
    """Resolve Micro-Autotuner mode: ``'auto'``, ``'off'``, or ``'force'``."""
    if autotune is None:
        raw = os.environ.get("NEO_RIFE_AUTOTUNE", "auto")
    elif isinstance(autotune, bool):
        return "auto" if autotune else "off"
    else:
        raw = str(autotune)

    norm = raw.strip().lower()
    if norm in ("", "auto", "on", "1", "true", "yes"):
        return "auto"
    if norm in ("off", "0", "false", "no", "none", "disabled"):
        return "off"
    if norm in ("force", "retune", "refresh"):
        return "force"
    raise ValueError(
        f"Invalid autotune={autotune!r}. Expected 'auto' (default), 'off'/False, or 'force'."
    )


def resolve_tactics_cache_path(cache_dir: str | Path | None = None) -> Path:
    """Return the persistent JSON path for cached per-GPU kernel tactics."""
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
    else:
        env_dir = os.environ.get("NEO_RIFE_CACHE_DIR", "").strip()
        base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".cache" / "neo_rife")
    return base / f"tactics_v{TACTIC_SCHEMA_VERSION}.json"


def fatbin_fingerprint(fatbin_bytes: bytes) -> str:
    """Short stable digest of the loaded fatbin so kernel upgrades auto-invalidate cache."""
    return hashlib.sha256(fatbin_bytes).hexdigest()[:12]


def make_device_key(
    dev_info: dict[str, Any],
    fb_digest: str,
    acc_mode: str,
    use_cuda_graph: bool,
) -> str:
    """Build a unique hardware + driver + fatbin + mode cache key."""
    name = str(dev_info.get("name", "unknown")).strip().replace("|", "_")
    sm = dev_info.get("sm", (0, 0))
    sm_str = f"sm{int(sm[0])}{int(sm[1])}" if isinstance(sm, (tuple, list)) and len(sm) == 2 else "sm00"
    sm_cnt = int(dev_info.get("sm_count", 0))
    drv_ver = int(dev_info.get("driver_version", 0))
    return f"{name}|{sm_str}|n{sm_cnt}|drv{drv_ver}|fb{fb_digest}|{acc_mode}|g{int(bool(use_cuda_graph))}"


class TacticCache:
    """Safe, atomic JSON cache mapping ``device_key -> {shape_key: tactic_name}``."""

    def __init__(self, path: Path, device_key: str, *, ignore_existing: bool = False):
        self.path = path
        self.device_key = device_key
        self._tactics: dict[str, str] = {}
        self._dirty = False
        if not ignore_existing:
            self._load()

    def _load(self) -> None:
        try:
            if not self.path.is_file():
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema") != TACTIC_SCHEMA_VERSION:
                return
            devices = data.get("devices")
            if isinstance(devices, dict):
                entry = devices.get(self.device_key)
                if isinstance(entry, dict):
                    self._tactics = {str(k): str(v) for k, v in entry.items()}
        except Exception:
            self._tactics = {}

    def get(self, shape_key: str) -> str | None:
        return self._tactics.get(shape_key)

    def set(self, shape_key: str, tactic: str) -> None:
        if self._tactics.get(shape_key) != tactic:
            self._tactics[shape_key] = tactic
            self._dirty = True

    def snapshot(self) -> dict[str, str]:
        return dict(self._tactics)

    def save(self) -> bool:
        if not self._dirty:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {"schema": TACTIC_SCHEMA_VERSION, "devices": {}}
            if self.path.is_file():
                try:
                    existing = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict) and existing.get("schema") == TACTIC_SCHEMA_VERSION:
                        devs = existing.get("devices")
                        if isinstance(devs, dict):
                            payload["devices"] = dict(devs)
                except Exception:
                    pass
            prev = payload["devices"].get(self.device_key)
            merged = dict(prev) if isinstance(prev, dict) else {}
            merged.update(self._tactics)
            payload["devices"][self.device_key] = merged

            fd, tmp_name = tempfile.mkstemp(
                prefix=".tactics_", suffix=".tmp", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2, sort_keys=True)
                os.replace(tmp_name, self.path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            self._dirty = False
            return True
        except Exception:
            return False


def benchmark_candidates(
    rt,
    stream_ptr: int,
    candidates: list[tuple[str, Callable[[int], None]]],
    *,
    capture_stream: int = 0,
    warmup: int = 2,
    samples: int = 5,
) -> tuple[str, dict[str, float]]:
    """Measure precompiled CUDA kernel candidates on ``stream_ptr`` using ``cudaEvent``.

    When ``capture_stream`` is provided, each candidate's batched repeats are captured
    into a mini CUDA Graph so multi-kernel tactics (e.g. Split-K + reduce) are timed
    with zero WDDM/host launch gap, matching real CUDA Graph execution.
    Returns ``(winner_name, {candidate_name: median_ms})``.
    """
    if not candidates:
        raise ValueError("benchmark_candidates requires at least one candidate.")
    if len(candidates) == 1:
        return candidates[0][0], {candidates[0][0]: 0.0}

    err, ev_s = rt.cudaEventCreate()
    if int(err) != 0:
        return candidates[0][0], {}
    err, ev_e = rt.cudaEventCreate()
    if int(err) != 0:
        try:
            rt.cudaEventDestroy(ev_s)
        except Exception:
            pass
        return candidates[0][0], {}

    timings: dict[str, float] = {}
    try:
        # Pilot the first candidate to choose an appropriate repeat count per bracket
        repeats = 1
        try:
            fn0 = candidates[0][1]
            for _ in range(max(1, warmup)):
                fn0(stream_ptr)
            rt.cudaEventRecord(ev_s, stream_ptr)
            fn0(stream_ptr)
            rt.cudaEventRecord(ev_e, stream_ptr)
            rt.cudaEventSynchronize(ev_e)
            e_ms, pilot_ms = rt.cudaEventElapsedTime(ev_s, ev_e)
            if int(e_ms) == 0 and pilot_ms > 0.0:
                if pilot_ms < 0.05:
                    repeats = 8
                elif pilot_ms < 0.15:
                    repeats = 4
                elif pilot_ms < 0.35:
                    repeats = 2
        except Exception:
            repeats = 1

        use_graph = bool(capture_stream)
        cap_mode = (
            rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed if use_graph else None
        )

        # Pre-capture all candidate mini-graphs upfront so interleaved rounds measure
        # every candidate under identical GPU clock / thermal conditions (A/B/C, C/B/A).
        prepared: list[tuple[str, Any, Any, Any]] = []  # (name, fn, graph, g_exec)
        try:
            for name, fn in candidates:
                if use_graph:
                    graph = None
                    g_exec = None
                    try:
                        rt.cudaStreamSynchronize(stream_ptr)
                        err_b = rt.cudaStreamBeginCapture(capture_stream, cap_mode)
                        if int(err_b[0] if isinstance(err_b, tuple) else err_b) != 0:
                            raise RuntimeError("beginCapture failed")
                        try:
                            for _ in range(repeats):
                                fn(capture_stream)
                        except Exception:
                            try:
                                rt.cudaStreamEndCapture(capture_stream)
                            except Exception:
                                pass
                            raise
                        err_e, graph = rt.cudaStreamEndCapture(capture_stream)
                        if int(err_e) != 0:
                            raise RuntimeError("endCapture failed")
                        err_i, g_exec = rt.cudaGraphInstantiate(graph, 0)
                        if int(err_i) != 0:
                            raise RuntimeError("graphInstantiate failed")
                        prepared.append((name, fn, graph, g_exec))
                    except Exception:
                        if g_exec is not None:
                            try:
                                rt.cudaGraphExecDestroy(g_exec)
                            except Exception:
                                pass
                        if graph is not None:
                            try:
                                rt.cudaGraphDestroy(graph)
                            except Exception:
                                pass
                else:
                    prepared.append((name, fn, None, None))

            if not prepared:
                return candidates[0][0], {}

            # Interleaved warmup across all candidates
            for _ in range(warmup):
                for _name, fn, _graph, g_exec in prepared:
                    if g_exec is not None:
                        rt.cudaGraphLaunch(g_exec, stream_ptr)
                    else:
                        fn(stream_ptr)
            rt.cudaStreamSynchronize(stream_ptr)

            # Interleaved alternating-order timed rounds (eliminates GPU clock drift bias!)
            per_cand: dict[str, list[float]] = {name: [] for name, _, _, _ in prepared}
            for rnd in range(samples):
                order = prepared if (rnd & 1) == 0 else list(reversed(prepared))
                for name, fn, _graph, g_exec in order:
                    try:
                        rt.cudaEventRecord(ev_s, stream_ptr)
                        if g_exec is not None:
                            rt.cudaGraphLaunch(g_exec, stream_ptr)
                        else:
                            for _ in range(repeats):
                                fn(stream_ptr)
                        rt.cudaEventRecord(ev_e, stream_ptr)
                        rt.cudaEventSynchronize(ev_e)
                        e_ms, ms = rt.cudaEventElapsedTime(ev_s, ev_e)
                        if int(e_ms) == 0:
                            per_cand[name].append(float(ms) / float(repeats))
                    except Exception:
                        continue

            for name, vals in per_cand.items():
                if vals:
                    timings[name] = float(statistics.median(vals))
        finally:
            for _name, _fn, graph, g_exec in prepared:
                if g_exec is not None:
                    try:
                        rt.cudaGraphExecDestroy(g_exec)
                    except Exception:
                        pass
                if graph is not None:
                    try:
                        rt.cudaGraphDestroy(graph)
                    except Exception:
                        pass
    finally:
        try:
            rt.cudaEventDestroy(ev_s)
        except Exception:
            pass
        try:
            rt.cudaEventDestroy(ev_e)
        except Exception:
            pass

    if not timings:
        return candidates[0][0], {}
    winner = min(timings.items(), key=lambda kv: kv[1])[0]
    return winner, timings
