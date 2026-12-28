"""Lightweight background nvidia-smi sampler for power (W), VRAM (MiB), clock (MHz), temp (C)."""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Any


def query_gpu_once() -> dict[str, float]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=power.draw,memory.used,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip().splitlines()[0]
    vals = [x.strip() for x in out.split(",")]
    return {
        "power_w": float(vals[0]),
        "mem_used_mib": float(vals[1]),
        "clk_gr_mhz": float(vals[2]),
        "clk_mem_mhz": float(vals[3]),
        "temp_c": float(vals[4]),
        "util_pct": float(vals[5]),
    }


class GpuMonitor:
    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_mem_mib: float = 0.0
        self.baseline_temp_c: float = 0.0

    def __enter__(self) -> "GpuMonitor":
        try:
            b = query_gpu_once()
            self.baseline_mem_mib = b["mem_used_mib"]
            self.baseline_temp_c = b["temp_c"]
        except Exception:
            pass
        self._stop.clear()
        self.samples.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.samples.append(query_gpu_once())
            except Exception:
                pass
            dt = time.perf_counter() - t0
            rem = self.interval_s - dt
            if rem > 0:
                self._stop.wait(rem)

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {
                "n_samples": 0,
                "avg_power_w": 0.0,
                "max_power_w": 0.0,
                "peak_mem_mib": self.baseline_mem_mib,
                "vram_delta_mib": 0.0,
                "avg_clk_gr_mhz": 0.0,
                "avg_temp_c": self.baseline_temp_c,
                "max_temp_c": self.baseline_temp_c,
                "avg_util_pct": 0.0,
            }
        # Also include steady-state (drop first/last sample if >= 4 samples)
        s = self.samples
        pw = [x["power_w"] for x in s]
        mem = [x["mem_used_mib"] for x in s]
        clk = [x["clk_gr_mhz"] for x in s]
        tmp = [x["temp_c"] for x in s]
        utl = [x["util_pct"] for x in s]
        return {
            "n_samples": len(s),
            "avg_power_w": round(sum(pw) / len(pw), 2),
            "max_power_w": round(max(pw), 2),
            "baseline_mem_mib": round(self.baseline_mem_mib, 1),
            "peak_mem_mib": round(max(mem), 1),
            "vram_delta_mib": round(max(mem) - self.baseline_mem_mib, 1),
            "avg_clk_gr_mhz": round(sum(clk) / len(clk), 0),
            "avg_temp_c": round(sum(tmp) / len(tmp), 1),
            "max_temp_c": round(max(tmp), 1),
            "avg_util_pct": round(sum(utl) / len(utl), 1),
        }
