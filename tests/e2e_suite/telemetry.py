"""Hardware, VRAM, host load, and solver stdout/stderr telemetry for E2E suite."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Any

import psutil

from tests.e2e_suite import HOST_LOAD_MAX, VRAM_LIMIT_MIB

_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def parse_kv(line: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV_RE.finditer(line)}


def _coerce_num(val: str) -> Any:
    try:
        if "." in val or "e" in val.lower():
            return float(val)
        return int(val)
    except ValueError:
        return val


def parse_solver_logs(text: str) -> dict[str, Any]:
    """Parse all solver telemetry lines emitted by Fortran and CUDA drivers."""
    gpu_gmres: list[dict[str, Any]] = []
    gpu_post: list[dict[str, Any]] = []
    msspec_timing: list[dict[str, Any]] = []
    solver_status: list[dict[str, Any]] = []
    source_compression: list[dict[str, Any]] = []
    tree_gmres: list[dict[str, Any]] = []
    check_mv: list[dict[str, Any]] = []
    check_tree: list[dict[str, Any]] = []
    py_done: dict[str, Any] = {}
    py_energy: list[dict[str, Any]] = []
    none_available = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if "none_available" in line:
            none_available = True

        if line.startswith("GPU_GMRES "):
            kv = {k: _coerce_num(v) for k, v in parse_kv(line).items()}
            gpu_gmres.append(kv)
        elif line.startswith("GPU_POST "):
            kv = {k: _coerce_num(v) for k, v in parse_kv(line).items()}
            gpu_post.append(kv)
        elif line.startswith("GPU_GMRES_CHECK_MV"):
            kv = {k: _coerce_num(v) for k, v in parse_kv(line).items()}
            check_mv.append(kv)
        elif line.startswith("GPU_GMRES_CHECK_TREE"):
            kv = {k: _coerce_num(v) for k, v in parse_kv(line).items()}
            check_tree.append(kv)
        elif "MSSPEC_TIMING" in line and "=" in line:
            rhs = line.split("=", 1)[1].strip().split()
            if len(rhs) >= 5:
                try:
                    msspec_timing.append({
                        "je": int(float(rhs[0])),
                        "tree_setup_s": float(rhs[1]),
                        "solve_s": float(rhs[2]),
                        "n": int(float(rhs[3])),
                        "na": int(float(rhs[4])),
                    })
                except ValueError:
                    pass
        elif "MSSPEC_SOLVER_STATUS" in line and "=" in line:
            rhs = line.split("=", 1)[1].strip().split()
            entry: dict[str, Any] = {"raw": line}
            if len(rhs) >= 3:
                try:
                    entry["je"] = int(float(rhs[0]))
                    entry["tree_info"] = int(float(rhs[1]))
                    entry["status"] = rhs[2]
                except ValueError:
                    pass
            solver_status.append(entry)
        elif "MSSPEC_SOURCE_COMPRESSION" in line and "=" in line:
            rhs = line.split("=", 1)[1].strip().split()
            if len(rhs) >= 2:
                try:
                    source_compression.append({
                        "raw_rhs": int(float(rhs[0])),
                        "combined_rhs": int(float(rhs[1])),
                    })
                except ValueError:
                    pass
        elif "TREE_GMRES" in line:
            entry_tg: dict[str, Any] = {"raw": line}
            if "iterations,rhs=" in line and "=" in line:
                parts = line.split("=", 1)[1].strip().split()
                if len(parts) >= 2:
                    try:
                        entry_tg["iterations"] = int(float(parts[0]))
                        entry_tg["rhs"] = int(float(parts[1]))
                    except ValueError:
                        pass
            elif "stop_after=" in line and "=" in line:
                parts = line.split("=", 1)[1].strip().split()
                if parts:
                    try:
                        entry_tg["stop_after"] = int(float(parts[0]))
                    except ValueError:
                        pass
            tree_gmres.append(entry_tg)
        elif line.startswith("PY_DONE "):
            py_done = {k: _coerce_num(v) for k, v in parse_kv(line).items()}
        elif line.startswith("PY_ENERGY_TIMING "):
            py_energy.append({k: _coerce_num(v) for k, v in parse_kv(line).items()})

    return {
        "gpu_gmres": gpu_gmres,
        "gpu_post": gpu_post,
        "msspec_timing": msspec_timing,
        "solver_status": solver_status,
        "source_compression": source_compression,
        "tree_gmres": tree_gmres,
        "check_mv": check_mv,
        "check_tree": check_tree,
        "py_done": py_done,
        "py_energy": py_energy,
        "none_available": none_available,
    }


def sample_gpu_vram_mib() -> float | None:
    """Query current GPU memory.used in MiB via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return None
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        return float(lines[0])
    except Exception:
        return None


def check_gpu_compute_apps() -> list[dict[str, Any]]:
    """Return active GPU compute processes reported by nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return []
        apps: list[dict[str, Any]] = []
        for ln in proc.stdout.splitlines():
            s = ln.strip()
            if not s:
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) >= 3:
                try:
                    pid = int(parts[0])
                except ValueError:
                    pid = -1
                try:
                    mem = float(parts[2])
                except ValueError:
                    mem = 0.0
                apps.append({"pid": pid, "name": parts[1], "used_memory_mib": mem})
        return apps
    except Exception:
        return []


class VramMonitor:
    """Context manager polling nvidia-smi memory.used at 0.15 s intervals."""

    def __init__(self, interval_s: float = 0.15) -> None:
        self.interval_s = interval_s
        self.base_mib: float | None = None
        self.peak_mib: float | None = None
        self.delta_mib: float = 0.0
        self.samples: list[float] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            val = sample_gpu_vram_mib()
            if val is not None:
                self.samples.append(val)
                if self.peak_mib is None or val > self.peak_mib:
                    self.peak_mib = val

    def __enter__(self) -> "VramMonitor":
        self.base_mib = sample_gpu_vram_mib()
        self.peak_mib = self.base_mib
        if self.base_mib is not None:
            self.samples.append(self.base_mib)
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        final_val = sample_gpu_vram_mib()
        if final_val is not None:
            self.samples.append(final_val)
            if self.peak_mib is None or final_val > self.peak_mib:
                self.peak_mib = final_val
        if self.base_mib is not None and self.peak_mib is not None:
            self.delta_mib = max(0.0, self.peak_mib - self.base_mib)


def effective_peak_vram_mib(solver_vram_mb: float | None, smi_peak_mb: float | None) -> float:
    return max(float(solver_vram_mb or 0.0), float(smi_peak_mb or 0.0))


def check_vram_budget(solver_vram_mb: float | None, smi_peak_mb: float | None) -> tuple[bool, float]:
    peak = effective_peak_vram_mib(solver_vram_mb, smi_peak_mb)
    return (peak < VRAM_LIMIT_MIB), peak


def get_host_telemetry() -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg()
    vm = psutil.virtual_memory()
    return {
        "loadavg_1m": round(float(load1), 3),
        "loadavg_5m": round(float(load5), 3),
        "loadavg_15m": round(float(load15), 3),
        "ram_total_mib": round(vm.total / (1024.0 ** 2), 2),
        "ram_available_mib": round(vm.available / (1024.0 ** 2), 2),
        "ram_used_pct": round(float(vm.percent), 2),
        "gpu_compute_apps": check_gpu_compute_apps(),
    }


def check_host_clean(allow_busy_host: bool = False, max_load: float = HOST_LOAD_MAX) -> dict[str, Any]:
    info = get_host_telemetry()
    reasons: list[str] = []
    if info["loadavg_1m"] > max_load:
        reasons.append(f"loadavg_1m={info['loadavg_1m']:.2f} > {max_load:.2f}")
    if info["gpu_compute_apps"]:
        reasons.append(f"active_gpu_compute_apps={len(info['gpu_compute_apps'])}")
    clean = len(reasons) == 0
    if clean:
        status = "CLEAN"
    elif allow_busy_host:
        status = "CONTENTION_WARN"
    else:
        status = "CONTENTION_FAIL"
    return {
        "clean": clean,
        "status": status,
        "reasons": reasons,
        "telemetry": info,
    }
