"""Report CUDA / NVIDIA GPU and nvcc toolkit health."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from win_dev_doctor.models import BaseCheck, CheckResult, Status


def _first_line(command: list[str]) -> str | None:
    """Return the first non-empty output line of `command`, or None if it fails."""
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln.strip() for ln in (proc.stdout or proc.stderr).splitlines() if ln.strip()]
    return lines[0] if lines else None


class CudaCheck(BaseCheck):
    id = "cuda"
    name = "CUDA / NVIDIA GPU"
    category = "toolchain"
    description = "Check the NVIDIA GPU driver, nvcc toolkit and CUDA_PATH."
    order = 38

    def run(self) -> CheckResult:
        smi = shutil.which("nvidia-smi")
        nvcc = shutil.which("nvcc")
        cuda_path = os.environ.get("CUDA_PATH")

        if cuda_path and not Path(cuda_path).is_dir():
            status = Status.WARN
            summary = f"CUDA_PATH points to a missing folder: {cuda_path}"
        elif cuda_path and nvcc and Path(cuda_path).resolve() not in Path(nvcc).resolve().parents:
            status = Status.WARN
            summary = f"CUDA_PATH ({cuda_path}) conflicts with the nvcc on PATH ({nvcc})"
        elif smi is None and nvcc is None and not cuda_path:
            status = Status.INFO
            summary = "No NVIDIA GPU or CUDA toolkit detected"
        elif nvcc is None:
            gpu = (
                _first_line([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"])
                if smi
                else None
            )
            status = Status.INFO
            summary = f"NVIDIA GPU found ({gpu}) but nvcc is not on PATH" if gpu else "nvcc is not on PATH"
        else:
            gpu = (
                _first_line([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"])
                if smi
                else None
            )
            toolkit = _first_line([nvcc, "--version"])
            status = Status.OK
            summary = f"GPU: {gpu or 'unknown'}; nvcc: {toolkit or 'version unreadable'}"

        return CheckResult(
            check_id=self.id, name=self.name, category=self.category, status=status, summary=summary
        )
