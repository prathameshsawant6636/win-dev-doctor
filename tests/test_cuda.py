"""Tests for the CUDA / NVIDIA GPU toolchain diagnostic."""

import subprocess
from unittest.mock import Mock

from win_dev_doctor.checks import cuda
from win_dev_doctor.models import Status

SMI = "C:/Windows/System32/nvidia-smi.exe"
GPU_LINE = "NVIDIA GeForce RTX 4070, 551.23\n"
NVCC_BANNER = "nvcc: NVIDIA (R) Cuda compiler driver\n"


def _which(monkeypatch, found):
    monkeypatch.setattr(cuda.shutil, "which", lambda name: found.get(name))


def _fake_run(command, **kwargs):
    out = GPU_LINE if command[0] == SMI else NVCC_BANNER
    return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")


def test_nothing_detected_is_informational(monkeypatch):
    _which(monkeypatch, {})
    monkeypatch.delenv("CUDA_PATH", raising=False)
    run = Mock()
    monkeypatch.setattr(cuda.subprocess, "run", run)

    assert cuda.CudaCheck().run().status is Status.INFO
    run.assert_not_called()


def test_gpu_without_nvcc_is_informational(monkeypatch):
    _which(monkeypatch, {"nvidia-smi": SMI})
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(cuda.subprocess, "run", _fake_run)

    result = cuda.CudaCheck().run()

    assert result.status is Status.INFO
    assert "RTX 4070" in result.summary


def test_cuda_path_to_missing_folder_warns(monkeypatch, tmp_path):
    _which(monkeypatch, {})
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "missing"))

    result = cuda.CudaCheck().run()

    assert result.status is Status.WARN
    assert "missing folder" in result.summary


def test_cuda_path_conflicting_with_nvcc_warns(monkeypatch, tmp_path):
    root = tmp_path / "v12.4"
    root.mkdir()
    other_nvcc = tmp_path / "other" / "bin" / "nvcc.exe"
    _which(monkeypatch, {"nvcc": str(other_nvcc)})
    monkeypatch.setenv("CUDA_PATH", str(root))

    result = cuda.CudaCheck().run()

    assert result.status is Status.WARN
    assert "conflicts" in result.summary


def test_matching_gpu_and_toolkit_is_ok(monkeypatch, tmp_path):
    root = tmp_path / "v12.4"
    root.mkdir()
    nvcc = root / "bin" / "nvcc.exe"
    _which(monkeypatch, {"nvidia-smi": SMI, "nvcc": str(nvcc)})
    monkeypatch.setenv("CUDA_PATH", str(root))
    monkeypatch.setattr(cuda.subprocess, "run", _fake_run)

    result = cuda.CudaCheck().run()

    assert result.status is Status.OK
    assert "RTX 4070" in result.summary


def test_unreadable_versions_still_report_ok(monkeypatch, tmp_path):
    root = tmp_path / "v12.4"
    root.mkdir()
    nvcc = root / "bin" / "nvcc.exe"
    _which(monkeypatch, {"nvidia-smi": SMI, "nvcc": str(nvcc)})
    monkeypatch.setenv("CUDA_PATH", str(root))
    monkeypatch.setattr(cuda.subprocess, "run", Mock(side_effect=OSError()))

    result = cuda.CudaCheck().run()

    assert result.status is Status.OK
    assert "unknown" in result.summary
