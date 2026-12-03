"""dream_device on NVIDIA and AMD: Ollama keeps the GPU on an AMD card (PyTorch has no CUDA there, but
Ollama has its own GPU support), and only Device cpu sends it to the CPU. CPU-only helpers get every
brand's GPU hidden."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import dream_device  # noqa: E402


def _config(monkeypatch, tmp_path, **dream):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"Config": {"DREAM": dream}}), encoding="utf-8")
    monkeypatch.setattr(dream_device, "CONFIG_PATH", str(p))


@pytest.mark.parametrize("device,cuda,cpu_llm", [
    ("cuda", True, False),     # NVIDIA
    ("cuda", False, False),    # AMD: no CUDA PyTorch, Ollama still on the GPU
    ("auto", False, False),
    ("cpu", True, True),       # asked for the CPU
    ("cpu", False, True),
])
def test_ollama_options(monkeypatch, tmp_path, device, cuda, cpu_llm):
    _config(monkeypatch, tmp_path, Device=device)
    monkeypatch.setattr(dream_device, "_gpu_present", lambda: cuda)
    opts = dream_device.ollama_options(temperature=0.7)
    assert opts["temperature"] == 0.7
    assert (opts.get("num_gpu") == 0) == cpu_llm


def test_cpu_helpers_hide_every_gpu(monkeypatch, tmp_path):
    _config(monkeypatch, tmp_path, ImageDevice="cpu")
    env = dream_device.subprocess_env("image")
    assert env["CUDA_VISIBLE_DEVICES"] == "-1" and env["HIP_VISIBLE_DEVICES"] == "-1"
