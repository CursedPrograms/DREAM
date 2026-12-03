"""WhisperEngine: whisper.cpp's whisper_serve for GPUs PyTorch can't use (AMD/Intel through Vulkan).

The protocol and the engine choice run against a pretend whisper_serve (a few lines of Python), so
they need no build. The real one is tested too when cpp_dream has built it (build_whisper_gpu.bat):
it transcribes whisper.cpp's own sample (JFK) with the hint, as DREAM does."""
import glob
import json
import os
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import dream_device  # noqa: E402
import whisper_cpp  # noqa: E402
import whisper_model  # noqa: E402

FAKE = textwrap.dedent("""
    import json, sys
    gpu = "--cpu" not in sys.argv
    print(json.dumps({"ready": True, "device": "AMD Radeon RX 6800" if gpu else "CPU", "gpu": gpu,
                      "backend": "Vulkan0" if gpu else "CPU"}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            break
        job = json.loads(line)
        if job["path"].endswith("missing.wav"):
            print(json.dumps({"error": "could not read " + job["path"]}), flush=True)
        else:
            print(json.dumps({"text": " heard " + job["language"] + " | hint " + str(len(job["prompt"]))}), flush=True)
""")


@pytest.fixture
def fake(tmp_path):
    script = tmp_path / "fake_serve.py"
    script.write_text(FAKE, encoding="utf-8")
    return lambda *extra: whisper_cpp.WhisperCpp("", "", cmd=[sys.executable, str(script), *extra])


def test_it_talks_like_openai_whisper(fake):
    m = fake()
    assert m.gpu and m.device.type == "vulkan" and m.device_name == "AMD Radeon RX 6800"
    assert m.transcribe("clip.wav", language="en", fp16=False, initial_prompt="KIDA01")["text"] == " heard en | hint 6"
    # whisper_model.transcribe passes the fleet's names as the hint
    assert whisper_model.transcribe(m, "clip.wav") == f"heard en | hint {len(whisper_model.NAMES)}"
    with pytest.raises(RuntimeError, match="could not read"):
        m.transcribe("missing.wav")
    m.close()


def test_cpu_flag(fake):
    m = fake("--cpu")
    assert not m.gpu and m.device.type == "cpu"
    m.close()


def _config(monkeypatch, tmp_path, **dream):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"Config": {"DREAM": dream}}), encoding="utf-8")
    monkeypatch.setattr(whisper_model, "CONFIG_PATH", str(p))
    monkeypatch.setattr(dream_device, "CONFIG_PATH", str(p))


class Loaded:
    def __init__(self, cpu):
        self.cpu, self.gpu, self.device_name = cpu, not cpu, "GPU"
        self.device = type("D", (), {"type": "cpu" if cpu else "vulkan"})()


@pytest.mark.parametrize("engine,device,cuda,built,want", [
    ("auto", "cuda", True, True, "cpp-gpu"),        # NVIDIA: whisper.cpp on Vulkan, ~4x faster than PyTorch CUDA
    ("auto", "cuda", False, True, "cpp-gpu"),       # AMD: whisper.cpp on Vulkan
    ("auto", "auto", False, True, "cpp-gpu"),
    ("auto", "cuda", True, False, "torch-cuda"),    # not built: PyTorch on CUDA, as before
    ("auto", "cuda", False, False, "torch-cpu"),    # not built, no CUDA: PyTorch on the CPU
    ("auto", "cpu", False, True, "cpp-cpu"),        # Device cpu: whisper.cpp on the CPU
    ("whispercpp", "cpu", True, True, "cpp-cpu"),   # asked for: whisper.cpp, on the CPU
    ("whispercpp", "cuda", True, True, "cpp-gpu"),
    ("whispercpp", "cuda", True, False, "torch-cuda"),   # asked for but not built: PyTorch
    ("torch", "cuda", False, True, "torch-cpu"),
    ("torch", "cuda", True, True, "torch-cuda"),
])
def test_engine_choice(monkeypatch, tmp_path, engine, device, cuda, built, want):
    _config(monkeypatch, tmp_path, WhisperEngine=engine, Device=device, WhisperModel="tiny.en")
    monkeypatch.setattr(dream_device, "_gpu_present", lambda: cuda)
    monkeypatch.setattr(whisper_cpp, "exe_path", lambda: "whisper_serve.exe" if built else "")
    monkeypatch.setattr(whisper_cpp, "model_path", lambda n: __file__)   # a file that exists
    monkeypatch.setattr(whisper_cpp, "WhisperCpp", lambda exe, model, cpu=False: Loaded(cpu))
    fake_whisper = type(sys)("whisper")
    fake_whisper.load_model = lambda n, device: "torch-" + device
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    m, desc = whisper_model.load()
    got = m if isinstance(m, str) else ("cpp-cpu" if m.cpu else "cpp-gpu")
    assert got.startswith(want), (got, desc)


def _real():
    """whisper_serve (cpp_dream's build, or DREAM_WHISPER_SERVE), the tiny.en model, whisper.cpp's JFK sample."""
    exe = os.environ.get("DREAM_WHISPER_SERVE") or whisper_cpp.exe_path()
    model = whisper_cpp.model_path("ggml-tiny.en.bin")
    if not exe or not os.path.isfile(model):
        return exe, model, ""
    build = os.path.dirname(exe)
    if os.path.basename(build).lower() == "release":
        build = os.path.dirname(build)
    jfk = glob.glob(os.path.join(build, "_deps", "whisper-src", "**", "jfk.wav"), recursive=True)
    return exe, model, jfk[0] if jfk else ""


@pytest.mark.skipif(not all(_real()), reason="whisper_serve, ggml-tiny.en.bin or the JFK sample isn't there")
@pytest.mark.parametrize("cpu", [False, True])
def test_real_whisper_serve(cpu):
    exe, model, jfk = _real()
    m = whisper_cpp.WhisperCpp(exe, model, cpu=cpu)
    try:
        text = m.transcribe(jfk, language="en", initial_prompt=whisper_model.NAMES)["text"].lower()
        assert "ask not what your country can do for you" in text
        if cpu:
            assert m.device.type == "cpu"
    finally:
        m.close()
