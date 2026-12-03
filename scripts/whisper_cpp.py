"""
Whisper through whisper.cpp (cpp_dream's whisper_serve), for when PyTorch has no GPU to run on:
an AMD or Intel card (Vulkan), or no CUDA build of PyTorch. The program loads the model once
and stays running; each clip is one JSON line each way (see cpp_dream/whisper_serve.cpp).

It looks like openai-whisper's model to the rest of DREAM: .transcribe(path, **kw) returns
{"text": ...} and .device.type says where it runs ("vulkan", "cuda" or "cpu"), so app.py,
dream.py, dream_app.py and webserver.py use it unchanged.

Build it with cpp_dream/build_whisper_gpu.bat. whisper_model.py picks it (WhisperEngine).
"""

import json
import os
import subprocess
import threading

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP_DIR = os.path.join(ROOT_DIR, "cpp_dream")


def exe_path():
    """whisper_serve.exe, wherever a build put it ("" when there's none). DREAM_WHISPER_SERVE overrides."""
    env = os.environ.get("DREAM_WHISPER_SERVE", "")
    if env and os.path.isfile(env):
        return env
    for p in (os.path.join(CPP_DIR, "build", "whisper_serve.exe"),
              os.path.join(CPP_DIR, "build", "Release", "whisper_serve.exe"),
              os.path.join(CPP_DIR, "build-gpu", "whisper_serve.exe"),
              os.path.join(CPP_DIR, "build-gpu", "Release", "whisper_serve.exe"),
              os.path.join(CPP_DIR, "build", "whisper_serve"),
              os.path.join(CPP_DIR, "build-gpu", "whisper_serve")):
        if os.path.isfile(p):
            return p
    return ""


def model_path(ggml_name):
    return os.path.join(CPP_DIR, "models", ggml_name)


class _Device:
    def __init__(self, kind):
        self.type = kind

    def __repr__(self):
        return f"device(type='{self.type}')"


class WhisperCpp:
    """A running whisper_serve. Thread-safe: one clip at a time."""

    def __init__(self, exe, model, cpu=False, cmd=None):
        args = cmd or ([exe, model] + (["--cpu"] if cpu else []))
        self._p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._lock = threading.Lock()
        hello = self._read()
        if not hello.get("ready"):
            self.close()
            raise RuntimeError(hello.get("error") or "whisper_serve didn't start")
        self.gpu = bool(hello.get("gpu"))
        self.device_name = hello.get("device", "CPU")
        backend = hello.get("backend", "CPU").lower()   # "vulkan0", "cuda0", "cpu"
        self.device = _Device("cuda" if backend.startswith("cuda") else "vulkan" if self.gpu else "cpu")

    def _read(self):
        line = self._p.stdout.readline()
        if not line:
            raise RuntimeError("whisper_serve stopped")
        return json.loads(line)

    def transcribe(self, path, language="en", initial_prompt=None, **_ignored):
        """openai-whisper's call; fp16, condition_on_previous_text and the thresholds don't apply."""
        job = {"path": os.path.abspath(path), "language": language or "en", "prompt": initial_prompt or ""}
        with self._lock:
            self._p.stdin.write(json.dumps(job) + "\n")
            self._p.stdin.flush()
            answer = self._read()
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return {"text": answer.get("text", "")}

    def close(self):
        try:
            if self._p.poll() is None:
                self._p.stdin.write("\n")
                self._p.stdin.flush()
                self._p.wait(timeout=5)
        except Exception:
            self._p.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
