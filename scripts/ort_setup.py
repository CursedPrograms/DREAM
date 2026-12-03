"""
Windows: DREAM's ONNX Runtime is the DirectML build - the GPU on NVIDIA, AMD and Intel cards alike (it has the
CPU path too), for MuseTalk lip-sync without CUDA (LipsyncEngine) and anything else that runs ONNX models.

piper-tts asks pip for plain "onnxruntime", so every requirements install brings the CPU-only build back, and the
two would overwrite each other's files. run.bat runs this after each install: it takes the plain (and CUDA) builds
out and puts the DirectML one in, without its dependencies, so numpy & co stay where DREAM's requirements pin them.
Linux and macOS keep pip's choice.

    python scripts/ort_setup.py           switch if needed (quiet when it's already right)
    python scripts/ort_setup.py --check   just say what's installed
"""

import importlib.metadata as md
import subprocess
import sys

VERSION = "1.24.4"          # the DirectML build tested with DREAM (2026-12-03)
OTHERS = ("onnxruntime", "onnxruntime-gpu")


def installed(dist):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return ""


def main():
    have = {d: installed(d) for d in ("onnxruntime-directml",) + OTHERS}
    if "--check" in sys.argv:
        print(", ".join(f"{d} {v}" for d, v in have.items() if v) or "no ONNX Runtime")
        return 0
    if sys.platform != "win32":
        return 0
    others = [d for d in OTHERS if have[d]]
    if have["onnxruntime-directml"] and not others:
        return 0
    print("ONNX Runtime: switching to its DirectML build (the GPU on NVIDIA, AMD and Intel) ...")
    pip = [sys.executable, "-m", "pip"]
    if others:
        subprocess.run(pip + ["uninstall", "-y", "-q"] + others, check=False)
    # --force-reinstall: the uninstall above removed files the DirectML build shares with them
    r = subprocess.run(pip + ["install", "-q", "--force-reinstall", "--no-deps", f"onnxruntime-directml=={VERSION}"])
    if r.returncode != 0:
        print("ONNX Runtime: couldn't install onnxruntime-directml - putting the plain build back")
        subprocess.run(pip + ["install", "-q", "--no-deps", f"onnxruntime=={VERSION}"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
