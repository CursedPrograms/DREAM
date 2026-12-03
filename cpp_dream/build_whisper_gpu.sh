#!/usr/bin/env bash
# Builds whisper_serve -> cpp_dream/build-gpu/ (see build_whisper_gpu.bat): auto, vulkan, cuda or cpu.
# dream.exe itself is Windows-only, so on Linux only whisper_serve is built (CMake skips the rest).
# Vulkan on Linux: sudo apt install libvulkan-dev glslc   (AMD and NVIDIA alike)
set -e
cd "$(dirname "$0")"
GPU="${1:-auto}"
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DDREAM_GPU="$GPU"
cmake --build build-gpu --target whisper_serve -j
echo "Built whisper_serve. Python DREAM uses it with WhisperEngine auto (no CUDA) or whispercpp."
