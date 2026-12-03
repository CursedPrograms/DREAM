// whisper_serve.cpp - whisper.cpp for the Python DREAMs (scripts/whisper_model.py, WhisperEngine).
// Loads the model once and transcribes WAV files on request, on the GPU it was built for:
// Vulkan (NVIDIA, AMD and Intel alike), CUDA (NVIDIA), or the CPU.
//
//   whisper_serve <model.bin> [--cpu]
//
// It talks JSON, one line each way, on stdin/stdout:
//   first line out:  {"ready": true, "device": "AMD Radeon RX 6800", "gpu": true, "backend": "Vulkan0"}
//                    (or {"ready": false, "error": "..."} and it exits)
//   a job in:        {"path": "clip.wav", "prompt": "the hint", "language": "en"}
//   its answer out:  {"text": "what was said"}   or   {"error": "..."}
// An empty line or end of input quits. whisper.cpp's own log goes to stderr.
#include "wav.h"

#include <ggml-backend.h>
#include <nlohmann/json.hpp>
#include <whisper.h>

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>

using nlohmann::json;

namespace {

void say(const json& j) {
    std::cout << j.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    std::cout.flush();
}

// The GPU whisper.cpp will use: the first GPU device ggml has (desc "" when only the CPU),
// and its backend ("Vulkan0", "CUDA0")
std::string gpuName(std::string* backend = nullptr) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            const char* desc = ggml_backend_dev_description(d);
            if (backend) *backend = ggml_backend_dev_name(d);
            return desc && *desc ? desc : ggml_backend_dev_name(d);
        }
    }
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: whisper_serve <model.bin> [--cpu]\n");
        return 2;
    }
    bool cpuOnly = false;
    for (int i = 2; i < argc; ++i)
        if (std::string(argv[i]) == "--cpu") cpuOnly = true;

    std::string backend = "CPU";
    const std::string gpu = cpuOnly ? "" : gpuName(&backend);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = !gpu.empty();
    whisper_context* ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) {
        say({{"ready", false}, {"error", std::string("could not load the model ") + argv[1]}});
        return 1;
    }
    say({{"ready", true}, {"device", gpu.empty() ? "CPU" : gpu}, {"gpu", !gpu.empty()}, {"backend", gpu.empty() ? "CPU" : backend}});

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) break;
        json job;
        try {
            job = json::parse(line);
        } catch (const std::exception& e) {
            say({{"error", std::string("not JSON: ") + e.what()}});
            continue;
        }
        const std::string path = job.value("path", "");
        const std::string prompt = job.value("prompt", "");
        const std::string language = job.value("language", "en");
        Wav wav;
        if (path.empty() || !readWav(path, wav)) {
            say({{"error", "could not read " + path}});
            continue;
        }
        std::vector<float> pcm = toWhisperInput(wav.samples, wav.sampleRate);
        if (pcm.size() < 16000 * 12 / 10) pcm.resize(16000 * 12 / 10, 0.0f);   // Whisper wants at least ~1 s

        whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        p.language = language.c_str();
        p.translate = false;
        p.no_context = true;                    // condition_on_previous_text=False
        p.initial_prompt = prompt.empty() ? nullptr : prompt.c_str();
        p.print_progress = p.print_realtime = p.print_timestamps = p.print_special = false;
        p.n_threads = int(std::clamp(std::thread::hardware_concurrency() / 2, 2u, 8u));
        if (whisper_full(ctx, p, pcm.data(), int(pcm.size())) != 0) {
            say({{"error", "transcription failed"}});
            continue;
        }
        std::string text;
        for (int i = 0; i < whisper_full_n_segments(ctx); i++) text += whisper_full_get_segment_text(ctx, i);
        say({{"text", text}});
    }
    whisper_free(ctx);
    return 0;
}
