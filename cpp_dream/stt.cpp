#include "stt.h"

#include "common.h"
#include "config.h"
#include "wav.h"

#include <ggml-backend.h>
#include <whisper.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>

namespace {

whisper_context* g_ctx = nullptr;
std::mutex g_mutex;               // one transcription at a time
std::atomic<bool> g_ready{false};

// Whisper marks non-speech as "[BLANK_AUDIO]", "(silence)", "[Music]" and so on.
// The GPU whisper.cpp runs on (NVIDIA or AMD, through Vulkan or CUDA), "" when only the CPU
std::string gpuName() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            const char* desc = ggml_backend_dev_description(d);
            return std::string(desc && *desc ? desc : ggml_backend_dev_name(d)) + " (" + ggml_backend_dev_name(d) + ")";
        }
    }
    return "";
}

bool isNonSpeechMarker(const std::string& t) {
    if (t.size() < 2) return false;
    char a = t.front(), b = t.back();
    return (a == '[' && b == ']') || (a == '(' && b == ')') || (a == '*' && b == '*');
}

} // namespace

bool sttLoad(const std::string& modelPath) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_ctx) return true;
    if (!dream::fileExists(modelPath)) {
        dream::logf("Whisper model not found: %s", modelPath.c_str());
        return false;
    }
    whisper_context_params cp = whisper_context_default_params();
    // Device from config.json. The GPU is whatever whisper.cpp was built for (build.bat: Vulkan
    // when the Vulkan SDK is installed, so NVIDIA and AMD alike); a CPU build runs on the CPU either way.
    const std::string gpu = cfg().useGpu() ? gpuName() : "";
    cp.use_gpu = !gpu.empty();
    g_ctx = whisper_init_from_file_with_params(modelPath.c_str(), cp);
    if (!g_ctx) {
        dream::logf("Could not load the Whisper model.");
        return false;
    }
    dream::logf("Whisper on %s", gpu.empty() ? "the CPU" : gpu.c_str());
    g_ready = true;
    return true;
}

bool sttReady() { return g_ready; }

std::string sttTranscribe(const std::vector<int16_t>& samples, int rate) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_ctx) return "";

    std::vector<float> pcm = toWhisperInput(samples, rate);
    if (pcm.size() < 16000 * 12 / 10) pcm.resize(16000 * 12 / 10, 0.0f); // Whisper wants at least ~1 s

    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.language = "en";
    p.translate = false;
    p.no_context = true;
    p.single_segment = false;
    p.print_progress = p.print_realtime = p.print_timestamps = p.print_special = false;
    p.n_threads = int(std::clamp(std::thread::hardware_concurrency() / 2, 2u, 8u));

    if (whisper_full(g_ctx, p, pcm.data(), int(pcm.size())) != 0) return "";

    std::string text;
    for (int i = 0; i < whisper_full_n_segments(g_ctx); i++) text += whisper_full_get_segment_text(g_ctx, i);
    text = dream::trim(text);
    return isNonSpeechMarker(text) ? "" : text;
}
