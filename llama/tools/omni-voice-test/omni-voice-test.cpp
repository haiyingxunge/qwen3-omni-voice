// Code2Wav-only smoke test for the Qwen3-Omni voice mmproj.
//
// Loads the mmproj's gen-audio model and decodes a synthetic code matrix (n_frames x 16 random
// codes) straight to PCM, without the talker. Used to validate the flat-embed code2wav variant:
// the output must be audible (energy, no NaN, sane RMS) for random codes.

#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void write_wav16(const char * path, const std::vector<float> & pcm, int32_t rate) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        return;
    }
    const uint32_t data_sz = (uint32_t) (pcm.size() * 2);
    const uint32_t riff_sz = 36 + data_sz;
    auto put32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto put16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    fwrite("RIFF", 1, 4, f); put32(riff_sz); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); put32(16); put16(1); put16(1); put32((uint32_t) rate);
    put32((uint32_t) rate * 2); put16(2); put16(16);
    fwrite("data", 1, 4, f); put32(data_sz);
    for (float v : pcm) {
        float c = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
        put16((uint16_t) (int16_t) lrintf(c * 32767.0f));
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    std::string mmproj_path;
    std::string model_path;
    std::string out_path  = "omni_voice_test.wav";
    int  n_frames         = 16;
    bool use_gpu          = false;
    unsigned seed         = 1234;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (!strcmp(argv[i], "-n") && i + 1 < argc) {
            n_frames = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            seed = (unsigned) atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--gpu")) {
            use_gpu = true;
        }
    }
    if (mmproj_path.empty()) {
        fprintf(stderr, "usage: %s -m talker.gguf --mmproj voice.gguf [-n frames] [-o out.wav] [--seed N] [--gpu]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    // the talker model is only needed because mtmd_init_from_file wants a text model
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = nullptr;
    if (!model_path.empty()) {
        model = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model) {
            fprintf(stderr, "failed to load %s\n", model_path.c_str());
            return 1;
        }
    }

    mtmd_context_params mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu   = use_gpu;
    mtmd_params.n_threads = 16;
    mtmd::context_ptr mctx(mtmd_init_from_file(mmproj_path.c_str(), model, mtmd_params));
    if (!mctx) {
        fprintf(stderr, "failed to load mmproj %s\n", mmproj_path.c_str());
        return 1;
    }

    const mtmd_gen_audio_info info = mtmd_gen_audio_get_info(mctx.get());
    printf("gen audio: type=%d rate=%d ch=%d variant=%s\n", (int) info.type, info.sample_rate, info.n_channels,
            info.model_variant ? info.model_variant : "(none)");
    if (info.type == MTMD_GEN_AUDIO_TYPE_NONE) {
        fprintf(stderr, "mmproj has no audio generation model\n");
        return 1;
    }

    mtmd_gen_state_params sp = mtmd_gen_state_params_default();
    sp.seed = seed;
    mtmd_gen_state * state = mtmd_gen_state_init(mctx.get(), sp);
    if (!state) {
        fprintf(stderr, "mtmd_gen_state_init failed\n");
        return 1;
    }

    // 16 codebooks, 2048 entries each
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(0, 2047);
    std::vector<int32_t> codes((size_t) n_frames * 16);
    for (auto & c : codes) {
        c = dist(rng);
    }

    mtmd_gen_inp inp = mtmd_gen_inp_default(mctx.get());
    inp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    inp.codes   = codes.data();
    inp.n_codes = codes.size();

    mtmd_gen_out out;
    memset(&out, 0, sizeof(out));
    if (mtmd_gen_audio_process(mctx.get(), state, &inp, &out) != 0) {
        fprintf(stderr, "gen_wav process failed\n");
        return 1;
    }

    std::vector<float> pcm(out.audio, out.audio + out.n_samples);
    double sum2 = 0.0;
    bool   bad  = false;
    for (float v : pcm) {
        if (!std::isfinite(v)) {
            bad = true;
            break;
        }
        sum2 += (double) v * v;
    }
    const double rms = pcm.empty() ? 0.0 : sqrt(sum2 / (double) pcm.size());
    printf("decoded %lld frames -> %zu samples (%.3f s), rms=%.4f%s\n", (long long) n_frames, pcm.size(),
            info.sample_rate > 0 ? (double) pcm.size() / info.sample_rate : 0.0, rms, bad ? " NON-FINITE!" : "");

    if (!bad && !pcm.empty()) {
        write_wav16(out_path.c_str(), pcm, info.sample_rate > 0 ? info.sample_rate : 24000);
        printf("wrote %s\n", out_path.c_str());
    }

    mtmd_gen_state_free(state);
    if (model) {
        llama_model_free(model);
    }
    llama_backend_free();
    return bad || pcm.empty() ? 1 : 0;
}
