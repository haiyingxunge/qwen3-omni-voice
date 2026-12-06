// Qwen3-Omni text -> speech driver.
//
// Pieces:
//   thinker GGUF : tokenizer + token_embd rows (only the embedding table is used, no forward)
//   talker GGUF  : arch qwen3omnitalker, codec-only vocab 3072
//   voice mmproj : code predictor (MTP) + code2wav, plus text_projection / codec_special_embd
//
// Prompt layout follows transformers' Qwen3OmniMoeForConditionalGeneration:
//   user segment      : text_projection(thinker_embed(ids))
//   assistant segment : [h0 h1 h2 pad pad pad pad tts_bos h3] + [0 0 0 nothink think_bos think_eos speaker pad bos]
//   trailing text     : assistant h4..hn + tts_eos, overlaid one frame at a time, then tts_pad
//
// Per frame: cb0 sampled greedily from the talker -> GEN_CODE (MTP) -> 16 codes + feedback embd,
// next talker input = feedback + overlay(frame). Codes are vocoded in windows of 72 frames.
//
// Two modes:
//   one shot : --thinker ... --talker ... --mmproj ... -p "text" -o out.wav
//   server   : same flags + --server, then read requests from stdin, one per line:
//                <speaker>\t<max_frames>\t<out.wav>\t<text>
//              and answer on stdout:  OK\t<ms>\t<samples>   or   ERR\t<message>

#include "llama.h"
#include "ggml.h"
#include "gguf.h"
#include "mtmd.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  include <fcntl.h>
#  include <io.h>
#endif

// ---- Qwen3-Omni constants (from the checkpoint config) ----
static const int32_t IM_START_ID   = 151644;
static const int32_t ROLE_USER     = 872;
static const int32_t ROLE_ASSIST   = 77091;
static const int32_t TTS_PAD_ID    = 151671;
static const int32_t TTS_BOS_ID    = 151672;
static const int32_t TTS_EOS_ID    = 151673;
static const int32_t CODEC_EOS     = 2150;
static const int32_t CODEC_VOCAB   = 2048;   // codec codes 0..2047
static const int32_t N_CODEBOOKS   = 16;
static const int32_t WINDOW_FRAMES  = 72;

static const int32_t SAMPLE_RATE = 24000;

// 末尾 sec 秒的 RMS 低于 thresh，就认为这句话已经念完了。
// 用途：短句有时采不到 codec EOS，会一直生成"静音码"把帧预算跑满（900 帧 = 72 s）。
static bool tail_is_silent(const std::vector<float> & pcm, float sec, float thresh) {
    const size_t n = (size_t) (sec * SAMPLE_RATE);
    if (pcm.size() < n) {
        return false;
    }
    const float * p = pcm.data() + (pcm.size() - n);
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double) p[i] * (double) p[i];
    }
    return std::sqrt(acc / (double) n) < (double) thresh;
}

// 砍掉尾部纯静音，只留 keep_sec 秒。按 10 ms 一块扫，不引入额外依赖。
static bool trim_trailing_silence(std::vector<float> & pcm, float thresh, float keep_sec) {
    const size_t block = SAMPLE_RATE / 100;   // 10 ms
    if (pcm.size() < block * 2) {
        return false;
    }
    size_t nblk = pcm.size() / block;
    size_t last = nblk;
    while (last > 0) {
        const float * p = pcm.data() + (last - 1) * block;
        double acc = 0.0;
        for (size_t i = 0; i < block; i++) {
            acc += (double) p[i] * (double) p[i];
        }
        if (std::sqrt(acc / (double) block) >= (double) thresh) {
            break;
        }
        last--;
    }
    if (last == nblk) {
        return false;   // 结尾本来就有声，别动
    }
    size_t end = last + (size_t) (keep_sec * 100.0f);
    end *= block;
    if (end < pcm.size()) {
        pcm.resize(end);
        return true;
    }
    return false;
}

static void write_wav16(const char * path, const std::vector<float> & pcm, int32_t rate) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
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

// ---- thinker token embedding table, read straight from the GGUF ----
struct embd_table {
    FILE * f = nullptr;
    ggml_type type = GGML_TYPE_F32;
    ggml_type sim_type = GGML_TYPE_COUNT;   // 非 COUNT：把读出的行再量化到该类型（实验用，模拟"表用这个精度存的"）
    int64_t n_embd = 0;
    int64_t n_vocab = 0;
    size_t row_bytes = 0;
    size_t data_off = 0;

    bool open(const char * path) {
        gguf_init_params p = { /*.no_alloc=*/ true, /*.ctx=*/ nullptr };
        gguf_context * g = gguf_init_from_file(path, p);
        if (!g) {
            fprintf(stderr, "gguf: cannot open %s\n", path);
            return false;
        }
        int idx = -1;
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
            if (strcmp(gguf_get_tensor_name(g, i), "token_embd.weight") == 0) {
                idx = (int) i;
                break;
            }
        }
        if (idx < 0) {
            fprintf(stderr, "gguf: token_embd.weight not found\n");
            gguf_free(g);
            return false;
        }
        type      = gguf_get_tensor_type(g, idx);
        data_off  = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, idx);
        const int64_t * ne = gguf_get_tensor_ne(g, idx);
        n_embd  = ne[0];
        n_vocab = ne[1];
        row_bytes = ggml_row_size(type, n_embd);
        gguf_free(g);

        f = fopen(path, "rb");
        if (!f) {
            return false;
        }
        fprintf(stderr, "thinker embd: n_embd=%lld n_vocab=%lld type=%s row=%zu B\n", (long long) n_embd,
                (long long) n_vocab, ggml_type_name(type), row_bytes);
        return true;
    }

    bool row(int32_t id, std::vector<float> & out) const {
        if (id < 0 || id >= n_vocab) {
            return false;
        }
        std::vector<char> buf(row_bytes);
        if (fseek(f, (long) (data_off + (size_t) id * row_bytes), SEEK_SET) != 0) {
            return false;
        }
        if (fread(buf.data(), 1, row_bytes, f) != row_bytes) {
            return false;
        }
        out.resize(n_embd);
        const ggml_type_traits * tr = ggml_get_type_traits(type);
        if (!tr || !tr->to_float) {
            return false;
        }
        tr->to_float(buf.data(), out.data(), n_embd);

        // 模拟"词嵌入表以 sim_type 精度存储"：量化一轮再反量化回来
        if (sim_type != GGML_TYPE_COUNT && sim_type != type) {
            const ggml_type_traits * tr2 = ggml_get_type_traits(sim_type);
            if (!tr2 || !tr2->to_float) {
                return false;
            }
            std::vector<char> q(ggml_row_size(sim_type, n_embd));
            ggml_quantize_chunk(sim_type, out.data(), q.data(), 0, 1, n_embd, nullptr);
            tr2->to_float(q.data(), out.data(), n_embd);
        }
        return true;
    }
};

// ---- generic GGUF tensor reader (dequantizes to F32) ----
struct gguf_reader {
    FILE * f = nullptr;
    gguf_context * g = nullptr;
    size_t data_off = 0;

    bool open(const char * path) {
        gguf_init_params p = { true, nullptr };
        g = gguf_init_from_file(path, p);
        if (!g) {
            return false;
        }
        data_off = gguf_get_data_offset(g);
        f = fopen(path, "rb");
        fprintf(stderr, "gguf: %s has %lld tensors, data_off=%zu\n", path, (long long) gguf_get_n_tensors(g), data_off);
        return f != nullptr;
    }

    bool read_f32(const char * name, std::vector<float> & out) {
        // linear scan: gguf_find_tensor assumes sorted names and converted files are not always sorted
        int idx = -1;
        for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
            if (strcmp(gguf_get_tensor_name(g, i), name) == 0) {
                idx = (int) i;
                break;
            }
        }
        if (idx < 0) {
            return false;
        }
        const ggml_type type = gguf_get_tensor_type(g, idx);
        const int64_t * ne = gguf_get_tensor_ne(g, idx);
        const int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
        const size_t nbytes = gguf_get_tensor_size(g, idx);
        std::vector<char> buf(nbytes);
        const long off = (long) (data_off + gguf_get_tensor_offset(g, idx));
        if (fseek(f, off, SEEK_SET) != 0) {
            fprintf(stderr, "gguf: fseek failed for %s at %ld\n", name, off);
            return false;
        }
        if (fread(buf.data(), 1, nbytes, f) != nbytes) {
            fprintf(stderr, "gguf: fread short for %s (%zu bytes)\n", name, nbytes);
            return false;
        }
        out.resize(n);
        if (type == GGML_TYPE_F32) {
            memcpy(out.data(), buf.data(), (size_t) n * sizeof(float));
            return true;
        }
        const ggml_type_traits * tr = ggml_get_type_traits(type);
        if (!tr || !tr->to_float) {
            fprintf(stderr, "gguf: no dequant for %s (type %s)\n", name, ggml_type_name(type));
            return false;
        }
        tr->to_float(buf.data(), out.data(), n);
        return true;
    }
};

// ---- talker text front-end: text_projection MLP (2048 -> 2048 -> 1024), SiLU ----
struct text_proj {
    int64_t n_in = 0, n_mid = 0, n_out = 0;
    std::vector<float> w1, b1, w2, b2;

    bool load(gguf_reader & rd) {
        if (!rd.read_f32("text_projection.linear_fc1.bias", b1)) {
            fprintf(stderr, "text_projection: missing linear_fc1.bias\n");
            return false;
        }
        if (!rd.read_f32("text_projection.linear_fc2.bias", b2)) {
            fprintf(stderr, "text_projection: missing linear_fc2.bias\n");
            return false;
        }
        n_mid = (int64_t) b1.size();
        n_out = (int64_t) b2.size();
        if (!rd.read_f32("text_projection.linear_fc1.weight", w1) ||
            !rd.read_f32("text_projection.linear_fc2.weight", w2)) {
            fprintf(stderr, "text_projection: missing weights\n");
            return false;
        }
        n_in = (int64_t) w1.size() / n_mid;
        if ((int64_t) w1.size() != n_in * n_mid || (int64_t) w2.size() != n_mid * n_out) {
            fprintf(stderr, "text_projection: inconsistent shapes\n");
            return false;
        }
        fprintf(stderr, "text_projection: %lld -> %lld -> %lld\n", (long long) n_in, (long long) n_mid, (long long) n_out);
        return true;
    }

    // y = fc2(silu(fc1(x) + b1)) + b2, w layout [out][in] (ggml ne0 = in)
    void apply(const float * x, float * y) const {
        std::vector<float> mid(n_mid);
        for (int64_t o = 0; o < n_mid; o++) {
            const float * w = w1.data() + o * n_in;
            float s = b1[o];
            for (int64_t i = 0; i < n_in; i++) {
                s += w[i] * x[i];
            }
            mid[o] = s / (1.0f + expf(-s)); // SiLU
        }
        for (int64_t o = 0; o < n_out; o++) {
            const float * w = w2.data() + o * n_mid;
            float s = b2[o];
            for (int64_t i = 0; i < n_mid; i++) {
                s += w[i] * mid[i];
            }
            y[o] = s;
        }
    }
};

static std::vector<std::string> split_args(int argc, char ** argv) {
    std::vector<std::string> out;
    for (int i = 0; i < argc; i++) {
        out.push_back(argv[i]);
    }
    return out;
}

static std::string arg_value(const std::vector<std::string> & a, const char * name, const std::string & def = "") {
    for (size_t i = 0; i + 1 < a.size(); i++) {
        if (a[i] == name) {
            return a[i + 1];
        }
    }
    return def;
}

static bool arg_flag(const std::vector<std::string> & a, const char * name) {
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] == name) {
            return true;
        }
    }
    return false;
}

static ggml_type type_from_name(const std::string & n) {
    if (n == "Q2_K") return GGML_TYPE_Q2_K;
    if (n == "Q3_K") return GGML_TYPE_Q3_K;
    if (n == "Q4_0") return GGML_TYPE_Q4_0;
    if (n == "Q4_K") return GGML_TYPE_Q4_K;
    if (n == "Q5_K") return GGML_TYPE_Q5_K;
    if (n == "Q6_K") return GGML_TYPE_Q6_K;
    if (n == "Q8_0") return GGML_TYPE_Q8_0;
    if (n == "F16")  return GGML_TYPE_F16;
    return GGML_TYPE_COUNT;
}

// ------------------------------------------------------------------ engine
// Everything heavy (models, vocab, projection tables) is loaded once; synth() can be
// called any number of times and resets the talker KV cache / gen state in between.

struct engine {
    llama_model * thinker_vocab = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_model * talker = nullptr;
    llama_context * lctx = nullptr;
    mtmd::context_ptr mctx;
    gguf_reader voice_gguf;
    text_proj proj;
    std::vector<float> codec_special;
    embd_table etbl;
    std::map<int32_t, std::vector<float>> proj_cache;
    std::vector<llama_token> ids;
    std::map<std::string, int> speaker_rows;
    int n_embd = 0;
    int n_threads = 16;
    uint32_t seed = 1234;
    int32_t top_k = 1;   // greedy MTP keeps the frame count stable; 0 = model sampling
    ggml_type embd_sim = GGML_TYPE_COUNT;   // 实验：把 thinker 词嵌入再量化到该精度
    bool  sil_stop = true;      // 窗口 flush 后末尾静音就提前收尾
    float sil_rms  = 0.005f;    // 静音判定阈值（RMS）
    float sil_sec  = 2.0f;      // 连续静音多久算念完

    bool init(const std::string & thinker_path, const std::string & talker_path,
              const std::string & mmproj_path, int ngl, int n_threads_) {
        n_threads = n_threads_;

        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        thinker_vocab = llama_model_load_from_file(thinker_path.c_str(), mparams);
        if (!thinker_vocab) {
            fprintf(stderr, "failed to load thinker vocab from %s\n", thinker_path.c_str());
            return false;
        }
        vocab = llama_model_get_vocab(thinker_vocab);

        llama_model_params tparams = llama_model_default_params();
        tparams.n_gpu_layers = ngl;
        talker = llama_model_load_from_file(talker_path.c_str(), tparams);
        if (!talker) {
            fprintf(stderr, "failed to load talker %s\n", talker_path.c_str());
            return false;
        }

        mtmd_context_params mtmd_params = mtmd_context_params_default();
        mtmd_params.use_gpu   = true;
        mtmd_params.n_threads = n_threads;
        mctx.reset(mtmd_init_from_file(mmproj_path.c_str(), talker, mtmd_params));
        if (!mctx) {
            fprintf(stderr, "failed to load mmproj %s\n", mmproj_path.c_str());
            return false;
        }
        const mtmd_gen_audio_info info = mtmd_gen_audio_get_info(mctx.get());
        if (info.type == MTMD_GEN_AUDIO_TYPE_NONE) {
            fprintf(stderr, "mmproj has no gen audio model\n");
            return false;
        }
        fprintf(stderr, "gen audio: type=%d rate=%d ch=%d\n", (int) info.type, info.sample_rate, info.n_channels);

        if (!voice_gguf.open(mmproj_path.c_str())) {
            fprintf(stderr, "cannot open %s\n", mmproj_path.c_str());
            return false;
        }
        if (!proj.load(voice_gguf)) {
            return false;
        }
        if (!voice_gguf.read_f32("codec_special_embd.weight", codec_special) ||
            codec_special.size() != (size_t) 9 * proj.n_out) {
            fprintf(stderr, "codec_special_embd: missing or unexpected size\n");
            return false;
        }
        speaker_rows = {{"chelsie", 6}, {"ethan", 7}, {"aiden", 8}};

        if (!etbl.open(thinker_path.c_str())) {
            return false;
        }
        etbl.sim_type = embd_sim;
        if (embd_sim != GGML_TYPE_COUNT) {
            fprintf(stderr, "embd sim quant: %s (from %s)\n", ggml_type_name(embd_sim), ggml_type_name(etbl.type));
        }
        if (etbl.n_embd != proj.n_in) {
            fprintf(stderr, "thinker n_embd %lld != text_projection input %lld\n",
                    (long long) etbl.n_embd, (long long) proj.n_in);
            return false;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx        = 2048;
        cparams.n_batch      = 512;
        cparams.n_ubatch     = 256;
        cparams.n_threads    = n_threads;
        cparams.embeddings   = true;
        cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        lctx = llama_init_from_model(talker, cparams);
        if (!lctx) {
            fprintf(stderr, "failed to create talker context\n");
            return false;
        }
        n_embd = (int) llama_model_n_embd_out(talker);
        if (n_embd != proj.n_out) {
            fprintf(stderr, "talker n_embd %d != %lld\n", n_embd, (long long) proj.n_out);
            return false;
        }
        fprintf(stderr, "engine ready: talker n_embd=%d, speaker rows=%zu\n", n_embd, speaker_rows.size());
        return true;
    }

    void shutdown() {
        if (lctx) { llama_free(lctx); lctx = nullptr; }
        if (talker) { llama_model_free(talker); talker = nullptr; }
        if (thinker_vocab) { llama_model_free(thinker_vocab); thinker_vocab = nullptr; }
        mctx.reset();
        if (voice_gguf.f) { fclose(voice_gguf.f); voice_gguf.f = nullptr; }
        if (voice_gguf.g) { gguf_free(voice_gguf.g); voice_gguf.g = nullptr; }
        if (etbl.f) { fclose(etbl.f); etbl.f = nullptr; }
    }

    const float * project(int32_t id) {
        auto it = proj_cache.find(id);
        if (it != proj_cache.end()) {
            return it->second.data();
        }
        std::vector<float> e;
        if (!etbl.row(id, e)) {
            fprintf(stderr, "embd lookup failed for id %d\n", id);
            return nullptr;
        }
        std::vector<float> y((size_t) proj.n_out);
        proj.apply(e.data(), y.data());
        return proj_cache.emplace(id, std::move(y)).first->second.data();
    }

    bool decode_embd(const float * embd, int n_tok, int pos0, bool want_logits) {
        llama_batch batch = llama_batch_init(n_tok, n_embd, 1);
        batch.n_tokens = n_tok;
        if (!batch.embd || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            llama_batch_free(batch);
            return false;
        }
        memcpy(batch.embd, embd, (size_t) n_tok * n_embd * sizeof(float));
        for (int i = 0; i < n_tok; i++) {
            batch.pos[i]       = pos0 + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (i == n_tok - 1 && want_logits) ? 1 : 0;
        }
        const int rc = llama_decode(lctx, batch);
        llama_batch_free(batch);
        return rc == 0;
    }

    int32_t sample_cb0() {
        const float * logits = llama_get_logits_ith(lctx, -1);
        if (!logits) {
            return CODEC_EOS;
        }
        int32_t best = -1;
        float best_v = -INFINITY;
        for (int32_t i = 0; i < CODEC_VOCAB; i++) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best   = i;
            }
        }
        if (logits[CODEC_EOS] > best_v) {
            best = CODEC_EOS;
        }
        return best;
    }

    // text -> 24 kHz mono float pcm
    bool synth(const std::string & spoken, const std::string & user_prompt, const std::string & speaker,
               int max_frames, std::vector<float> & pcm, std::string & err) {
        const int64_t D = proj.n_out;

        std::string chatml = "<|im_start|>user\n" + user_prompt + "<|im_end|>\n" +
                             "<|im_start|>assistant\n" + spoken + "<|im_end|>\n";

        ids.resize(chatml.size() + 64);
        int n_ids = llama_tokenize(vocab, chatml.c_str(), (int32_t) chatml.size(), ids.data(),
                                   (int32_t) ids.size(), true /*add_special*/, true /*parse_special*/);
        if (n_ids < 0) {
            ids.resize(-n_ids);
            n_ids = llama_tokenize(vocab, chatml.c_str(), (int32_t) chatml.size(), ids.data(),
                                   (int32_t) ids.size(), true, true);
        }
        if (n_ids <= 0) {
            err = "tokenize failed";
            return false;
        }
        ids.resize(n_ids);

        const float * pad_emb = project(TTS_PAD_ID);
        const float * bos_emb = project(TTS_BOS_ID);
        const float * eos_emb = project(TTS_EOS_ID);
        if (!pad_emb || !bos_emb || !eos_emb) {
            err = "tts special embedding lookup failed";
            return false;
        }

        std::vector<float> prompt;   // [N, D]
        std::vector<float> trailing; // [R, D]

        std::vector<int> starts;
        for (int i = 0; i < n_ids; i++) {
            if (ids[i] == IM_START_ID) {
                starts.push_back(i);
            }
        }
        starts.push_back(n_ids);

        for (size_t s = 0; s + 1 < starts.size(); s++) {
            const int b = starts[s];
            const int e = starts[s + 1];
            if (b + 1 >= e) {
                continue;
            }
            const int32_t role = ids[b + 1];
            const bool is_last = (s + 2 == starts.size());

            if (role == ROLE_USER) {
                for (int i = b; i < e; i++) {
                    const float * v = project(ids[i]);
                    if (!v) { err = "embedding lookup failed"; return false; }
                    prompt.insert(prompt.end(), v, v + D);
                }
            } else if (role == ROLE_ASSIST && is_last) {
                const int n_seg = e - b;
                if (n_seg < 4) {
                    err = "assistant segment too short, the sentence needs >= 4 tokens";
                    return false;
                }
                std::vector<float> ah((size_t) n_seg * D);
                for (int i = 0; i < n_seg; i++) {
                    const float * v = project(ids[b + i]);
                    if (!v) { err = "embedding lookup failed"; return false; }
                    memcpy(ah.data() + (size_t) i * D, v, D * sizeof(float));
                }
                // text stream: h0 h1 h2 pad pad pad pad tts_bos h3
                for (int i = 0; i < 3; i++) {
                    prompt.insert(prompt.end(), ah.data() + (size_t) i * D, ah.data() + (size_t) (i + 1) * D);
                }
                for (int i = 0; i < 4; i++) {
                    prompt.insert(prompt.end(), pad_emb, pad_emb + D);
                }
                prompt.insert(prompt.end(), bos_emb, bos_emb + D);
                prompt.insert(prompt.end(), ah.data() + 3 * D, ah.data() + 4 * D);

                // codec stream: 0 0 0 nothink think_bos think_eos speaker pad bos
                const size_t codec_start = prompt.size() - 9 * (size_t) D;
                auto add_row = [&](int row, int pos_index) {
                    const float * v = codec_special.data() + (size_t) row * D;
                    float * dst = prompt.data() + codec_start + (size_t) pos_index * D;
                    for (int64_t i = 0; i < D; i++) dst[i] += v[i];
                };
                add_row(0, 3);          // nothink
                add_row(1, 4);          // think_bos
                add_row(2, 5);          // think_eos
                auto sr = speaker_rows.find(speaker);
                add_row(sr == speaker_rows.end() ? 7 : sr->second, 6);
                add_row(3, 7);          // codec pad
                add_row(4, 8);          // codec bos

                // trailing text: h4..hn + tts_eos
                for (int i = 4; i < n_seg; i++) {
                    trailing.insert(trailing.end(), ah.data() + (size_t) i * D, ah.data() + (size_t) (i + 1) * D);
                }
                trailing.insert(trailing.end(), eos_emb, eos_emb + D);
            }
        }
        if (prompt.empty() || trailing.empty()) {
            err = "failed to assemble the talker prompt";
            return false;
        }

        const int n_prompt = (int) (prompt.size() / D);
        const int n_trail  = (int) (trailing.size() / D);

        llama_memory_clear(llama_get_memory(lctx), true);

        if (!decode_embd(prompt.data(), n_prompt, 0, true)) {
            err = "prefill decode failed";
            return false;
        }
        const float * hidden = llama_get_embeddings_ith(lctx, -1);
        if (!hidden) {
            err = "no talker hidden state after prefill";
            return false;
        }
        std::vector<float> h_state(hidden, hidden + n_embd);

        mtmd_gen_state_params sp = mtmd_gen_state_params_default();
        sp.seed = seed;
        mtmd_gen_state * gstate = mtmd_gen_state_init(mctx.get(), sp);
        if (!gstate) {
            err = "mtmd_gen_state_init failed";
            return false;
        }

        std::vector<int32_t> codes;
        int pos = n_prompt;
        int32_t cb0 = sample_cb0();
        int frame = 0;
        bool stopped = false;
        const char * stop_reason = "max_frames";
        std::vector<float> next_in((size_t) n_embd);

        auto flush_codes = [&](std::vector<int32_t> & c) -> bool {
            mtmd_gen_inp winp = mtmd_gen_inp_default(mctx.get());
            winp.type    = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            winp.codes   = c.data();
            winp.n_codes = c.size();
            mtmd_gen_out wout{};
            if (mtmd_gen_audio_process(mctx.get(), gstate, &winp, &wout) != 0) {
                return false;
            }
            pcm.insert(pcm.end(), wout.audio, wout.audio + wout.n_samples);
            c.clear();
            return true;
        };

        while (!stopped && frame < max_frames) {
            if (cb0 == CODEC_EOS) {
                stopped = true;
                stop_reason = "codec_eos";
                break;
            }
            mtmd_gen_inp ginp = mtmd_gen_inp_default(mctx.get());
            ginp.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
            ginp.code0 = cb0;
            ginp.embd  = h_state.data();
            ginp.top_k = top_k;   // 1 = greedy MTP (stable); 0 = model default sampling
            ginp.top_p = 1.0f;

            mtmd_gen_out gout{};
            if (mtmd_gen_audio_process(mctx.get(), gstate, &ginp, &gout) != 0) {
                err = "GEN_CODE failed";
                mtmd_gen_state_free(gstate);
                return false;
            }
            if (gout.n_codes != (size_t) N_CODEBOOKS || !gout.embd) {
                err = "GEN_CODE returned unexpected codes";
                mtmd_gen_state_free(gstate);
                return false;
            }
            codes.insert(codes.end(), gout.codes, gout.codes + gout.n_codes);

            const float * ov = frame < n_trail ? trailing.data() + (size_t) frame * D : pad_emb;
            for (int i = 0; i < n_embd; i++) {
                next_in[i] = gout.embd[i] + ov[i];
            }

            if (!decode_embd(next_in.data(), 1, pos, true)) {
                err = "decode failed";
                mtmd_gen_state_free(gstate);
                return false;
            }
            pos++;
            frame++;

            const float * h = llama_get_embeddings_ith(lctx, -1);
            if (!h) {
                err = "no hidden at frame";
                mtmd_gen_state_free(gstate);
                return false;
            }
            memcpy(h_state.data(), h, (size_t) n_embd * sizeof(float));
            cb0 = sample_cb0();

            if ((int) (codes.size() / N_CODEBOOKS) >= WINDOW_FRAMES) {
                if (!flush_codes(codes)) {
                    err = "GEN_WAV failed";
                    mtmd_gen_state_free(gstate);
                    return false;
                }
                // 短句兜底：这段窗口已经 VOCode 出来了，末尾 silent 就说明念完了
                if (sil_stop && tail_is_silent(pcm, sil_sec, sil_rms)) {
                    stopped = true;
                    stop_reason = "silence";
                    break;
                }
            }
        }

        if (!codes.empty() && !flush_codes(codes)) {
            err = "final GEN_WAV failed";
            mtmd_gen_state_free(gstate);
            return false;
        }
        mtmd_gen_state_free(gstate);

        bool trimmed = false;
        if (sil_stop) {
            // 两种收尾都要看：窗口边界判到静音的、以及帧预算用完但尾巴早就是静音的
            if (strcmp(stop_reason, "silence") == 0 || tail_is_silent(pcm, sil_sec, sil_rms)) {
                trimmed = trim_trailing_silence(pcm, sil_rms, 0.25f);
            }
        }
        fprintf(stderr, "synth: %d frames (%s), %.2f s%s\n", frame, stop_reason,
                pcm.size() / (double) SAMPLE_RATE,
                trimmed ? ", trailing silence trimmed" : "");
        return true;
    }
};

// ------------------------------------------------------------------ stdin protocol
static std::string read_stdin_line() {
    std::string s;
    int c;
    while ((c = fgetc(stdin)) != EOF) {
        if (c == '\n') {
            break;
        }
        if (c != '\r') {
            s.push_back((char) c);
        }
    }
    return s;
}

static void split_tsv(const std::string & line, int n, std::vector<std::string> & out) {
    out.clear();
    size_t p = 0;
    for (int i = 0; i < n - 1; i++) {
        size_t q = line.find('\t', p);
        if (q == std::string::npos) {
            out.push_back(line.substr(p));
            p = line.size();
            continue;
        }
        out.push_back(line.substr(p, q - p));
        p = q + 1;
    }
    out.push_back(line.substr(p));
}

int main(int argc, char ** argv) {
    setvbuf(stderr, nullptr, _IONBF, 0);
    const auto args = split_args(argc, argv);

    std::string thinker_path = arg_value(args, "--thinker");
    std::string talker_path  = arg_value(args, "--talker");
    std::string mmproj_path  = arg_value(args, "--mmproj");
    std::string out_path     = arg_value(args, "-o", "omni_out.wav");
    std::string spoken       = arg_value(args, "-p");
    std::string user_prompt  = arg_value(args, "--prompt", "Please read this aloud.");
    std::string speaker      = arg_value(args, "--speaker", "ethan");
    const int   max_frames   = atoi(arg_value(args, "--max-frames", "600").c_str());
    const int   ngl          = atoi(arg_value(args, "--ngl", "99").c_str());
    const int   n_threads    = atoi(arg_value(args, "--threads", "16").c_str());
    const int   top_k        = atoi(arg_value(args, "--top-k", "1").c_str());
    const int   seed_v       = atoi(arg_value(args, "--seed", "1234").c_str());
    const std::string embd_q = arg_value(args, "--embd-quant", "native");
    const int   sil_stop_v   = atoi(arg_value(args, "--silence-stop", "1").c_str());
    const float sil_rms_v    = (float) atof(arg_value(args, "--silence-rms", "0.005").c_str());
    const float sil_sec_v    = (float) atof(arg_value(args, "--silence-sec", "2.0").c_str());
    const bool  server       = arg_flag(args, "--server");

    if (thinker_path.empty() || talker_path.empty() || mmproj_path.empty()) {
        fprintf(stderr,
                "usage: %s --thinker thinker.gguf --talker omni_talker_q8.gguf --mmproj omni_voice_q8.gguf\n"
                "          (-p \"sentence\" -o out.wav) | --server\n"
                "          [--prompt \"instruction\"] [--speaker ethan|chelsie|aiden]\n"
                "          [--max-frames 600] [--ngl 99] [--threads 16] [--top-k 1] [--seed 1234]\n"
                "          [--embd-quant native|Q2_K|Q4_K|Q5_K|Q8_0|F16]\n"
                "          [--silence-stop 1] [--silence-rms 0.005] [--silence-sec 2.0]   (末尾静音提前收尾；0 关闭)\n", argv[0]);
        return 1;
    }

#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    llama_backend_init();

    engine eng;
    eng.top_k = top_k;
    eng.seed  = (uint32_t) seed_v;
    eng.sil_stop = sil_stop_v != 0;
    eng.sil_rms  = sil_rms_v > 0.0f ? sil_rms_v : 0.005f;
    eng.sil_sec  = sil_sec_v > 0.5f ? sil_sec_v : 2.0f;
    if (embd_q != "native") {
        eng.embd_sim = type_from_name(embd_q);
        if (eng.embd_sim == GGML_TYPE_COUNT) {
            fprintf(stderr, "unknown --embd-quant: %s\n", embd_q.c_str());
            return 1;
        }
    }
    if (!eng.init(thinker_path, talker_path, mmproj_path, ngl, n_threads)) {
        eng.shutdown();
        llama_backend_free();
        return 1;
    }

    int rc = 0;
    if (server) {
        fprintf(stderr, "server: ready, waiting for requests on stdin\n");
        fflush(stdout);
        std::vector<std::string> f;
        for (;;) {
            std::string line = read_stdin_line();
            if (line.empty()) {
                if (feof(stdin)) {
                    break;
                }
                continue;
            }
            split_tsv(line, 4, f);
            if (f.size() < 4) {
                printf("ERR\tbad request\n");
                fflush(stdout);
                continue;
            }
            const std::string & spk  = f[0];
            const int mf             = atoi(f[1].c_str());
            const std::string & outp = f[2];
            const std::string & text = f[3];

            const long t0 = (long) (clock() * 1000 / CLOCKS_PER_SEC);
            std::vector<float> pcm;
            std::string err;
            if (!eng.synth(text, user_prompt, spk, mf > 0 ? mf : max_frames, pcm, err)) {
                printf("ERR\t%s\n", err.c_str());
                fflush(stdout);
                continue;
            }
            write_wav16(outp.c_str(), pcm, 24000);
            const long ms = (long) (clock() * 1000 / CLOCKS_PER_SEC) - t0;
            printf("OK\t%ld\t%zu\n", ms, pcm.size());
            fflush(stdout);
        }
    } else {
        if (spoken.empty()) {
            fprintf(stderr, "no -p text and not --server\n");
            rc = 1;
        } else {
            std::vector<float> pcm;
            std::string err;
            if (!eng.synth(spoken, user_prompt, speaker, max_frames, pcm, err)) {
                fprintf(stderr, "synth failed: %s\n", err.c_str());
                rc = 1;
            } else {
                double sum2 = 0.0;
                for (float v : pcm) sum2 += (double) v * v;
                const double rms = pcm.empty() ? 0.0 : sqrt(sum2 / (double) pcm.size());
                printf("generated %zu samples (%.2f s), rms=%.4f\n", pcm.size(),
                       (double) pcm.size() / 24000.0, rms);
                write_wav16(out_path.c_str(), pcm, 24000);
                printf("wrote %s\n", out_path.c_str());
            }
        }
    }

    eng.shutdown();
    llama_backend_free();
    return rc;
}
