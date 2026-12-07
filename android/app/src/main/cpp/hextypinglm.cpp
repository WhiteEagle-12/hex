#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#endif

#ifndef HEXTYPINGLM_STANDALONE
#include <jni.h>
#endif

namespace {

constexpr uint32_t HXLM_MAGIC = 0x4D4C5848u;  // "HXLM"
constexpr uint32_t HXLM_VERSION = 1u;
constexpr int BLOCK_SIZE = 32;

struct __attribute__((packed)) HxlmHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t max_seq_len;
    uint32_t bos_id;
    float rms_eps;
    float rope_theta;
    uint64_t tok_offset;
    uint64_t tok_size;
};
static_assert(sizeof(HxlmHeader) == 64, "HxlmHeader must be 64 bytes");

struct Q8Block {
    float scale;
    int8_t q[BLOCK_SIZE];
};
static_assert(sizeof(Q8Block) == 36, "Q8Block must be 36 bytes");

struct LayerPointers {
    const float * in_norm;
    const Q8Block * q;
    const Q8Block * k;
    const Q8Block * v;
    const Q8Block * o;
    const float * post_norm;
    const Q8Block * gate;
    const Q8Block * up;
    const Q8Block * down;
};

static bool detect_dotprod() {
#if defined(__aarch64__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    return (hwcap & HWCAP_ASIMDDP) != 0;
#else
    return false;
#endif
}

static inline void quantize_row(const float * src, int cols, Q8Block * dst) {
    const int nb = cols / BLOCK_SIZE;
    for (int b = 0; b < nb; ++b) {
        const float * x = src + b * BLOCK_SIZE;
        float amax = 0.0f;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
        dst[b].scale = scale;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            int v = static_cast<int>(std::lrintf(x[i] * inv));
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            dst[b].q[i] = static_cast<int8_t>(v);
        }
    }
}

#if defined(__aarch64__)
__attribute__((target("dotprod")))
static float dot_q8_dotprod(const Q8Block * w, const Q8Block * x, int nb) {
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32x4_t acc = vdupq_n_s32(0);
        int8x16_t w0 = vld1q_s8(w[b].q);
        int8x16_t x0 = vld1q_s8(x[b].q);
        acc = vdotq_s32(acc, w0, x0);
        int8x16_t w1 = vld1q_s8(w[b].q + 16);
        int8x16_t x1 = vld1q_s8(x[b].q + 16);
        acc = vdotq_s32(acc, w1, x1);
        sum += static_cast<float>(vaddvq_s32(acc)) * (w[b].scale * x[b].scale);
    }
    return sum;
}

static float dot_q8_neon(const Q8Block * w, const Q8Block * x, int nb) {
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int8x16_t w0 = vld1q_s8(w[b].q);
        int8x16_t x0 = vld1q_s8(x[b].q);
        int8x16_t w1 = vld1q_s8(w[b].q + 16);
        int8x16_t x1 = vld1q_s8(x[b].q + 16);
        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
        int32x4_t acc = vpaddlq_s16(p0);
        acc = vpadalq_s16(acc, p1);
        sum += static_cast<float>(vaddvq_s32(acc)) * (w[b].scale * x[b].scale);
    }
    return sum;
}
#endif

static float dot_q8_scalar(const Q8Block * w, const Q8Block * x, int nb) {
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t acc = 0;
        const int8_t * wq = w[b].q;
        const int8_t * xq = x[b].q;
        for (int i = 0; i < BLOCK_SIZE; ++i) {
            acc += static_cast<int32_t>(wq[i]) * static_cast<int32_t>(xq[i]);
        }
        sum += static_cast<float>(acc) * (w[b].scale * x[b].scale);
    }
    return sum;
}

using DotFn = float (*)(const Q8Block *, const Q8Block *, int);

struct Engine {
    void * mapped = nullptr;
    size_t file_size = 0;
    HxlmHeader hdr{};
    const Q8Block * embed = nullptr;
    std::vector<LayerPointers> layers;
    const float * final_norm = nullptr;
    std::vector<float> rope_cos;  // [max_seq_len * head_dim]
    std::vector<float> rope_sin;  // [max_seq_len * head_dim]
    DotFn dot_fn = dot_q8_scalar;

    // Reusable scratch buffers (protected by mu; inference runs on one serial thread)
    std::mutex mu;
    std::vector<float> x_buf;
    std::vector<float> h_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_buf;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> logits_buf;
    std::vector<Q8Block> xq_buf;

    // Small worker pool for lm_head projection
    struct ParallelJob {
        const Q8Block * w = nullptr;
        const Q8Block * xq = nullptr;
        float * out = nullptr;
        int rows = 0;
        int nb = 0;
    };
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::mutex pool_mu;
    std::condition_variable pool_cv;
    std::condition_variable done_cv;
    ParallelJob job{};
    uint64_t job_gen = 0;
    int workers_done = 0;
    bool stop_pool = false;

    ~Engine() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                stop_pool = true;
                ++job_gen;
            }
            pool_cv.notify_all();
            for (auto & t : workers) {
                if (t.joinable()) t.join();
            }
        }
        if (mapped && mapped != MAP_FAILED) {
            munmap(mapped, file_size);
        }
    }

    void init_pool(int threads) {
        n_threads = std::clamp(threads, 1, 4);
        if (n_threads <= 1) return;
        workers.reserve(n_threads - 1);
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() {
                uint64_t seen = 0;
                while (true) {
                    ParallelJob local;
                    {
                        std::unique_lock<std::mutex> lk(pool_mu);
                        pool_cv.wait(lk, [&] { return job_gen != seen; });
                        seen = job_gen;
                        if (stop_pool) return;
                        local = job;
                    }
                    const int chunk = (local.rows + n_threads - 1) / n_threads;
                    const int r0 = tid * chunk;
                    const int r1 = std::min(local.rows, r0 + chunk);
                    for (int r = r0; r < r1; ++r) {
                        local.out[r] = dot_fn(local.w + static_cast<size_t>(r) * local.nb, local.xq, local.nb);
                    }
                    {
                        std::lock_guard<std::mutex> lk(pool_mu);
                        ++workers_done;
                        if (workers_done == n_threads - 1) {
                            done_cv.notify_one();
                        }
                    }
                }
            });
        }
    }

    void matvec_parallel(const Q8Block * w, const Q8Block * xq, float * out, int rows, int cols) {
        const int nb = cols / BLOCK_SIZE;
        if (n_threads <= 1 || rows < 2048) {
            for (int r = 0; r < rows; ++r) {
                out[r] = dot_fn(w + static_cast<size_t>(r) * nb, xq, nb);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pool_mu);
            job = ParallelJob{w, xq, out, rows, nb};
            workers_done = 0;
            ++job_gen;
        }
        pool_cv.notify_all();
        const int chunk = (rows + n_threads - 1) / n_threads;
        const int r1 = std::min(rows, chunk);
        for (int r = 0; r < r1; ++r) {
            out[r] = dot_fn(w + static_cast<size_t>(r) * nb, xq, nb);
        }
        std::unique_lock<std::mutex> lk(pool_mu);
        done_cv.wait(lk, [&] { return workers_done == n_threads - 1; });
    }

    void matmul_rows(const Q8Block * w, const float * x, float * out, int T, int rows, int cols) {
        const int nb = cols / BLOCK_SIZE;
        for (int t = 0; t < T; ++t) {
            quantize_row(x + t * cols, cols, xq_buf.data());
            float * y = out + t * rows;
            for (int r = 0; r < rows; ++r) {
                y[r] = dot_fn(w + static_cast<size_t>(r) * nb, xq_buf.data(), nb);
            }
        }
    }

    void rmsnorm(const float * x, const float * w, float * out, int T, int d) const {
        const float eps = hdr.rms_eps;
        for (int t = 0; t < T; ++t) {
            const float * xt = x + t * d;
            float * ot = out + t * d;
            float ss = 0.0f;
            for (int i = 0; i < d; ++i) ss += xt[i] * xt[i];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
            for (int i = 0; i < d; ++i) ot[i] = xt[i] * inv * w[i];
        }
    }

    void apply_rope(float * buf, int T, int heads, int head_dim) const {
        const int half = head_dim / 2;
        for (int t = 0; t < T; ++t) {
            const float * c = rope_cos.data() + t * head_dim;
            const float * s = rope_sin.data() + t * head_dim;
            for (int h = 0; h < heads; ++h) {
                float * v = buf + (t * heads + h) * head_dim;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[i];
                    const float x1 = v[i + half];
                    v[i]        = x0 * c[i]        - x1 * s[i];
                    v[i + half] = x1 * c[i + half] + x0 * s[i + half];
                }
            }
        }
    }

    void run_transformer(const int32_t * tokens, int T) {
        const int d = static_cast<int>(hdr.hidden_size);
        const int inter = static_cast<int>(hdr.inter_size);
        const int n_heads = static_cast<int>(hdr.n_heads);
        const int n_kv = static_cast<int>(hdr.n_kv_heads);
        const int head_dim = d / n_heads;
        const int kv_dim = n_kv * head_dim;
        const int rep = n_heads / n_kv;
        const int nb_d = d / BLOCK_SIZE;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));

        // 1. Dequantize token embeddings
        for (int t = 0; t < T; ++t) {
            const int32_t tid = std::clamp(tokens[t], 0, static_cast<int32_t>(hdr.vocab_size) - 1);
            const Q8Block * row = embed + static_cast<size_t>(tid) * nb_d;
            float * xt = x_buf.data() + t * d;
            for (int b = 0; b < nb_d; ++b) {
                const float sc = row[b].scale;
                const int8_t * q = row[b].q;
                float * dst = xt + b * BLOCK_SIZE;
                for (int i = 0; i < BLOCK_SIZE; ++i) dst[i] = static_cast<float>(q[i]) * sc;
            }
        }

        // 2. Transformer layers
        float att_scores[32];
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            const LayerPointers & lp = layers[l];
            rmsnorm(x_buf.data(), lp.in_norm, h_buf.data(), T, d);
            matmul_rows(lp.q, h_buf.data(), q_buf.data(), T, d, d);
            matmul_rows(lp.k, h_buf.data(), k_buf.data(), T, kv_dim, d);
            matmul_rows(lp.v, h_buf.data(), v_buf.data(), T, kv_dim, d);

            apply_rope(q_buf.data(), T, n_heads, head_dim);
            apply_rope(k_buf.data(), T, n_kv, head_dim);

            // Causal GQA attention
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < n_heads; ++h) {
                    const int kvh = h / rep;
                    const float * qt = q_buf.data() + (t * n_heads + h) * head_dim;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int s = 0; s <= t; ++s) {
                        const float * ks = k_buf.data() + (s * n_kv + kvh) * head_dim;
                        float dot = 0.0f;
                        for (int i = 0; i < head_dim; ++i) dot += qt[i] * ks[i];
                        const float sc = dot * inv_sqrt_hd;
                        att_scores[s] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        att_scores[s] = std::exp(att_scores[s] - max_s);
                        sum_e += att_scores[s];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float * out_h = attn_buf.data() + (t * n_heads + h) * head_dim;
                    std::memset(out_h, 0, sizeof(float) * head_dim);
                    for (int s = 0; s <= t; ++s) {
                        const float p = att_scores[s] * inv_e;
                        const float * vs = v_buf.data() + (s * n_kv + kvh) * head_dim;
                        for (int i = 0; i < head_dim; ++i) out_h[i] += p * vs[i];
                    }
                }
            }

            // O proj + residual
            matmul_rows(lp.o, attn_buf.data(), h_buf.data(), T, d, d);
            for (int i = 0; i < T * d; ++i) x_buf[i] += h_buf[i];

            // MLP (SwiGLU) + residual
            rmsnorm(x_buf.data(), lp.post_norm, h_buf.data(), T, d);
            matmul_rows(lp.gate, h_buf.data(), gate_buf.data(), T, inter, d);
            matmul_rows(lp.up, h_buf.data(), up_buf.data(), T, inter, d);
            for (int i = 0; i < T * inter; ++i) {
                const float g = gate_buf[i];
                gate_buf[i] = (g / (1.0f + std::exp(-g))) * up_buf[i];
            }
            matmul_rows(lp.down, gate_buf.data(), h_buf.data(), T, d, inter);
            for (int i = 0; i < T * d; ++i) x_buf[i] += h_buf[i];
        }

        // 3. Final RMSNorm
        rmsnorm(x_buf.data(), final_norm, h_buf.data(), T, d);
    }

    void project_log_softmax(const float * hidden_row, float * out_logprobs) {
        const int d = static_cast<int>(hdr.hidden_size);
        const int V = static_cast<int>(hdr.vocab_size);
        quantize_row(hidden_row, d, xq_buf.data());
        matvec_parallel(embed, xq_buf.data(), out_logprobs, V, d);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (out_logprobs[i] > max_l) max_l = out_logprobs[i];
        }
        double sum_e = 0.0;
        for (int i = 0; i < V; ++i) {
            sum_e += std::exp(static_cast<double>(out_logprobs[i] - max_l));
        }
        const float lse = max_l + static_cast<float>(std::log(sum_e));
        for (int i = 0; i < V; ++i) {
            out_logprobs[i] -= lse;
        }
    }
};

static Engine * open_engine(const char * path, int threads) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(HxlmHeader))) {
        close(fd);
        return nullptr;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void * mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return nullptr;

    HxlmHeader hdr{};
    std::memcpy(&hdr, mapped, sizeof(hdr));
    if (hdr.magic != HXLM_MAGIC || hdr.version != HXLM_VERSION ||
        hdr.vocab_size == 0 || hdr.vocab_size > 200000 ||
        hdr.hidden_size == 0 || (hdr.hidden_size % BLOCK_SIZE) != 0 ||
        hdr.inter_size == 0 || (hdr.inter_size % BLOCK_SIZE) != 0 ||
        hdr.n_layers == 0 || hdr.n_layers > 64 ||
        hdr.n_heads == 0 || hdr.n_kv_heads == 0 || (hdr.n_heads % hdr.n_kv_heads) != 0 ||
        hdr.max_seq_len == 0 || hdr.max_seq_len > 32 ||
        hdr.tok_offset + hdr.tok_size > file_size) {
        munmap(mapped, file_size);
        return nullptr;
    }

    auto * eng = new (std::nothrow) Engine();
    if (!eng) {
        munmap(mapped, file_size);
        return nullptr;
    }
    eng->mapped = mapped;
    eng->file_size = file_size;
    eng->hdr = hdr;

#if defined(__aarch64__)
    eng->dot_fn = detect_dotprod() ? dot_q8_dotprod : dot_q8_neon;
#else
    eng->dot_fn = dot_q8_scalar;
#endif

    const uint8_t * base = static_cast<const uint8_t *>(mapped);
    size_t off = sizeof(HxlmHeader);
    auto take = [&](size_t bytes) -> const uint8_t * {
        if (off + bytes > hdr.tok_offset) return nullptr;
        const uint8_t * p = base + off;
        off += bytes;
        return p;
    };
    auto q8_bytes = [](size_t rows, size_t cols) -> size_t {
        return rows * (cols / BLOCK_SIZE) * sizeof(Q8Block);
    };

    const size_t d = hdr.hidden_size;
    const size_t inter = hdr.inter_size;
    const size_t kv_dim = (d / hdr.n_heads) * hdr.n_kv_heads;

    eng->embed = reinterpret_cast<const Q8Block *>(take(q8_bytes(hdr.vocab_size, d)));
    if (!eng->embed) { delete eng; return nullptr; }

    eng->layers.resize(hdr.n_layers);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        auto & lp = eng->layers[l];
        lp.in_norm   = reinterpret_cast<const float *>(take(d * sizeof(float)));
        lp.q         = reinterpret_cast<const Q8Block *>(take(q8_bytes(d, d)));
        lp.k         = reinterpret_cast<const Q8Block *>(take(q8_bytes(kv_dim, d)));
        lp.v         = reinterpret_cast<const Q8Block *>(take(q8_bytes(kv_dim, d)));
        lp.o         = reinterpret_cast<const Q8Block *>(take(q8_bytes(d, d)));
        lp.post_norm = reinterpret_cast<const float *>(take(d * sizeof(float)));
        lp.gate      = reinterpret_cast<const Q8Block *>(take(q8_bytes(inter, d)));
        lp.up        = reinterpret_cast<const Q8Block *>(take(q8_bytes(inter, d)));
        lp.down      = reinterpret_cast<const Q8Block *>(take(q8_bytes(d, inter)));
        if (!lp.in_norm || !lp.q || !lp.k || !lp.v || !lp.o || !lp.post_norm || !lp.gate || !lp.up || !lp.down) {
            delete eng;
            return nullptr;
        }
    }
    eng->final_norm = reinterpret_cast<const float *>(take(d * sizeof(float)));
    if (!eng->final_norm) { delete eng; return nullptr; }

    // Precompute RoPE cos/sin table
    const int head_dim = static_cast<int>(d / hdr.n_heads);
    const int half = head_dim / 2;
    eng->rope_cos.resize(hdr.max_seq_len * head_dim);
    eng->rope_sin.resize(hdr.max_seq_len * head_dim);
    for (uint32_t t = 0; t < hdr.max_seq_len; ++t) {
        for (int i = 0; i < half; ++i) {
            const double inv_freq = 1.0 / std::pow(static_cast<double>(hdr.rope_theta), static_cast<double>(2 * i) / head_dim);
            const double angle = static_cast<double>(t) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            eng->rope_cos[t * head_dim + i]        = c;
            eng->rope_cos[t * head_dim + i + half] = c;
            eng->rope_sin[t * head_dim + i]        = s;
            eng->rope_sin[t * head_dim + i + half] = s;
        }
    }

    // Allocate reusable scratch buffers
    const size_t maxT = hdr.max_seq_len;
    eng->x_buf.resize(maxT * d);
    eng->h_buf.resize(maxT * d);
    eng->q_buf.resize(maxT * d);
    eng->k_buf.resize(maxT * kv_dim);
    eng->v_buf.resize(maxT * kv_dim);
    eng->attn_buf.resize(maxT * d);
    eng->gate_buf.resize(maxT * inter);
    eng->up_buf.resize(maxT * inter);
    eng->logits_buf.resize(hdr.vocab_size);
    eng->xq_buf.resize(std::max(d, inter) / BLOCK_SIZE);

    eng->init_pool(threads);
    return eng;
}

}  // namespace

#ifndef HEXTYPINGLM_STANDALONE

extern "C" JNIEXPORT jlong JNICALL
Java_ly_anoma_hex_typing_TypingLMNative_open(JNIEnv * env, jobject, jstring path, jint threads) {
    try {
        if (!path) return 0;
        const char * chars = env->GetStringUTFChars(path, nullptr);
        if (!chars) return 0;
        Engine * eng = open_engine(chars, threads);
        env->ReleaseStringUTFChars(path, chars);
        return reinterpret_cast<jlong>(eng);
    } catch (...) {
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_ly_anoma_hex_typing_TypingLMNative_close(JNIEnv *, jobject, jlong handle) {
    try {
        delete reinterpret_cast<Engine *>(handle);
    } catch (...) {}
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_ly_anoma_hex_typing_TypingLMNative_tokenizerBounds(JNIEnv * env, jobject, jlong handle) {
    try {
        auto * eng = reinterpret_cast<Engine *>(handle);
        if (!eng) return nullptr;
        jlong vals[2] = {static_cast<jlong>(eng->hdr.tok_offset), static_cast<jlong>(eng->hdr.tok_size)};
        jlongArray out = env->NewLongArray(2);
        if (out) env->SetLongArrayRegion(out, 0, 2, vals);
        return out;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_ly_anoma_hex_typing_TypingLMNative_prefetch(JNIEnv * env, jobject, jlong handle, jintArray tokens) {
    try {
        auto * eng = reinterpret_cast<Engine *>(handle);
        if (!eng || !tokens) return nullptr;
        const jsize len = env->GetArrayLength(tokens);
        if (len <= 0 || static_cast<uint32_t>(len) > eng->hdr.max_seq_len) return nullptr;
        int32_t seq[32];
        env->GetIntArrayRegion(tokens, 0, len, seq);
        if (env->ExceptionCheck()) return nullptr;

        std::lock_guard<std::mutex> lk(eng->mu);
        eng->run_transformer(seq, static_cast<int>(len));
        const float * last_h = eng->h_buf.data() + (len - 1) * eng->hdr.hidden_size;
        eng->project_log_softmax(last_h, eng->logits_buf.data());

        const jsize V = static_cast<jsize>(eng->hdr.vocab_size);
        jfloatArray out = env->NewFloatArray(V);
        if (out) env->SetFloatArrayRegion(out, 0, V, eng->logits_buf.data());
        return out;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jdouble JNICALL
Java_ly_anoma_hex_typing_TypingLMNative_scoreClause(JNIEnv * env, jobject, jlong handle, jintArray tokens, jint fromPos) {
    try {
        auto * eng = reinterpret_cast<Engine *>(handle);
        if (!eng || !tokens) return std::numeric_limits<double>::quiet_NaN();
        const jsize len = env->GetArrayLength(tokens);
        if (len < 2 || static_cast<uint32_t>(len) > eng->hdr.max_seq_len || fromPos < 1 || fromPos >= len) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        int32_t seq[32];
        env->GetIntArrayRegion(tokens, 0, len, seq);
        if (env->ExceptionCheck()) return std::numeric_limits<double>::quiet_NaN();

        std::lock_guard<std::mutex> lk(eng->mu);
        eng->run_transformer(seq, static_cast<int>(len));
        double total = 0.0;
        for (int p = fromPos; p < len; ++p) {
            const float * h = eng->h_buf.data() + (p - 1) * eng->hdr.hidden_size;
            eng->project_log_softmax(h, eng->logits_buf.data());
            const int32_t target = seq[p];
            if (target < 0 || static_cast<uint32_t>(target) >= eng->hdr.vocab_size) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            total += static_cast<double>(eng->logits_buf[target]);
        }
        return total;
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

#else

#include <chrono>
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc < 2) return 1;
    Engine * eng = open_engine(argv[1], 4);
    if (!eng) { std::fprintf(stderr, "Failed to open %s\n", argv[1]); return 2; }
    // "can you fix" -> [0, 7453, 551, 3150] (check actual IDs passed as args)
    std::vector<int32_t> seq;
    for (int i = 2; i < argc; ++i) seq.push_back(std::atoi(argv[i]));
    auto t0 = std::chrono::steady_clock::now();
    eng->run_transformer(seq.data(), static_cast<int>(seq.size()));
    const float * last_h = eng->h_buf.data() + (seq.size() - 1) * eng->hdr.hidden_size;
    eng->project_log_softmax(last_h, eng->logits_buf.data());
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<int> idx(eng->hdr.vocab_size);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) {
        return eng->logits_buf[a] > eng->logits_buf[b];
    });
    std::printf("Forward pass (%zu tokens) in %.2f ms:\n", seq.size(), ms);
    for (int i = 0; i < 5; ++i) {
        std::printf("  rank %d: id=%d logprob=%.4f\n", i + 1, idx[i], eng->logits_buf[idx[i]]);
    }
    delete eng;
    return 0;
}

#endif
