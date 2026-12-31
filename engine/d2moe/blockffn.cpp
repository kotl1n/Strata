// blockffn: how fast is a block-sparse FFN, really?  A minimal Strata-like CPU engine.
//
// One SwiGLU FFN layer is stored block by block (gate rows, up rows, down columns of each block, fp16).
// Per token a router picks blocks; only those are read (from RAM, or from disk with O_DIRECT) and computed.
// Weights are random: this measures the runtime (bytes and multiply-adds), not quality.
//
//   g++ -O3 -march=native -fopenmp blockffn.cpp -o blockffn
//   ./blockffn gen   FILE --block 256 --layers 2
//   ./blockffn run   FILE --block 256 --layers 2 --active 0.6 --router energy --rank 256 [--direct]
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static int H = 6656, N = 19968;

struct Opt {
    std::string cmd, file, router = "energy";
    int block = 256, layers = 2, rank = 256, tokens = 16, threads = 0, core = -1;
    double active = 0.6;
    bool direct = false;
};

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void* aligned(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, (bytes + 4095) / 4096 * 4096)) { perror("memalign"); exit(1); }
    return p;
}

// ---- kernels (AVX-512, fp16 weights, fp32 activations)
static inline __m512 load16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }

// out[r] = W[r] . x  for 4 consecutive rows
static inline void dot4(const uint16_t* w, const float* x, float* out) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const uint16_t *r0 = w, *r1 = w + H, *r2 = w + 2 * H, *r3 = w + 3 * H;
    for (int i = 0; i < H; i += 32) {
        __m512 x0 = _mm512_loadu_ps(x + i), x1 = _mm512_loadu_ps(x + i + 16);
        a0 = _mm512_fmadd_ps(load16(r0 + i), x0, a0);
        b0 = _mm512_fmadd_ps(load16(r0 + i + 16), x1, b0);
        a1 = _mm512_fmadd_ps(load16(r1 + i), x0, a1);
        b1 = _mm512_fmadd_ps(load16(r1 + i + 16), x1, b1);
        a2 = _mm512_fmadd_ps(load16(r2 + i), x0, a2);
        b2 = _mm512_fmadd_ps(load16(r2 + i + 16), x1, b2);
        a3 = _mm512_fmadd_ps(load16(r3 + i), x0, a3);
        b3 = _mm512_fmadd_ps(load16(r3 + i + 16), x1, b3);
    }
    out[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
    out[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
    out[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
    out[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

// out += c0*W[0] + c1*W[1] + c2*W[2] + c3*W[3]
static inline void axpy4(const uint16_t* w, const float* c, float* out) {
    __m512 c0 = _mm512_set1_ps(c[0]), c1 = _mm512_set1_ps(c[1]), c2 = _mm512_set1_ps(c[2]), c3 = _mm512_set1_ps(c[3]);
    for (int i = 0; i < H; i += 16) {
        __m512 o = _mm512_loadu_ps(out + i);
        o = _mm512_fmadd_ps(load16(w + i), c0, o);
        o = _mm512_fmadd_ps(load16(w + H + i), c1, o);
        o = _mm512_fmadd_ps(load16(w + 2 * H + i), c2, o);
        o = _mm512_fmadd_ps(load16(w + 3 * H + i), c3, o);
        _mm512_storeu_ps(out + i, o);
    }
}

static inline float silu(float v) { return v / (1.f + std::exp(-v)); }

// one block: gate[s x H], up[s x H], down[s x H]  ->  out += down^T (silu(gate x) * (up x))
static void block_forward(const uint16_t* w, int s, const float* x, float* out, float* tmp) {
    float *g = tmp, *u = tmp + s;
    const uint16_t *gate = w, *up = w + (size_t)s * H, *down = w + 2 * (size_t)s * H;
    for (int r = 0; r < s; r += 4) dot4(gate + (size_t)r * H, x, g + r);
    for (int r = 0; r < s; r += 4) dot4(up + (size_t)r * H, x, u + r);
    for (int r = 0; r < s; r++) g[r] = silu(g[r]) * u[r];
    for (int r = 0; r < s; r += 4) axpy4(down + (size_t)r * H, g + r, out);
}

static uint16_t f2h(float f) {
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
}

// ---- router
struct Router {
    std::string kind;
    int r, nb, block;
    std::vector<float> P, W;       // P: r x H;  energy head W: nb x (2r+1)
    std::vector<uint16_t> Q;       // sketch: 2N x r
    std::vector<float> z, phi, score, y;

    Router(const std::string& kind, int r, int nb, int block) : kind(kind), r(r), nb(nb), block(block) {
        std::mt19937 gen(7);
        std::normal_distribution<float> nd(0.f, 0.012f);
        if (kind == "none") return;
        P.resize((size_t)r * H);
        for (auto& v : P) v = nd(gen);
        z.resize(r);
        score.resize(nb);
        if (kind == "energy") {
            W.resize((size_t)nb * (2 * r + 1));
            for (auto& v : W) v = nd(gen);
            phi.resize(2 * r + 1);
        } else {
            Q.resize((size_t)2 * N * r);
            for (auto& v : Q) v = f2h(nd(gen));
            y.resize(2 * N);
        }
    }

    static float dot(const float* a, const float* b, int n) {
        __m512 s0 = _mm512_setzero_ps(), s1 = s0;
        int i = 0;
        for (; i + 32 <= n; i += 32) {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
            s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        }
        float s = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        for (; i < n; i++) s += a[i] * b[i];
        return s;
    }

    // fills score[] for one token
    void run(const float* x) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < r; i++) z[i] = dot(&P[(size_t)i * H], x, H);
        if (kind == "energy") {
            phi[0] = 1.f;
            for (int i = 0; i < r; i++) {
                phi[1 + i] = z[i];
                phi[1 + r + i] = z[i] * z[i] - 1.f;
            }
#pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; b++) score[b] = dot(&W[(size_t)b * (2 * r + 1)], phi.data(), 2 * r + 1);
        } else {
#pragma omp parallel for schedule(static)
            for (int n = 0; n < 2 * N; n++) {
                const uint16_t* q = &Q[(size_t)n * r];
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < r; i += 16) acc = _mm512_fmadd_ps(load16(q + i), _mm512_loadu_ps(&z[i]), acc);
                y[n] = _mm512_reduce_add_ps(acc);
            }
#pragma omp parallel for schedule(static)
            for (int b = 0; b < nb; b++) {
                float e = 0;
                for (int n = b * block; n < (b + 1) * block && n < N; n++) {
                    float a = silu(y[n]) * y[N + n];
                    e += a * a;
                }
                score[b] = e;
            }
        }
    }
};

int main(int argc, char** argv) {
    Opt o;
    if (argc < 3) {
        fprintf(stderr, "usage: %s gen|run FILE [--block S --layers L --active F --router none|energy|sketch "
                        "--rank R --tokens T --threads K --direct --hidden H --ffn N]\n", argv[0]);
        return 1;
    }
    o.cmd = argv[1];
    o.file = argv[2];
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--block") o.block = std::stoi(next());
        else if (a == "--layers") o.layers = std::stoi(next());
        else if (a == "--active") o.active = std::stod(next());
        else if (a == "--router") o.router = next();
        else if (a == "--rank") o.rank = std::stoi(next());
        else if (a == "--tokens") o.tokens = std::stoi(next());
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--hidden") H = std::stoi(next());
        else if (a == "--ffn") N = std::stoi(next());
        else if (a == "--direct") o.direct = true;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (o.threads) omp_set_num_threads(o.threads);
    const int s = o.block, nb = N / s;          // N must be a multiple of the block size
    if (N % s || s % 4 || H % 32) { fprintf(stderr, "need N %% block == 0, block %% 4 == 0, H %% 32 == 0\n"); return 1; }
    const size_t block_bytes = (size_t)3 * s * H * 2;
    const size_t stride = (block_bytes + 4095) / 4096 * 4096;
    const size_t layer_bytes = stride * nb;

    if (o.cmd == "gen") {
        FILE* f = fopen(o.file.c_str(), "wb");
        if (!f) { perror("open"); return 1; }
        std::mt19937 gen(1);
        std::normal_distribution<float> nd(0.f, 0.012f);
        std::vector<uint16_t> buf(stride / 2);
        for (auto& v : buf) v = f2h(nd(gen));
        for (int l = 0; l < o.layers; l++)
            for (int b = 0; b < nb; b++) {
                buf[(l * 131 + b) % buf.size()] ^= 1;          // blocks differ, so nothing can be deduplicated away
                if (fwrite(buf.data(), 1, stride, f) != stride) { perror("write"); return 1; }
            }
        fflush(f);
        fsync(fileno(f));
        fclose(f);
        printf("wrote %s: %d layers x %d blocks, %.2f GB\n", o.file.c_str(), o.layers, nb, o.layers * layer_bytes / 1e9);
        return 0;
    }

    int fd = open(o.file.c_str(), O_RDONLY | (o.direct ? O_DIRECT : 0));
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    if ((size_t)st.st_size < layer_bytes * o.layers) { fprintf(stderr, "file too small: run gen with the same options\n"); return 1; }

    std::vector<uint16_t*> ram;
    if (!o.direct) {                                    // everything resident: pure compute + memory bandwidth
        for (int l = 0; l < o.layers; l++) {
            uint16_t* p = (uint16_t*)aligned(layer_bytes);
            size_t done = 0;
            while (done < layer_bytes) {
                ssize_t k = pread(fd, (char*)p + done, layer_bytes - done, l * layer_bytes + done);
                if (k <= 0) { perror("read"); return 1; }
                done += k;
            }
            ram.push_back(p);
        }
    }

    // core = blocks that are always computed (13% of neurons, as in the quality experiments)
    const int core = o.router == "none" ? nb : std::min(nb, (int)std::lround(0.13 * nb));
    const int want = o.router == "none" ? nb : std::max(core, std::min(nb, (int)std::lround(o.active * nb)));
    Router router(o.router, o.rank, nb, s);

    const int nt = omp_get_max_threads();
    std::vector<float*> outs(nt), tmps(nt);
    std::vector<uint16_t*> bufs(nt);
    for (int t = 0; t < nt; t++) {
        outs[t] = (float*)aligned(H * sizeof(float));
        tmps[t] = (float*)aligned(2 * s * sizeof(float));
        bufs[t] = (uint16_t*)aligned(stride);
    }
    std::vector<float> x(H), out(H);
    std::mt19937 gen(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int> order(nb), pick;

    double t_router = 0, t_blocks = 0, bytes = 0, sink = 0;
    int calls = 0;
    for (int tok = -1; tok < o.tokens; tok++) {             // token -1 warms up
        for (int l = 0; l < o.layers; l++) {
            for (auto& v : x) v = nd(gen);
            double t0 = now();
            std::iota(order.begin(), order.end(), 0);
            pick.assign(order.begin(), order.begin() + core);
            if (o.router != "none") {
                router.run(x.data());
                std::partial_sort(order.begin() + core, order.begin() + want, order.end(),
                                  [&](int a, int b) { return router.score[a] > router.score[b]; });
                pick.insert(pick.end(), order.begin() + core, order.begin() + want);
                std::sort(pick.begin(), pick.end());       // sequential access on disk
            } else {
                pick = order;
            }
            double t1 = now();
            for (int t = 0; t < nt; t++) std::memset(outs[t], 0, H * sizeof(float));
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < (int)pick.size(); i++) {
                const int t = omp_get_thread_num();
                const uint16_t* w;
                if (o.direct) {
                    ssize_t k = pread(fd, bufs[t], stride, (off_t)l * layer_bytes + (off_t)pick[i] * stride);
                    if (k != (ssize_t)stride) { perror("pread"); exit(1); }
                    w = bufs[t];
                } else {
                    w = ram[l] + (size_t)pick[i] * stride / 2;
                }
                block_forward(w, s, x.data(), outs[t], tmps[t]);
            }
            for (int i = 0; i < H; i++) {
                float v = 0;
                for (int t = 0; t < nt; t++) v += outs[t][i];
                out[i] = v;
            }
            double t2 = now();
            sink += out[0];
            if (tok >= 0) {
                t_router += t1 - t0;
                t_blocks += t2 - t1;
                bytes += (double)pick.size() * stride;
                calls++;
            }
        }
    }
    const double per_layer = (t_router + t_blocks) / calls;
    printf("{\"router\": \"%s\", \"rank\": %d, \"block\": %d, \"active\": %.3f, \"direct\": %s, \"threads\": %d, "
           "\"router_ms\": %.3f, \"blocks_ms\": %.3f, \"layer_ms\": %.3f, \"gb_per_layer\": %.4f, \"sink\": %d}\n",
           o.router.c_str(), o.router == "none" ? 0 : o.rank, s, (double)want / nb, o.direct ? "true" : "false", nt,
           1e3 * t_router / calls, 1e3 * t_blocks / calls, 1e3 * per_layer, bytes / calls / 1e9, (int)std::isnan(sink));
    return 0;
}
