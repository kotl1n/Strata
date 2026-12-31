// neuronffn: CPU speed of neuron-level sparse FFN with a sketch router, Bayes scoring and an exact-gate cascade.
//
// One SwiGLU FFN layer is kept as three row matrices (gate N x H, up N x H, down-columns N x H, fp16).
// Per token:  z = P x (rank r);  [g; u] ~= Q z;  score = E[(silu(g') u' - m)^2] by 3-point quadrature;
// optionally the exact gate of the best (budget + margin) neurons is computed and they are re-scored;
// the chosen neurons are computed exactly, the rest enter through a rank-`tail` estimate of their output.
// Weights are random: this measures the runtime, not quality.
//
//   g++ -O3 -march=native -fopenmp neuronffn.cpp -o neuronffn
//   ./neuronffn --active 0.6 --rank 256 --cascade 0.1 [--layers 2 --tokens 12 --tail 256 --dense]
// --gatefirst: the exact gate of every neuron comes first and only `up` is sketched (rank can be tiny);
// --int8gate:  gate rows are stored as int8 with one scale per row (half the bytes of fp16).
// --int8both:  gate and up rows are int8.
// --upfirst:   the best selection found: exact up for all neurons, the gate from the sketch (quadrature score),
//              exact gate for budget + margin candidates (--cascade), down for the chosen ones and the skipped
//              ones through a 2-bit copy of down (--int8down: int8 down for the chosen ones).
#include <immintrin.h>
#include <omp.h>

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

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
static T* alloc(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(T) + 64)) { perror("memalign"); exit(1); }
    return (T*)p;
}

static inline uint16_t f2h(float f) { return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
static inline __m512 load16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }

// fp16 matrix (rows x cols) filled from a pool of random values, so that generation is quick
static uint16_t* random16(size_t rows, size_t cols, float scale, unsigned seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<uint16_t> pool(1 << 20);
    for (auto& v : pool) v = f2h(nd(gen));
    uint16_t* w = alloc<uint16_t>(rows * cols);
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; r++) {
        size_t off = (r * 7919 + seed * 31) % (pool.size() - cols);
        std::memcpy(w + r * cols, pool.data() + off, cols * 2);
    }
    return w;
}

// start loading rows that will be needed soon (the hardware prefetcher cannot guess which row comes next)
static inline void prefetch_rows(const uint16_t* base, const int* id, int count, size_t row) {
    for (int j = 0; j < count; j++)
        for (size_t off = 0; off < 2048; off += 32) _mm_prefetch((const char*)(base + id[j] * row + off), _MM_HINT_T1);
}

// out[j] = row[j] . x for four arbitrary rows of length n (n % 32 == 0)
static inline void dot4(const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, const float* x,
                        int n, float* out) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int i = 0; i < n; i += 32) {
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

static inline __m512 load8(const int8_t* p) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)p)));
}

static inline void dot4_int8(const int8_t* r0, const int8_t* r1, const int8_t* r2, const int8_t* r3, const float* x,
                             int n, float* out) {
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int i = 0; i < n; i += 32) {
        __m512 x0 = _mm512_loadu_ps(x + i), x1 = _mm512_loadu_ps(x + i + 16);
        a0 = _mm512_fmadd_ps(load8(r0 + i), x0, a0);
        b0 = _mm512_fmadd_ps(load8(r0 + i + 16), x1, b0);
        a1 = _mm512_fmadd_ps(load8(r1 + i), x0, a1);
        b1 = _mm512_fmadd_ps(load8(r1 + i + 16), x1, b1);
        a2 = _mm512_fmadd_ps(load8(r2 + i), x0, a2);
        b2 = _mm512_fmadd_ps(load8(r2 + i + 16), x1, b2);
        a3 = _mm512_fmadd_ps(load8(r3 + i), x0, a3);
        b3 = _mm512_fmadd_ps(load8(r3 + i + 16), x1, b3);
    }
    out[0] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
    out[1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
    out[2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
    out[3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
}

// out += sum_j c[j] row[j]
static inline void axpy4(const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, const float* c,
                         int n, float* out) {
    __m512 c0 = _mm512_set1_ps(c[0]), c1 = _mm512_set1_ps(c[1]), c2 = _mm512_set1_ps(c[2]), c3 = _mm512_set1_ps(c[3]);
    for (int i = 0; i < n; i += 16) {
        __m512 o = _mm512_loadu_ps(out + i);
        o = _mm512_fmadd_ps(load16(r0 + i), c0, o);
        o = _mm512_fmadd_ps(load16(r1 + i), c1, o);
        o = _mm512_fmadd_ps(load16(r2 + i), c2, o);
        o = _mm512_fmadd_ps(load16(r3 + i), c3, o);
        _mm512_storeu_ps(out + i, o);
    }
}

static inline __m512 exp16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.f)), _mm512_set1_ps(80.f));
    __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f));
    __m512 k = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT);
    __m512 f = _mm512_sub_ps(t, k);
    __m512 p = _mm512_set1_ps(0.00133336f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.00961813f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.0555041f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.240227f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.693147f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.f));
    return _mm512_scalef_ps(p, k);
}

static inline __m512 silu16(__m512 x) {
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.f), exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
static inline float silu(float v) { return v / (1.f + std::exp(-v)); }

// put the first `count` indices into increasing order (one pass over a bitmap: cheaper than sorting)
static void in_order(std::vector<int>& idx, int count) {
    static std::vector<uint8_t> mark;
    mark.assign(N, 0);
    for (int i = 0; i < count; i++) mark[idx[i]] = 1;
    int k = 0;
    for (int n = 0; n < N; n++)
        if (mark[n]) idx[k++] = n;
}

// out += sum_j c[j] * {-1.5, -.5, .5, 1.5}[code] for four rows of 2-bit codes (n values in n / 4 bytes, n % 16 == 0)
static inline void axpy4_int2(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                              const float* c, int n, float* out) {
    const __m512 levels = _mm512_setr_ps(-1.5f, -.5f, .5f, 1.5f, -1.5f, -.5f, .5f, 1.5f,
                                         -1.5f, -.5f, .5f, 1.5f, -1.5f, -.5f, .5f, 1.5f);
    const __m512i shift = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512 t0 = _mm512_mul_ps(levels, _mm512_set1_ps(c[0])), t1 = _mm512_mul_ps(levels, _mm512_set1_ps(c[1])),
                 t2 = _mm512_mul_ps(levels, _mm512_set1_ps(c[2])), t3 = _mm512_mul_ps(levels, _mm512_set1_ps(c[3]));
    for (int i = 0; i < n; i += 16) {
        int32_t w0, w1, w2, w3;
        std::memcpy(&w0, r0 + i / 4, 4);
        std::memcpy(&w1, r1 + i / 4, 4);
        std::memcpy(&w2, r2 + i / 4, 4);
        std::memcpy(&w3, r3 + i / 4, 4);
        // the permutation reads only the low four bits of each lane and the table repeats every four entries
        __m512 a = _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi32(w0), shift), t0);
        __m512 b = _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi32(w1), shift), t1);
        __m512 d = _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi32(w2), shift), t2);
        __m512 e = _mm512_permutexvar_ps(_mm512_srlv_epi32(_mm512_set1_epi32(w3), shift), t3);
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(out + i),
                                                _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(d, e))));
    }
}

static inline void axpy4_int8(const int8_t* r0, const int8_t* r1, const int8_t* r2, const int8_t* r3, const float* c,
                              int n, float* out) {
    __m512 c0 = _mm512_set1_ps(c[0]), c1 = _mm512_set1_ps(c[1]), c2 = _mm512_set1_ps(c[2]), c3 = _mm512_set1_ps(c[3]);
    for (int i = 0; i < n; i += 16) {
        __m512 o = _mm512_loadu_ps(out + i);
        o = _mm512_fmadd_ps(load8(r0 + i), c0, o);
        o = _mm512_fmadd_ps(load8(r1 + i), c1, o);
        o = _mm512_fmadd_ps(load8(r2 + i), c2, o);
        o = _mm512_fmadd_ps(load8(r3 + i), c3, o);
        _mm512_storeu_ps(out + i, o);
    }
}

struct Layer {
    uint16_t *gate = nullptr, *up = nullptr, *down, *P, *Q, *DtU, *U;
    int8_t *gate8 = nullptr, *up8 = nullptr, *down8 = nullptr;
    uint8_t* down2 = nullptr;
    std::vector<float> m, dn, sg, su, rho;
};

static int8_t* random8(size_t rows, size_t cols, unsigned seed) {
    int8_t* w = alloc<int8_t>(rows * cols);
#pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; r++) {
        std::mt19937 gen(seed + r);
        for (size_t c = 0; c < cols; c += 4) {
            uint32_t v = gen();
            for (int k = 0; k < 4 && c + k < cols; k++) w[r * cols + c + k] = (int8_t)(v >> (8 * k));
        }
    }
    return w;
}

static const float* gscale = nullptr;   // per-row scales of the int8 gate (all layers share random ones)

static inline void gate4(const Layer& y, const int* id, const float* x, float* out) {
    if (y.gate8) {
        dot4_int8(y.gate8 + (size_t)id[0] * H, y.gate8 + (size_t)id[1] * H, y.gate8 + (size_t)id[2] * H,
                  y.gate8 + (size_t)id[3] * H, x, H, out);
        for (int j = 0; j < 4; j++) out[j] *= gscale[id[j]];
    } else {
        dot4(y.gate + (size_t)id[0] * H, y.gate + (size_t)id[1] * H, y.gate + (size_t)id[2] * H,
             y.gate + (size_t)id[3] * H, x, H, out);
    }
}

// second projection of four neurons (the one that is not computed for everybody)
static inline void second4(const Layer& y, const int* id, const float* x, float* out) {
    if (y.up8) {
        dot4_int8(y.up8 + (size_t)id[0] * H, y.up8 + (size_t)id[1] * H, y.up8 + (size_t)id[2] * H,
                  y.up8 + (size_t)id[3] * H, x, H, out);
        for (int j = 0; j < 4; j++) out[j] *= gscale[id[j]];
    } else {
        dot4(y.up + (size_t)id[0] * H, y.up + (size_t)id[1] * H, y.up + (size_t)id[2] * H,
             y.up + (size_t)id[3] * H, x, H, out);
    }
}

struct Times {
    double up = 0, router = 0, gate = 0, neurons = 0, fill = 0;
};

// "up first": exact up for every neuron, the gate from the sketch, exact gate for the candidates, down for the
// chosen ones, the skipped ones through the 2-bit copy of down
static void upfirst_token(Layer& y, const float* x, float* out, int rank, int budget, int ncand, float beta, Times& t,
                          std::vector<float*>& part) {
    static float *u = alloc<float>(N), *z = alloc<float>(rank), *gh = alloc<float>(N), *score = alloc<float>(N),
                 *mean = alloc<float>(N), *gx = alloc<float>(N);
    static std::vector<int> order(N), chosen, skipped;
    const int nt = (int)part.size();
    double t0 = now();
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n += 4) {
        int id[4] = {n, n + 1, n + 2, n + 3};
        second4(y, id, x, u + n);
    }
    double t1 = now();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rank; i += 4) {
        const uint16_t* w = y.P + (size_t)i * H;
        dot4(w, w + H, w + 2 * (size_t)H, w + 3 * (size_t)H, x, H, z + i);
    }
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n += 4) {
        const uint16_t* w = y.Q + (size_t)n * rank;
        dot4(w, w + rank, w + 2 * (size_t)rank, w + 3 * (size_t)rank, z, rank, gh + n);
    }
    const float nodes[3] = {-1.7320508f, 0.f, 1.7320508f}, weights[3] = {1.f / 6, 2.f / 3, 1.f / 6};
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n += 16) {
        __m512 g = _mm512_loadu_ps(gh + n), sd = _mm512_loadu_ps(&y.sg[n]), uu = _mm512_loadu_ps(u + n);
        __m512 m1 = _mm512_setzero_ps(), m2 = m1;
        for (int q = 0; q < 3; q++) {
            __m512 v = silu16(_mm512_fmadd_ps(sd, _mm512_set1_ps(nodes[q]), g));
            __m512 w = _mm512_set1_ps(weights[q]);
            m1 = _mm512_fmadd_ps(w, v, m1);
            m2 = _mm512_fmadd_ps(w, _mm512_mul_ps(v, v), m2);
        }
        __m512 a = _mm512_mul_ps(m1, uu), m = _mm512_loadu_ps(&y.m[n]), dn = _mm512_loadu_ps(&y.dn[n]);
        __m512 var = _mm512_mul_ps(_mm512_fnmadd_ps(m1, m1, m2), _mm512_mul_ps(uu, uu));
        __m512 d = _mm512_sub_ps(a, m);
        __m512 e = _mm512_fmadd_ps(_mm512_set1_ps(beta), _mm512_mul_ps(d, d), _mm512_max_ps(var, _mm512_setzero_ps()));
        _mm512_storeu_ps(mean + n, a);
        _mm512_storeu_ps(score + n, _mm512_mul_ps(e, _mm512_mul_ps(dn, dn)));
    }
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + ncand, order.end(), [&](int a, int b) { return score[a] > score[b]; });
    double t2 = now();
    in_order(order, ncand);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ncand; i += 4) {
        int id[4];
        for (int j = 0; j < 4; j++) id[j] = order[std::min(i + j, ncand - 1)];
        if (i + 8 <= ncand && y.gate) prefetch_rows(y.gate, &order[i + 4], 4, H);
        float v[4];
        gate4(y, id, x, v);
        for (int j = 0; j < 4 && i + j < ncand; j++) gx[id[j]] = v[j];
    }
    for (int i = 0; i < ncand; i++) {
        const int n = order[i];
        const float a = silu(gx[n]) * u[n];
        mean[n] = a;
        score[n] = (a - y.m[n]) * (a - y.m[n]) * y.dn[n] * y.dn[n];
    }
    std::nth_element(order.begin(), order.begin() + budget, order.begin() + ncand,
                     [&](int a, int b) { return score[a] > score[b]; });
    chosen.assign(order.begin(), order.begin() + budget);
    in_order(chosen, budget);
    double t3 = now();
    for (auto& p : part) std::memset(p, 0, H * sizeof(float));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < budget; i += 4) {
        int id[4];
        float a[4];
        for (int j = 0; j < 4; j++) {
            id[j] = chosen[std::min(i + j, budget - 1)];
            a[j] = i + j < budget ? mean[id[j]] - y.m[id[j]] : 0.f;
        }
        float* dst = part[omp_get_thread_num()];
        if (y.down8) {
            for (int j = 0; j < 4; j++) a[j] *= gscale[id[j]];
            axpy4_int8(y.down8 + (size_t)id[0] * H, y.down8 + (size_t)id[1] * H, y.down8 + (size_t)id[2] * H,
                       y.down8 + (size_t)id[3] * H, a, H, dst);
        } else {
            if (i + 8 <= budget) prefetch_rows(y.down, &chosen[i + 4], 4, H);
            axpy4(y.down + (size_t)id[0] * H, y.down + (size_t)id[1] * H, y.down + (size_t)id[2] * H,
                  y.down + (size_t)id[3] * H, a, H, dst);
        }
    }
    double t4 = now();
    skipped.clear();
    for (int n = 0, k = 0; n < N; n++) {
        if (k < budget && chosen[k] == n) k++;
        else skipped.push_back(n);
    }
    const int ns = (int)skipped.size();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < ns; i += 4) {
        int id[4];
        float c[4];
        for (int j = 0; j < 4; j++) {
            id[j] = skipped[std::min(i + j, ns - 1)];
            c[j] = i + j < ns ? (mean[id[j]] - y.m[id[j]]) * gscale[id[j]] : 0.f;
        }
        axpy4_int2(y.down2 + (size_t)id[0] * H / 4, y.down2 + (size_t)id[1] * H / 4, y.down2 + (size_t)id[2] * H / 4,
                   y.down2 + (size_t)id[3] * H / 4, c, H, part[omp_get_thread_num()]);
    }
    for (int i = 0; i < H; i++) {
        float v = 0;
        for (int k = 0; k < nt; k++) v += part[k][i];
        out[i] = v;
    }
    double t5 = now();
    t.up += t1 - t0;
    t.router += t2 - t1;
    t.gate += t3 - t2;
    t.neurons += t4 - t3;
    t.fill += t5 - t4;
}

int main(int argc, char** argv) {
    int rank = 256, layers = 2, tokens = 12, tail = 256, threads = 0;
    double active = 0.6, cascade = 0.1;
    bool dense = false, gatefirst = false, int8gate = false, int8both = false, upfirst = false, int8down = false;
    double beta = 0.1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return std::string(argv[++i]); };
        if (a == "--rank") rank = std::stoi(next());
        else if (a == "--layers") layers = std::stoi(next());
        else if (a == "--tokens") tokens = std::stoi(next());
        else if (a == "--tail") tail = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--active") active = std::stod(next());
        else if (a == "--cascade") cascade = std::stod(next());
        else if (a == "--hidden") H = std::stoi(next());
        else if (a == "--ffn") N = std::stoi(next());
        else if (a == "--dense") dense = true;
        else if (a == "--gatefirst") gatefirst = true;
        else if (a == "--int8gate") int8gate = true;
        else if (a == "--int8both") int8gate = int8both = true;
        else if (a == "--upfirst") upfirst = true;
        else if (a == "--int8down") int8down = true;
        else if (a == "--beta") beta = std::stod(next());
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (threads) omp_set_num_threads(threads);
    if (H % 32 || N % 16 || rank % 32 || tail % 32) { fprintf(stderr, "need H, rank, tail %% 32 == 0 and N %% 16 == 0\n"); return 1; }

    std::vector<Layer> L(layers);
    std::mt19937 gen(5);
    std::uniform_real_distribution<float> ur(0.f, 1.f);
    for (int l = 0; l < layers; l++) {
        Layer& y = L[l];
        if (int8gate) y.gate8 = random8(N, H, 10 * l + 1);
        else y.gate = random16(N, H, 0.012f, 10 * l + 1);
        if (int8both) y.up8 = random8(N, H, 10 * l + 2);
        else y.up = random16(N, H, 0.012f, 10 * l + 2);
        y.down = random16(N, H, 0.012f, 10 * l + 3);
        if (int8down) y.down8 = random8(N, H, 10 * l + 3);
        if (upfirst && !dense) y.down2 = (uint8_t*)random8(N, H / 4, 10 * l + 8);
        if (!dense) {
            y.P = random16(rank, H, 0.012f, 10 * l + 4);
            y.Q = random16(gatefirst ? N : 2 * N, rank, 0.012f, 10 * l + 5);
            y.DtU = random16(tail, N, 0.012f, 10 * l + 6);
            y.U = random16(tail, H, 0.012f, 10 * l + 7);
        }
        for (auto* v : {&y.m, &y.dn, &y.sg, &y.su, &y.rho}) {
            v->resize(N);
            for (auto& e : *v) e = ur(gen);
        }
    }

    const int core = upfirst ? 0 : (int)std::lround(0.13 * N);
    const int budget = dense ? N : std::max(core, (int)std::lround(active * N));
    const int margin = dense ? 0 : (int)std::lround(cascade * N);
    const int ncand = std::min(N, budget + margin);
    const int nt = omp_get_max_threads();

    std::vector<float> scales(N, 0.012f / 40);
    gscale = scales.data();
    float* x = alloc<float>(H);
    float* out = alloc<float>(H);
    float* z = alloc<float>(rank);
    float* est = alloc<float>(2 * N);
    float* score = alloc<float>(N);
    float* mean = alloc<float>(N);
    float* gx = alloc<float>(N);
    float* ux = alloc<float>(N);
    float* coef = alloc<float>(N);
    float* tc = alloc<float>(tail + 16);
    std::vector<float*> part(nt);
    for (auto& p : part) p = alloc<float>(std::max(H, tail));
    std::vector<int> order(N), chosen;
    std::normal_distribution<float> nd(0.f, 1.f);

    double t_router = 0, t_gate = 0, t_neurons = 0, t_tail = 0, sink = 0;
    int calls = 0;
    if (upfirst && !dense) {
        Times t;
        for (int tok = -1; tok < tokens; tok++)
            for (int l = 0; l < layers; l++) {
                for (int i = 0; i < H; i++) x[i] = nd(gen);
                if (tok == 0 && l == 0) t = Times();
                upfirst_token(L[l], x, out, rank, budget, ncand, (float)beta, t, part);
                sink += out[0];
            }
        const double k = 1e3 / (tokens * layers);
        printf("{\"mode\": \"upfirst\", \"int8gate\": %s, \"int8both\": %s, \"int8down\": %s, \"rank\": %d, "
               "\"active\": %.3f, \"cascade\": %.2f, \"threads\": %d, \"up_ms\": %.3f, \"router_ms\": %.3f, "
               "\"gate_ms\": %.3f, \"neurons_ms\": %.3f, \"fill_ms\": %.3f, \"layer_ms\": %.3f, \"sink\": %d}\n",
               int8gate ? "true" : "false", int8both ? "true" : "false", int8down ? "true" : "false", rank,
               (double)budget / N, cascade, nt, k * t.up, k * t.router, k * t.gate, k * t.neurons, k * t.fill,
               k * (t.up + t.router + t.gate + t.neurons + t.fill), (int)std::isnan(sink));
        return 0;
    }
    for (int tok = -1; tok < tokens; tok++) {
        for (int l = 0; l < layers; l++) {
            Layer& y = L[l];
            for (int i = 0; i < H; i++) x[i] = nd(gen);
            double t0 = now();
            std::iota(order.begin(), order.end(), 0);
            double t_gate_all = 0;
            if (gatefirst && !dense) {                                    // exact gate for every neuron
                double a = now();
#pragma omp parallel for schedule(static)
                for (int n = 0; n < N; n += 4) {
                    int id[4] = {n, n + 1, n + 2, n + 3};
                    gate4(y, id, x, gx + n);
                }
                t_gate_all = now() - a;
#pragma omp parallel for schedule(static)
                for (int i = 0; i < rank; i += 4) {
                    const uint16_t* w = y.P + (size_t)i * H;
                    dot4(w, w + H, w + 2 * (size_t)H, w + 3 * (size_t)H, x, H, z + i);
                }
#pragma omp parallel for schedule(static)
                for (int n = 0; n < N; n += 4) {
                    const uint16_t* w = y.Q + (size_t)n * rank;
                    dot4(w, w + rank, w + 2 * (size_t)rank, w + 3 * (size_t)rank, z, rank, est + n);
                }
                // E[(silu(g) u' - m)^2] with u' ~ N(u, su^2)
#pragma omp parallel for schedule(static)
                for (int n = 0; n < N; n += 16) {
                    __m512 sg = silu16(_mm512_loadu_ps(gx + n)), u = _mm512_loadu_ps(est + n);
                    __m512 su = _mm512_loadu_ps(&y.su[n]), m = _mm512_loadu_ps(&y.m[n]), dn = _mm512_loadu_ps(&y.dn[n]);
                    __m512 mn = _mm512_mul_ps(sg, u);
                    __m512 e = _mm512_mul_ps(_mm512_mul_ps(sg, sg), _mm512_fmadd_ps(u, u, _mm512_mul_ps(su, su)));
                    e = _mm512_fmadd_ps(m, _mm512_sub_ps(m, _mm512_add_ps(mn, mn)), e);
                    _mm512_storeu_ps(mean + n, mn);
                    _mm512_storeu_ps(score + n, _mm512_mul_ps(_mm512_max_ps(e, _mm512_setzero_ps()), _mm512_mul_ps(dn, dn)));
                }
                for (int n = 0; n < core; n++) score[n] = 1e30f;
                std::nth_element(order.begin(), order.begin() + ncand, order.end(),
                                 [&](int a, int b) { return score[a] > score[b]; });
            } else if (!dense) {
#pragma omp parallel for schedule(static)
                for (int i = 0; i < rank; i += 4) {
                    const uint16_t* w = y.P + (size_t)i * H;
                    dot4(w, w + H, w + 2 * (size_t)H, w + 3 * (size_t)H, x, H, z + i);
                }
#pragma omp parallel for schedule(static)
                for (int n = 0; n < 2 * N; n += 4) {
                    const uint16_t* w = y.Q + (size_t)n * rank;
                    dot4(w, w + rank, w + 2 * (size_t)rank, w + 3 * (size_t)rank, z, rank, est + n);
                }
                // Bayes score: E[(silu(g') u' - m)^2] and the posterior mean, 3-point Gauss-Hermite
                const float nodes[3] = {-1.7320508f, 0.f, 1.7320508f}, weights[3] = {1.f / 6, 2.f / 3, 1.f / 6};
#pragma omp parallel for schedule(static)
                for (int n = 0; n < N; n += 16) {
                    __m512 g = _mm512_loadu_ps(est + n), u = _mm512_loadu_ps(est + N + n);
                    __m512 sg = _mm512_loadu_ps(&y.sg[n]), su = _mm512_loadu_ps(&y.su[n]), rho = _mm512_loadu_ps(&y.rho[n]);
                    __m512 m = _mm512_loadu_ps(&y.m[n]), dn = _mm512_loadu_ps(&y.dn[n]);
                    __m512 rsu = _mm512_mul_ps(rho, su);
                    __m512 cond = _mm512_mul_ps(_mm512_mul_ps(su, su),
                                                _mm512_sub_ps(_mm512_set1_ps(1.f), _mm512_mul_ps(rho, rho)));
                    __m512 e1 = _mm512_setzero_ps(), e2 = e1;
                    for (int q = 0; q < 3; q++) {
                        __m512 node = _mm512_set1_ps(nodes[q]), w = _mm512_set1_ps(weights[q]);
                        __m512 s = silu16(_mm512_fmadd_ps(sg, node, g));
                        __m512 mu = _mm512_fmadd_ps(rsu, node, u);
                        e1 = _mm512_fmadd_ps(w, _mm512_mul_ps(s, mu), e1);
                        e2 = _mm512_fmadd_ps(w, _mm512_mul_ps(_mm512_mul_ps(s, s), _mm512_fmadd_ps(mu, mu, cond)), e2);
                    }
                    __m512 e = _mm512_fmadd_ps(m, _mm512_sub_ps(m, _mm512_add_ps(e1, e1)), e2);
                    _mm512_storeu_ps(mean + n, e1);
                    _mm512_storeu_ps(score + n, _mm512_mul_ps(_mm512_max_ps(e, _mm512_setzero_ps()), _mm512_mul_ps(dn, dn)));
                }
                for (int n = 0; n < core; n++) score[n] = 1e30f;          // the always-on core
                std::nth_element(order.begin(), order.begin() + ncand, order.end(),
                                 [&](int a, int b) { return score[a] > score[b]; });
            }
            double t1 = now();
            if (margin && gatefirst) {                        // the other projection, exactly, for the candidates
                in_order(order, ncand);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < ncand; i += 4) {
                    int id[4];
                    for (int j = 0; j < 4; j++) id[j] = order[std::min(i + j, ncand - 1)];
                    if (i + 8 <= ncand && y.up) prefetch_rows(y.up, &order[i + 4], 4, H);
                    float v[4];
                    second4(y, id, x, v);
                    for (int j = 0; j < 4 && i + j < ncand; j++) ux[id[j]] = v[j];
                }
                for (int i = 0; i < ncand; i++) {
                    const int n = order[i];
                    const float a = silu(gx[n]) * ux[n];
                    mean[n] = a;
                    score[n] = n < core ? 1e30f : (a - y.m[n]) * (a - y.m[n]) * y.dn[n] * y.dn[n];
                }
                std::nth_element(order.begin(), order.begin() + budget, order.begin() + ncand,
                                 [&](int a, int b) { return score[a] > score[b]; });
            } else if (margin) {                                          // exact gate for the candidates
                in_order(order, ncand);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < ncand; i += 4) {
                    int id[4];
                    for (int j = 0; j < 4; j++) id[j] = order[std::min(i + j, ncand - 1)];
                    if (i + 8 <= ncand) prefetch_rows(y.gate, &order[i + 4], 4, H);
                    float v[4];
                    gate4(y, id, x, v);
                    for (int j = 0; j < 4 && i + j < ncand; j++) gx[id[j]] = v[j];
                }
                for (int i = 0; i < ncand; i++) {                         // second look: u still uncertain
                    const int n = order[i];
                    const float t = std::clamp((gx[n] - est[n]) / std::max(y.sg[n], 1e-6f), -4.f, 4.f);
                    const float mu = est[N + n] + y.rho[n] * y.su[n] * t;
                    const float cond = y.su[n] * y.su[n] * (1 - y.rho[n] * y.rho[n]);
                    const float s = silu(gx[n]);
                    mean[n] = s * mu;
                    score[n] = n < core ? 1e30f : std::max(0.f, s * s * (mu * mu + cond) - 2 * y.m[n] * s * mu + y.m[n] * y.m[n]) * y.dn[n] * y.dn[n];
                }
                std::nth_element(order.begin(), order.begin() + budget, order.begin() + ncand,
                                 [&](int a, int b) { return score[a] > score[b]; });
            }
            chosen.assign(order.begin(), order.begin() + budget);
            in_order(chosen, budget);
            double t2 = now();
            for (auto& p : part) std::memset(p, 0, H * sizeof(float));
#pragma omp parallel for schedule(static)
            for (int i = 0; i < budget; i += 4) {
                int id[4];
                for (int j = 0; j < 4; j++) id[j] = chosen[std::min(i + j, budget - 1)];
                float g[4], u[4], a[4];
                const bool have_both = gatefirst && margin && !dense;       // both pre-activations are known
                if (i + 8 <= budget) {
                    if (!have_both && y.up) prefetch_rows(y.up, &chosen[i + 4], 4, H);
                    if (!y.down8) prefetch_rows(y.down, &chosen[i + 4], 4, H);
                }
                if (margin || (gatefirst && !dense)) {
                    for (int j = 0; j < 4; j++) g[j] = gx[id[j]];
                } else {
                    gate4(y, id, x, g);
                }
                if (have_both) {
                    for (int j = 0; j < 4; j++) u[j] = ux[id[j]];
                } else {
                    second4(y, id, x, u);
                }
                for (int j = 0; j < 4; j++) a[j] = i + j < budget ? silu(g[j]) * u[j] : 0.f;
                if (y.down8) {
                    for (int j = 0; j < 4; j++) a[j] *= gscale[id[j]];
                    axpy4_int8(y.down8 + (size_t)id[0] * H, y.down8 + (size_t)id[1] * H, y.down8 + (size_t)id[2] * H,
                               y.down8 + (size_t)id[3] * H, a, H, part[omp_get_thread_num()]);
                } else {
                    axpy4(y.down + (size_t)id[0] * H, y.down + (size_t)id[1] * H, y.down + (size_t)id[2] * H,
                          y.down + (size_t)id[3] * H, a, H, part[omp_get_thread_num()]);
                }
            }
            for (int i = 0; i < H; i++) {
                float v = 0;
                for (int t = 0; t < nt; t++) v += part[t][i];
                out[i] = v;
            }
            double t3 = now();
            if (!dense && tail) {                                         // skipped neurons through a rank-`tail` map
                for (int n = 0; n < N; n++) coef[n] = mean[n] - y.m[n];
                for (int n : chosen) coef[n] = 0.f;
#pragma omp parallel for schedule(static)
                for (int k = 0; k < tail; k += 4) {
                    const uint16_t* w = y.DtU + (size_t)k * N;
                    dot4(w, w + N, w + 2 * (size_t)N, w + 3 * (size_t)N, coef, N, tc + k);
                }
                for (int k = 0; k < tail; k += 4) {
                    const uint16_t* w = y.U + (size_t)k * H;
                    axpy4(w, w + H, w + 2 * (size_t)H, w + 3 * (size_t)H, tc + k, H, out);
                }
            }
            double t4 = now();
            sink += out[0];
            if (tok >= 0) {
                t_router += t1 - t0 - t_gate_all;
                t_gate += t2 - t1 + t_gate_all;
                t_neurons += t3 - t2;
                t_tail += t4 - t3;
                calls++;
            }
        }
    }
    const double total = (t_router + t_gate + t_neurons + t_tail) / calls;
    printf("{\"gatefirst\": %s, \"int8gate\": %s, \"int8both\": %s, \"int8down\": %s, ", gatefirst ? "true" : "false",
           int8gate ? "true" : "false", int8both ? "true" : "false", int8down ? "true" : "false");
    printf("\"mode\": \"%s\", \"rank\": %d, \"active\": %.3f, \"cascade\": %.2f, \"tail\": %d, \"threads\": %d, "
           "\"router_ms\": %.3f, \"gate_ms\": %.3f, \"neurons_ms\": %.3f, \"tail_ms\": %.3f, \"layer_ms\": %.3f, \"sink\": %d}\n",
           dense ? "dense" : "sparse", dense ? 0 : rank, (double)budget / N, dense ? 0.0 : cascade, dense ? 0 : tail, nt,
           1e3 * t_router / calls, 1e3 * t_gate / calls, 1e3 * t_neurons / calls, 1e3 * t_tail / calls, 1e3 * total,
           (int)std::isnan(sink));
    return 0;
}
