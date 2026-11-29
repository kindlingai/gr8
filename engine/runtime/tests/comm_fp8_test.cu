// Unit test for cross-rank prefill AG wire compression (engine/runtime/comm_fp8.cuh):
//   1. Block-128 FP8 E4M3 round-trip accuracy across realistic hidden vectors (including heavy-tailed outliers & all-zero row).
//   2. Owner-local vs peer-unpacked FP16 bit-exact identity (both normal rows and all edge cases), proving every TP rank
//      holds bit-identical P.x2 / P.x rows with zero router split or KV cache divergence.
//   3. Edge-case safety: zeros, tiny subnormals (< 448 * 1e-35), small normals (1e-30), large finite (up to 3e38),
//      NaN, +Inf, -Inf (proving non-finite values propagate as NaN across the block while neighboring blocks stay finite).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <cuda_runtime.h>
#include "../comm_fp8.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(2); } } while (0)

static uint64_t rng_state = 0x123456789abcdef0ull;
static float rand_u01()
{
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (float)((x * 2685821657736338717ull) >> 40) * (1.f / 16777216.f);
}
static float rand_norm()
{
    float u1 = fmaxf(rand_u01(), 1e-7f), u2 = rand_u01();
    return sqrtf(-2.f * logf(u1)) * cosf(6.28318530718f * u2);
}

// Grid M, block HID/8 (768 = 24 warps for GLM-5.3):
// Owner quantizes to wire AND packs register-dequantized FP16 to owner_h16;
// Peer loads wire via load_fp8_row_blk, outputs FP32 to peer_f32 and packs FP16 to peer_h16.
__global__ void k_owner_peer_roundtrip(const float* src, char* wire, float* peer_f32,
                                       uint16_t* owner_h16, uint16_t* peer_h16, int M)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int col0 = threadIdx.x * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = src[(size_t)row * g6comm::HID + col0 + k];
    char* wrow = wire + (size_t)row * g6comm::FP8_ROW;
    float owner_dq[8];
    g6comm::store_fp8_row_blk(v, wrow, col0, owner_dq);
    *reinterpret_cast<uint4*>(owner_h16 + (size_t)row * g6comm::HID + col0) = g6comm::pack_fp16x8(owner_dq);
    __syncthreads();
    float peer_dq[8];
    g6comm::load_fp8_row_blk(wrow, col0, peer_dq);
    *reinterpret_cast<uint4*>(peer_h16 + (size_t)row * g6comm::HID + col0) = g6comm::pack_fp16x8(peer_dq);
    #pragma unroll
    for (int k = 0; k < 8; ++k) peer_f32[(size_t)row * g6comm::HID + col0 + k] = peer_dq[k];
}

struct Metrics { double rel_l2, cos_sim, max_abs; int non_finite; };
static Metrics compare(const std::vector<float>& ref, const std::vector<float>& got)
{
    double dot = 0, nref = 0, ngot = 0, diff2 = 0, mx = 0;
    int nf = 0;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        if (!std::isfinite(got[i])) { ++nf; continue; }
        const double a = ref[i], b = got[i], d = a - b;
        dot += a * b; nref += a * a; ngot += b * b; diff2 += d * d;
        if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    Metrics m{};
    m.rel_l2 = (nref > 0) ? std::sqrt(diff2 / nref) : std::sqrt(diff2);
    m.cos_sim = (nref > 0 && ngot > 0) ? (dot / std::sqrt(nref * ngot)) : 1.0;
    m.max_abs = mx;
    m.non_finite = nf;
    return m;
}

static int count_bit_mismatches(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b)
{
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++bad;
    return bad;
}

static int test_roundtrip_and_parity()
{
    const int M = 17, H = g6comm::HID;   // non-power-of-two M
    std::vector<float> h_src((size_t)M * H), h_dst((size_t)M * H);
    std::vector<uint16_t> h_own((size_t)M * H), h_peer((size_t)M * H);
    for (int r = 0; r < M; ++r)
    {
        const float row_scale = (r % 4 == 0) ? 0.05f : ((r % 4 == 1) ? 1.5f : ((r % 4 == 2) ? 25.f : 0.0f));
        for (int c = 0; c < H; ++c)
        {
            float v = row_scale * rand_norm();
            if (row_scale > 0.f && (c % 257 == 13)) v *= 12.f;   // heavy-tailed channel outlier
            h_src[(size_t)r * H + c] = v;
        }
    }
    float *d_src = nullptr, *d_dst = nullptr;
    uint16_t *d_own = nullptr, *d_peer = nullptr;
    char* d_wire = nullptr;
    CK(cudaMalloc(&d_src, h_src.size() * sizeof(float)));
    CK(cudaMalloc(&d_dst, h_dst.size() * sizeof(float)));
    CK(cudaMalloc(&d_own, h_own.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_peer, h_peer.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_wire, (size_t)M * g6comm::FP8_ROW));
    CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));

    k_owner_peer_roundtrip<<<M, H / 8>>>(d_src, d_wire, d_dst, d_own, d_peer, M);
    CK(cudaGetLastError());
    CK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_own.data(), d_own, h_own.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_peer.data(), d_peer, h_peer.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_src)); CK(cudaFree(d_dst)); CK(cudaFree(d_own)); CK(cudaFree(d_peer)); CK(cudaFree(d_wire));

    int fails = 0;
    Metrics m1 = compare(h_src, h_dst);
    int zero_bad = 0;
    for (int c = 0; c < H; ++c) if (h_dst[(size_t)3 * H + c] != 0.f) ++zero_bad;
    const int bit_diff = count_bit_mismatches(h_own, h_peer);
    printf("[E4M3 blk128] rel_l2=%.5f cos=%.6f max_abs=%.4f nf=%d zero_bad=%d owner_peer_bit_diff=%d\n",
           m1.rel_l2, m1.cos_sim, m1.max_abs, m1.non_finite, zero_bad, bit_diff);
    if (m1.non_finite != 0 || zero_bad != 0 || bit_diff != 0 || m1.rel_l2 > 0.045 || m1.cos_sim < 0.9988) ++fails;
    return fails;
}

static int test_edge_cases()
{
    const int H = g6comm::HID;
    const int B = g6comm::BLK;
    std::vector<float> h_src(H, 0.f), h_dst(H, 0.f);
    std::vector<uint16_t> h_own(H, 0), h_peer(H, 0);
    // Block 0: all zeros
    // Block 1: tiny subnormals (< 448 * 1e-35) — must flush cleanly to 0, never Inf/NaN
    for (int i = 0; i < B; ++i) h_src[1 * B + i] = (i & 1) ? -1e-38f : 1e-36f;
    // Block 2: small normal above threshold (1e-30)
    for (int i = 0; i < B; ++i) h_src[2 * B + i] = ((i & 1) ? -1.f : 1.f) * (1e-30f * (1.f + (float)(i % 7)));
    // Block 3: large finite values up to 3e38
    for (int i = 0; i < B; ++i) h_src[3 * B + i] = (i == 0) ? 3.0e38f : ((i == 1) ? -1.5e38f : 6.0e4f * ((i & 1) ? -1.f : 1.f));
    // Block 4: single qNaN at lane offset 5
    for (int i = 0; i < B; ++i) h_src[4 * B + i] = 1.25f;
    h_src[4 * B + 5] = std::numeric_limits<float>::quiet_NaN();
    // Block 5: single +Inf at last element of block
    for (int i = 0; i < B; ++i) h_src[5 * B + i] = -2.5f;
    h_src[5 * B + B - 1] = std::numeric_limits<float>::infinity();
    // Block 6: single -Inf at first element of block
    for (int i = 0; i < B; ++i) h_src[6 * B + i] = 0.75f;
    h_src[6 * B + 0] = -std::numeric_limits<float>::infinity();
    // Block 7: healthy finite neighbor right after corrupted blocks
    for (int i = 0; i < B; ++i) h_src[7 * B + i] = 2.0f * std::sin((float)i * 0.37f);

    float *d_src = nullptr, *d_dst = nullptr;
    uint16_t *d_own = nullptr, *d_peer = nullptr;
    char* d_wire = nullptr;
    CK(cudaMalloc(&d_src, H * sizeof(float)));
    CK(cudaMalloc(&d_dst, H * sizeof(float)));
    CK(cudaMalloc(&d_own, H * sizeof(uint16_t)));
    CK(cudaMalloc(&d_peer, H * sizeof(uint16_t)));
    CK(cudaMalloc(&d_wire, g6comm::FP8_ROW));
    CK(cudaMemcpy(d_src, h_src.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    k_owner_peer_roundtrip<<<1, H / 8>>>(d_src, d_wire, d_dst, d_own, d_peer, 1);
    CK(cudaGetLastError());
    CK(cudaMemcpy(h_dst.data(), d_dst, H * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_own.data(), d_own, H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_peer.data(), d_peer, H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_src)); CK(cudaFree(d_dst)); CK(cudaFree(d_own)); CK(cudaFree(d_peer)); CK(cudaFree(d_wire));

    int fails = 0;
    // Owner-local == peer-unpacked bit-exact across ALL edge blocks (including zero, subnormal, large, NaN, +-Inf)
    const int bit_diff = count_bit_mismatches(h_own, h_peer);
    if (bit_diff != 0)
    {
        fprintf(stderr, "FAIL edge owner_peer_bit_diff=%d\n", bit_diff);
        ++fails;
    }
    // Block 0 & 1: exact 0.0f, finite
    for (int blk : {0, 1})
        for (int i = 0; i < B; ++i)
            if (!std::isfinite(h_dst[blk * B + i]) || h_dst[blk * B + i] != 0.f) { ++fails; break; }
    // Block 2: finite and close
    {
        double e2 = 0, r2 = 0;
        for (int i = 0; i < B; ++i)
        {
            float g = h_dst[2 * B + i], r = h_src[2 * B + i];
            if (!std::isfinite(g)) { ++fails; break; }
            e2 += (double)(g - r) * (g - r);
            r2 += (double)r * r;
        }
        if (std::sqrt(e2 / r2) > 0.05) ++fails;
    }
    // Block 3: all finite, peaks within 8%
    for (int i = 0; i < B; ++i) if (!std::isfinite(h_dst[3 * B + i])) { ++fails; break; }
    if (std::fabs(h_dst[3 * B + 0] - 3.0e38f) / 3.0e38f > 0.08f) ++fails;
    if (std::fabs(h_dst[3 * B + 1] + 1.5e38f) / 1.5e38f > 0.08f) ++fails;
    // Blocks 4, 5, 6: EVERY element must be NaN (zero silent swallowing!)
    for (int blk : {4, 5, 6})
    {
        int not_nan = 0;
        for (int i = 0; i < B; ++i) if (!std::isnan(h_dst[blk * B + i])) ++not_nan;
        if (not_nan != 0)
        {
            fprintf(stderr, "FAIL edge blk%d: %d/%d elements not NaN\n", blk, not_nan, B);
            ++fails;
        }
    }
    // Block 7: healthy neighbor unaffected
    {
        double e2 = 0, r2 = 0;
        for (int i = 0; i < B; ++i)
        {
            float g = h_dst[7 * B + i], r = h_src[7 * B + i];
            if (!std::isfinite(g)) { ++fails; break; }
            e2 += (double)(g - r) * (g - r);
            r2 += (double)r * r;
        }
        if (std::sqrt(e2 / r2) > 0.05) ++fails;
    }
    printf("[edge E4M3 blk128] owner_peer_bit_diff=%d %s\n", bit_diff, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main()
{
    int fails = 0;
    if (g6comm::FP8_ROW != g6comm::HID + (g6comm::HID / g6comm::BLK) * 4)
    {
        fprintf(stderr, "FAIL FP8_ROW mismatch\n");
        return 1;
    }
    fails += test_roundtrip_and_parity();
    fails += test_edge_cases();
    if (fails == 0) printf("comm_fp8_test: PASS\n");
    else fprintf(stderr, "comm_fp8_test: FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
