#pragma once
// Block-128 FP8 E4M3 cross-rank prefill all-gather compression (GLM-5.3, GR8_COMM_FP8=1).
// Inspiration credit: Arlo Gilbert.
//
// Wire layout (exact multiple of 16 bytes):
//   FP8_ROW: [0..HID-1] HID B E4M3 (NBLK blocks x 128) | [HID..FP8_ROW-1] NBLK*4 B (FP32 scale = amax / 448)
//   For GLM-5.3 (HID=6144, NBLK=48): 6,336 B/row vs 12,288 B/row FP16 (48.4% AG wire reduction).
//   RS partials stay exact BF16 and keep GR8_PF_RSDIRECT=1 zero-copy.
//
// Thread mapping (8 consecutive columns per thread, zero shared memory, zero CTA barriers):
//   16 consecutive threads (one half-warp) own one 128-col block (NBLK even -> warp-uniform).
//   store_fp8_row_blk also returns the register-dequantized FP32 values via the identical unpack_fp8_u2
//   path used by peer ranks in load_fp8_row_blk, so owner and peer ranks store bit-identical FP16 rows.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "../model_geom.h"

namespace g6comm {

constexpr int HID = geom::HID;
constexpr int BLK = 128;
constexpr int NBLK = HID / BLK;                  // 48 for GLM-5.3 (6144)
constexpr int FP8_ROW = HID + NBLK * 4;          // 6,336 B for GLM-5.3 (exact multiple of 16)
static_assert(HID % BLK == 0, "HID must be a multiple of BLK (128)");
static_assert(NBLK % 2 == 0, "NBLK must be even for warp-uniform half-warp shfl_sync");
static_assert(FP8_ROW % 16 == 0, "FP8_ROW must be 16-byte aligned");
static_assert(FP8_ROW <= HID * 2, "compressed wire row must fit inside raw 16-bit slot");

__device__ __forceinline__ uint32_t f2_e4m3x2(float a, float b)
{
    uint32_t r;
    asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t; }" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t f4_e4m3x4(float a, float b, float c, float d)
{
    return f2_e4m3x2(a, b) | (f2_e4m3x2(c, d) << 16);
}

__device__ __forceinline__ uint32_t pack_fp16x2(float a, float b)
{
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint4 pack_fp16x8(const float (&v)[8])
{
    return make_uint4(
        pack_fp16x2(v[0], v[1]),
        pack_fp16x2(v[2], v[3]),
        pack_fp16x2(v[4], v[5]),
        pack_fp16x2(v[6], v[7]));
}

// Shared dequantize path used by both owner local writeback (from registers) and peer unpack (from wire).
__device__ __forceinline__ void unpack_fp8_u2(uint2 raw, float sc, float (&out)[8])
{
    const __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw.x & 0xffffu), __NV_E4M3));
    const __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw.x >> 16), __NV_E4M3));
    const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw.y & 0xffffu), __NV_E4M3));
    const __half2 h3 = __half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(raw.y >> 16), __NV_E4M3));
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
    out[0] = __fmul_rn(f0.x, sc); out[1] = __fmul_rn(f0.y, sc);
    out[2] = __fmul_rn(f1.x, sc); out[3] = __fmul_rn(f1.y, sc);
    out[4] = __fmul_rn(f2.x, sc); out[5] = __fmul_rn(f2.y, sc);
    out[6] = __fmul_rn(f3.x, sc); out[7] = __fmul_rn(f3.y, sc);
}

// Half-warp collective (16 consecutive threads, col0 = blk*128 + (lane&15)*8):
// quantize 8 FP32 values -> E4M3 uint2 + per-128-col FP32 scale into one FP8_ROW wire row,
// and reconstruct the exact dequantized FP32 values into `out` from registers so owner and peers match bit-for-bit.
// Non-finite inputs (NaN/+-Inf) write qNaN to the block scale so faults propagate rather than silently zeroing;
// tiny finite subnormals (< 448 * 1e-35) flush cleanly to scale = 0 without overflowing inv = 448 / am.
__device__ __forceinline__ void store_fp8_row_blk(const float (&v)[8], char* row_dst, int col0, float (&out)[8])
{
    float am = 0.f;
    unsigned bad = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        const float a = fabsf(v[k]);
        bad |= (unsigned)(!isfinite(a));
        am = fmaxf(am, a);
    }
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1)
    {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o, 16));
        bad |= __shfl_xor_sync(0xffffffffu, bad, o, 16);
    }
    float sc;
    uint2 q;
    if (bad != 0u)
    {
        sc = __int_as_float(0x7fc00000);
        q = make_uint2(0u, 0u);
    }
    else if (am >= 448.f * 1e-35f)
    {
        sc = am * (1.f / 448.f);
        const float inv = 448.f / am;
        q = make_uint2(
            f4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv),
            f4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
    }
    else
    {
        sc = 0.f;
        q = make_uint2(0u, 0u);
    }
    *reinterpret_cast<uint2*>(row_dst + col0) = q;
    if ((threadIdx.x & 15) == 0)
        reinterpret_cast<float*>(row_dst + HID)[col0 >> 7] = sc;
    sc = __shfl_sync(0xffffffffu, sc, threadIdx.x & 16);
    unpack_fp8_u2(q, sc, out);
}

// Half-warp collective: load 8 E4M3 values + shared per-128-col FP32 scale from pinned wire row via __ldcv.
__device__ __forceinline__ void load_fp8_row_blk(const char* row_src, int col0, float (&out)[8])
{
    const int hw_lead = threadIdx.x & 16;   // 0 or 16 within the warp
    float sc = 0.f;
    if ((threadIdx.x & 15) == 0)
        sc = __ldcv(reinterpret_cast<const float*>(row_src + HID) + (col0 >> 7));
    sc = __shfl_sync(0xffffffffu, sc, hw_lead);
    const uint2 raw = __ldcv(reinterpret_cast<const uint2*>(row_src + col0));
    unpack_fp8_u2(raw, sc, out);
}

} // namespace g6comm
