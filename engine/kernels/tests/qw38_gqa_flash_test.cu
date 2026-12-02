// Parity & latency test for k_qw38_gqa_flash_tiled (cp.async double-buffered + tile-level softmax)
// + k_qw38_gqa_split_reduce + gqa_split_count (NS=24 at M<=2, NS=12 at M>2).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "attn/qw38_attn.cuh"

static uint32_t rng_state = 0x12345678u;
static float randf() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return (static_cast<float>(rng_state >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

static void cpu_ref(
    const std::vector<__nv_bfloat16>& q,
    const std::vector<__nv_bfloat16>& gate,
    const std::vector<__nv_bfloat16>& kv_pages,
    const std::vector<int>& row_slot,
    const std::vector<int>& row_pos,
    const std::vector<int>& sel_blocks,
    const std::vector<int>& sel_counts,
    bool use_qsa,
    int M, int nh_q, int nh_kv, int max_pages,
    std::vector<float>& out_ref) {
    const size_t page_stride = static_cast<size_t>(2) * geom::KV_PAGE * nh_kv * 256;
    const size_t plane_stride = static_cast<size_t>(geom::KV_PAGE) * nh_kv * 256;
    constexpr float scale = 0.0625f;
    out_ref.assign(static_cast<size_t>(M) * nh_q * 256, 0.0f);

    for (int m = 0; m < M; ++m) {
        const int slot = row_slot[m];
        const int pos = row_pos[m];
        const int nsel = use_qsa ? sel_counts[m] : -1;
        const int n_blk_tok = (nsel >= 0) ? (nsel * geom::IDX_COMPRESS) : 0;
        const int tail_start = ((pos + 1) / geom::IDX_COMPRESS) * geom::IDX_COMPRESS;
        const int total_tok = (nsel < 0) ? (pos + 1) : (n_blk_tok + (pos + 1 - tail_start));
        const int* sb = (nsel >= 0) ? (&sel_blocks[static_cast<size_t>(m) * geom::IDX_TOP_BLOCKS]) : nullptr;

        for (int lq = 0; lq < nh_q; ++lq) {
            const int lkv = lq / geom::GQA;
            const size_t qh = static_cast<size_t>(m) * nh_q + lq;
            std::vector<float> scores(total_tok, 0.0f);
            float m_max = -1e30f;
            for (int k = 0; k < total_tok; ++k) {
                int kv_pos;
                if (nsel < 0) kv_pos = k;
                else if (k < n_blk_tok) kv_pos = sb[k >> 2] * geom::IDX_COMPRESS + (k & 3);
                else kv_pos = tail_start + (k - n_blk_tok);
                const int page = kv_pos / geom::KV_PAGE;
                const int off = kv_pos % geom::KV_PAGE;
                const size_t base = static_cast<size_t>(slot) * max_pages * page_stride
                                  + static_cast<size_t>(page) * page_stride
                                  + (static_cast<size_t>(off) * nh_kv + lkv) * 256;
                float dot = 0.0f;
                for (int d = 0; d < 256; ++d) {
                    dot += __bfloat162float(q[qh * 256 + d]) * __bfloat162float(kv_pages[base + d]);
                }
                scores[k] = dot * scale;
                if (scores[k] > m_max) m_max = scores[k];
            }
            float l_sum = 0.0f;
            std::vector<float> acc(256, 0.0f);
            for (int k = 0; k < total_tok; ++k) {
                const float p = std::exp(scores[k] - m_max);
                l_sum += p;
                int kv_pos;
                if (nsel < 0) kv_pos = k;
                else if (k < n_blk_tok) kv_pos = sb[k >> 2] * geom::IDX_COMPRESS + (k & 3);
                else kv_pos = tail_start + (k - n_blk_tok);
                const int page = kv_pos / geom::KV_PAGE;
                const int off = kv_pos % geom::KV_PAGE;
                const size_t base = static_cast<size_t>(slot) * max_pages * page_stride
                                  + static_cast<size_t>(page) * page_stride
                                  + plane_stride
                                  + (static_cast<size_t>(off) * nh_kv + lkv) * 256;
                for (int d = 0; d < 256; ++d) {
                    acc[d] += p * __bfloat162float(kv_pages[base + d]);
                }
            }
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            for (int d = 0; d < 256; ++d) {
                const float o = __bfloat162float(__float2bfloat16(acc[d] * inv_l));
                const float g = __bfloat162float(gate[qh * 256 + d]);
                const float sg = 1.0f / (1.0f + std::exp(-g));
                out_ref[qh * 256 + d] = __bfloat162float(__float2bfloat16(o * sg));
            }
        }
    }
}

struct Case {
    const char* name;
    int M;
    int nh_kv;
    int pos;
    bool use_qsa;
    int ns_override; // 0 = use gqa_split_count
};

static bool validate_outputs(const std::vector<__nv_bfloat16>& got_vec,
                             const std::vector<float>& ref_vec,
                             float tol,
                             float& out_max_err,
                             size_t& out_bad_idx,
                             const char*& out_reason) {
    out_max_err = 0.0f;
    out_bad_idx = 0;
    out_reason = nullptr;
    if (got_vec.size() != ref_vec.size()) {
        out_reason = "size_mismatch";
        return false;
    }
    for (size_t i = 0; i < got_vec.size(); ++i) {
        const float got = __bfloat162float(got_vec[i]);
        const float ref = ref_vec[i];
        const float err = std::fabs(got - ref);
        if (!std::isfinite(got) || !std::isfinite(ref) || !std::isfinite(err)) {
            out_bad_idx = i;
            out_reason = "non_finite";
            return false;
        }
        if (err > out_max_err) out_max_err = err;
        if (err > tol) {
            out_bad_idx = i;
            out_reason = "tol_exceeded";
            return false;
        }
    }
    return true;
}

int main() {
    // Negative control: ensure non-finite (NaN) outputs are strictly rejected.
    {
        std::vector<__nv_bfloat16> nan_got(4, __float2bfloat16(0.0f));
        std::vector<float> nan_ref(4, 0.0f);
        nan_got[2] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
        float max_err = 0.0f;
        size_t bad_idx = 0;
        const char* reason = nullptr;
        if (validate_outputs(nan_got, nan_ref, 1e-2f, max_err, bad_idx, reason) || bad_idx != 2) {
            fprintf(stderr, "FAIL nan_negative_control: validator failed to reject NaN at idx=2\n");
            return 1;
        }
        printf("PASS %-20s (rejected %s at idx=%zu)\n", "nan_negative_control", reason, bad_idx);
    }
    const std::vector<Case> cases = {
        {"dense_pos7_ns1",     1, 2, 7,    false, 1},
        {"dense_pos15_ns1",    1, 2, 15,   false, 1},
        {"dense_pos16_ns24",   1, 2, 16,   false, 0},
        {"dense_pos17_ns24",   1, 2, 17,   false, 0},
        {"dense_pos63_tp2",    1, 1, 63,   false, 0},
        {"dense_pos511_m2",    2, 2, 511,  false, 0},
        {"dense_pos511_m4",    4, 2, 511,  false, 0},
        {"qsa_pos4095_tp1_m1", 1, 2, 4095, true,  0},
        {"qsa_pos4095_tp2_m1", 1, 1, 4095, true,  0},
        {"qsa_pos4095_tp1_m4", 4, 2, 4095, true,  0},
    };

    for (const auto& tc : cases) {
        const int M = tc.M;
        const int nh_kv = tc.nh_kv;
        const int nh_q = nh_kv * geom::GQA;
        const int max_pages = (tc.pos + 1 + geom::KV_PAGE - 1) / geom::KV_PAGE;
        const int NS = (tc.ns_override > 0) ? tc.ns_override : qw38::gqa_split_count(M, nh_kv, tc.pos, true);

        const size_t q_elems = static_cast<size_t>(M) * nh_q * 256;
        const size_t page_stride = static_cast<size_t>(2) * geom::KV_PAGE * nh_kv * 256;
        const size_t kv_elems = static_cast<size_t>(M) * max_pages * page_stride;

        std::vector<__nv_bfloat16> h_q(q_elems), h_gate(q_elems), h_kv(kv_elems);
        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i] = __float2bfloat16(randf() * 0.5f);
            h_gate[i] = __float2bfloat16(randf() * 1.5f);
        }
        for (size_t i = 0; i < kv_elems; ++i) {
            h_kv[i] = __float2bfloat16(randf() * 0.5f);
        }

        std::vector<int> h_slot(M), h_pos(M, tc.pos), h_sel_counts(M, 0);
        std::vector<int> h_sel_blocks(static_cast<size_t>(M) * geom::IDX_TOP_BLOCKS, 0);
        const int total_blks = (tc.pos + 1) / geom::IDX_COMPRESS;
        for (int m = 0; m < M; ++m) {
            h_slot[m] = m;
            if (tc.use_qsa) {
                const int nsel = std::min(total_blks, geom::IDX_TOP_BLOCKS);
                h_sel_counts[m] = nsel;
                for (int b = 0; b < nsel; ++b) {
                    h_sel_blocks[static_cast<size_t>(m) * geom::IDX_TOP_BLOCKS + b] =
                        (b * 3 + m) % total_blks;
                }
            }
        }

        std::vector<float> h_ref;
        cpu_ref(h_q, h_gate, h_kv, h_slot, h_pos, h_sel_blocks, h_sel_counts,
                tc.use_qsa, M, nh_q, nh_kv, max_pages, h_ref);

        __nv_bfloat16 *d_q, *d_gate, *d_kv, *d_out;
        int *d_slot, *d_pos, *d_sb = nullptr, *d_sc = nullptr;
        float *d_sm = nullptr, *d_sl = nullptr, *d_so = nullptr;

        check_cuda(cudaMalloc(&d_q, q_elems * sizeof(__nv_bfloat16)), "d_q");
        check_cuda(cudaMalloc(&d_gate, q_elems * sizeof(__nv_bfloat16)), "d_gate");
        check_cuda(cudaMalloc(&d_kv, kv_elems * sizeof(__nv_bfloat16)), "d_kv");
        check_cuda(cudaMalloc(&d_out, q_elems * sizeof(__nv_bfloat16)), "d_out");
        check_cuda(cudaMalloc(&d_slot, M * sizeof(int)), "d_slot");
        check_cuda(cudaMalloc(&d_pos, M * sizeof(int)), "d_pos");
        check_cuda(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp q");
        check_cuda(cudaMemcpy(d_gate, h_gate.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp gate");
        check_cuda(cudaMemcpy(d_kv, h_kv.data(), kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cp kv");
        check_cuda(cudaMemcpy(d_slot, h_slot.data(), M * sizeof(int), cudaMemcpyHostToDevice), "cp slot");
        check_cuda(cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int), cudaMemcpyHostToDevice), "cp pos");

        if (tc.use_qsa) {
            check_cuda(cudaMalloc(&d_sb, h_sel_blocks.size() * sizeof(int)), "d_sb");
            check_cuda(cudaMalloc(&d_sc, M * sizeof(int)), "d_sc");
            check_cuda(cudaMemcpy(d_sb, h_sel_blocks.data(), h_sel_blocks.size() * sizeof(int), cudaMemcpyHostToDevice), "cp sb");
            check_cuda(cudaMemcpy(d_sc, h_sel_counts.data(), M * sizeof(int), cudaMemcpyHostToDevice), "cp sc");
        }
        if (NS > 1) {
            check_cuda(cudaMalloc(&d_sm, static_cast<size_t>(M) * nh_q * 24 * sizeof(float)), "d_sm");
            check_cuda(cudaMalloc(&d_sl, static_cast<size_t>(M) * nh_q * 24 * sizeof(float)), "d_sl");
            check_cuda(cudaMalloc(&d_so, static_cast<size_t>(M) * nh_q * 24 * 256 * sizeof(float)), "d_so");
        }

        qw38::k_qw38_gqa_flash_tiled<<<M * nh_kv * NS, 384>>>(
            d_q, d_gate, d_kv, d_slot, d_pos, d_sb, d_sc,
            d_out, d_sm, d_sl, d_so,
            M, nh_q, nh_kv, 0, 0, max_pages, NS);
        if (NS > 1) {
            qw38::k_qw38_gqa_split_reduce<<<M * nh_q, 32>>>(
                d_sm, d_sl, d_so, d_gate, d_out, M, nh_q, NS);
        }
        check_cuda(cudaDeviceSynchronize(), tc.name);

        std::vector<__nv_bfloat16> h_out(q_elems);
        check_cuda(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cp out");

        float max_err = 0.0f;
        size_t bad_idx = 0;
        const char* reason = nullptr;
        if (!validate_outputs(h_out, h_ref, 1e-2f, max_err, bad_idx, reason)) {
            fprintf(stderr, "FAIL %s: reason=%s idx=%zu got=%f ref=%f max_err=%.6f\n",
                    tc.name, reason ? reason : "unknown", bad_idx,
                    __bfloat162float(h_out[bad_idx]), h_ref[bad_idx], max_err);
            return 1;
        }
        printf("PASS %-20s (M=%d nh_kv=%d pos=%d NS=%2d qsa=%d) max_abs_err=%.6f\n",
               tc.name, M, nh_kv, tc.pos, NS, tc.use_qsa ? 1 : 0, max_err);

        cudaFree(d_q); cudaFree(d_gate); cudaFree(d_kv); cudaFree(d_out);
        cudaFree(d_slot); cudaFree(d_pos);
        if (d_sb) cudaFree(d_sb);
        if (d_sc) cudaFree(d_sc);
        if (d_sm) cudaFree(d_sm);
        if (d_sl) cudaFree(d_sl);
        if (d_so) cudaFree(d_so);
    }

    // Quick microbenchmark on local GPU: QSA 2048-token decode (TP=1 nh_kv=2 and TP=2 nh_kv=1)
    for (int nh_kv : {2, 1}) {
        const int M = 1, pos = 8191, nh_q = nh_kv * geom::GQA;
        const int max_pages = (pos + 1 + geom::KV_PAGE - 1) / geom::KV_PAGE;
        const int NS = qw38::gqa_split_count(M, nh_kv, pos, true);
        const size_t q_elems = static_cast<size_t>(M) * nh_q * 256;
        const size_t page_stride = static_cast<size_t>(2) * geom::KV_PAGE * nh_kv * 256;
        const size_t kv_elems = static_cast<size_t>(max_pages) * page_stride;

        __nv_bfloat16 *d_q, *d_gate, *d_kv, *d_out;
        int *d_slot, *d_pos, *d_sb, *d_sc;
        float *d_sm, *d_sl, *d_so;
        check_cuda(cudaMalloc(&d_q, q_elems * sizeof(__nv_bfloat16)), "b_q");
        check_cuda(cudaMalloc(&d_gate, q_elems * sizeof(__nv_bfloat16)), "b_g");
        check_cuda(cudaMalloc(&d_kv, kv_elems * sizeof(__nv_bfloat16)), "b_kv");
        check_cuda(cudaMalloc(&d_out, q_elems * sizeof(__nv_bfloat16)), "b_out");
        check_cuda(cudaMalloc(&d_slot, sizeof(int)), "b_slot");
        check_cuda(cudaMalloc(&d_pos, sizeof(int)), "b_pos");
        check_cuda(cudaMalloc(&d_sb, geom::IDX_TOP_BLOCKS * sizeof(int)), "b_sb");
        check_cuda(cudaMalloc(&d_sc, sizeof(int)), "b_sc");
        check_cuda(cudaMalloc(&d_sm, static_cast<size_t>(nh_q) * 24 * sizeof(float)), "b_sm");
        check_cuda(cudaMalloc(&d_sl, static_cast<size_t>(nh_q) * 24 * sizeof(float)), "b_sl");
        check_cuda(cudaMalloc(&d_so, static_cast<size_t>(nh_q) * 24 * 256 * sizeof(float)), "b_so");

        int h0 = 0, hp = pos, hsc = geom::IDX_TOP_BLOCKS;
        std::vector<int> hsb(geom::IDX_TOP_BLOCKS);
        for (int b = 0; b < geom::IDX_TOP_BLOCKS; ++b) hsb[b] = b * 3;
        cudaMemcpy(d_slot, &h0, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, &hp, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, &hsc, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sb, hsb.data(), hsb.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemset(d_q, 0, q_elems * sizeof(__nv_bfloat16));
        cudaMemset(d_gate, 0, q_elems * sizeof(__nv_bfloat16));
        cudaMemset(d_kv, 0, kv_elems * sizeof(__nv_bfloat16));

        for (int i = 0; i < 20; ++i) {
            qw38::k_qw38_gqa_flash_tiled<<<M * nh_kv * NS, 384>>>(
                d_q, d_gate, d_kv, d_slot, d_pos, d_sb, d_sc,
                d_out, d_sm, d_sl, d_so, M, nh_q, nh_kv, 0, 0, max_pages, NS);
            qw38::k_qw38_gqa_split_reduce<<<M * nh_q, 32>>>(
                d_sm, d_sl, d_so, d_gate, d_out, M, nh_q, NS);
        }
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int ITERS = 200;
        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i) {
            qw38::k_qw38_gqa_flash_tiled<<<M * nh_kv * NS, 384>>>(
                d_q, d_gate, d_kv, d_slot, d_pos, d_sb, d_sc,
                d_out, d_sm, d_sl, d_so, M, nh_q, nh_kv, 0, 0, max_pages, NS);
            qw38::k_qw38_gqa_split_reduce<<<M * nh_q, 32>>>(
                d_sm, d_sl, d_so, d_gate, d_out, M, nh_q, NS);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        printf("BENCH nh_kv=%d (NS=%d, QSA 2048 tok): %.2f us/call\n", nh_kv, NS, (ms * 1000.0f) / ITERS);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_q); cudaFree(d_gate); cudaFree(d_kv); cudaFree(d_out);
        cudaFree(d_slot); cudaFree(d_pos); cudaFree(d_sb); cudaFree(d_sc);
        cudaFree(d_sm); cudaFree(d_sl); cudaFree(d_so);
    }
    return 0;
}
