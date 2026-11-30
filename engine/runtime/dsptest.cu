// dsptest: the DSpine B=16 drafter step (dspine.cuh) of all NR ranks on ONE GPU with a loopback fabric,
// for exact bit/logit parity verification against scripts/dspine_v3.py.
//
// Usage: dsptest DIR [--refine 0|1] [--temp T --seed S] [--fill 1]
//   DIR/dspine.r<r>.manifest.json + .pack   DSpine packs (engine/loader-rs/src/dspine.rs)
//   DIR/head.r<r>.manifest.json + .pack     target lm_head slice of rank r, G.lm_head.mx.gv
//   DIR/case.bin   int32 n (context rows), p0 (first position), bonus (token), lo (first position written);
//                  float32 feat [n][NT x HID], float32 emb [16][HID]
//   DIR/out.<ref>.bin  int32 drafts [16] (rank 0; [0] = bonus), float32 lp [16],
//                      float32 x [16][HID] (rank 0's final-norm backbone rows),
//                      float32 pre_inj [16][HID] (rank 0's layer L-1 pre-injection rows),
//                      int32 cand_id [15][16], float32 cand_l [15][16]
#include <cstdio>
#include <vector>
#include "packfind.h"
#include "dspine.cuh"

using namespace g6rt;
constexpr int NR = g6nr::NR;

struct DLoop { const char* send[NR]; char* recv; const u64* stepp; int c, ncoll, n16; size_t stride; };
__global__ void __launch_bounds__(128) k_dloop(DLoop a)
{
    const u64 step = *a.stepp;
    const size_t slot = (step & 1) * a.ncoll + a.c;
    const uint4* s = reinterpret_cast<const uint4*>(a.send[blockIdx.x] + slot * a.stride);
    uint4* d = reinterpret_cast<uint4*>(a.recv + (slot * NR + blockIdx.x) * a.stride);
    for (int i = threadIdx.x; i < a.n16; i += 128) d[i] = s[i];
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); *reinterpret_cast<u64*>(d + a.n16) = g6::coll_seq(step, a.c, a.ncoll); }
}
__global__ void k_h2f(const __half* a, float* b, int n) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) b[i] = __half2float(a[i]); }

int main(int argc, char** argv)
{
    if (argc < 2) die("usage: dsptest DIR [--refine 0|1] [--temp T] [--seed S] [--fill 1]");
    const std::string dir = argv[1];
    int refine = 1;
    float temp = 0.f;
    uint32_t seed = 1234;
    bool fill = false;
    for (int i = 2; i + 1 < argc; i += 2)
    {
        const std::string a = argv[i];
        if (a == "--refine") refine = atoi(argv[i + 1]);
        else if (a == "--temp") temp = (float)atof(argv[i + 1]);
        else if (a == "--seed") seed = (uint32_t)strtoul(argv[i + 1], nullptr, 10);
        else if (a == "--fill") fill = atoi(argv[i + 1]) != 0;
        else die("unknown argument " + a);
    }
    FILE* cf = fopen((dir + "/case.bin").c_str(), "rb");
    if (!cf) die("no " + dir + "/case.bin");
    int hdr[4];
    if (fread(hdr, 4, 4, cf) != 4) die("case.bin: short header");
    const int n = hdr[0], p0 = hdr[1], bonus = hdr[2], lo = hdr[3];
    std::vector<float> feat((size_t)n * dsp::NT * HID), emb((size_t)dsp::B * HID);
    if (fread(feat.data(), 4, feat.size(), cf) != feat.size() || fread(emb.data(), 4, emb.size(), cf) != emb.size()) die("case.bin: short");
    fclose(cf);
    G6RT_CK(bind::init());
    cudaStream_t st;
    G6RT_CK(cudaStreamCreate(&st));
    const size_t stride = ((size_t)dsp::B * HID * 2 + 8 + 255) / 256 * 256;
    char* recv = dmalloc<char>(2 * (size_t)dsp::NC * NR * stride);
    u64* stepp = dmalloc<u64>(1);
    unsigned* err = dmalloc<unsigned>(1);
    unsigned long long* bell = dmalloc<unsigned long long>(dsp::NC);
    DspIn* in = dmalloc<DspIn>(1);
    DspOut* out[NR];
    std::vector<g6::Pack> dp(NR), hp(NR);
    DevStore store;
    std::vector<Model> M(NR);
    std::vector<Dsp> D(NR);
    DLoop loop{};
    std::vector<__nv_bfloat16> eb(emb.size());
    for (size_t i = 0; i < emb.size(); ++i) eb[i] = __float2bfloat16(emb[i]);
    __nv_bfloat16* emb_d = dmalloc<__nv_bfloat16>(eb.size());
    G6RT_CK(cudaMemcpy(emb_d, eb.data(), eb.size() * 2, cudaMemcpyHostToDevice));
    int rows[dsp::B];
    for (int r = 0; r < dsp::B; ++r) rows[r] = r;
    int* rows_d = dmalloc<int>(dsp::B);
    G6RT_CK(cudaMemcpy(rows_d, rows, sizeof rows, cudaMemcpyHostToDevice));
    for (int r = 0; r < NR; ++r)
    {
        const std::string b = dir + "/dspine.r" + std::to_string(r), h = dir + "/head.r" + std::to_string(r);
        load_pack(dp[r], b + ".manifest.json", b + ".pack", r);
        load_pack(hp[r], h + ".manifest.json", h + ".pack", r);
        const Find fd = pack_find(dp[r], store), fh = pack_find(hp[r], store);
        Model& m = M[r];
        m.rank = r;
        m.emb = emb_d;
        m.head_t = bind::head_tensors([&](const char* nm) { return as_bind(fh(nm)); });
        if (!bind::vocab_slice(r, m.vlo, m.vn)) die("vocab slice");
        g6::FabricDev f{};
        f.send = dmalloc<char>(2 * (size_t)dsp::NC * stride);
        f.recv = recv; f.doorbell = bell; f.error = err;
        f.rank = r; f.nr = NR; f.ncoll = dsp::NC; f.stride = stride;
        loop.send[r] = f.send;
        out[r] = dmalloc<DspOut>(1);
        D[r].in = in; D[r].out = out[r]; D[r].nc = 0;
        const DspMeta meta = dsp_read_meta(fd);
        dsp_build(D[r], m, fd, meta, f, stepp, st, fill);
        if (!refine) D[r].refine = false;
        D[r].emb_rows = rows_d;
    }
    fprintf(stderr, "# device tensors: %.2f GB held, %.2f GB shared between ranks\n", store.bytes / 1e9, store.shared_bytes / 1e9);
    loop.recv = recv; loop.stepp = stepp; loop.ncoll = dsp::NC; loop.stride = stride;
    u64 step = 0;
    const int nch = (n + dsp::B - 1) / dsp::B;
    if (fill)
    {
        if (n > dsp::WIN) die("--fill: at most WIN context rows");
        for (int r = 0; r < NR; ++r)
        {
            std::vector<__half> pf((size_t)n * dsp::NT * HID, __float2half(0.f));
            for (int i = r; i < n; i += NR)
                for (int k = 0; k < dsp::NT * HID; ++k) pf[(size_t)i * dsp::NT * HID + k] = __float2half(feat[(size_t)i * dsp::NT * HID + k] * dsp::FEAT_SCALE);
            G6RT_CK(cudaMemcpy(D[r].pf_feat, pf.data(), pf.size() * 2, cudaMemcpyHostToDevice));
            D[r].pf_lo = p0; D[r].pf_hi = p0 + n;
        }
    }
    for (int c = 0; c < nch; ++c)
    {
        const int rows_c = std::min(dsp::B, n - c * dsp::B);
        const bool query = c == nch - 1;
        if (fill && !query)
        {
            DspIn di;
            memset(&di, 0, sizeof di);
            di.step = ++step;
            di.ctx_rows = rows_c; di.ctx_pos0 = p0 + c * dsp::B; di.q0 = di.ctx_pos0 + rows_c; di.lo = p0;
            G6RT_CK(cudaMemcpy(in, &di, sizeof di, cudaMemcpyHostToDevice));
            for (int p = 0; p < DSP_FILL_PH; ++p)
            {
                for (Dsp& x : D) dsp_fill_phase(x, p, st);
                const std::vector<uint32_t> sz = dsp_fill_sizes();
                for (int k = p == 0 ? 0 : dsp::NT; p < 2 && k < (p == 0 ? dsp::NT : dsp::NT + 1); ++k)
                {
                    DLoop a = loop;
                    a.c = k; a.n16 = (int)(sz[k] / 16);
                    k_dloop<<<NR, 128, 0, st>>>(a);
                }
            }
            G6RT_CK(cudaStreamSynchronize(st));
            G6RT_CK(cudaGetLastError());
            continue;
        }
        std::vector<__half> fh((size_t)dsp::B * dsp::NT * HID, __float2half(0.f));
        for (int r = 0; r < rows_c; ++r)
            for (int k = 0; k < dsp::NT * HID; ++k) fh[(size_t)r * dsp::NT * HID + k] = __float2half(feat[((size_t)c * dsp::B + r) * dsp::NT * HID + k] * dsp::FEAT_SCALE);
        for (Dsp& x : D) G6RT_CK(cudaMemcpy(x.feat, fh.data(), fh.size() * 2, cudaMemcpyHostToDevice));
        DspIn di;
        memset(&di, 0, sizeof di);
        di.step = ++step;
        di.ctx_rows = rows_c; di.ctx_pos0 = p0 + c * dsp::B; di.q0 = di.ctx_pos0 + rows_c; di.lo = lo; di.tok0 = bonus; di.query = query;
        for (int r = 0; r < dsp::B; ++r) di.srow[r] = glue::SampleRow{temp > 0 ? 1.f / temp : 0.f, seed, 0u, di.q0 + r, 0, 0.f};
        G6RT_CK(cudaMemcpy(in, &di, sizeof di, cudaMemcpyHostToDevice));
        for (int p = 0; p < (query ? dsp::NPH : 2); ++p)
        {
            for (Dsp& x : D) dsp_phase(x, p, st, query);
            if (dsp_delivered(p, query, D[0].refine))
            {
                DLoop a = loop;
                a.c = p; a.n16 = (int)(dsp_payload(D[0], p) / 16);
                k_dloop<<<NR, 128, 0, st>>>(a);
            }
        }
        G6RT_CK(cudaStreamSynchronize(st));
        G6RT_CK(cudaGetLastError());
    }
    unsigned e = 0;
    G6RT_CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
    if (e) die("fabric error word " + std::to_string(e));
    std::vector<DspOut> o(NR);
    for (int r = 0; r < NR; ++r) G6RT_CK(cudaMemcpy(&o[r], out[r], sizeof(DspOut), cudaMemcpyDeviceToHost));
    for (int r = 1; r < NR; ++r)
        if (memcmp(o[r].tok + 1, o[0].tok + 1, sizeof(int) * dsp::K) || memcmp(o[r].lp + 1, o[0].lp + 1, sizeof(float) * dsp::K))
            die("ranks disagree on the drafts or their log-probabilities");
    printf("drafts");
    for (int r = 1; r < dsp::B; ++r) printf(" %d", o[0].tok[r]);
    printf("\nlp");
    for (int r = 1; r < dsp::B; ++r) { uint32_t b; memcpy(&b, &o[0].lp[r], 4); printf(" %08x", b); }
    printf("\n");

    const std::string of = dir + "/out." + std::to_string(refine) + ".bin";
    FILE* f = fopen(of.c_str(), "wb");
    fwrite(o[0].tok, 4, dsp::B, f);
    fwrite(o[0].lp, 4, dsp::B, f);
    float* xf = dmalloc<float>((size_t)dsp::B * HID);
    k_h2f<<<48, 256, 0, st>>>(D[0].x, xf, dsp::B * HID);
    std::vector<float> xh((size_t)dsp::B * HID);
    G6RT_CK(cudaMemcpy(xh.data(), xf, xh.size() * 4, cudaMemcpyDeviceToHost));
    fwrite(xh.data(), 4, xh.size(), f);
    std::vector<float> pi((size_t)dsp::B * HID);
    G6RT_CK(cudaMemcpy(pi.data(), D[0].pre_inj, pi.size() * 4, cudaMemcpyDeviceToHost));
    fwrite(pi.data(), 4, pi.size(), f);
    std::vector<int> cid((size_t)dsp::K * dsp::TOPK);
    std::vector<float> cl((size_t)dsp::K * dsp::TOPK);
    G6RT_CK(cudaMemcpy(cid.data(), D[0].cand_id, cid.size() * 4, cudaMemcpyDeviceToHost));
    G6RT_CK(cudaMemcpy(cl.data(), D[0].cand_l, cl.size() * 4, cudaMemcpyDeviceToHost));
    fwrite(cid.data(), 4, cid.size(), f);
    fwrite(cl.data(), 4, cl.size(), f);
    fclose(f);
    fprintf(stderr, "# wrote %s (%d context rows, refine=%d)\n", of.c_str(), n, refine);
    return 0;
}
