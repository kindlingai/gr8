# Drama 3 (`g6tts`)

One DGX Spark (GB10) box (`TP=1`). Native CUDA text-to-speech engine for `fishaudio/drama-3` (`FishOmniModel`, Built with Fish Audio), with zero PyTorch at serve time.

`gr8` serves Drama 3 through `bin/g6tts` (built with `MODEL=tts`, `engine/tts/build_tts.sh`) connected directly over a Unix domain socket (`run/engine.sock`, PROTOCOL v1) to `bin/g6front-rs`, exposing `/v1/audio/speech`, `/v1/audio/voices`, `/v1/models`, and `/health` on port `8100`.

## Architecture

- **Backbone**: 40 layers, hidden 2048 (`l % 4 == 3` full gated GQA attention with 16 Q / 2 KV heads × 256 dim and NeoX partial RoPE on 64 dims; remaining 30 layers Gated DeltaNet with 16 K / 32 V heads × 128 and depthwise conv k=4), every layer has a 256-expert top-8 MoE (intermediate 512) + gated shared expert.
- **Codebook-MTP tower**: 4 shared layers + 9 residual layers + 9 residual heads emitting 10 codebooks per frame (1 semantic code in `[0, 4096)` + 9 residual codes in `[0, 1024)`).
- **Audio codec**: native CUDA `modded_dac` (`exlr8-codec-v1`, 44.1 kHz mono, 2048 samples/frame = 21.533 Hz, zero lookahead) supporting both streaming decode (per-slot conv arenas, transposed-conv carry tails, 8-layer window-128 KV rings) and reference-voice encode (`encode_audio`).

## Variants

Release repository: `https://huggingface.co/kindlingai/drama-3-exlr8` (EXLR8 trellis routed experts at K2/K3/K4, K4 shared expert, EXLR8 dense/tower projections, FP8-row vocab and heads, and `codec/exlr8-codec.safetensors`).

| Variant | Manifest | Expert Width | Notes |
|---|---|---:|---|
| `bit200` | `exlr8-manifest-bit200.json` | 2.0 bpw (K2) | Smallest footprint (`9.56 GiB`) / fastest bandwidth; EN WER PASS, ZH CER `+0.306 pp` vs `+0.300 pp` Gate Q cap |
| `bit300` | `exlr8-manifest-bit300.json` | 3.0 bpw (K3) | **Default balanced variant** (`13.31 GiB`, Gate Q PASS; launcher default in `tools/launch/models.py`) |
| `bit400` | `exlr8-manifest-bit400.json` | 4.0 bpw (K4) | Highest expert fidelity (`17.06 GiB`, Gate Q PASS) |

## Launch & Smoke Test

```bash
./gr8 tts up --tp 1 --peers 127.0.0.1 \
  --model https://huggingface.co/kindlingai/drama-3-exlr8 \
  --variant bit300 --model-cache /var/lib/gr8/cache

./gr8 tts smoke
```

Default launcher settings (`scripts/engine_args.sh`): `TP=1`, `CAP=4096`, `SESS=8`, `MAX_MODEL_LEN=CAP` (up to `8192`), `PORT=8100`, `READY_TMO=600`, served model name `drama-3`.

## Knobs (`GR8_TTS_*`)

Defined in `knobs/tts.yaml` and documented in [docs/ENV.md](ENV.md):

| Variable | Default | Description |
|---|---|---|
| `GR8_TTS_STREAMS` | `8` | Max concurrent streaming sessions when `--streams` is unset (`1..64`) |
| `GR8_TTS_GRAPH` | `1` | `1` = fused per-frame CUDA graph + codec decode graphs; `0` = eager launches |
| `GR8_TTS_VOC_STRIDES` | `1,1,2,4` | Per-stream codec decode stride schedule in frames (last entry repeats) |
| `GR8_TTS_CODEC_FP32` | `1` | `1` (default) = strict IEEE FP32 codec decoder GEMMs (streaming within 1 LSB of whole-sequence); `0` = FP16 GEMMs + FP32 norms/Snake |

## Hill-Climb Results

Measured on one DGX Spark (GB10) with `bench/tts_bench.py` (`--concurrency 1,2,4,8 --runs 4 --max-new-tokens 500 --temperature 1.0 --top-p 0.98 --top-k 30 --voice default`). Rows are appended as Wave 3.6 optimization passes land.

| Pass | Description | Exactness / Tolerance Check | TTFA@1 p50 (ms) | RTF@1 | audio-s/s@4 | audio-s/s@8 | Kept |
|---:|---|---|---:|---:|---:|---:|---|
| Baseline | Upstream SGLang-Omni (`drama-3`) | — | 112.0 | 0.51 | 4.2 | — | ref |
| 0 | Baseline (`g6tts` native dense + FP8 experts + FP32 codec + `g6front-rs`) | `smoketest/tts.sh` 6/6 PASS; `whisper-large-v3` WER `0.0000`; `tts_bench` 60/60 HTTP 200 | 401.2 | 0.536 | 3.42 | 4.34 | base |
| 1 | Codec: W16A32 decoder + fused channels-last `k=7` conv + fused Snake/residual (`codec` `m1` `-7.5%`, `m4` `-32.5%`; `m4` graph `37.84 -> 35.45 ms/step`, `+6.7%`) | Gate E2 PASS (`68.48 dB` min / `70.85 dB` mean, `<= 1` LSB, `1.0000` enc, `120 dB` RT); `--verify-graph m1,m4` `0/0` mismatches; `tts_bench` 60/60 HTTP 200 | 408.1¹ | 0.559¹ (`0.525` warm) | 3.65 | 4.68 | keep |
| 2 | TTFA + Prefill: zero-sync GPU grouped FP8 prefill MoE + early Frame-0 emit + SHA-256 prefix state cache + startup graph warmup (`TTFA@1` `-77.4%`, beats 112 ms; `RTF@1` beats 0.51) | `smoketest/tts.sh` 6/6 PASS; `--verify-graph m1,m4` `0/0` mismatches; Gate E3 `same_router=0.999996` / `head_min=0.999949`²; `tts_bench` 60/60 HTTP 200 | 92.0 | 0.476 | 3.75 | 4.85 | keep |
| 3 | Experts + Projections: `M <= 32` direct SMEM + `L1::no_allocate` FP8 MoE + fused `fc2_combine` + fused shared/GDN projections (`m4` `moe` `-22.4%`, `gdn` `-10.3%`, `m4` graph `40.01 -> 34.55 ms/step`, beats 4.2 `audio-s/s@4`) | `--verify-graph m1,m4` `0/0` mismatches; Gate E3 `main_cos=0.999919`, `head_min=0.999944`, `same_router=0.999997` (`bb_min=0.999996`, `tower_min=0.999913`); `tts_bench` 60/60 HTTP 200 | 93.3 | 0.466 | 4.27 | 5.71 | keep |
| 4 | Codec stream: dedicated `cudaStreamNonBlocking` `codec_stream` concurrent with next `step_frame` (`ev_codes_ready` + `PendingCodecBatch` drain; `TTFA@1` `-20.1%`, `m1` graph `20.87 -> 20.15 ms/step`, `m4` graph `34.55 -> 33.90 ms/step`) | `smoketest/tts.sh` 6/6 PASS; `--verify-graph m1,m4` `0/0` mismatches; `tts_bench` 60/60 HTTP 200 | 74.6 | 0.450 | 4.34 | 5.72 | keep |
| 5 | GDN + Dense rot: Ring-4 `gdn_conv` + fused `k_gdn_conv_rec_norm_dec` (`float4` `S_head` + direct `H128` rot) + fused `k_tts_scale_rot_h16_row` + `s==1` unscale early-exit (`gdn` `-11.4%` `m1` / `-8.7%` `m4`, `m1` graph `20.15 -> 19.79 ms/step`, `m4` graph `33.90 -> 33.67 ms/step`) | `smoketest/tts.sh` 6/6 PASS; `--verify-graph m1,m4` `0/0` mismatches; Gate E3 `main_cos=0.999919`, `head_min=0.999944`, `same_router=0.999997`; `tts_bench` 60/60 HTTP 200 | 74.3 | 0.441 | 4.44 | 5.72 | keep |
| 6 | Heads + Sampler: single-pass register/warp exact top-K + 8-way merge (`sample` `-65.1%` `m1` / `-62.8%` `m4`) + SMEM/`L1::no_allocate` 8-warp FP8_ROW head GEMV/GEMM (`m1` graph `19.79 -> 18.78 ms/step`, `-5.1%`; `m4` graph `33.67 -> 32.60 ms/step`, `-3.2%`) | `smoketest/tts.sh` 6/6 PASS (bit-exact vs Pass 5); `--verify-graph m1,m4` `0/0` mismatches; Gate E3 bit-exact vs Pass 5 (`main=0.999919`, `head_min=0.999944`, `same_router=0.999997`); `tts_bench` 60/60 HTTP 200 | 73.0 | 0.424 | 4.54 | 5.85 | keep |
| 7 | Dense + Tower fusion: fused RMSNorm/SwiGLU/`eh_cat` into `H128` rot + small-NB Split-K for shared expert (`< 3%` gain under CUDA graphs; DRAM-bandwidth bound) | `smoketest/tts.sh` 6/6 PASS (bit-exact vs Pass 6); `--verify-graph m1,m4` `0/0` mismatches; Gate E3 bit-exact vs Pass 6; `tts_bench` 60/60 HTTP 200 | 73.1 | 0.421 | 4.61 | 5.84 | revert |
| 8 | Scheduling + Buckets: `{1,2,3,4,6,8}` CUDA graph buckets + batched multi-request prefill (`--verify-prefill-batch` FAIL & `c=4` regression; clean `{3,6}` buckets carried into Pass 9) | `--verify-prefill-batch` FAIL (`hidden_cos=0.9939`, `340` code mismatches); `--verify-graph m1,m3,m4,m6` `0/0` mismatches; `smoketest/tts.sh` 6/6 PASS | 74.2 | 0.424 | 4.43 | 5.87 | revert |
| 9 | Attention/KV + Buckets: FP8 E4M3 KV cache (`-0.79 GiB` VRAM) + warp-tiled Flash FP8 GQA (`attn` `-30.6%`, `tower` `-15%`) + clean `{1,2,3,4,6,8}` buckets (`m1` graph `18.78 -> 17.50 ms/step`, `-6.8%`; `m4` graph `32.60 -> 31.04 ms/step`, `-4.8%`) | `smoketest/tts.sh` 6/6 PASS; `--verify-graph m1,m3,m4,m6` `0/0` mismatches; Gate E3 FP8 KV vs BF16 ref `same_router=0.999977/0.999978`, `bb_min=0.999986`, `head_min=0.998793`; `tts_bench` 60/60 HTTP 200 | 72.8 | 0.387 | 4.94 | 6.17 | keep |
| 10 | Codec: zero-cuBLAS custom `m16n8k16` implicit-GEMM TensorCore decoder + `W16A32<16>` + coalesced SMEM final conv (`codec` `m1` `-88.2%` / `8.4×`, `m4` `-50.5%` / `2.0×`; `m1` graph `17.50 -> 16.54 ms/step`, `-5.5%`; `m4` graph `31.04 -> 28.32 ms/step`, `-8.8%`) | Gate E2 PASS (20 clips, `61.39 dB` min / `64.48 dB` mean, `0` LSB stream diff, `1.0000` enc, `120 dB` RT); `--verify-graph m1,m3,m4,m6` `0/0` mismatches; `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 71.7 | 0.371 | 5.27 | 6.81 | keep |
| 11 | MoE PTX + grouped decode: PTX `cvt.rn.f16x2.e4m3x2` + expert-major `M=1` + `M >= 2` grouped FP8 MoE (`m1` flat `16.52 ms`; `M >= 2` grouped MoE regressed `m4` `+13.0%` and `c=2/4/8` `-7.3%..-8.0%`) | `--verify-graph m1,m3,m4,m6` `0/0` mismatches; Gate E3 `same_router=0.999979/0.999975`, `main_cos=0.999874`; `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 82.4 | 0.371 | 4.88 | 6.27 | revert |
| 12 | Codec full-TC: unified fixed-K `m16n8k16` TensorCore GEMMs (`16/32/64/96`) across all decoder stages + `BN=64/96` `conv7` + zero-`im2col` `dec_in` + fused LayerScale/ConvNeXt (`m4` `codec` `-20.1%`; `m4` graph `28.32 -> 27.41 ms/step`, `-3.2%`; `m6` `34.05 -> 32.75 ms/step`, `-3.8%`; `c=8` RTF `1.066 -> 1.018`) | Gate E2 PASS (20 clips, `60.07 dB` min / `62.55 dB` mean, `0` LSB stream diff, `1.0000` enc, `120 dB` RT); `--verify-graph m1,m3,m4,m6` `0/0` mismatches; `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 72.2 | 0.369 | 5.43 | 6.97 | keep |
| 13 | GDN BF16 state: store GDN recurrent state `S` in BF16 (`-283 MiB` VRAM, `-50%` state DRAM) with 4× `LDG.128`/`STG.128` `uint4` loads and FP32 register recurrence (`gdn` `-7.1%` `m1` / `-12.4%` `m4`; `m6` `32.75 -> 31.34 ms/step`, `-4.3%`; `c=8` RTF `0.974 < 1.0`) | `--verify-graph m1,m3,m4,m6` `0/0` mismatches; Gate E3 BF16 GDN `S` vs FP32 ref `same_router=0.999977/0.999978` (0 GDN parity loss); `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 71.3 | 0.362 | 5.32³ (`5.77` clean) | 7.32 | keep |
| 14 | Interleaved admission + deferred Frame-0 backbone: immediate per-slot Frame-0 stride-1 emit on admission + batched deferred Frame-0 backbone (`k_graph_gather_bb_in` + dedicated `h_bb_slot_of_row` staging) + 1/frame mid-stream admission (`TTFA@2/4/8` `-17.5% / -33.1% / -37.9%`; `audio-s/s@4` `+4.9%`; `m4` graph `26.48 ms/step`, `7.02× RT`) | `--verify-graph m1,m3,m4,m6` `0/0` mismatches (100% bit-exact hashes vs Pass 13); `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 71.3 | 0.362 | 5.58 | 7.22 | keep |
| 15 | Dense Trellis K4 Split-K: zero-SMEM register-decode `k_tts_tr4_m8_splitk` + inline unscale reducer across all 204 Trellis matrices (`attn` `-13.1%`, `tower` `-9.1%`, `gdn` `-6.7%`; `m1` graph `16.24 -> 15.42 ms/step`, `-5.0%`, breaks `3.01× RT`; `RTF@1` `-5.0%`)⁴ | Gate E3 identical to 8 dp (`same_router=0.99997677/0.99997816`); `--verify-graph m1,m3,m4,m6` `0/0` mismatches; `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 70.9 | 0.344 | 5.42⁴ (`5.93` peak) | 7.10⁴ | keep |
| 16 | Trellis K4 `M <= 4` cap + 1-warp parallel sampler: keep TensorCore `k_emb_tr_h16` for `M >= 5` (`m6` `-2.3%`, `31.03 ms/step`, `8.98× RT`) + 1-warp parallel `K <= 32` softmax/Hillis-Steele top-p/Philox sampling (`sample` `-12.5%` `m1` / `-16.2%` `m4`; `m1` `15.32 ms/step`, `3.03× RT`; `c=8` RTF `0.981 < 1.0`) | `--verify-graph m1,m3,m4,m6` `0/0` mismatches (bit-exact `m1/m3/m4` vs Pass 15, bit-exact `m6` vs Pass 14); `smoketest/tts.sh` 6/6 PASS; `tts_bench` 60/60 HTTP 200 | 70.8 | 0.341 | 5.67 | 7.46 | keep |
| 17 | EXLR8 `tr3` MoE direct/split-shared kernels: zero-SMEM register-decode `k_tts_moe_fc{1,2}_direct` (`M <= 8`, unified `M=1` 144 CTAs) + split MMA shared (`M in 2..32`, 64 CTAs) + fused `combine_finalize` (`0` spills across 43 kernels; `tr3` `m1` `moe` `-64%..-70%` / `2.8–3.3×`) | Layer-0 Gate E3 `0.99999955..73` (8 dp exact); 15/15 `--verify-graph m1,m3,m4,m6,m8` `0/0`; 4/4 FP8 ref `0/0` bit-exact | —⁵ | —⁵ | —⁵ | —⁵ | keep |
| 18 | EXLR8 `tr3` K2/K3 coalescing + FC1/norm fusion: 32-bit `PRMT` `decode_ab` + coalesced `3×128 B` (K3) / `2×128 B` (K2) FC2 bursts + double-buffered SMEM FC1 (`0` `SHFL`, K2/K3) + 1-pass fused `fc1` (`M in 3..8`) + fused `post_attn_ln_xhad_shgate` (`0` spills across 50 kernels; `bit300` `-3.2%..-4.3%`) | Real 40L Gate E3 `bb_layer_cos_min = 0.99998384 / 0.99998635 / 0.99998648`; 15/15 real 40L `--verify-graph` `0/0`; 3/3 `smoketest/tts.sh` (SHA-256 ON) PASS; 180/180 `tts_bench` HTTP 200 | **42.7 / 48.6 / 50.2** *(K2/K3/K4)* | **0.246 / 0.259 / 0.271** *(K2/K3/K4)* | **9.59 / 8.14 / 7.89** *(K2/K3/K4)* | **12.59 / 10.95 / 10.06** *(K2/K3/K4)* | keep |

> **Phase 1 Checkpoint (Passes 0–16, FP8 experts, `13/16` kept)**: `TTFA@1` `401.2 -> 70.8 ms` (`-82.4%`, `-36.8%` vs SGLang `112 ms`); `RTF@1` `0.536 -> 0.341` (`-36.3%`, `-33.1%` vs SGLang `0.51`, `2.93 audio-s/s`); `audio-s/s@2` `2.57 -> 4.24`; `audio-s/s@4` `3.42 -> 5.67` (`+65.9%`, `+35.0%` vs SGLang `4.2`); `audio-s/s@8` `4.34 -> 7.46` (`+71.9%`, `160.59 fr/s`, `RTF 0.981 < 1.0`); steady CUDA graph `m1` `15.32 ms/step` (`3.03× RT`), `m4` `26.32 ms/step` (`7.06× RT`), `m6` `31.03 ms/step` (`8.98× RT`); runtime state VRAM `-48.4%` (`2.17 -> 1.12 GiB`).

### Phase 2: Real 40-Layer EXLR8 `pmcgx` Release (`bit200` / `bit300` / `bit400`)

Measured on one DGX Spark (GB10, `sm_121a`) with SHA-256 weight verification enabled, native CUDA codec, and the exact Pass 16 `bench/tts_bench.py` workload (`--concurrency 1,2,4,8 --runs 4`, `60/60 HTTP 200` per variant):

| Arm (Model VRAM) | `c=1` TTFA p50 / RTF / `aud-s/s` | `c=2` TTFA p50 / RTF / `aud-s/s` | `c=4` TTFA p50 / RTF / `aud-s/s` | `c=8` TTFA p50 / RTF / `aud-s/s` (`fr/s`) | Steady Graph `m1 / m4 / m8` (ms/step, `×RT`) | 40L Verification |
|---|---:|---:|---:|---:|---:|---|
| Upstream SGLang-Omni | `112.0 ms` / `0.510` / `~1.96` | — | `4.20 aud-s/s` | — | — | reference |
| `g6tts` FP8 Pass 16 (`32.21 GiB`) | `70.8 ms` / `0.341` / `2.93` | `117.2 ms` / `0.457` / `4.24` | `192.3 ms` / `0.640` / `5.67` | `353.6 ms` / `0.981` / `7.46` (`160.6`) | `15.32 (3.03×)` / `26.32 (7.06×)` / — | `--verify-graph` `0/0`; `smoketest` PASS |
| **EXLR8 `bit400`** (`17.06 GiB`, `-47%`) | **`50.2 ms`** / **`0.271`** / **`3.69`** | `79.0 ms` / `0.351` / `5.63` | `141.3 ms` / `0.458` / **`7.89`** | `237.0 ms` / `0.721` / **`10.06`** (`216.7`) | `12.27 (3.79×)` / `19.45 (9.55×)` / `29.42 (12.63×)` | 40L E3 `bb_min=0.99998648`; 5/5 graph `0/0`; `smoketest` PASS |
| **EXLR8 `bit300`** (`13.31 GiB`, `-59%`) | **`48.6 ms`** / **`0.259`** / **`3.86`** | `78.6 ms` / `0.325` / `5.68` | `136.3 ms` / `0.425` / **`8.14`** | `262.1 ms` / `0.659` / **`10.95`** (`235.8`) | `11.77 (3.95×)` / `18.11 (10.26×)` / `26.86 (13.83×)` | 40L E3 `bb_min=0.99998635`; 5/5 graph `0/0`; `smoketest` PASS |
| **EXLR8 `bit200`** (`9.56 GiB`, `-70%`) | **`42.7 ms`** / **`0.246`** / **`4.07`** | **`70.6 ms`** / **`0.306`** / **`6.32`** | **`115.4 ms`** / **`0.386`** / **`9.59`** | **`199.4 ms`** / **`0.574`** / **`12.59`** (`271.0`) | `11.34 (4.09×)` / `17.17 (10.82×)` / `24.66 (15.07×)` | 40L E3 `bb_min=0.99998384`; 5/5 graph `0/0`; `smoketest` PASS |

> **Phase 2 Highlights (`Pass 0 -> Pass 18 EXLR8 bit200 / bit300 / bit400`)**: `bit200` cuts model VRAM **`-70.3%`** (`32.21 -> 9.56 GiB`) while hitting **`42.7 ms` `TTFA@1`** (`2.62×` faster than SGLang `112 ms`, `-89.4%` vs Pass 0), **`0.246` `RTF@1`** (`4.07 audio-s/s`, `2.07×` faster than SGLang `0.51`), **`9.59 audio-s/s@4`** (**`2.28×`** SGLang `4.2`), and **`12.59 audio-s/s@8`** (`271.0 fr/s`, `RTF 0.574`, **`2.90×`** Pass 0). `bit300` (`13.31 GiB`, `-58.7%` VRAM) delivers `48.6 ms` `TTFA@1`, `0.259` `RTF@1`, **`8.14 audio-s/s@4`** (`1.94×` SGLang), and **`10.95 audio-s/s@8`** (`235.8 fr/s`). Peak GPU temperature during full 4-concurrency sweeps stayed `56–58 °C` at `39–43 W` mean power.

> ¹ Pass 1 ran `tts_bench.py` (`warmup=0`) cold on `c=1` run 0 (`ttfa = 1179.5 ms`, `rtf = 0.659`); across warm `c=1` runs 1–3, Pass 1 averaged `ttfa = 400.0 ms`, `rtf = 0.525` (`+2.1%` vs Pass 0), matching the deterministic `+1.8%` `m1` graph speedup (`21.56 -> 21.18 ms/step`).
>
> ² Pass 2's grouped FP8 MoE ran for `M >= 2` (`m4` graph `40.01 ms/step`, uncontrolled `main_cos=0.999862` on `M=32` Gate E3); Pass 3 raises the grouped threshold to `M > 32` while adding fused `M <= 32` MoE kernels, recovering both `m4` decode and Gate E3 `RC=0`.
>
> ³ Pass 13 `c=4` runs 0, 1, and 3 averaged `5.77 audio-s/s` (`+6.3%` vs Pass 12), while run 2 hit a single host co-tenant slowdown (`4.31 audio-s/s`), pulling the 4-round aggregate to `5.32 audio-s/s`. Combined with Pass 9's FP8 KV cache, total `g6tts` runtime state VRAM drops `-48.4%` (`2.17 -> 1.12 GiB`).
>
> ⁴ Pass 15's scalar FMA Split-K Trellis K4 kernel improved `m1` (`-5.0%`, `3.01× RT`), `m3` (`-2.7%`), and `m4` (`-1.1%`, `c=4` run 0 peak `5.93 audio-s/s`), but crossed over TensorCore `k_emb_tr_h16` at `M >= 6` (`m6` `31.12 -> 31.77 ms/step`, `+2.1%`, plus a run-3 host co-tenant blip on `c=4`/`c=8`). Pass 16 clamps Split-K dispatch to `M <= 4`, keeping TensorCore `k_emb_tr_h16` for `M >= 5`.
>
> ⁵ Pass 17 (`#675`) was validated on single-layer real EXLR8 `pmcgx` Gate E3 + 40-layer micro-benchmarks (`m1` `20.80 -> 11.46 ms`, `m4` `23.56 -> 16.93 ms` on `bit200`) while full 40-layer expert encoding completed; full live `tts_bench.py` sweeps across all 40 real layers (`bit200`/`bit300`/`bit400`) are recorded at Pass 18 (`#676`) in the Phase 2 table above.

## Quality Evaluation (Gate Q)

End-to-end generation parity across the full 40-layer EXLR8 release (`bit200`, `bit300`, `bit400`) against the FP8/BF16 reference (`ref`) on `seedtts-en` (`n = 1,088`, Whisper-large-v3 WER) and `seedtts-zh` (`n = 500`, Whisper-large-v3 CER), plus `microsoft/wavlm-base-plus-sv` speaker similarity (`SIM`) and runaway rate (`6,352 / 6,352` utterances synthesized with `0` failures; `seed = 0`, `temperature = 0.7`, `top_p = 0.7`, `top_k = 30`, `max_new_tokens = 1024`).

Gate Q pass thresholds: `ΔWER (EN) <= +0.30 pp`, `ΔCER (ZH) <= +0.30 pp`, `ΔSIM >= -0.010`, `Δrunaway <= +0.50 pp`. Default selection picks the smallest passing variant (`default_variant = bit300`).

| Arm (Model VRAM) | `seedtts-en` WER (`Δ` vs `ref`) | `seedtts-zh` CER (`Δ` vs `ref`) | Speaker `SIM` EN / ZH (`Δmin`) | Runaway EN / ZH (`Δmax`) | Gate Q Verdict |
|---|---:|---:|---:|---:|---|
| `ref` (`35.93 GiB`) | `0.91%` (ref) | `6.18%` (ref) | `0.9332 / 0.9517` (ref) | `0.00% / 0.00%` (ref) | reference |
| **`bit400`** (`17.06 GiB`) | `0.90%` (`-0.017 pp`) | `5.88%` (`-0.306 pp`) | `0.9320 / 0.9518` (`-0.0012`) | `0.00% / 0.00%` (`0.00 pp`) | **PASS** |
| **`bit300`** (`13.31 GiB`) | `0.89%` (`-0.025 pp`) | `6.30%` (`+0.112 pp`) | `0.9306 / 0.9522` (`-0.0026`) | `0.00% / 0.00%` (`0.00 pp`) | **PASS (default)** |
| `bit200` (`9.56 GiB`) | `0.88%` (`-0.033 pp`) | `6.49%` (`+0.306 pp`) | `0.9324 / 0.9511` (`-0.0008`) | `0.00% / 0.20%` (`+0.20 pp`) | FAIL *(ZH CER `+0.0056 pp` over cap)* |

Teacher-forced hidden-state & logit parity on `256` held-out calibration sequences (`76,603` total rows / `57,372` semantic rows vs `ref`):

| Variant | `final_hidden_cos` (mean) | Main Head Top-1 / Mean KL | 9-Head Residual Mean Top-1 / Mean KL |
|---|---:|---:|---:|
| `bit400` | `0.99805` | `89.75%` / `0.0146` | `81.88%` / `0.0257` |
| `bit300` | `0.99700` | `87.69%` / `0.0206` | `81.12%` / `0.0293` |
| `bit200` | `0.99259` | `83.35%` / `0.0467` | `78.56%` / `0.0433` |

## License & Attribution

Built with Fish Audio. The `gr8` engine code is MIT licensed; Drama 3 model weights and quantized EXLR8 derivatives are subject to the Fish Audio Community License v1.0 (see `LICENSE` and `Notice` in the weights release).
