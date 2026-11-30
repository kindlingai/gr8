#!/bin/bash
# build the M4 drivers. usage: build_m4.sh <arch: 121a (DGX Spark GB10) | 120a (RTX 50xx)> [sim|g6|all|dfl|rs]
# sim / g6 / all: m4sim and g6m4, one binary each that runs every TP width in WIDTHS (default 6; below).
# JOBS: compiles at once (default: the CPU count; each takes under 1 GB).
# m4sim: one GPU, NR simulated ranks. g6m4: one rank on the real fabric (needs libibverbs; Spark only).
# dfl: dfltest and dflreplay only, the DFlash2 drafter step of all ranks on one GPU (engine/ref/dflash2_check.py; the
#      GR8_DFL_BODY_I4 replay of a GR8_DFL_DUMP)
# rs: rstest only, the head kernels of all ranks on one GPU: rejection sampling vs the target distribution.
# dfl and rs build the one width EXTRA names (EXTRA="-DG6_NR=4 -DDEC_S2"; default 6).
# EXTRA=-DG6_MODEL_FLASH=1: the GLM 5.3 Flash geometry (engine/model_geom.h); scripts/build.sh MODEL=flash names the results *_flash.
set -e
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
default_arch=121a
case "${HOSTTYPE:-}" in x86_64|amd64) default_arch=120a ;; esac
A=${1:-$default_arch}
WHAT=${2:-all}
GEN="-gencode=arch=compute_${A},code=sm_${A} ${EXTRA:-}"   # EXTRA: optional nvcc flags, e.g. EXTRA=-DPF_FC2GL=6
CPU=""
[ "$(uname -m)" = aarch64 ] && CPU="-mcpu=neoverse-v2+crypto"
OUT=${OUT:-../../bin}
O=$OUT/obj                 # one object dir per variant (OUT): concurrent flag / NR builds never share objects
mkdir -p $OUT $O
# the old G6_ names of these variables still work
for v in XGRAMMAR XGRAMMAR_LIB NVCC_CACHE NVCC_CACHE_DIR; do o=G6_$v n=GR8_$v; if [ -n "${!o:-}" ] && [ -z "${!n:-}" ]; then export "$n=${!o}"; fi; done
# every compile goes through nvcc_cache.sh (#32): a rebuild compiles only what an edit reaches. GR8_NVCC_CACHE=0: plain nvcc
if [ "${GR8_NVCC_CACHE:-1}" = 0 ]; then NVCC=nvcc; GXX=g++; else NVCC="./nvcc_cache.sh nvcc"; GXX="./nvcc_cache.sh g++"; fi
export GR8_NVCC_CACHE_LOG=$O/nvcc_cache.calls
rm -f $GR8_NVCC_CACHE_LOG
cache_counts() { [ -f $GR8_NVCC_CACHE_LOG ] && echo "nvcc cache: $(grep -c '^hit' $GR8_NVCC_CACHE_LOG) hit, $(grep -c '^miss' $GR8_NVCC_CACHE_LOG) miss, $(grep -c '^pass' $GR8_NVCC_CACHE_LOG) not cacheable"; return 0; }
# the knob table's C API (engine/knobs-rs, gr8_knobs.h): every binary that reads a knob links it. scripts/build.sh
# builds it with cargo
KNOBLIB=../knobs-rs/target/release/libgr8knobs.a
[ -f "$KNOBLIB" ] || { echo "need $KNOBLIB: cargo build --release --features capi --manifest-path engine/knobs-rs/Cargo.toml"; exit 1; }
# the host Rust (engine/Cargo.toml): the S2 scheduling logic (g6sched.h) and the S2 page allocator (g6kvman.h, wrapped
# by s2/pool.h) in one library. Everything that links the knob table links it. scripts/build.sh builds it with cargo
HOSTLIB=../target/release/libg6host.a
[ -f "$HOSTLIB" ] || { echo "need $HOSTLIB: cargo build --release --manifest-path engine/Cargo.toml"; exit 1; }
KNOBS="$KNOBLIB $HOSTLIB -lpthread -ldl -lm"
# the attention TU, its binder and its op table (attn/ops.h): attn.cu + bind.cu + ops_glm.cu (GLM), flash_attn.cu +
# flash_bind.cu + ops_flash.cu (Flash: NoPE MLA + kpool indexer), ds41_attn_dspark.cu + ds41_bind.cu + ops_ds41.cu (DeepSeek-V4.1-Flash-1017:
# ops_ds41.cu is the table that names the ops that exist)
ATTN_CU=../attn/attn.cu; ATTN_BIND_CU=../attn/bind.cu; ATTN_OPS_CU=../attn/ops_glm.cu
case " $EXTRA " in *" -DG6_MODEL_FLASH=1 "*) ATTN_CU=../attn/flash_attn.cu; ATTN_BIND_CU=../attn/flash_bind.cu; ATTN_OPS_CU=../attn/ops_flash.cu ;; esac
case " $EXTRA " in *" -DG6_MODEL_DS41=1 "*) ATTN_CU=../attn/ds41_attn_dspark.cu; ATTN_BIND_CU=../attn/ds41_bind.cu; ATTN_OPS_CU=../attn/ops_ds41.cu ;; esac
if [ "$WHAT" = rs ]; then
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -o $OUT/rstest rstest.cu $KNOBS
  ls -la $OUT/rstest
  cache_counts
  exit 0
fi
nice -n 19 $GXX -O3 -std=c++20 $CPU -pthread -c ../loader/g6pack.cpp -o $O/g6pack.o
# GLM and Flash: the kvchunks VMM regions (GR8_KV_CHUNKS / GR8_GLM53F_KV_CHUNKS), one object for every width
KVC=
if [ "$ATTN_CU" = ../attn/flash_attn.cu ] || [ "$ATTN_CU" = ../attn/attn.cu ]; then
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -c ../attn/kvchunks.cu -o $O/kvchunks.o; KVC="$O/kvchunks.o"
fi
nice -n 19 $GXX -O3 -std=c++20 $CPU -pthread -I/usr/local/cuda/include -c ../loader/devimage.cpp -o $O/devimage.o
if [ "$WHAT" = dsp ]; then
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_CU -o $O/attn.o
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_BIND_CU -o $O/attn_bind.o
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_OPS_CU -o $O/attn_ops.o
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -o $OUT/dfltest dfltest.cu $O/attn.o $O/attn_bind.o $O/attn_ops.o $KVC $O/g6pack.o $O/devimage.o -lcublas $KNOBS
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -o $OUT/dsptest dsptest.cu $O/attn.o $O/attn_bind.o $O/attn_ops.o $KVC $O/g6pack.o $O/devimage.o -lcublas $KNOBS
  ls -la $OUT/dfltest $OUT/dsptest
  cache_counts
  exit 0
fi
if [ "$WHAT" = dfl ]; then
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_CU -o $O/attn.o
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_BIND_CU -o $O/attn_bind.o
  nice -n 19 $NVCC -O3 -std=c++17 $GEN -c $ATTN_OPS_CU -o $O/attn_ops.o
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -o $OUT/dfltest dfltest.cu $O/attn.o $O/attn_bind.o $O/attn_ops.o $KVC $O/g6pack.o $O/devimage.o -lcublas $KNOBS
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -o $OUT/dflreplay dflreplay.cu $O/attn.o $O/attn_bind.o $O/attn_ops.o $KVC $O/g6pack.o $O/devimage.o -lcublas $KNOBS
  ls -la $OUT/dfltest $OUT/dflreplay
  cache_counts
  exit 0
fi
# the Rust pack loader (engine/loader-rs, G6_RS_LOADER) when its library is built. scripts/build.sh builds it with cargo
RSLIB=../loader-rs/target/release/libg6load.a
RSDEF=""
RSLINK=""
if [ -f "$RSLIB" ]; then RSDEF="-DG6_RS_LOADER"; RSLINK="$RSLIB -ldl -lm"; fi
# request grammars (grammar.h): GR8_XGRAMMAR=DIR, an XGrammar source tree (scripts/build.sh finds the one the front end's
# xgrammar crate pins). Its library is built once per object directory (xgrammar_build.sh), or comes prebuilt from
# GR8_XGRAMMAR_LIB. g6m4 then takes --grammar-dir; without GR8_XGRAMMAR a gram request is refused
GRDEF=""
GRLINK=""
if [ -n "${GR8_XGRAMMAR:-}" ] && [ "$WHAT" != sim ]; then
  XLIB=${GR8_XGRAMMAR_LIB:-$O/xgrammar/libxgrammar.a}
  if [ ! -f "$XLIB" ]; then
    [ -z "${GR8_XGRAMMAR_LIB:-}" ] || { echo "GR8_XGRAMMAR_LIB=$GR8_XGRAMMAR_LIB: no such file"; exit 1; }
    bash xgrammar_build.sh "$GR8_XGRAMMAR" "$O/xgrammar" || exit 1
  fi
  GRDEF="-DG6_GRAMMAR=1"
  g++ -O2 -std=c++17 -DG6_GRAMMAR=1 -I"$GR8_XGRAMMAR/include" -I"$GR8_XGRAMMAR/3rdparty/dlpack/include" \
      -I"$GR8_XGRAMMAR/3rdparty/picojson" -c grammar.cc -o $O/grammar.o || exit 1
  GRLINK="$O/grammar.o $XLIB"
  g++ -O2 -std=c++17 -DG6_GRAMMAR=1 -I. -o $OUT/grammar_test tests/grammar_test.cc $GRLINK -lpthread || exit 1
  $OUT/grammar_test || exit 1
fi

# One binary for every TP width. Each width compiles the sources that depend on it (m4sim.cu / g6m4.cu and the
# attn.cu / bind.cu they link) with that width's flags, as a one-width build did, so its kernels are the same ones.
# ld -r joins them into the width's instance; objcopy renames its main g6w<N>_main and makes every other symbol local,
# since the widths define the same names with different code and a global name would be merged across them.
# --force-group-allocation settles the instance's inline functions inside it: the final link would otherwise keep one
# width's copy of each. -fno-gnu-unique (host code only) binds inline variables and the static locals of inline
# functions weak instead of unique, which objcopy cannot make local. Symbols the shared objects (fabric.o, the pack
# loaders, the page allocator) define as well stay global and weak, so the process has one copy of each (fabric.o's
# progress CPU lists). widths.cpp is the main that picks the instance.
WIDTHS=${WIDTHS:-6}
# the flags of width N: the multi-session path (DEC_S2, which g6m4 needs) at every width, and PF_F12 (F12_NE=2 must
# divide the expert blocks per rank: 4 at TP4, 3 at TP6) at 4, except in the Flash build, whose fp16 MoE refuses it
# DS41_MX=48 (DeepSeek build only, default 48): 48 rows a step (g6mx.h), so 8 sessions x DSpark (GR8_DS_MTP=5 + 1) verify rows are one step; 32 or 40 opt down
wflags() {
  local f="-DG6_NR=$1 -DDEC_S2"
  if [ "$ATTN_CU" = ../attn/ds41_attn_dspark.cu ]; then
    case " ${EXTRA:-} " in
      *" -DG6_MX="*) ;;
      *)
        case ${DS41_MX:-48} in
          32|40|48) f="$f -DG6_MX=${DS41_MX:-48}" ;;
          *) echo "DS41_MX=$DS41_MX: 32, 40 or 48" >&2 ;;
        esac ;;
    esac
  fi
  case ${GLM_MX:-} in '') ;; 32|40|48) [ "$ATTN_CU" = ../attn/attn.cu ] && f="$f -DG6_MX=$GLM_MX" ;; *) echo "GLM_MX=$GLM_MX: 32, 40 or 48" >&2 ;; esac
  case " ${F12_WIDTHS:-4} " in *" $1 "*) [ "$ATTN_CU" = ../attn/attn.cu ] && f="$f -DPF_F12" ;; esac   # PF_F12 (fat-CTA prefill fc1): TP4 by default; F12_WIDTHS="4 5" adds TP5; never in the Flash build
  echo "$f"
}
for n in $WIDTHS; do
  case $n in 1|2|3|4|5|6|8) ;; *) echo "WIDTHS: $n is not a TP width (1, 2, 3, 4, 5, 6 or 8)"; exit 2 ;; esac
done
if [ -n "${JOBS:-}" ]; then
  J=$JOBS
else
  J=$(nproc)
  # g6m4.cu / m4sim.cu ptxas peaks near 4 GB per TU on Flash; cap default parallelism to fit host RAM (e.g. 16 GB CI runners)
  if [ -r /proc/meminfo ]; then
    MEM_GIB=$(awk '/^MemTotal:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
    PER_JOB=5
    case " ${EXTRA:-} " in *" -DG6_MODEL_FLASH=1 "*) PER_JOB=6 ;; esac
    MEM_J=$(( MEM_GIB / PER_JOB ))
    [ "$MEM_J" -lt 1 ] && MEM_J=1
    [ "$J" -gt "$MEM_J" ] && J=$MEM_J
  fi
fi
rm -f $O/*.log $O/*.failed
job() {   # job <log> <command..>: in the background, at most J at once; a failure leaves <log>.failed
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n || true; done
  { nice -n 19 "${@:2}" > "$1" 2>&1 || touch "$1.failed"; } &
}
if [ "$WHAT" != sim ]; then job $O/fabric.log $NVCC -O2 -std=c++17 $GEN -c ../comms/fabric.cpp -o $O/fabric.o; fi
INK2=0
QW38=0
HY4=0
ERNIE55=0
case " $EXTRA " in *" -DG6_MODEL_INK2=1 "*) INK2=1 ;; esac
case " $EXTRA " in *" -DG6_MODEL_QW38=1 "*) QW38=1 ;; esac
case " $EXTRA " in *" -DG6_MODEL_HY4=1 "*) HY4=1 ;; esac
case " $EXTRA " in *" -DG6_MODEL_ERNIE55=1 "*) ERNIE55=1 ;; esac
if [ "$INK2" = 1 ] && [ -z "$RSDEF" ]; then echo "build_m4.sh: Inkling-2-Small needs the Rust loader ($RSLIB): it plans the image from the checkpoint"; exit 1; fi
if [ "$QW38" = 1 ] && [ -z "$RSDEF" ]; then echo "build_m4.sh: Qwen3.8-Flash-Next needs the Rust loader ($RSLIB): it plans the image from the release"; exit 1; fi
if [ "$HY4" = 1 ] && [ -z "$RSDEF" ]; then echo "build_m4.sh: Hy4-flash needs the Rust loader ($RSLIB): it plans the image from the release"; exit 1; fi
if [ "$ERNIE55" = 1 ] && [ -z "$RSDEF" ]; then echo "build_m4.sh: ERNIE-5.5-Flash needs the Rust loader ($RSLIB): it plans the image from the release"; exit 1; fi
for n in $WIDTHS; do
  F="$GEN $(wflags $n) -Xcompiler -fno-gnu-unique"
  if [ "$INK2" = 1 ]; then   # Inkling-2-Small: its own drivers (ink2_sim.cu, ink2_m4.cu) hold every kernel; no attn objects
    if [ "$WHAT" != g6 ]; then job $O/m4sim.w$n.log $NVCC -O2 -std=c++17 $F -Xcompiler -ffp-contract=off $RSDEF -c ink2_sim.cu -o $O/m4sim.w$n.o; fi
    if [ "$WHAT" != sim ]; then job $O/g6m4.w$n.log $NVCC -O2 -std=c++17 $F -Xcompiler -ffp-contract=off $RSDEF -c ink2_m4.cu -o $O/g6m4.w$n.o; fi
    continue
  fi
  if [ "$QW38" = 1 ]; then   # Qwen3.8-Flash-Next: its own drivers (qw38_sim.cu, qw38_m4.cu) hold every kernel; no attn objects
    if [ "$WHAT" != g6 ]; then job $O/m4sim.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c qw38_sim.cu -o $O/m4sim.w$n.o; fi
    if [ "$WHAT" != sim ]; then job $O/g6m4.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c qw38_m4.cu -o $O/g6m4.w$n.o; fi
    continue
  fi
  if [ "$HY4" = 1 ]; then    # Tencent Hy4-flash: its own drivers (hy4_sim.cu, hy4_m4.cu) hold every kernel; no attn objects
    if [ "$WHAT" != g6 ]; then job $O/m4sim.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c hy4_sim.cu -o $O/m4sim.w$n.o; fi
    if [ "$WHAT" != sim ]; then job $O/g6m4.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c hy4_m4.cu -o $O/g6m4.w$n.o; fi
    continue
  fi
  if [ "$ERNIE55" = 1 ]; then # ERNIE-5.5-Flash: its own drivers (ernie55_sim.cu, ernie55_m4.cu) hold every kernel; no attn objects
    if [ "$WHAT" != g6 ]; then job $O/m4sim.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c ernie55_sim.cu -o $O/m4sim.w$n.o; fi
    if [ "$WHAT" != sim ]; then job $O/g6m4.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c ernie55_m4.cu -o $O/g6m4.w$n.o; fi
    continue
  fi
  job $O/attn.w$n.log $NVCC -O3 -std=c++17 $F -c $ATTN_CU -o $O/attn.w$n.o
  job $O/attn_bind.w$n.log $NVCC -O3 -std=c++17 $F -c $ATTN_BIND_CU -o $O/attn_bind.w$n.o
  job $O/attn_ops.w$n.log $NVCC -O3 -std=c++17 $F -c $ATTN_OPS_CU -o $O/attn_ops.w$n.o
  if [ "$WHAT" != g6 ]; then job $O/m4sim.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF -c m4sim.cu -o $O/m4sim.w$n.o; fi
  if [ "$WHAT" != sim ]; then job $O/g6m4.w$n.log $NVCC -O2 -std=c++17 $F $RSDEF $GRDEF -c g6m4.cu -o $O/g6m4.w$n.o; fi
done
wait
cat $O/*.log
if ls $O/*.failed > /dev/null 2>&1; then echo "build_m4.sh failed: $(cd $O && ls *.failed | sed 's/\.log\.failed//')"; exit 1; fi
SHARED="$O/g6pack.o $O/devimage.o ${KVC%% *} $KNOBLIB $HOSTLIB"
if [ "$WHAT" != sim ]; then SHARED="$SHARED $O/fabric.o"; fi
if [ -n "$RSDEF" ]; then SHARED="$SHARED $RSLIB"; fi
nm --defined-only -g $SHARED 2> /dev/null | awk 'NF == 3 { print $3 }' | sort -u > $O/shared.syms
inst() {   # inst <bin> <width>: $O/<bin>.w<width>.i.o, the width's instance of <bin>
  local b=$O/$1.w$2
  local attn="$O/attn.w$2.o $O/attn_bind.w$2.o $O/attn_ops.w$2.o"
  [ "$INK2" = 1 ] || [ "$QW38" = 1 ] || [ "$HY4" = 1 ] || [ "$ERNIE55" = 1 ] && attn=""
  ld -r --force-group-allocation -o $b.r.o $b.o $attn
  objcopy --redefine-sym main=g6w$2_main --redefine-sym g6_width_create=g6w$2_create $b.r.o
  nm --defined-only -g $b.r.o | awk 'NF == 3 { print $3 }' | sort -u | comm -12 - $O/shared.syms > $b.weak
  { echo g6w$2_main; nm --defined-only -g $b.r.o | awk '$3 == "g6w'"$2"'_create" { print $3 }'; cat $b.weak; } > $b.keep
  objcopy --keep-global-symbols=$b.keep --weaken-symbols=$b.weak $b.r.o $b.i.o
}
if [ "$WHAT" != g6 ]; then
  I=""
  for n in $WIDTHS; do inst m4sim $n; I="$I $O/m4sim.w$n.i.o"; done
  nice -n 19 $NVCC -O2 -std=c++17 $GEN -DM4SIM -o $OUT/m4sim widths.cpp $I $O/g6pack.o $O/devimage.o $KVC $RSLINK $KNOBS -lcublas -lcublasLt
  ls -la $OUT/m4sim
fi
if [ "$WHAT" != sim ]; then
  I=""
  for n in $WIDTHS; do inst g6m4 $n; I="$I $O/g6m4.w$n.i.o"; done
  nice -n 19 $NVCC -O2 -std=c++17 $GEN $GRDEF -o $OUT/g6m4 widths.cpp $I $O/fabric.o $O/g6pack.o $O/devimage.o $KVC $GRLINK $RSLINK $KNOBS -lcublas -lcublasLt -libverbs
  if [ -n "$GRDEF" ]; then echo "g6m4: request grammars (XGrammar) linked"; fi
  if [ -n "$RSDEF" ]; then echo "g6m4: Rust pack loader linked"; else echo "g6m4: no $RSLIB, C++ pack loader only"; fi
  ls -la $OUT/g6m4
fi
cache_counts
echo "TP widths: $WIDTHS"