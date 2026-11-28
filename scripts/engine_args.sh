# The engine command line. The per-box supervisor (tools/launch) sources this file. ./gr8 knobs lists
# the knobs. docs/SETTINGS.md explains every engine variable and flag.
#
# GR8_MODEL picks the model: glm53 (unset), glm53f, GLM-5.3-Flash (bin/g6m4_flash, TP 4 or 2), ds41, DeepSeek-V4.1-Flash-1017
# (bin/g6m4_ds41, TP 4; docs/DEEPSEEK.md), ink2, Inkling-2-Small (bin/g6m4_ink2, TP 6 or 4), or pseudo, the pseudo engine (bin/g6pseudo, frontend/pseudo-engine).
#
#   engine_defaults          needs TP (4, 6, 3, 5, 2 or 8); sets every knob that is unset to its default for this TP. An unset CAP
#                            follows SHARE_LIMIT, so the KV pool keeps the same physical pages per rank (share_cap below)
#   engine_env               sets ENGINE_ENV, the engine environment for every rank (K=V words), and ENGINE_BIN, the
#                            engine under bin/ for KV_FORMAT (g6m4, or g6m4-int4 for int4)
#   engine_args R RANK_PACKS AUX_PACKS HOME [EPOCH]
#                            prints the arguments that follow `--proxy-cpu N` for rank R. RANK_PACKS holds
#                            rank<R>.{manifest.json,pack} (unused with V2_DENSE: the release is the model), AUX_PACKS
#                            the drafter and QO packs, HOME is GR8_WORK_DIR
#                            (the s2/ directory), EPOCH the S2 epoch. SET_ID, when set, adds --set-id.
#   flash_donor_budget [KIB] GLM-5.3-Flash: the whole GiB this box lends a KV node next to the serve (below)

# The registry owns dispatch and per-TP metadata; profiles below own geometry-specific tuning.
_model_registry=$(cd "$(dirname "${BASH_SOURCE[0]}")/../tools/launch" && pwd)/models.py
model_field() { python3 "$_model_registry" get "${GR8_MODEL:-glm53}" "$@"; }
_engine_profile=$(model_field engine_profile) || return 2
_engine_binary=$(model_field engine) || return 2
case $_engine_profile in glm|flash|ds41|ink2|qw38|hy4|embed|tts|pseudo) ;;
  *) echo "unknown engine profile: $_engine_profile" >&2; return 2 ;;
esac

# share_cap P: the CAP that gives P physical KV pages per rank at this SHARE_LIMIT. Each rank holds the first
# SHARE_LIMIT tokens of a session (64 per page) and 1/TP of the rest.
share_cap() {
  [ $(( SHARE_LIMIT / 64 )) -le "$1" ] || { echo "engine_defaults: SHARE_LIMIT $SHARE_LIMIT is more than the $(( $1 * 64 )) tokens a rank's KV pool holds at TP=$TP" >&2; return 2; }
  echo $(( SHARE_LIMIT + ($1 - SHARE_LIMIT / 64) * 64 * TP ))
}

# int4_pages FP8_PAGES: the pages a rank holds with the int4 KV row (KV_FORMAT=int4) in the memory FP8_PAGES take with the
# fp8 row, everything that grows with CAP counted (docs/KV4.md, Capacity). TP=4 is measured on boots; TP=3 and TP=6 are
# the model's estimates.
int4_pages() {
  case $TP:$1 in
    2:768) echo 1056 ;;    # 1056 int4 pages/rank = 131,072 CAP (128K) at SHARE_LIMIT=4096 (~2.0 GiB live headroom after decode/prefill weight reclaim; --cap 172032 fits with GR8_MEM_MIN=1)
    4:2280) echo 2390 ;;   # measured against fp8 at 1,920 pages, and not re-measured since the drafter's prefill shares
                           # the target's scratch: int4 keeps the memory of 1,981 fp8 pages
    3:1941) echo 2480 ;;
    6:2026) echo 2440 ;;
    6:3307) echo 3940 ;;
    *) echo "engine_defaults: no int4 page count for $1 fp8 pages at TP=$TP: set CAP" >&2; return 2 ;;
  esac
}
# dispram_bonus_pages: extra physical KV pages per rank funded by DISPRAM_BYTES (the cluster-wide minimum free bytes
# probed from Kindling OS dispramd across all ranks), with an 8% safety margin over analytical per-page growth (docs/KV4.md).
dispram_bonus_pages() {
  local bytes=${DISPRAM_BYTES:-0}
  [ "${DISPRAM:-0}" = 1 ] && [[ $bytes =~ ^[0-9]+$ ]] && [ "$bytes" -gt 0 ] || { echo 0; return 0; }
  local row=656
  [ "${KV_FORMAT:-fp8}" = int4 ] && row=416
  local per_page=$(( (78 * 64 * row + 21 * 64 * 132 + 64 * TP * (3 * (row + 132) + 9840)) * 108 / 100 ))
  echo $(( bytes / per_page ))
}
# pool_cap P: the default CAP from P fp8 pages a rank, or their int4 equivalent, plus any dispramd page bonus
pool_cap() {
  local p=$1 base_cap cap bonus
  if [ "${KV_FORMAT:-fp8}" = int4 ]; then p=$(int4_pages "$1") || return 2; fi
  base_cap=$(share_cap "$p") || return 2
  bonus=$(dispram_bonus_pages)
  if [ "$bonus" -gt 0 ]; then
    cap=$(share_cap $(( p + bonus ))) || return 2
    if [ "$cap" -gt 1048576 ] && [ "$base_cap" -le 1048576 ]; then
      cap=$(( SHARE_LIMIT + ((1048576 - SHARE_LIMIT) / (64 * TP)) * 64 * TP ))
    fi
    echo "$cap"
  else
    echo "$base_cap"
  fi
}

# EXTRA_ENV with each old G6_ name as its GR8_ name, so an override under the old name and a default here are one
# variable to the engine (the knob table refuses both names with different values)
read -ra _extra <<< "${EXTRA_ENV:-}"
EXTRA_ENV=""
for _w in ${_extra[@]+"${_extra[@]}"}; do
  [[ $_w == G6_* ]] && _w=GR8_${_w#G6_}
  EXTRA_ENV="$EXTRA_ENV${EXTRA_ENV:+ }$_w"
done

# tp4_default KNOB VALUE: KNOB=VALUE unless KNOB is set or EXTRA_ENV already carries GR8_KNOB
tp4_default() {
  [ -n "${!1:-}" ] && return 0
  case " ${EXTRA_ENV:-} " in *" GR8_$1="*) return 0 ;; esac
  printf -v "$1" %s "$2"
}

# GLM-5.3-Flash under --serve takes no CP, prefix reuse or PF_OWN (engine/runtime/g6m4.cu refuses them). DFLASH=1 (TP=4,
# the default): a session alone drafts with the DFlash2 drafter, SPEC_ADAPT on with it. MTP=1 for sessions sharing steps.
# SESS: 2..8 share decode steps and the CAP pool, each with its own KDA state slots (docs/FLASH.md, Several sessions);
# 8 at TP=4, 4 at TP=3 and TP=2 with KV_FORMAT=int4; otherwise 1 at TP=2 and TP=1. TP=2 INT4 with SESS >= 2
# defaults to MTP=3, S2_SHARED_WATERFILL=1 and S2_SHARED_WF_MARGIN=0.02. A round of SESS x (MTP + 1) rows must fit
# the engine's 32. CAP is a 262,144-token request plus a page for the guard rows (2 at MTP=1). Only the 11 DSA layers and
# the MTP layer keep KV, 1,664 B a token each (928 B with KV_FORMAT=int4), and without CP every rank holds the whole
# context: about 5.2 GB a rank at any TP (2.9 GB with int4; docs/FLASH.md, Context). With one session SHARE_LIMIT only sets the front end's default max_tokens.
flash_defaults() {
  case $TP in 4|3|2|1) ;; *) echo "engine_defaults: TP=$TP; GLM-5.3-Flash wants 4, 3, 2 or 1" >&2; return 2 ;; esac
  local k
  for k in REUSE PF_OWN; do
    [ "${!k:-0}" = 0 ] || { echo "engine_defaults: $k=${!k}: GLM-5.3-Flash has no $k" >&2; return 2; }
  done
  [ "${DFLASH:-0}" = 0 ] || [ "$TP" != 3 ] || { echo "engine_defaults: DFLASH=1: GLM-5.3-Flash runs its DFlash2 drafter at TP=4, TP=2 and TP=1" >&2; return 2; }
  local mtp_set=${MTP:+1}
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-262208}; READY_TMO=${READY_TMO:-1800}
  case $TP in
    4) SESS=${SESS:-8} ;;
    3) SESS=${SESS:-4} ;;
    2) if [ "${KV_FORMAT:-fp8}" = int4 ]; then SESS=${SESS:-4}; else SESS=${SESS:-1}; fi ;;
    *) SESS=${SESS:-1} ;;
  esac
  case $SESS in [1-8]) ;; *) echo "engine_defaults: SESS=$SESS: GLM-5.3-Flash serves 1 to 8 sessions" >&2; return 2 ;; esac
  if [ "$TP" = 2 ] && [ "${KV_FORMAT:-fp8}" = int4 ] && [ "$SESS" -ge 2 ]; then
    tp4_default S2_SHARED_WATERFILL 1
    local _wf_eff=${S2_SHARED_WATERFILL:-0}
    case " ${EXTRA_ENV:-} " in *" GR8_S2_SHARED_WATERFILL=1 "*) _wf_eff=1 ;; *" GR8_S2_SHARED_WATERFILL=0 "*) _wf_eff=0 ;; esac
    if [ "$_wf_eff" = 1 ]; then
      tp4_default S2_SHARED_WF_MARGIN 0.02
      [ -n "$mtp_set" ] || MTP=3
    fi
  fi
  MTP=${MTP:-1}
  [ "$SESS" = 1 ] || [ $((SESS * (MTP + 1))) -le 32 ] ||
    { echo "engine_defaults: SESS=$SESS MTP=$MTP: a round of $((SESS * (MTP + 1))) rows; GLM-5.3-Flash steps hold 32" >&2; return 2; }
  # DFLASH: on at TP=4, TP=2 and TP=1, where the drafter's 8 KV heads split evenly across the ranks (the supervisor
  # turns it off, with a notice, when no drafter is given)
  case $TP in 4|2|1) DFLASH=${DFLASH:-1} ;; *) DFLASH=${DFLASH:-0} ;; esac
  S2PORT=${S2PORT:-7341}; SPEC_ADAPT=${SPEC_ADAPT:-$DFLASH}; PF_OWN=0; REUSE=0
  flash_donor_defaults
}

# A KV node next to the Flash serve: FLASH_KV_DONATE_GIB > 0 lends at most that many GiB of this box to a
# ./gr8 kv up --lazy-lock node once the serve has booted. FLASH_KV_GROWTH_GIB is what the serve may still allocate after
# boot; it has no default because it is not measured yet. FLASH_KV_GROUP is the mentat group the node serves (the cluster
# that borrows from it, not this serve's), also without a default. FLASH_CAP_POLICY=protected: the configured CAP's memory is
# never lent. borrow-idle (needs a donation): the KV pool in chunks (GR8_GLM53F_KV_CHUNKS=1), every chunk but one lent to
# the node once the serve has been idle FLASH_KV_IDLE_S (default 60), recalled before a request that needs it is
# admitted (the request waits for the recall; s2/flash_lend.h).
num_ok() { [[ $1 =~ ^[0-9]+([.][0-9]+)?$ ]]; }
flash_donor_defaults() {
  FLASH_KV_DONATE_GIB=${FLASH_KV_DONATE_GIB:-0}; FLASH_CAP_POLICY=${FLASH_CAP_POLICY:-protected}
  num_ok "$FLASH_KV_DONATE_GIB" || { echo "engine_defaults: FLASH_KV_DONATE_GIB=$FLASH_KV_DONATE_GIB: want GiB" >&2; return 2; }
  case $FLASH_CAP_POLICY in
    protected) ;;
    borrow-idle)
      [ "$FLASH_KV_DONATE_GIB" = 0 ] && { echo "engine_defaults: FLASH_CAP_POLICY=borrow-idle needs FLASH_KV_DONATE_GIB > 0 (a KV node to lend to)" >&2; return 2; }
      FLASH_KV_IDLE_S=${FLASH_KV_IDLE_S:-60}
      [[ $FLASH_KV_IDLE_S =~ ^[0-9]+$ ]] && [ "$FLASH_KV_IDLE_S" -ge 1 ] || { echo "engine_defaults: FLASH_KV_IDLE_S=$FLASH_KV_IDLE_S: want whole seconds >= 1" >&2; return 2; } ;;
    *) echo "engine_defaults: FLASH_CAP_POLICY=$FLASH_CAP_POLICY: want protected or borrow-idle" >&2; return 2 ;;
  esac
  [ "$FLASH_KV_DONATE_GIB" = 0 ] && return 0
  num_ok "${FLASH_KV_GROWTH_GIB:-}" || { echo "engine_defaults: FLASH_KV_DONATE_GIB=$FLASH_KV_DONATE_GIB needs FLASH_KV_GROWTH_GIB, the GiB the serve may still allocate after boot (not measured yet)" >&2; return 2; }
  [ -n "${FLASH_KV_GROUP:-}" ] || { echo "engine_defaults: FLASH_KV_DONATE_GIB=$FLASH_KV_DONATE_GIB needs FLASH_KV_GROUP, the mentat group of the cluster that borrows the node (not this serve's)" >&2; return 2; }
  return 0
}
# flash_donor_budget [KIB]: FLASH_KV_DONATE_GIB, or less when MemAvailable (KIB, else /proc/meminfo, read after the
# serve booted) - FLASH_KV_GROWTH_GIB - KV_MIN_FREE_GB (the node's own floor, 10) is less; whole GiB, 0 = no node.
flash_donor_budget() {
  local kib=${1:-}
  [ "${FLASH_KV_DONATE_GIB:-0}" = 0 ] && { echo 0; return 0; }
  [ -n "$kib" ] || kib=$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)
  num_ok "$kib" || { echo "flash_donor_budget: MemAvailable $kib: want KiB" >&2; return 2; }
  awk -v kib="$kib" -v g="${FLASH_KV_GROWTH_GIB:-0}" -v r="${KV_MIN_FREE_GB:-10}" -v w="$FLASH_KV_DONATE_GIB" \
    'BEGIN { b = kib / 1048576 - g - r; if (b > w) b = w; if (b < 0) b = 0; printf "%d\n", b }'
}

# DeepSeek-V4.1-Flash-1017 (docs/DEEPSEEK.md): TP 4 only; CP, DFlash2 and PF_OWN remain off.
# REUSE=1 by default: prefix reuse through the DS41 snapshot cache. MTP stays 0: the DSpark drafts are GR8_DS_MTP (DS41_TUNED below).
# SESS 1..32 sessions, 5 by default: with GR8_DS_MTP=5 a round of 5 x 6 rows fits the default build's 32 rows a step (8 sessions need
# DS41_MX=48 at build). CAP: the tokens of one session; every session holds its own attention, index and Engram slab of CAP rows, and
# five slabs of the full 1,048,576-token context (MAX_POS) leave a rank under GR8_MEM_MIN, so 262,144 by default. The KV row is 890 B
# a token a rank (CA 288 B + ICA 68 B at 2.5 rows a token).
# READY_TMO: the 289 GB of routed experts load from disk; the worst boot
# seen was 807 s, so 1800. Each DeepSeek-only variable is a GR8_DS_* engine variable in EXTRA_ENV (GR8_DS_ENGRAM=0
# turns Engram off, which gives wrong logits: use it only to diagnose).
ds41_defaults() {
  case $TP in 4) ;; *) echo "engine_defaults: TP=$TP; DeepSeek-V4.1-Flash-1017 wants 4" >&2; return 2 ;; esac
  local k
  for k in DFLASH PF_OWN SPEC_ADAPT; do
    [ "${!k:-0}" = 0 ] || { echo "engine_defaults: $k=${!k}: DeepSeek-V4.1-Flash-1017 has no $k" >&2; return 2; }
  done
  case ${REUSE:-0} in 0|1) ;; *) echo "engine_defaults: REUSE=${REUSE}: DeepSeek-V4.1-Flash-1017 needs REUSE=0 or 1" >&2; return 2 ;; esac
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-262144}; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-0}; SESS=${SESS:-5}
  # CHUNK: the prompt rows a main step takes (the DS41 serve path runs the prompt as decode steps). 8 gives 140-145 prompt
  # tok/s on the ring against about 37 at 1; the engine takes 1..8 and dies at parse time on more (the MoE slots)
  CHUNK=${CHUNK:-8}
  case $CHUNK in [1-8]) ;; *) echo "engine_defaults: CHUNK=$CHUNK: DeepSeek-V4.1-Flash-1017 takes 1 to 8 prompt rows a step" >&2; return 2 ;; esac
  # EAGER=1 drops --graph (the engine runs each step eagerly): for the first run of an op that has never been captured on a GPU
  EAGER=${EAGER:-0}
  case $EAGER in 0|1) ;; *) echo "engine_defaults: EAGER=$EAGER: 0 (one captured graph a step) or 1 (eager, no --graph)" >&2; return 2 ;; esac
  case $MTP in [0-5]) ;; *) echo "engine_defaults: MTP=$MTP: DeepSeek-V4.1-Flash-1017 drafts 0 to 5 (the DSpark block)" >&2; return 2 ;; esac
  case $SESS in [1-9]|[12][0-9]|3[0-2]) ;; *) echo "engine_defaults: SESS=$SESS: DeepSeek-V4.1-Flash-1017 serves 1 to 32 sessions" >&2; return 2 ;; esac
  [ $((SESS * (MTP + 1))) -le 32 ] ||
    { echo "engine_defaults: SESS=$SESS MTP=$MTP: a round of $((SESS * (MTP + 1))) rows; DeepSeek-V4.1-Flash-1017 steps hold 32" >&2; return 2; }
  # The DS41 serve path: MTP 0, split 0, no --prefill (engine_args() passes none); prompts take the W-row prefill
  # (GR8_DS_PREFILL_*), which several sessions need (below). Engram is off unless the box sets
  # EXTRA_ENV='GR8_DS_ENGRAM=1 GR8_DS_ENGRAM_PREFIX=/path/PREFIX' (the token ring of ds41_engram_ops.cuh covers one session from position 0,
  # MTP 0; the sidecar PREFIX.engram.* must be on every rank, same path; with GR8_DS_MTP=k also in EXTRA_ENV the engine refuses unless
  # GR8_DS_ENGRAM_MTP=1 is there too, g6m4.cu). g6m4_ds41 dies at parse time on the rest; refusing here
  # saves a boot. Each line below goes when the engine takes the setting (DSpark serve, per-session attention buffers);
  # test_models.py holds the refusals.
  [ "$MTP" = 0 ] || { echo "engine_defaults: MTP=$MTP: DeepSeek-V4.1-Flash-1017 serves with MTP=0 (DSpark serve is not built)" >&2; return 2; }
  # EXACT=1 (exact output): the old prefill stack (layers 0..20 on the range-A path, two lanes, W 4096, GR8_DS_SH_TC unset = 0).
  # The default is the release stack: the v2 sequence-parallel prefill (GR8_DS_PF_V2=1, docs/DEEPSEEK.md), whose tensor-core
  # shared expert (GR8_DS_SH_TC=1) changes output bits; v2 BF16 projections stay on the stock reductions (GR8_DS_PF_V2_BF16_TC=0).
  # EXTRA_ENV GR8_DS_PF_V2=0 or GR8_DS_MHC_ROW_SHARD=1 (the 1M-context setup) selects the old stack;
  # EXTRA_ENV GR8_DS_PF_V2_BF16_TC=7 opts into tensor-core BF16 projections, which change output bits.
  EXACT=${EXACT:-0}
  case $EXACT in 0|1) ;; *) echo "engine_defaults: EXACT=$EXACT: 0 (the release stack, v2 prefill) or 1 (exact output, the old prefill)" >&2; return 2 ;; esac
  local kv kvs engram=0 prefix=0 pmin=2 dsmtp=5 pw= old=$EXACT w16k=1
  read -ra kvs <<<"${EXTRA_ENV:-}"
  for kv in ${kvs[@]+"${kvs[@]}"}; do
    case $kv in
      GR8_DS_PF_V2=0) old=1 ;;
      GR8_DS_PF_V2_W16K=0) w16k=0 ;;
      GR8_DS_MHC_ROW_SHARD=1) old=1 ;;
      GR8_DS_PREFILL_MIN=[0-9]*) pmin=${kv#*=} ;;
      GR8_DS_MTP=[0-5]) dsmtp=${kv#*=} ;;
      GR8_DS_PREFILL_W=[0-9]*) pw=${kv#*=} ;;
      GR8_DEC_SPLIT=0) ;;
      GR8_DEC_SPLIT=*) echo "engine_defaults: $kv: DeepSeek-V4.1-Flash-1017 serves at GR8_DEC_SPLIT=0" >&2; return 2 ;;
      GR8_DS_ENGRAM=1) engram=1 ;;
      GR8_DS_ENGRAM_PREFIX=?*) prefix=1 ;;
    esac
  done
  # W: 12288-row chunks on v2 (8192 when GR8_DS_PF_V2_W16K=0), 4096 on the old path; EXTRA_ENV GR8_DS_PREFILL_W wins
  [ -n "$pw" ] || { [ "$old" = 1 ] && pw=4096 || { [ "$w16k" = 1 ] && pw=12288 || pw=8192; }; }
  # Engram ON needs the sidecar PREFIX (the engine dies at parse time without it)
  [ "$engram" = 0 ] || [ "$prefix" = 1 ] ||
    { echo "engine_defaults: GR8_DS_ENGRAM=1 needs GR8_DS_ENGRAM_PREFIX=/path/PREFIX in EXTRA_ENV (the Engram sidecar, PREFIX.engram.*)" >&2; return 2; }
  # SESS 2..32: one attention / index / Engram slab per session (CAP rows each), and every prompt of 2+ tokens on the W-row prefill, so a
  # step of several sessions has the same rows per session (g6m4.cu refuses the same at parse time). With the DSpark draft
  # (GR8_DS_MTP=k) a round of up to 8 sessions is one step: min(SESS, 8) x (k + 1) verify rows and min(SESS, 8) x 5 draft rows within the engine's 48 (GR8_MX);
  # above 8 active sessions S2 dynamically switches to MTP=0 (1 row per session).
  [ "$SESS" = 1 ] || [ "$pmin" -ge 2 ] ||
    { echo "engine_defaults: SESS=$SESS: DeepSeek-V4.1-Flash-1017 serves several sessions only with GR8_DS_PREFILL_MIN>=2 (and GR8_DS_PREFILL_W) in EXTRA_ENV" >&2; return 2; }
  local dsmtp_sess=$(( SESS < 8 ? SESS : 8 ))
  [ "$SESS" = 1 ] || [ "$dsmtp" = 0 ] || { [ $((dsmtp_sess * (dsmtp + 1))) -le 48 ] && [ $((dsmtp_sess * 5)) -le 48 ]; } ||
    { echo "engine_defaults: SESS=$SESS GR8_DS_MTP=$dsmtp: a round of $((dsmtp_sess * (dsmtp + 1))) verify rows; DeepSeek-V4.1-Flash-1017 steps hold 48" >&2; return 2; }
  # DS41_TUNED: the DSpark drafts with Engram, the W-row prefill (the prefill stack below) with its reduce-scatter and direct-send collectives,
  # and the decode and prefill kernel paths that give the same bytes as their defaults. Measured together at TP4 (RigMark, reasoning
  # effort low, thermal-capped clocks): decode code 33.8 -> 77.8 tok/s, prose 33.7 -> 49.7, 8K prefill 149 -> 2,023 tok/s against
  # SESS=1 and none of these. GR8_DS_ATTN_TC=1 puts the attention projections of a prefill chunk on the tensor-core MXFP8 GEMM: 8K
  # prefill 2,102 -> 3,288 tok/s, 2 / 4 stream aggregates 51 / 72 -> 87 / 113 tok/s; same operands, another summation order, so
  # the partials' bytes change (the tokens at temperature 0 did not). GR8_DS_MOE_TC=1 runs the routed experts of a prefill chunk on
  # the block-scaled tensor cores with MXFP8 activations: 8K prefill 3,265 -> 3,820 tok/s, 32K 3,375 -> 3,920, decode unchanged;
  # the expert outputs move by about 5% RMS (E4M3 rounding). W = 4096 with GR8_DS_PF_POOL=4: 32K prefill +4.6% over W = 1024, 8K
  # within the boot spread. GR8_DS_SRC_FAST=3: decode +3.4 to +3.8% (bit 1 gives the same bytes; bit 2 sums in another order, the
  # qeval answers did not change). GR8_DS_MOE_PDL=1: decode +0.6 to +1.4%. GR8_DS41_ADMIT_KEEP_SCRATCH=1: a request starts 12-17 ms
  # sooner. GR8_DS41_PUB16=1 and GR8_DS41_GV_QUAD=1: a decode round -0.9 to -1.3% and -1.6 to -1.8%, the same bytes. A variable
  # EXTRA_ENV names keeps its value; GR8_DS_ATTN_PW and GR8_DS41_IDX_PW follow GR8_DS_PREFILL_W.
  # GR8_DS_COMP_FP4=1: the compressed KV rows are kept as packed FP4 (288 B, not 1,024 B BF16) and layer 20's BF16 copy is gone,
  # the same values, so the same bytes out: 0 of 75 qeval outputs differ on 2 boot pairs, 2.1-2.9 GiB a box more free at ready
  # (5 x 262,144), a prefix snapshot at about 1M 882 MiB a rank instead of 3,134 (measured), one-chat decode within the
  # boot spread. EXTRA_ENV GR8_DS_COMP_FP4=0 keeps the BF16 rows.
  # A 4096-row prefill quantum with 16 decode rounds keeps chats writing during a long new prompt.
  # The caller may override either in EXTRA_ENV or with S2_DECODE_PF / S2_DECODE_ROUNDS; cap the quantum at W.
  local dpf=${S2_DECODE_PF:-$((pmin == 0 ? 0 : (pw < 4096 ? pw : 4096)))}
  local effective_dpf=$dpf rounds=
  for kv in ${kvs[@]+"${kvs[@]}"}; do
    case $kv in GR8_S2_DECODE_PF=*) effective_dpf=${kv#*=} ;; esac
  done
  # No implicit decode burst when interleaving is disabled. An explicit rounds setting still wins.
  if [ -n "${S2_DECODE_ROUNDS:-}" ]; then rounds=GR8_S2_DECODE_ROUNDS=$S2_DECODE_ROUNDS
  elif [ "${effective_dpf:-0}" -gt 0 ]; then rounds=GR8_S2_DECODE_ROUNDS=16; fi
  # The prefill stack: 12,288-row v2 default, layer-20 bounded-replay tail hoist, direct quarter publish / dual unpack, and
  # stock BF16 router, ratio-2 compressor and indexer/cmp_wkv reductions (GR8_DS_PF_V2_BF16_TC=0).
  # The release stack (default): v2 for layers 0..20 of a W-row chunk on one lane with the 128-row late
  # tail, the tensor-core shared expert v2's FFN reads, v2's own-row gate, its two-rail stripe at 1 MiB and its pipelined
  # attention core; Engram's pread pool at 64 threads (where io_uring is denied); the persistent attention GEMM tile; S2
  # admits a queued burst at one boundary and serves a prompt tail first. The old stack (EXACT=1): two lanes, nothing else.
  # The engine runs the old path, with one log line, where v2's conditions fail (a trellis release, an EXTRA_ENV word).
  local pfs
  if [ "$old" = 1 ]; then pfs="GR8_DS_PF_LANES=2"
  else
    pfs="GR8_DS_PF_V2=1 GR8_DS_PF_LANES=1 GR8_DS_PF_TAIL=128 GR8_DS_SH_TC=1 GR8_DS_PF_V2_GATE_RO=1 GR8_DS_PF_V2_STRIPE_MIN=1048576"
    pfs="$pfs GR8_DS_PF_V2_ATTN_PIPE=1 GR8_DS_ENGRAM_IO_THREADS=64 GR8_DS_ATTN_TC_TILE=2 GR8_S2_ADMIT_HOLD=${S2_ADMIT_HOLD:-1} GR8_S2_TAIL_FIRST=1"
    pfs="$pfs GR8_DS_PF_V2_L20_TAIL=1 GR8_DS_PF_V2_SEND_FFN_OPT=3 GR8_DS_PF_V2_BF16_TC=0"
    [ "$pw" -gt 8192 ] && pfs="$pfs GR8_DS_PF_V2_W16K=1"
  fi
  # Park finished chats in their session slots instead of copying their state through the prefix cache.
  # Explicit park overrides win below. Keep disabled-cache spellings out of the default, including the old alias
  # after this file's G6_ -> GR8_ normalization.
  REUSE=${REUSE:-1}
  local park= cache_mib_zero=0 word
  for word in ${EXTRA_ENV:-}; do
    case ${word%%=*} in
      GR8_DS_CACHE_MIB|G6_DS41_CACHE_MIB|GR8_DS41_CACHE_MIB)
        [ "${word#*=}" != 0 ] || cache_mib_zero=1 ;;
    esac
  done
  if [ "$REUSE" = 1 ] && [ "$SESS" -ge 2 ] && [ "$cache_mib_zero" = 0 ]; then park=GR8_DS_PARK=1; fi
  DS41_TUNED=
  for kv in GR8_DS_MTP=5 GR8_DS_ENGRAM_MTP=1 GR8_DS_PREFILL_MIN=2 GR8_DS_PREFILL_W=$pw GR8_DS_ATTN_PW=$pw GR8_DS41_IDX_PW=$pw GR8_S2_DECODE_PF=$dpf \
      $rounds $pfs GR8_DS_PF_RS=1 GR8_DS_PF_DIRECT=1 GR8_DS_PF_GATHER=1 GR8_DS_PF_LATE_FINAL=1 GR8_DS_WAIT_K=2 GR8_DS_DEC_STAGE=1 \
      GR8_DS_ATTN_CPA=1 GR8_DS_DSP_GV=1 GR8_DS_RO_ORDER=1 GR8_DS_GATE_RO=1 GR8_DS_ENGRAM_LOOKAHEAD=1 GR8_DS_ATTN_TC=1 \
      GR8_DS_MOE_TC=1 GR8_DS_PF_POOL=4 GR8_DS_SRC_FAST=3 GR8_DS_MOE_PDL=1 GR8_DS41_ADMIT_KEEP_SCRATCH=1 GR8_DS41_PUB16=1 \
      GR8_DS41_GV_QUAD=1 GR8_DS_COMP_FP4=1 $park; do
    case " ${EXTRA_ENV:-} " in *" ${kv%%=*}="*) ;; *) DS41_TUNED="$DS41_TUNED$kv " ;; esac
  done
  S2PORT=${S2PORT:-7341}; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0
}

# Inkling-2-Small: TP 6 or 4, MTP 0 to 7 drafts a round from the checkpoint's drafter layers (0, the default: no
# drafter), no DFlash2, no prefill stack: a
# prompt runs as CHUNK-row steps. CAP: the tokens of one session; every session holds its own pages of the 8
# full-attention layers. EAGER=1 drops --graph.
ink2_defaults() {
  case $TP in 6|4) ;; *) echo "engine_defaults: TP=$TP; Inkling-2-Small wants 6 or 4" >&2; return 2 ;; esac
  local k
  for k in DFLASH PF_OWN SPEC_ADAPT; do
    [ "${!k:-0}" = 0 ] || { echo "engine_defaults: $k=${!k}: Inkling-2-Small has no $k" >&2; return 2; }
  done
  case ${REUSE:-0} in 0|1) ;; *) echo "engine_defaults: REUSE=${REUSE}: Inkling-2-Small needs REUSE=0 or 1" >&2; return 2 ;; esac
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-262144}; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-0}; SESS=${SESS:-4}
  CHUNK=${CHUNK:-8}
  case $CHUNK in [1-8]) ;; *) echo "engine_defaults: CHUNK=$CHUNK: Inkling-2-Small takes 1 to 8 prompt rows a step" >&2; return 2 ;; esac
  EAGER=${EAGER:-0}
  case $EAGER in 0|1) ;; *) echo "engine_defaults: EAGER=$EAGER: 0 (--graph) or 1 (eager, no --graph)" >&2; return 2 ;; esac
  case $MTP in [0-7]) ;; *) echo "engine_defaults: MTP=$MTP: Inkling-2-Small drafts 0 to 7 tokens a round" >&2; return 2 ;; esac
  case $SESS in [1-8]) ;; *) echo "engine_defaults: SESS=$SESS: Inkling-2-Small serves 1 to 8 sessions" >&2; return 2 ;; esac
  S2PORT=${S2PORT:-7341}; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=${REUSE:-0}
}

# Qwen3.8-Flash-Next: TP 1, 2, 3 or 4, hybrid 36 GDN + 12 QSA full-attention layers, layer-1 PLE NVMe store,
# weight paging (PTAB=0|1|2) and live scaling (`./gr8 qw38 scale` with g6layout + GR8_KV_REWIDTH).
qw38_defaults() {
  case $TP in 1|2|3|4) ;; *) echo "engine_defaults: TP=$TP; Qwen3.8-Flash-Next wants 1, 2, 3 or 4" >&2; return 2 ;; esac
  local k
  for k in DFLASH PF_OWN SPEC_ADAPT; do
    [ "${!k:-0}" = 0 ] || { echo "engine_defaults: $k=${!k}: Qwen3.8-Flash-Next has no $k" >&2; return 2; }
  done
  case ${REUSE:-0} in 0|1) ;; *) echo "engine_defaults: REUSE=${REUSE}: Qwen3.8-Flash-Next needs REUSE=0 or 1" >&2; return 2 ;; esac
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-65536}; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-0}
  case $TP in
    1) SESS=${SESS:-2} ;;
    *) SESS=${SESS:-4} ;;
  esac
  CHUNK=${CHUNK:-8}
  case $CHUNK in [1-8]) ;; *) echo "engine_defaults: CHUNK=$CHUNK: Qwen3.8-Flash-Next takes 1 to 8 prompt rows a step" >&2; return 2 ;; esac
  EAGER=${EAGER:-0}
  case $EAGER in 0|1) ;; *) echo "engine_defaults: EAGER=$EAGER: 0 (--graph) or 1 (eager, no --graph)" >&2; return 2 ;; esac
  case $MTP in [0-5]) ;; *) echo "engine_defaults: MTP=$MTP: Qwen3.8-Flash-Next drafts 0 to 5 tokens a round" >&2; return 2 ;; esac
  case $SESS in [1-8]) ;; *) echo "engine_defaults: SESS=$SESS: Qwen3.8-Flash-Next serves 1 to 8 sessions" >&2; return 2 ;; esac
  S2PORT=${S2PORT:-7341}; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=${REUSE:-0}
}

# The pseudo engine: no KV pool to size, MTP, drafter or fabric. CAP bounds a request's prompt plus max_tokens.
pseudo_defaults() {
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-202752}; READY_TMO=${READY_TMO:-60}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
  MTP=0; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=0
}

engine_defaults() {
  local _defaults _key _value
  _defaults=$(model_field tp-defaults "$TP") || return 2
  while IFS='=' read -r _key _value; do
    [ -n "$_key" ] || continue
    [ -n "${!_key:-}" ] || printf -v "$_key" %s "$_value"
  done <<< "$_defaults"
  [ "$_engine_profile" = flash ] && { flash_defaults; return; }
  [ "$_engine_profile" = ds41 ] && { ds41_defaults; return; }
  [ "$_engine_profile" = ink2 ] && { ink2_defaults; return; }
  [ "$_engine_profile" = qw38 ] && { qw38_defaults; return; }
  [ "$_engine_profile" = hy4 ] && { hy4_defaults; return; }
  [ "$_engine_profile" = embed ] && { embed_defaults; return; }
  [ "$_engine_profile" = tts ] && { tts_defaults; return; }
  [ "$_engine_profile" = pseudo ] && { pseudo_defaults; return; }
  local _cap_set=${CAP:+1} _base_p=0; DISPRAM_MIN_BYTES=0
  case $TP in
    4) SHARE_LIMIT=${SHARE_LIMIT:-32768}; _base_p=2280; CAP=${CAP:-$(pool_cap 2280)} || return 2; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-2}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
       DFLASH=${DFLASH:-1}; SPEC_ADAPT=${SPEC_ADAPT:-$DFLASH}; PF_OWN=${PF_OWN:-4}; REUSE=${REUSE:-1}
       # the window-2 fc1 split on every MoE layer at M > 1 (bit-exact, measured at TP=4); 0 turns it off, and
       # GR8_TR3_W2ALL in EXTRA_ENV keeps its own value
       case " ${EXTRA_ENV:-} " in *" GR8_TR3_W2ALL="*) ;; *) TR3_W2ALL=${TR3_W2ALL:-1} ;; esac
       # the decode options measured at TP=4 (#85 draft head, #86 shared-expert overlap, #87 attention set, the decode
       # buckets and indexer, S2 scheduling, prefill selx); 0 turns one off, and a GR8_ name in EXTRA_ENV keeps its own value
       tp4_default ROUTE_OVL 1; [ "$MTP" = 0 ] || tp4_default DRAFT_HEAD_I4 1
       tp4_default ATTN_SC2 4; tp4_default ATTN_SC2_TR 2; tp4_default ATTN_CTX2 4; tp4_default ATTN_CTX3 2
       tp4_default ATTN_SEL2 16; tp4_default IDX_GRP 16; tp4_default ATTN_QT 1; tp4_default ATTN_FRONT 1
       tp4_default IDX_VEC 1; tp4_default DEC_BK 2048; tp4_default DEC_BK_MAX 2048; [ "$MTP" = 0 ] || tp4_default S2_ADAPT 1
       tp4_default S2_DECODE_PF 4096; tp4_default S2_ADMIT_HOLD 1; tp4_default PF_SELX_CTX 53248
       # bit-exact decode, prefill and DFlash2 kernel variants (#542; KL=0, +9.9% 32K / +8.4% 128K prefill at TP=4);
       # DFL_DEDUP and DFL_REUSE_MIN only with DFLASH=1 (the engine refuses GR8_DFL_DEDUP=1 without --dflash-manifest)
       tp4_default DEC_DENSE_OPT 1; tp4_default DTR_EXACT_OPT 1; tp4_default MOE_RTR_FIN_OPT 1
       tp4_default TR3_WIDE4 1; tp4_default PF_ATTN_OPT 1; tp4_default PF_DENSE_OPT 1
       tp4_default PF_ISGRT_CLEAN 1; [ "${DFLASH:-0}" = 0 ] || { tp4_default DFL_DEDUP 1; tp4_default DFL_REUSE_MIN 0; }
       tp4_default L2PF 31; tp4_default PF_GEMMF32 1
       [ "$MTP" = 0 ] || { tp4_default MTP_L2PF 3; tp4_default MTP_LASTROW 1; tp4_default DRAFT_HEAD2 1; }
       # batch-budgeted MoE union cap (#548): 48 = nearly lossless default; 32 = faster concurrency; 0 = uncapped
       tp4_default MOE_UNION_CAP 48
       if [ "${KV_FORMAT:-fp8}" = int4 ]; then
         tp4_default KV4_SC 4; tp4_default KV4_SC_TR 2; tp4_default KV4_QT 1; tp4_default KV4_CTX 2; tp4_default KV4_FUSE_ROT 1
         case " ${EXTRA_ENV:-} " in *" GR8_ATTN_FLIP=1 "*) ;; *) tp4_default CP_ONECHAIN 1 ;; esac
         tp4_default KV4_FOLD 1
         local _fold_eff=${KV4_FOLD:-0}
         case " ${EXTRA_ENV:-} " in *" GR8_KV4_FOLD=1 "*) _fold_eff=1 ;; *" GR8_KV4_FOLD=0 "*) _fold_eff=0 ;; esac
         if [ "$_fold_eff" = 1 ]; then tp4_default KV4_TC 1; fi
         # the prefix-reuse grid: 64-row page hits instead of 4,096-row cold cells (docs/SETTINGS.md).
         # REUSE_GRID=0 rolls it back; GR8_REUSE_GRID in EXTRA_ENV keeps its own value, and GR8_REUSE_ALIGN=0
         # there takes no grid
         if [ "$REUSE" = 1 ]; then
           case " ${EXTRA_ENV:-} " in *" GR8_REUSE_ALIGN=0 "*|*" G6_REUSE_ALIGN=0 "*) ;; *) tp4_default REUSE_GRID 64 ;; esac
         fi
       fi ;;
    6) SHARE_LIMIT=${SHARE_LIMIT:-131072}
       if [ "${KV_FORMAT:-fp8}" = int4 ]; then   # 614,400 is 3,307 fp8 pages a rank at 131072 and 2,026 at 32768
         if [ "$SHARE_LIMIT" = 131072 ]; then _base_p=3307; CAP=${CAP:-$(pool_cap 3307)} || return 2; else _base_p=2026; CAP=${CAP:-$(pool_cap 2026)} || return 2; fi
       else [[ "$SHARE_LIMIT" = 32768 || "$SHARE_LIMIT" = 131072 ]] && CAP=${CAP:-614400} || { _base_p=2026; CAP=${CAP:-$(pool_cap 2026)}; } || return 2; fi; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-2}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
       # DFLASH=1: the DFlash2 drafter with its body replicated on every rank (dflash.cuh dfl::REP; the drafter
       # converted per rank in the replicated layout, --drafter). Off unless set
       DFLASH=${DFLASH:-0}; SPEC_ADAPT=${SPEC_ADAPT:-$DFLASH}; PF_OWN=${PF_OWN:-3}; REUSE=${REUSE:-1}
       tp4_default DEC_BK_MAX 2048; tp4_default L2PF 31; tp4_default PF_GEMMF32 1
       [ "$MTP" = 0 ] || { tp4_default MTP_L2PF 3; tp4_default MTP_LASTROW 1; tp4_default DRAFT_HEAD2 1; }
       tp4_default DEC_DENSE_OPT 1; tp4_default DTR_EXACT_OPT 1; tp4_default MOE_RTR_FIN_OPT 1
       tp4_default TR3_WIDE4 1; tp4_default PF_ATTN_OPT 1; tp4_default PF_DENSE_OPT 1; tp4_default PF_ISGRT_CLEAN 1
       tp4_default MOE_UNION_CAP 48 ;;
    3) SHARE_LIMIT=${SHARE_LIMIT:-32768}; _base_p=1941; CAP=${CAP:-$(pool_cap 1941)} || return 2; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-2}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
       [ "${DFLASH:-0}" = 0 ] || { echo "engine_defaults: DFLASH=1 at TP=3: the drafter's 8 KV heads do not split three ways" >&2; return 2; }
       DFLASH=0; SPEC_ADAPT=${SPEC_ADAPT:-0}; PF_OWN=${PF_OWN:-1}; REUSE=${REUSE:-1} ;;
    5) [ "${KV_FORMAT:-fp8}" = fp8 ] || [ -n "${CAP:-}" ] || { echo "engine_defaults: KV_FORMAT=$KV_FORMAT at TP=5: no TP5 int4 page count; set CAP" >&2; return 2; }
       SHARE_LIMIT=${SHARE_LIMIT:-32768}; _base_p=1981; CAP=${CAP:-$(pool_cap 1981)} || return 2; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-2}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
       # 1,981 pages a rank = TP4's default (not boot-proven at TP5; a rank holds about 1/5 of the experts, so more fit)
       [ "${DFLASH:-0}" = 0 ] || { echo "engine_defaults: DFLASH=1 at TP=5: the drafter's 8 KV heads do not split five ways" >&2; return 2; }
       # PF_OWN=3: cold 8K prefill 1,554 tok/s against 935 with 1, at the same CAP; decode within 1 %
       DFLASH=0; SPEC_ADAPT=${SPEC_ADAPT:-0}; PF_OWN=${PF_OWN:-3}; REUSE=${REUSE:-1}
       tp4_default DEC_BK_MAX 2048; tp4_default L2PF 31; tp4_default PF_GEMMF32 1
       [ "$MTP" = 0 ] || { tp4_default MTP_L2PF 3; tp4_default MTP_LASTROW 1; tp4_default DRAFT_HEAD2 1; }
       tp4_default DEC_DENSE_OPT 1; tp4_default DTR_EXACT_OPT 1; tp4_default MOE_RTR_FIN_OPT 1
       tp4_default TR3_WIDE4 1; tp4_default PF_ATTN_OPT 1; tp4_default PF_DENSE_OPT 1; tp4_default PF_ISGRT_CLEAN 1
       tp4_default MOE_UNION_CAP 48 ;;
    2) SHARE_LIMIT=${SHARE_LIMIT:-4096}; _base_p=768; CAP=${CAP:-$(pool_cap 768)} || return 2; READY_TMO=${READY_TMO:-1800}; MTP=${MTP:-1}; SESS=${SESS:-4}; S2PORT=${S2PORT:-7341}
       DFLASH=${DFLASH:-1}; SPEC_ADAPT=${SPEC_ADAPT:-$DFLASH}; PF_OWN=${PF_OWN:-1}; REUSE=${REUSE:-1}
       [ -z "${V2_DENSE:-}" ] || KVB=${KVB:-fp8}
       case " ${EXTRA_ENV:-} " in *" GR8_TR3_W2ALL="*) ;; *) TR3_W2ALL=${TR3_W2ALL:-1} ;; esac
       # TP=2 omits duplicate INT4 head copies (DRAFT_HEAD_I4, DRAFT_HEAD2, DFL_HEAD_I4) to save ~0.68 GB/rank;
       # native INT4 DFlash2 packs (--int4 body --int4-codebooks 1) keep the drafter in INT4 (~714 MiB/rank).
       tp4_default ROUTE_OVL 1
       tp4_default QA_SPLIT 2; tp4_default IDXQ_SPLIT 1
       [ "$MTP" = 0 ] || tp4_default MTP_SPLIT 1
       tp4_default ATTN_SC2 4; tp4_default ATTN_SC2_TR 2; tp4_default ATTN_CTX2 4; tp4_default ATTN_CTX3 2
       tp4_default ATTN_SEL2 16; tp4_default IDX_GRP 16; tp4_default ATTN_QT 1; tp4_default ATTN_FRONT 1
       tp4_default IDX_VEC 1; tp4_default DEC_BK 4096; tp4_default DEC_BK_MAX 4096; [ "$MTP" = 0 ] || tp4_default S2_ADAPT 1
       tp4_default S2_DECODE_PF 1024; tp4_default S2_ADMIT_HOLD 1; tp4_default PF_SELX_CTX 53248
       tp4_default DEC_DENSE_OPT 1; tp4_default DTR_EXACT_OPT 1; tp4_default MOE_RTR_FIN_OPT 1
       tp4_default TR3_WIDE4 1; tp4_default PF_ATTN_OPT 1; tp4_default PF_DENSE_OPT 1
       tp4_default PF_ISGRT_CLEAN 1
       if [ "${DFLASH:-0}" != 0 ]; then
         tp4_default DFL_DEDUP 1; tp4_default DFL_REUSE_MIN 0
         [ "${SPEC_ADAPT:-0}" = 0 ] || tp4_default SPEC_K0 1
       fi
       tp4_default L2PF 31; tp4_default PF_GEMMF32 1
       [ "$MTP" = 0 ] || { tp4_default MTP_L2PF 3; tp4_default MTP_LASTROW 1; }
       tp4_default MOE_UNION_CAP 48
       if [ "${KV_FORMAT:-fp8}" = int4 ]; then
         if [ "$SESS" -ge 2 ]; then
           tp4_default S2_SHARED_WATERFILL 1
           local _wf_eff=${S2_SHARED_WATERFILL:-0}
           case " ${EXTRA_ENV:-} " in *" GR8_S2_SHARED_WATERFILL=1 "*) _wf_eff=1 ;; *" GR8_S2_SHARED_WATERFILL=0 "*) _wf_eff=0 ;; esac
           if [ "$_wf_eff" = 1 ]; then
             tp4_default S2_SHARED_WF_MARGIN 0.02
           fi
         fi
         tp4_default KV4_SC 4; tp4_default KV4_SC_TR 2; tp4_default KV4_QT 1; tp4_default KV4_CTX 2; tp4_default KV4_FUSE_ROT 1
         case " ${EXTRA_ENV:-} " in *" GR8_ATTN_FLIP=1 "*) ;; *) tp4_default CP_ONECHAIN 1 ;; esac
         tp4_default KV4_FOLD 1
         local _fold_eff=${KV4_FOLD:-0}
         case " ${EXTRA_ENV:-} " in *" GR8_KV4_FOLD=1 "*) _fold_eff=1 ;; *" GR8_KV4_FOLD=0 "*) _fold_eff=0 ;; esac
         if [ "$_fold_eff" = 1 ]; then tp4_default KV4_TC 1; fi
         if [ "$REUSE" = 1 ]; then
           case " ${EXTRA_ENV:-} " in *" GR8_REUSE_ALIGN=0 "*|*" G6_REUSE_ALIGN=0 "*) ;; *) tp4_default REUSE_GRID 64 ;; esac
         fi
       fi ;;
    8) # eight boxes on one switch, the mesh fabric (PR #139 TP8 arm + TP4/v1.5.0 bit-exact opts)
       [ "${KV_FORMAT:-fp8}" = fp8 ] || [ -n "${CAP:-}" ] || { echo "engine_defaults: KV_FORMAT=$KV_FORMAT at TP=8: no TP8 int4 page count; set CAP" >&2; return 2; }
       SHARE_LIMIT=${SHARE_LIMIT:-32768}; _base_p=2784; CAP=${CAP:-$(pool_cap 2784)} || return 2; READY_TMO=${READY_TMO:-3600}; MTP=${MTP:-2}; SESS=${SESS:-8}; S2PORT=${S2PORT:-7341}
       DFLASH=${DFLASH:-0}; SPEC_ADAPT=${SPEC_ADAPT:-$DFLASH}; PF_OWN=${PF_OWN:-3}; REUSE=${REUSE:-1}
       case " ${EXTRA_ENV:-} " in *" GR8_TR3_W2ALL="*) ;; *) TR3_W2ALL=${TR3_W2ALL:-1} ;; esac
       tp4_default ROUTE_OVL 1; [ "$MTP" = 0 ] || tp4_default DRAFT_HEAD_I4 1
       tp4_default ATTN_SC2 4; tp4_default ATTN_SC2_TR 2; tp4_default ATTN_CTX2 4; tp4_default ATTN_CTX3 2
       tp4_default ATTN_SEL2 16; tp4_default IDX_GRP 16; tp4_default ATTN_QT 1; tp4_default ATTN_FRONT 1
       tp4_default IDX_VEC 1; tp4_default DEC_BK 2048; tp4_default DEC_BK_MAX 2048; [ "$MTP" = 0 ] || tp4_default S2_ADAPT 1
       tp4_default S2_DECODE_PF 4096; tp4_default S2_ADMIT_HOLD 1; tp4_default PF_SELX_CTX 53248
       tp4_default L2PF 31; tp4_default PF_GEMMF32 1
       [ "$MTP" = 0 ] || { tp4_default MTP_L2PF 3; tp4_default MTP_LASTROW 1; tp4_default DRAFT_HEAD2 1; }
       tp4_default DEC_DENSE_OPT 1; tp4_default DTR_EXACT_OPT 1; tp4_default MOE_RTR_FIN_OPT 1
       tp4_default TR3_WIDE4 1; tp4_default PF_ATTN_OPT 1; tp4_default PF_DENSE_OPT 1; tp4_default PF_ISGRT_CLEAN 1
       [ "${DFLASH:-0}" = 0 ] || { tp4_default DFL_DEDUP 1; tp4_default DFL_REUSE_MIN 0; }
       tp4_default MOE_UNION_CAP 0
       local _wf_eff=${S2_SHARED_WATERFILL:-0}
       case " ${EXTRA_ENV:-} " in *" GR8_S2_SHARED_WATERFILL=1 "*) _wf_eff=1 ;; *" GR8_S2_SHARED_WATERFILL=0 "*) _wf_eff=0 ;; esac
       if [ "$_wf_eff" = 1 ]; then
         tp4_default CP_STEP_ROWS $(( SESS * (MTP + 1) )); tp4_default CP_STEP_KFIT 0
       else
         tp4_default CP_STEP_ROWS 8; tp4_default CP_STEP_KFIT 1
       fi
       case " ${EXTRA_ENV:-} " in *" GR8_ATTN_FLIP=1 "*) ;; *) tp4_default CP_ONECHAIN 1 ;; esac ;;
    *) echo "engine_defaults: TP=$TP; want 4, 6, 3, 5, 2 or 8" >&2; return 2 ;;
  esac
  if [ -z "$_cap_set" ] && [ "$_base_p" -gt 0 ] && [ "${DISPRAM:-0}" = 1 ] && [[ ${DISPRAM_BYTES:-0} =~ ^[0-9]+$ ]] && [ "${DISPRAM_BYTES:-0}" -gt 0 ]; then
    local _p=$_base_p _base_cap _added _row=656 _analytical
    if [ "${KV_FORMAT:-fp8}" = int4 ]; then _p=$(int4_pages "$_base_p") || return 2; _row=416; fi
    _base_cap=$(share_cap "$_p") || return 2
    _added=$(( (CAP - _base_cap) / (64 * TP) ))
    if [ "$_added" -gt 0 ]; then
      _analytical=$(( 78 * 64 * _row + 21 * 64 * 132 + 64 * TP * (3 * (_row + 132) + 9840) ))
      DISPRAM_MIN_BYTES=$(( ((_added * _analytical) / 2097152) * 2097152 ))
    fi
  fi
}

# The engine environment for every rank (docs/SETTINGS.md has each variable). Prefill: 64-row attention tiles, dense
# attention up to 8192 tokens of context and the indexer's sparse attention past it, reduce-scatter in place of
# all-reduce with o_proj writing into the send slot, two lanes on two streams, attention and cuBLAS in 1024-row chunks,
# the residual hash on the GPU, and GR8_PF_OWN as the attention ownership. Decode: two step
# graphs split at layer 3, one scratch shared with prefill. KV: the first SHARE_LIMIT tokens replicated on every rank
# and later pages spread across ranks (CP), every staged page checked against a HASH2 hash.
# TP=4 defaults GR8_PF_OWN to 4. OWN=3 needs the 13 GB full-head QO pack on every rank, and that pack does not fit next to
# a 90 GB TP=4 rank pack. OWN=4 runs the same attention over two head pairs, with the pair weights rolled in per layer
# (about 1.3-1.4 GB of device memory plus 84 MB pinned per rank). About 1.4 KB per position of it scales with QP_CTX.
# GLM-5.3-Flash: the prefill speed stack at top-k 8 (docs/FLASH.md). GR8_PF_RS, GR8_PF_OWN and CP stay off; EXTRA_ENV=GR8_CP=1
# turns CP on with R = SHARE_LIMIT (docs/FLASH.md).
flash_env() {
  ENGINE_BIN=$_engine_binary; [ "${KV_FORMAT:-fp8}" = int4 ] && ENGINE_BIN=$_engine_binary-int4
  # TP=4: mHC sequence-parallel (partials reduce-scatter, each owner runs mHC on its rows, the rows all-gather), which
  # sends a quarter of the bytes and replaces the peer-partial staging: 8K prefill 2,151 -> 2,533 tok/s. And the routed
  # experts on the expert tiles (GR8_PF_WT), which need the router unsplit: 8K 2,818 -> 2,963 with the G9 scan below.
  # GR8_GLM53F_PF_SP_X16: an MoE layer's all-gathered MLP input as FP16 rows (byte-equal), about +1.5%
  local sp=0 stage=1 rsplit=1
  [ "$TP" = 4 ] && sp=1 stage=0 rsplit=0
  [ "$TP" = 1 ] && rsplit=0   # one rank: no router to split
  ENGINE_ENV="GR8_CP=0 GR8_CP_R=$SHARE_LIMIT GR8_PF_RS=0 GR8_PF_OWN=0 GR8_GLM53F_PF_POOL_OWNER=0 GR8_FPF_P1=0 GR8_FPF_DSA_P1=0 \
GR8_FPF_ATTN_P1=0 GR8_GLM53F_PF_SPARSE_MLA=1 GR8_GLM53F_PF_SPARSE_MLA_512=1 \
GR8_GLM53F_PF_SPARSE_MLA_V2=1 GR8_GLM53F_PF_SPARSE_MLA_H16C=1 GR8_PF_DTR8=1 GR8_GLM53F_PF_SHFP8=1 GR8_PF_FC2V2=1 GR8_GLM53F_PF_KDA_WS=1 \
GR8_GLM53F_PF_DSA_FULL_GV=1 GR8_PF_ROUTER_SPLIT=$rsplit GR8_GLM53F_PF_DSA_F16GEMM=1 GR8_GLM53F_PF_PREWARM=1 GR8_GLM53F_PF_MHC_STAGE=1 GR8_GLM53F_PF_MHC_FUSE=2 \
GR8_GLM53F_PF_STAGE_ASYNC=$stage GR8_GLM53F_PF_SP=$sp GR8_GLM53F_PF_SP_X16=$sp"
  # the G9 KDA scan (a precision arm, not the same bytes as the scan it replaces) at every width: TP=4 8K prefill
  # 2,533 -> 2,818 tok/s, speedbench quality guard 30/30
  ENGINE_ENV="$ENGINE_ENV GR8_GLM53F_KDA_SCAN=1 GR8_GLM53F_KDA_VS=2"
  # FLASH_CAP_POLICY=borrow-idle: the KV pool in chunks, lent once idle (the supervisor adds GR8_GLM53F_KV_LEDGER, the box's)
  if [ "${FLASH_CAP_POLICY:-protected}" = borrow-idle ]; then
    ENGINE_ENV="$ENGINE_ENV GR8_GLM53F_KV_CHUNKS=1 GR8_GLM53F_KV_LEND_MS=$((${FLASH_KV_IDLE_S:-60} * 1000))"
  fi
  # FLASH_CACHE: session checkpoints at prefill quantum boundaries (docs/FLASH.md), off unless set
  if [ -n "${FLASH_CACHE:-}" ] && [ "$FLASH_CACHE" != off ]; then
    ENGINE_ENV="$ENGINE_ENV GR8_GLM53F_CACHE=$FLASH_CACHE"
    [ -n "${FLASH_STATE_BUDGET_MIB:-}" ] && ENGINE_ENV="$ENGINE_ENV GR8_GLM53F_STATE_BUDGET_MIB=$FLASH_STATE_BUDGET_MIB"
  fi
  # with DFLASH=1, a checkpoint hit inside the drafter's window keeps the drafter (DFL_REUSE, on with FLASH_CACHE; the
  # engine's default) after DFL_REUSE_MIN warm-up rows (docs/FLASH.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${DFL_REUSE:+ GR8_DFL_REUSE=$DFL_REUSE}${DFL_REUSE_MIN:+ GR8_DFL_REUSE_MIN=$DFL_REUSE_MIN}"
  # its KV_STORE on a group lease: when it gives segments to other groups (KV_SHARE_WHEN; docs/SETTINGS.md)
  ENGINE_ENV="$ENGINE_ENV${KV_SHARE_WHEN:+ GR8_KV_SHARE_WHEN=$KV_SHARE_WHEN}"
  # GR8_PF_STRIPE at the engine default at TP=3 and TP=4 (on: large prefill writes use both rails, or at TP=3 the devices
  # on the other PCIe root); TP=4 8K prefill 2,965 -> 3,067 tok/s. TP=2 keeps it off
  [ "$TP" = 2 ] && ENGINE_ENV="$ENGINE_ENV GR8_PF_STRIPE=0"
  # while sessions decode: S2_DECODE_ROUNDS decode rounds per prefill quantum, quanta of S2_DECODE_PF rows (#402).
  # Without them a long prompt holds the other sessions to one decode round per 8,192-row quantum. TP=2, a 240K prompt
  # beside seven 600-token requests: 32 rounds and 1,024 rows bring the short ones from 232 s to 65 s (alone ~40 s)
  # and the long one from 201 s to 249 s. TP 3 and 4 are not measured: 8 rounds, whole quanta
  local drounds=8 dpf=
  [ "$TP" -le 2 ] && drounds=32 dpf=1024
  dpf=${S2_DECODE_PF:-$dpf}
  ENGINE_ENV="$ENGINE_ENV GR8_S2_DECODE_ROUNDS=${S2_DECODE_ROUNDS:-$drounds}${dpf:+ GR8_S2_DECODE_PF=$dpf}"
  ENGINE_ENV="$ENGINE_ENV${S2_SHARED_WATERFILL:+ GR8_S2_SHARED_WATERFILL=$S2_SHARED_WATERFILL}${S2_SHARED_WF_MARGIN:+ GR8_S2_SHARED_WF_MARGIN=$S2_SHARED_WF_MARGIN}"
  ENGINE_ENV="$ENGINE_ENV${DISPRAM:+ GR8_DISPRAM=$DISPRAM}"
  ENGINE_ENV="$ENGINE_ENV ${EXTRA_ENV:-}"
}

# DeepSeek-V4.1-Flash-1017: no GLM prefill stack (GR8_PF_*), no CP; the DeepSeek-only GR8_DS_* variables come in EXTRA_ENV.
ds41_env() {
  ENGINE_BIN=$_engine_binary
  # g6m4 turns the GLM-5.3 replicated-GEMV splits on at NR > 1 for any build that is not Flash (g6m4.cu: GR8_QA_SPLIT 2, GR8_IDXQ_SPLIT 1,
  # GR8_MTP_SPLIT 1 with --mtp); on DeepSeek TP 4 that asserts in Fabric::init (fabric.cpp) after "layers bound". So all three are 0 unless QA_SPLIT, IDXQ_SPLIT, MTP_SPLIT say otherwise; the plan's env is the same on every rank.
  # DEC_BK defaults to CAP: one decode graph bucket. The DS41 step reads the live context from its step cell at run time and never the
  # bucket (ds41_step.cuh; the bucket only picks the graph), so the 16384..CAP buckets held identical graphs: 425 a rank at the
  # default 5 sessions and 262,144, 832 at 8 sessions and 1,048,576. One bucket keeps 89 and 124, the same answers and speed, and
  # 3.6-3.8 GiB (262,144) and 8.1-8.7 GiB (8 x 1,048,576) a box more free memory at ready (GBK, 11-03).
  ENGINE_ENV="GR8_CP=0 GR8_PF_RS=0 GR8_PF_OWN=0 GR8_PF_POOL_OWNER=0 GR8_DEC_BK=${DEC_BK:-$CAP} GR8_QA_SPLIT=${QA_SPLIT:-0} GR8_IDXQ_SPLIT=${IDXQ_SPLIT:-0} GR8_MTP_SPLIT=${MTP_SPLIT:-0} ${KV_SHARE_WHEN:+GR8_KV_SHARE_WHEN=$KV_SHARE_WHEN }${DS41_TUNED:-}${EXTRA_ENV:-}"
}

# Inkling-2-Small: none of the GLM or DeepSeek engine variables; EXTRA_ENV passes through.
ink2_env() {
  ENGINE_BIN=$_engine_binary
  ENGINE_ENV="${EXTRA_ENV:-}"
}

# Tencent Hy4-flash: text-only 1M-context DSA+SWA gated MLA + 4-stream iHC + NVMe Engram + pmcgx MoE.
hy4_defaults() {
  case $TP in 1|2) ;; *) echo "engine_defaults: TP=$TP; Hy4-flash wants TP=1 or TP=2" >&2; return 2 ;; esac
  SHARE_LIMIT=${SHARE_LIMIT:-32768}; CAP=${CAP:-1048576}; READY_TMO=${READY_TMO:-1800}; MTP=0
  case $TP in
    1) SESS=${SESS:-4} ;;
    2) SESS=${SESS:-8} ;;
  esac
  CHUNK=${CHUNK:-8}; EAGER=${EAGER:-0}
  S2PORT=${S2PORT:-7341}; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=${REUSE:-0}
}

hy4_env() {
  ENGINE_BIN=$_engine_binary
  ENGINE_ENV="${KV_FORMAT:+GR8_HY4_KV_FORMAT=$KV_FORMAT }${EXTRA_ENV:-}"
}

# Dense multimodal embeddings (g6embed): TP=1, direct Unix socket to g6front-rs (no S2 shim or KV cache).
embed_defaults() {
  case $TP in 1) ;; *) echo "engine_defaults: TP=$TP; embed (g6embed) wants TP=1" >&2; return 2 ;; esac
  CAP=${CAP:-16384}; MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}; READY_TMO=${READY_TMO:-600}
  SESS=${SESS:-1}; SHARE_LIMIT=${SHARE_LIMIT:-16384}
  S2PORT=${S2PORT:-7341}; MTP=0; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=0
}

embed_env() {
  ENGINE_BIN=$_engine_binary
  ENGINE_ENV="${EXTRA_ENV:-}"
}

# Native Drama 3 TTS (g6tts): TP=1, direct Unix socket to g6front-rs (no S2 shim).
tts_defaults() {
  case $TP in 1) ;; *) echo "engine_defaults: TP=$TP; tts (g6tts) wants TP=1" >&2; return 2 ;; esac
  CAP=${CAP:-4096}; MAX_MODEL_LEN=${MAX_MODEL_LEN:-$CAP}; READY_TMO=${READY_TMO:-600}
  SESS=${SESS:-8}; SHARE_LIMIT=${SHARE_LIMIT:-$CAP}
  S2PORT=${S2PORT:-7341}; MTP=0; DFLASH=0; SPEC_ADAPT=0; PF_OWN=0; REUSE=0
}

tts_env() {
  ENGINE_BIN=$_engine_binary
  ENGINE_ENV="${EXTRA_ENV:-}"
}

# Qwen3.8-Flash-Next: passes PTAB (GR8_PTAB=0|1|2) and EXTRA_ENV through.
qw38_env() {
  ENGINE_BIN=$_engine_binary
  ENGINE_ENV="${PTAB:+GR8_PTAB=$PTAB }${EXTRA_ENV:-}"
}

engine_env() {
  if [ "${KV4_FOLD:-0}" = 1 ] && { [ "$(model_field kv4_fold)" != 1 ] || [ "${KV_FORMAT:-fp8}" != int4 ]; }; then
    echo "engine_env: KV4_FOLD=1 requires glm53 int4 KV" >&2; return 2
  fi
  [ "$_engine_profile" = flash ] && { flash_env; return 0; }
  [ "$_engine_profile" = ds41 ] && { ds41_env; return 0; }
  [ "$_engine_profile" = ink2 ] && { ink2_env; return 0; }
  [ "$_engine_profile" = qw38 ] && { qw38_env; return 0; }
  [ "$_engine_profile" = hy4 ] && { hy4_env; return 0; }
  [ "$_engine_profile" = embed ] && { embed_env; return 0; }
  [ "$_engine_profile" = tts ] && { tts_env; return 0; }
  [ "$_engine_profile" = pseudo ] && { ENGINE_BIN=$_engine_binary; ENGINE_ENV=""; return 0; }
  ENGINE_BIN=$_engine_binary; [ "${KV_FORMAT:-fp8}" = int4 ] && ENGINE_BIN=$_engine_binary-int4
  local _pf_dense=8192 _pf_streams=2 _pf_attn=1024 _pf_blas=1024
  if [ "$TP" = 2 ]; then _pf_dense=1024; _pf_streams=1; _pf_attn=256; _pf_blas=512; fi
  ENGINE_ENV="GR8_PF_TILE=64 GR8_PF_DENSE=$_pf_dense GR8_PF_RS=1 GR8_PF_STREAMS=$_pf_streams GR8_PF_ATTN_ROWS=${PF_ATTN_ROWS:-$_pf_attn} GR8_PF_OWN=$PF_OWN \
GR8_PF_BLAS_ROWS=$_pf_blas GR8_PF_HASH_GPU=1 GR8_PF_RSDIRECT=1 GR8_DEC_SPLIT=3 GR8_DEC_SHARED_SCRATCH=1 \
GR8_CP=1 GR8_CP_R=$SHARE_LIMIT${SHARE_LIMIT_BUSY:+ GR8_CP_R2=$SHARE_LIMIT_BUSY}${SHARE_BIG:+ GR8_CP_R2_BIG=$SHARE_BIG} \
GR8_CP_S3=1 GR8_CP_PF_VERIFY=1 GR8_CP_PF_HASH2=1 ${EXTRA_ENV:-}"
  if [ "$TP" = 2 ]; then
    case " ${EXTRA_ENV:-} " in *" GR8_MEM_MIN="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_MEM_MIN=2" ;; esac
    case " ${EXTRA_ENV:-} " in *" GR8_V2_SHARED="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_V2_SHARED=trellis" ;; esac
    case " ${EXTRA_ENV:-} " in *" GR8_CP_STRIPE="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_CP_STRIPE=1" ;; esac
    case " ${EXTRA_ENV:-} " in *" GR8_PF_STRIPE="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_PF_STRIPE=1" ;; esac
    if [ "${REUSE:-0}" = 1 ]; then
      case " ${EXTRA_ENV:-} " in *" GR8_KV_SHARE_PAGES="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_KV_SHARE_PAGES=1" ;; esac
    fi
    if [ "${DFLASH:-0}" = 1 ] && [ "${SPEC_ADAPT:-0}" = 1 ]; then
      case " ${EXTRA_ENV:-} " in *" GR8_DFL_VERIFY_CAP="*) ;; *) ENGINE_ENV="$ENGINE_ENV GR8_DFL_VERIFY_CAP=0.18" ;; esac
    fi
  fi
  if [ "$TP" = 4 ] && [ "$PF_OWN" = 4 ]; then
    ENGINE_ENV="$ENGINE_ENV GR8_PF_QP_ROLL=${QP_ROLL:-2} GR8_PF_QP_CTX=${QP_CTX:-$CAP} GR8_PF_QP_EARLY=${QP_EARLY:-1}"
  fi
  # DFlash2 after a prefix-reuse hit (DFL_REUSE, DFL_REUSE_MIN; docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${DFL_REUSE:+ GR8_DFL_REUSE=$DFL_REUSE}"
  # a KV_STORE group= lease: when it gives segments to other groups (KV_SHARE_WHEN; docs/SETTINGS.md)
  ENGINE_ENV="$ENGINE_ENV${KV_SHARE_WHEN:+ GR8_KV_SHARE_WHEN=$KV_SHARE_WHEN}"
  ENGINE_ENV="$ENGINE_ENV${DFL_REUSE_MIN:+ GR8_DFL_REUSE_MIN=$DFL_REUSE_MIN}"
  # the MTP confidence stop for solo MTP rounds (MTP_KSTOP, MTP_KSTOP_KMAX, MTP_KSTOP_TAU; docs/SETTINGS.md): off
  # unless set. GR8_MTP_KSTOP_SEED3 and the round log GR8_MTP_LPLOG stay engine environment (EXTRA_ENV)
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOP:+ GR8_MTP_KSTOP=$MTP_KSTOP}"
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOP_KMAX:+ GR8_MTP_KSTOP_KMAX=$MTP_KSTOP_KMAX}"
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOP_TAU:+ GR8_MTP_KSTOP_TAU=$MTP_KSTOP_TAU}"
  # the DFlash2 drafter step under MTP's first form on its own stream (DRAFT_PAR; docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${DRAFT_PAR:+ GR8_DRAFT_PAR=$DRAFT_PAR}"
  # the replicated decode GEMVs split across the ranks (QA_SPLIT, IDXQ_SPLIT, MTP_SPLIT; docs/SETTINGS.md): unset = the
  # engine's default, which at TP > 1 is on (QA_SPLIT 2, IDXQ_SPLIT 1, MTP_SPLIT 1 with --mtp; g6m4.cu); 0 turns one off
  ENGINE_ENV="$ENGINE_ENV${QA_SPLIT:+ GR8_QA_SPLIT=$QA_SPLIT}"
  ENGINE_ENV="$ENGINE_ENV${IDXQ_SPLIT:+ GR8_IDXQ_SPLIT=$IDXQ_SPLIT}"
  ENGINE_ENV="$ENGINE_ENV${MTP_SPLIT:+ GR8_MTP_SPLIT=$MTP_SPLIT}"
  # draft weights on INT4 g32 copies (DRAFT_HEAD_I4, DFL_HEAD_I4, DFL_BODY_I4; docs/SETTINGS.md): off unless set; DRAFT_HEAD_I4 on at TP=4
  ENGINE_ENV="$ENGINE_ENV${DRAFT_HEAD_I4:+ GR8_DRAFT_HEAD_I4=$DRAFT_HEAD_I4}"
  ENGINE_ENV="$ENGINE_ENV${DFL_HEAD_I4:+ GR8_DFL_HEAD_I4=$DFL_HEAD_I4}"
  ENGINE_ENV="$ENGINE_ENV${DFL_BODY_I4:+ GR8_DFL_BODY_I4=$DFL_BODY_I4}"
  # the trellis shared expert on a forked stream during the router (ROUTE_OVL; docs/SETTINGS.md): off unless set; on at TP=4
  ENGINE_ENV="$ENGINE_ENV${ROUTE_OVL:+ GR8_ROUTE_OVL=$ROUTE_OVL}"
  # exact decode attention kernel variants (ATTN_SC2 .. ATTN_FRONT; docs/SETTINGS.md): off unless set; the measured set at TP=4
  ENGINE_ENV="$ENGINE_ENV${ATTN_SC2:+ GR8_ATTN_SC2=$ATTN_SC2}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_SC2_TR:+ GR8_ATTN_SC2_TR=$ATTN_SC2_TR}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_CTX2:+ GR8_ATTN_CTX2=$ATTN_CTX2}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_CTX3:+ GR8_ATTN_CTX3=$ATTN_CTX3}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_SEL2:+ GR8_ATTN_SEL2=$ATTN_SEL2}"
  ENGINE_ENV="$ENGINE_ENV${IDX_GRP:+ GR8_IDX_GRP=$IDX_GRP}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_QT:+ GR8_ATTN_QT=$ATTN_QT}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_FRONT:+ GR8_ATTN_FRONT=$ATTN_FRONT}"
  ENGINE_ENV="$ENGINE_ENV${KV4_SC:+ GR8_KV4_SC=$KV4_SC}"
  ENGINE_ENV="$ENGINE_ENV${KV4_SC_TR:+ GR8_KV4_SC_TR=$KV4_SC_TR}"
  ENGINE_ENV="$ENGINE_ENV${KV4_QT:+ GR8_KV4_QT=$KV4_QT}"
  ENGINE_ENV="$ENGINE_ENV${KV4_CTX:+ GR8_KV4_CTX=$KV4_CTX}"
  ENGINE_ENV="$ENGINE_ENV${KV4_FUSE_ROT:+ GR8_KV4_FUSE_ROT=$KV4_FUSE_ROT}"
  # the decode indexer's vector loads, the decode context buckets, the S2 MTP draft count from accept rates, S2 prefill
  # quanta and decode rounds while sessions decode, burst admissions, and prefill selx past PF_SELX_CTX (docs/SETTINGS.md):
  # off unless set; on at TP=4. DEC_BK 0 and PF_SELX_CTX 0 leave them to the engine (DEC_BK 2048, selx from 53248)
  ENGINE_ENV="$ENGINE_ENV${IDX_VEC:+ GR8_IDX_VEC=$IDX_VEC}"
  [ "${DEC_BK:-0}" = 0 ] || ENGINE_ENV="$ENGINE_ENV GR8_DEC_BK=$DEC_BK"
  [ "${DEC_BK_MAX:-0}" = 0 ] || ENGINE_ENV="$ENGINE_ENV GR8_DEC_BK_MAX=$DEC_BK_MAX"
  ENGINE_ENV="$ENGINE_ENV${S2_ADAPT:+ GR8_S2_ADAPT=$S2_ADAPT}"
  ENGINE_ENV="$ENGINE_ENV${S2_DECODE_PF:+ GR8_S2_DECODE_PF=$S2_DECODE_PF}"
  ENGINE_ENV="$ENGINE_ENV${S2_ADMIT_HOLD:+ GR8_S2_ADMIT_HOLD=$S2_ADMIT_HOLD}"
  ENGINE_ENV="$ENGINE_ENV${S2_SHARED_WATERFILL:+ GR8_S2_SHARED_WATERFILL=$S2_SHARED_WATERFILL}${S2_SHARED_WF_MARGIN:+ GR8_S2_SHARED_WF_MARGIN=$S2_SHARED_WF_MARGIN}"
  [ "${PF_SELX_CTX:-0}" = 0 ] || ENGINE_ENV="$ENGINE_ENV GR8_PF_SELX_CTX=$PF_SELX_CTX"
  # the prefix-reuse grid (REUSE_GRID; docs/SETTINGS.md): with REUSE only; 0 leaves the engine's --prefill grid
  [ "${REUSE_GRID:-0}" = 0 ] || [ "${REUSE:-0}" = 0 ] || ENGINE_ENV="$ENGINE_ENV GR8_REUSE_GRID=$REUSE_GRID"
  # KV_ROWS (remote attention rows): STORE,size=N(M|G|T)[,local=P][,pool=S][,place=P][,fmt=F] -> the engine's GR8_RT_*
  # (docs/SETTINGS.md). size is each rank's lease in bytes; options.py has checked the form
  if [ -n "${KV_ROWS:-}" ] && [ "$KV_ROWS" != off ]; then
    local f n u parts IFS=','
    read -ra parts <<< "$KV_ROWS"
    unset IFS
    ENGINE_ENV="$ENGINE_ENV GR8_RT_STORE=${parts[0]}"
    for f in "${parts[@]:1}"; do
      case $f in
        size=*) n=${f#size=}; u=${n: -1}; n=${n%?}
                ENGINE_ENV="$ENGINE_ENV GR8_RT_SIZE=$(awk -v n="$n" -v u="$u" 'BEGIN { e = u == "M" ? 20 : u == "G" ? 30 : 40; printf "%.0f", n * 2 ^ e }')";;
        local=*) ENGINE_ENV="$ENGINE_ENV GR8_RT_LOCAL=${f#local=}";;
        pool=*) ENGINE_ENV="$ENGINE_ENV GR8_RT_POOL=${f#pool=}";;
        place=*) ENGINE_ENV="$ENGINE_ENV GR8_RT_PLACE=${f#place=}";;
        fmt=*) ENGINE_ENV="$ENGINE_ENV GR8_RT_FMT=${f#fmt=}";;
      esac
    done
  fi
  # the drafter choice's frozen cost table (DSEL_MODEL, DSEL_TABLE; docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${DSEL_MODEL:+ GR8_S2_DSEL_MODEL=$DSEL_MODEL}"
  ENGINE_ENV="$ENGINE_ENV${DSEL_TABLE:+ GR8_S2_DSEL_TABLE=$DSEL_TABLE}"
  # the n-gram table as a draft source (NGRAM, NGRAM_KMAX, NGRAM_KMIN, NGRAM_MARGIN; docs/SETTINGS.md, #56): off unless
  # set. GR8_NGRAM_LOG stays engine environment (EXTRA_ENV)
  ENGINE_ENV="$ENGINE_ENV${NGRAM:+ GR8_NGRAM=$NGRAM}"
  ENGINE_ENV="$ENGINE_ENV${NGRAM_KMAX:+ GR8_NGRAM_KMAX=$NGRAM_KMAX}"
  ENGINE_ENV="$ENGINE_ENV${NGRAM_KMIN:+ GR8_NGRAM_KMIN=$NGRAM_KMIN}"
  ENGINE_ENV="$ENGINE_ENV${NGRAM_MARGIN:+ GR8_NGRAM_MARGIN=$NGRAM_MARGIN}"
  # the per-session MTP confidence stop in shared rounds (MTP_KSTOPB, MTP_KSTOPB_KMIN, MTP_KSTOPB_TAU, MTP_KSTOPB_TAU_S;
  # docs/SETTINGS.md): off unless set. MTP_KSTOPB_TAU_S="1:0.7,0.7/2:0.7,0.8" sets GR8_MTP_KSTOPB_TAU_S1 and _S2.
  # GR8_MTP_KSTOPB_EXPLORE stays engine environment (EXTRA_ENV)
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOPB:+ GR8_MTP_KSTOPB=$MTP_KSTOPB}"
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOPB_KMIN:+ GR8_MTP_KSTOPB_KMIN=$MTP_KSTOPB_KMIN}"
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOPB_TAU:+ GR8_MTP_KSTOPB_TAU=$MTP_KSTOPB_TAU}"
  if [ -n "${MTP_KSTOPB_TAU_S:-}" ]; then
    local e IFS=/
    for e in $MTP_KSTOPB_TAU_S; do
      case $e in
        [1-8]:?*) ENGINE_ENV="$ENGINE_ENV GR8_MTP_KSTOPB_TAU_S${e%%:*}=${e#*:}" ;;
        *) echo "engine_env: MTP_KSTOPB_TAU_S: want n:t1,t2,... entries (n 1..8) separated by /, not '$e'" >&2; return 2 ;;
      esac
    done
  fi
  # the paced L2 prefetch in the decode step's idle-DRAM windows (L2PF; docs/SETTINGS.md): off unless set. Its
  # tuning variables GR8_L2PF_T, _GBPS, _WAVE, _US, _MB and _OPMB stay engine environment (EXTRA_ENV)
  ENGINE_ENV="$ENGINE_ENV${L2PF:+ GR8_L2PF=$L2PF}"
  # the row cap for S2 steps past SHARE_LIMIT, which also sizes the CP fabric (CP_STEP_ROWS, CP_STEP_SEG;
  # docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${CP_STEP_ROWS:+ GR8_CP_STEP_ROWS=$CP_STEP_ROWS}"
  ENGINE_ENV="$ENGINE_ENV${CP_STEP_SEG:+ GR8_CP_STEP_SEG=$CP_STEP_SEG}"
  # with it, a round past SHARE_LIMIT takes every session with its drafts capped (CP_STEP_KFIT; docs/SETTINGS.md)
  ENGINE_ENV="$ENGINE_ENV${CP_STEP_KFIT:+ GR8_CP_STEP_KFIT=$CP_STEP_KFIT}"
  # CP decode's remote head groups as one attention call (CP_ONECHAIN; docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${CP_ONECHAIN:+ GR8_CP_ONECHAIN=$CP_ONECHAIN}"
  # kv_b (UK / UV) as the release's block FP8 (KVB=fp8, #50; docs/SETTINGS.md): BF16 unless set. Needs V2_DENSE
  ENGINE_ENV="$ENGINE_ENV${KVB:+ GR8_KVB=$KVB}${KV4_FOLD:+ GR8_KV4_FOLD=$KV4_FOLD}${KV4_TC:+ GR8_KV4_TC=$KV4_TC}"
  # deterministic fp-order attention variants (ATTN_CTX3_SP, ATTN_POSIDX; E1, docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${ATTN_CTX3_SP:+ GR8_ATTN_CTX3_SP=$ATTN_CTX3_SP}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_POSIDX:+ GR8_ATTN_POSIDX=$ATTN_POSIDX}"
  # prefill o_proj FP32 epilogue, MTP draft-step speed-ups (PF_GEMMF32, MTP_LASTROW, DRAFT_HEAD2, MTP_L2PF,
  # MTP_KSTOPB_WIDTHS; docs/SETTINGS.md): off unless set
  ENGINE_ENV="$ENGINE_ENV${PF_GEMMF32:+ GR8_PF_GEMMF32=$PF_GEMMF32}"
  ENGINE_ENV="$ENGINE_ENV${MTP_LASTROW:+ GR8_MTP_LASTROW=$MTP_LASTROW}"
  ENGINE_ENV="$ENGINE_ENV${DRAFT_HEAD2:+ GR8_DRAFT_HEAD2=$DRAFT_HEAD2}"
  ENGINE_ENV="$ENGINE_ENV${MTP_L2PF:+ GR8_MTP_L2PF=$MTP_L2PF}"
  ENGINE_ENV="$ENGINE_ENV${MTP_KSTOPB_WIDTHS:+ GR8_MTP_KSTOPB_WIDTHS=$MTP_KSTOPB_WIDTHS}"
  # the window-2 fc1 split on every MoE layer at M > 1 (TR3_W2ALL; docs/SETTINGS.md): off unless set; on at TP=4
  ENGINE_ENV="$ENGINE_ENV${TR3_W2ALL:+ GR8_TR3_W2ALL=$TR3_W2ALL}"
  # bit-exact decode, prefill and DFlash2 kernel variants (#542; docs/ENV.md): off unless set; on at TP=4
  ENGINE_ENV="$ENGINE_ENV${DEC_DENSE_OPT:+ GR8_DEC_DENSE_OPT=$DEC_DENSE_OPT}"
  ENGINE_ENV="$ENGINE_ENV${DTR_EXACT_OPT:+ GR8_DTR_EXACT_OPT=$DTR_EXACT_OPT}"
  ENGINE_ENV="$ENGINE_ENV${MOE_RTR_FIN_OPT:+ GR8_MOE_RTR_FIN_OPT=$MOE_RTR_FIN_OPT}"
  ENGINE_ENV="$ENGINE_ENV${TR3_WIDE4:+ GR8_TR3_WIDE4=$TR3_WIDE4}"
  ENGINE_ENV="$ENGINE_ENV${PF_ATTN_OPT:+ GR8_PF_ATTN_OPT=$PF_ATTN_OPT}"
  ENGINE_ENV="$ENGINE_ENV${PF_DENSE_OPT:+ GR8_PF_DENSE_OPT=$PF_DENSE_OPT}"
  ENGINE_ENV="$ENGINE_ENV${PF_ISGRT_CLEAN:+ GR8_PF_ISGRT_CLEAN=$PF_ISGRT_CLEAN}"
  ENGINE_ENV="$ENGINE_ENV${DFL_DEDUP:+ GR8_DFL_DEDUP=$DFL_DEDUP}"
  ENGINE_ENV="$ENGINE_ENV${SPEC_K0:+ GR8_SPEC_K0=$SPEC_K0}"
  # batch-budgeted MoE union cap (#548; docs/ENV.md): 0 leaves the engine uncapped; TP=4 defaults to 48
  [ "${MOE_UNION_CAP:-0}" = 0 ] || ENGINE_ENV="$ENGINE_ENV GR8_MOE_UNION_CAP=$MOE_UNION_CAP"
  ENGINE_ENV="$ENGINE_ENV${MOE_UNION_MODE:+ GR8_MOE_UNION_MODE=$MOE_UNION_MODE}"
  # routed experts through a per-layer piece table (PTAB, EL3 #151; docs/SETTINGS.md): off unless set (the pack layout)
  ENGINE_ENV="$ENGINE_ENV${PTAB:+ GR8_PTAB=$PTAB}"
  # QO cache, prefill index-score rows, fc1 kernels, P11 attention, dense trellis (QO_CACHE, PF_ISGRT_RG, PF_F12,
  # ATTN_P11, DTR, PF_AOP; docs/SETTINGS.md): the engine default unless set
  ENGINE_ENV="$ENGINE_ENV${QO_CACHE:+ GR8_QO_CACHE=$QO_CACHE}"
  ENGINE_ENV="$ENGINE_ENV${PF_ISGRT_RG:+ GR8_PF_ISGRT_RG=$PF_ISGRT_RG}"
  ENGINE_ENV="$ENGINE_ENV${PF_F12:+ GR8_PF_F12=$PF_F12}"
  ENGINE_ENV="$ENGINE_ENV${ATTN_P11:+ GR8_ATTN_P11=$ATTN_P11}"
  ENGINE_ENV="$ENGINE_ENV${DTR:+ GR8_DTR=$DTR}"
  ENGINE_ENV="$ENGINE_ENV${PF_AOP:+ GR8_PF_AOP=$PF_AOP}"
  ENGINE_ENV="$ENGINE_ENV${DISPRAM:+ GR8_DISPRAM=$DISPRAM}"
  [ "${DISPRAM_MIN_BYTES:-0}" -gt 0 ] && ENGINE_ENV="$ENGINE_ENV GR8_DISPRAM_MIN_BYTES=$DISPRAM_MIN_BYTES"
  return 0
}

engine_args() {
  local r=$1 rp=$2 ap=$3 home=$4 epoch=${5:-0} a src="" df="" qo=""
  [ -n "${V2:-}" ] && src="--v2 $V2 --v2-slices $V2_SLICES --v2-widths $V2_WIDTHS"
  # V2_DENSE: the image comes from the release alone. It holds PF_OWN=3's full-head weights too, so the QO pack is
  # left out.
  [ -n "${V2_DENSE:-}" ] && src="$src --v2-dense $V2_DENSE ${V2_DENSE_FORM:+--v2-dense-form $V2_DENSE_FORM}"
  [ -n "${LAYOUT:-}" ] && src="$src --layout $LAYOUT"   # the engine refuses it without --v2-dense
  [ -n "${GRAMMAR_DIR:-}" ] && src="$src --grammar-dir $GRAMMAR_DIR"
  local dd=${DFLASH_DIR:-$ap}   # the drafter packs: with the other packs, or where the supervisor converted them
  [ "${DFLASH:-0}" = 1 ] && df="--dflash-manifest $dd/dflash.r$r.manifest.json --dflash-pack $dd/dflash.r$r.pack ${DFLASH_SEL:+--dflash-sel $DFLASH_SEL} ${DFLASH_K:+--dflash-k $DFLASH_K}"
  [ "$PF_OWN" = 3 ] && [ -z "${V2_DENSE:-}" ] && qo="--qo-manifest $ap/qo.manifest.json --qo-pack $ap/qo.pack"
  a="--manifest $rp/rank$r.manifest.json --pack $rp/rank$r.pack --image --layers all"
  [ -n "${V2_DENSE:-}" ] && a="--image --layers all"
  if [ "$_engine_profile" = pseudo ]; then
    a="--model $V2_DENSE --cap $CAP --serve $home/s2 --s2-sessions $SESS --s2-epoch $epoch ${SET_ID:+--set-id $SET_ID}"
    (set -f; echo $a ${EXTRA_ARGS:-})
    return
  fi
  if [ "$_engine_profile" = embed ]; then
    a="--model-dir ${V2_DENSE:-$rp} --socket $home/run/engine.sock --max-batched-tokens $CAP --max-model-len ${MAX_MODEL_LEN:-$CAP}"
    [ "${NOHASH:-0}" = 1 ] && a="$a --no-hash"
    (set -f; echo $a ${EXTRA_ARGS:-})
    return
  fi
  if [ "$_engine_profile" = tts ]; then
    local _man
    if [ -n "${V2_WIDTHS:-}" ]; then
      _man=$(basename "$V2_WIDTHS")
    else
      _man="exlr8-manifest-${VARIANT:-bit300}.json"
    fi
    a="--model-dir ${V2_DENSE:-$rp} --manifest $_man --socket $home/run/engine.sock --streams $SESS --cap $CAP"
    [ "${NOHASH:-0}" = 1 ] && a="$a --no-hash"
    (set -f; echo $a ${EXTRA_ARGS:-})
    return
  fi
  # Inkling-2-Small: the checkpoint directory is the model (--v2-dense), CHUNK prompt rows a step, MTP drafts a round
  if [ "$_engine_profile" = ink2 ]; then
    a="--layers all --v2-dense ${V2_DENSE:-$rp} --top-p-cands 256 --chunk $CHUNK --temp 0.7 --cap $CAP --graph \
--mtp $MTP --serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
    [ "${EAGER:-0}" = 1 ] && a=${a/ --graph / }
    [ "${REUSE:-0}" = 1 ] && a="$a --reuse-prefix"
    a="$a ${EXTRA_ARGS:-}"
    [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
    if [ -n "${KV_STORE:-}" ] && [ "$KV_STORE" != off ]; then
      local t IFS=';'
      for t in $KV_STORE; do [ -n "$t" ] && a="$a --kv-store $t"; done
      unset IFS
      [ -n "${KV_KEEP:-}" ] && a="$a --kv-keep $KV_KEEP"
      [ -n "${KV_SYSTEM_AFTER:-}" ] && a="$a --kv-system-after $KV_SYSTEM_AFTER"
      [ -n "${KV_WRITE_LIMIT:-}" ] && a="$a --kv-write-limit $KV_WRITE_LIMIT"
    fi
    (set -f; echo $a)
    return
  fi
  # Tencent Hy4-flash: exlr8 v2 indexed release (--packs), width manifest (--widths), lossless FP8 Engram (--engram).
  if [ "$_engine_profile" = hy4 ]; then
    a="--packs ${V2_DENSE:-${V2:-$rp}} ${V2_WIDTHS:+--widths $V2_WIDTHS} ${ENGRAM_DIR:+--engram $ENGRAM_DIR} ${ENGRAM_CACHE_MB:+--engram-cache-mb $ENGRAM_CACHE_MB} --top-p-cands 256 --chunk $CHUNK --prefill ${PREFILL:-512} --temp ${TEMP:-0.7} --cap $CAP ${POOL_ROWS:+--pool-rows $POOL_ROWS} --serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
    [ "${EAGER:-0}" = 1 ] && a="$a --no-graph"
    [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
    a="$a ${EXTRA_ARGS:-}"
    (set -f; echo $a)
    return
  fi
  # Qwen3.8-Flash-Next: exlr8 v2 indexed release (--packs), width manifest (--widths), optional --layout, and KV_STORE.
  if [ "$_engine_profile" = qw38 ]; then
    a="--layers all --packs ${V2_DENSE:-${V2:-$rp}} ${V2_WIDTHS:+--widths $V2_WIDTHS} ${LAYOUT:+--layout $LAYOUT} \
--top-p-cands 256 --chunk $CHUNK --prefill ${PREFILL:-2048} --temp 0.7 --cap $CAP --graph --mtp $MTP \
--serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
    [ "${EAGER:-0}" = 1 ] && a=${a/ --graph / }
    [ "${REUSE:-0}" = 1 ] && a="$a --reuse-prefix"
    a="$a ${EXTRA_ARGS:-}"
    [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
    if [ -n "${KV_STORE:-}" ] && [ "$KV_STORE" != off ]; then
      local t IFS=';'
      for t in $KV_STORE; do [ -n "$t" ] && a="$a --kv-store $t"; done
      unset IFS
      [ -n "${KV_KEEP:-}" ] && a="$a --kv-keep $KV_KEEP"
      [ -n "${KV_SYSTEM_AFTER:-}" ] && a="$a --kv-system-after $KV_SYSTEM_AFTER"
      [ -n "${KV_WRITE_LIMIT:-}" ] && a="$a --kv-write-limit $KV_WRITE_LIMIT"
    fi
    (set -f; echo $a)
    return
  fi
  # a release only, SESS sessions (flash_defaults). --chunk 1: a prompt tail goes one row a step, and a session's rows
  # in a main step stay within its KDA state ring (MTP + 1)
  if [ "$_engine_profile" = flash ]; then
    a="--image --layers all $src --top-p-cands 256 --chunk 1 --temp 0.7 --cap $CAP --graph --prefill 4096 \
--pf-lanes 2 --mtp $MTP --serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
    [ "${NOHASH:-0}" = 1 ] && a="$a --no-hash"
    [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
    # DFLASH=1: a session alone drafts with the DFlash2 drafter (SPEC_ADAPT: its draft count each round)
    [ "$SPEC_ADAPT" = 1 ] && a="$a --spec-adaptive ${SPEC_LEVELS:+--spec-levels $SPEC_LEVELS}"
    a="$a $df"
    # FLASH_CACHE keeps its checkpoints in the KV_STORE store (one at most), else in memory
    if [ -n "${FLASH_CACHE:-}" ] && [ "$FLASH_CACHE" != off ] && [ -n "${KV_STORE:-}" ] && [ "$KV_STORE" != off ]; then
      local t IFS=';'
      for t in $KV_STORE; do [ -n "$t" ] && a="$a --kv-store $t"; done
      unset IFS
    fi
    [ "${KV_FORMAT:-fp8}" = int4 ] && a="$a --kv-format int4"   # bin/g6m4_flash-int4, which needs it
    (set -f; echo $a ${EXTRA_ARGS:-})
    return
  fi
  # DeepSeek-V4.1-Flash-1017: a release only, CHUNK rows a step for a prompt tail (8 unless set). No --prefill or --pf-lanes: the
  # DS41 serve path runs the prompt as decode steps and g6m4_ds41 refuses a prefill at parse time.
  if [ "$_engine_profile" = ds41 ]; then
    a="--image --layers all $src --top-p-cands 256 --chunk $CHUNK --temp 0.7 --cap $CAP --graph \
--mtp $MTP --serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
    [ "${EAGER:-0}" = 1 ] && a=${a/ --graph / }
    [ "${NOHASH:-0}" = 1 ] && a="$a --no-hash"
    [ "${REUSE:-0}" = 1 ] && a="$a --reuse-prefix"
    a="$a ${EXTRA_ARGS:-}"
    [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
    # KV_STORE: one --kv-store per store (stores separated by ;), and what they keep
    if [ -n "${KV_STORE:-}" ] && [ "$KV_STORE" != off ]; then
      local t IFS=';'
      for t in $KV_STORE; do [ -n "$t" ] && a="$a --kv-store $t"; done
      unset IFS
      [ -n "${KV_KEEP:-}" ] && a="$a --kv-keep $KV_KEEP"
      [ -n "${KV_SYSTEM_AFTER:-}" ] && a="$a --kv-system-after $KV_SYSTEM_AFTER"
      [ -n "${KV_WRITE_LIMIT:-}" ] && a="$a --kv-write-limit $KV_WRITE_LIMIT"
    fi
    (set -f; echo $a)
    return
  fi
  local _pf_w=4096 _pf_lanes=2
  [ "$TP" = 2 ] && { _pf_w=1024; _pf_lanes=1; }
  a="$a $src --top-p-cands 256 --chunk 8 --temp 0.7 --cap $CAP --graph --wide --prefill $_pf_w --pf-lanes $_pf_lanes --pfv2 \
--mtp $MTP --serve $home/s2 --s2-port $S2PORT --s2-sessions $SESS --s2-epoch $epoch"
  [ "${NOHASH:-0}" = 1 ] && a="$a --no-hash"
  [ "${REUSE:-0}" = 1 ] && a="$a --reuse-prefix"
  # KV_STORE: one --kv-store per store (stores separated by ;), and what they keep
  if [ -n "${KV_STORE:-}" ] && [ "$KV_STORE" != off ]; then
    local t IFS=';'
    for t in $KV_STORE; do [ -n "$t" ] && a="$a --kv-store $t"; done
    unset IFS
    [ -n "${KV_KEEP:-}" ] && a="$a --kv-keep $KV_KEEP"
    [ -n "${KV_SYSTEM_AFTER:-}" ] && a="$a --kv-system-after $KV_SYSTEM_AFTER"
    [ -n "${KV_WRITE_LIMIT:-}" ] && a="$a --kv-write-limit $KV_WRITE_LIMIT"
  fi
  [ "$SPEC_ADAPT" = 1 ] && a="$a --spec-adaptive ${SPEC_LEVELS:+--spec-levels $SPEC_LEVELS}"
  [ -n "${SPEC_ACCEPT:-}" ] && a="$a --spec-accept $SPEC_ACCEPT"
  a="$a $df $qo"
  [ -n "${STEERING_PROFILE:-}" ] && a="$a --steering-profile $STEERING_PROFILE \
--steering-model-revision $STEERING_MODEL_REVISION --steering-tokenizer-revision $STEERING_TOKENIZER_REVISION \
--steering-chat-template-sha256 $STEERING_CHAT_TEMPLATE_SHA256 --steering-chat-template $STEERING_CHAT_TEMPLATE \
--steering-weight-set ${STEERING_WEIGHT_SET:-$SET_ID} ${STEERING_FORCE:+--steering-force $STEERING_FORCE}"
  a="$a ${EXTRA_ARGS:-}"

  [ -n "${SET_ID:-}" ] && a="$a --set-id $SET_ID"
  [ "${KV_FORMAT:-fp8}" = int4 ] && a="$a --kv-format int4"   # bin/g6m4-int4 (the supervisor picks it), which needs it
  (set -f; echo $a)
}
