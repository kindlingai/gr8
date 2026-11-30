//! DSpine B=16 adaptive verify-length estimator (`DspSpecLen`, up to 15 drafts) and tandem 3-candidate
//! DSel state (`MTP`, `DFlash2`, `DSpine`). Kept separate from `SpecLen` (KX=7) so all existing 2-candidate
//! DFlash2/MTP ABI structs, learn hashes, and wire fingerprints stay 100% bit-identical when DSpine is off.

use crate::spec_len::{dmax, SpecLen};

/// DSpine block rows: bonus row + up to 15 drafts
pub const DSP_B: usize = 16;
/// Maximum drafts DSpine verifies in one round
pub const DSP_KX: usize = DSP_B - 1;
/// Maximum verify rows in DSpine's cost table (1..=16)
pub const DSP_VX: usize = DSP_KX + 1;
/// Confidence buckets (same edges as SpecLen::bucket)
pub const DSP_NB: usize = 8;
pub const DSP_LEVELS_MAX: usize = 16;

/// Candidate IDs in 3-candidate DSel
pub const CAND_MTP: i32 = 0;
pub const CAND_DFL: i32 = 1;
pub const CAND_DSP: i32 = 2;

/// Max concurrent sessions batched in one DSpine forward pass (BS = min(16, 32 / S), M = S * BS <= 32).
pub const DSP_BATCH_MAX: usize = 8;

/// One DSpine drafter step's answer: up to 15 drafts at indices 1..=15.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DspDrafts {
    pub tok: [i32; DSP_B],
    pub lp: [f32; DSP_B],
}

/// Batched concurrent DSpine step request (1..=DSP_BATCH_MAX sessions, M = count * bs <= 32).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DspBatchReq {
    pub count: i32,
    pub bs: i32,
    pub query: bool,
    pub phase: i32,
    pub sess: [i32; DSP_BATCH_MAX],
    pub src_row0: [i32; DSP_BATCH_MAX],
    pub rows: [i32; DSP_BATCH_MAX],
    pub pos0: [i32; DSP_BATCH_MAX],
    pub tok0: [i32; DSP_BATCH_MAX],
    pub lo: [i32; DSP_BATCH_MAX],
}

/// Batched concurrent DSpine drafts: session i writes drafts into tok[i][1..bs], lp[i][1..bs].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DspBatchDrafts {
    pub tok: [[i32; DSP_B]; DSP_BATCH_MAX],
    pub lp: [[f32; DSP_B]; DSP_BATCH_MAX],
}

impl Default for DspBatchDrafts {
    fn default() -> Self {
        DspBatchDrafts { tok: [[0; DSP_B]; DSP_BATCH_MAX], lp: [[f32::NAN; DSP_B]; DSP_BATCH_MAX] }
    }
}

impl Default for DspDrafts {
    fn default() -> Self {
        DspDrafts { tok: [0; DSP_B], lp: [f32::NAN; DSP_B] }
    }
}

/// C-ABI configuration for DSpine on a Batch (`g6s2_dsp_cfg`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CDspCfg {
    pub on: bool,
    pub kv: i32,
    pub adaptive: bool,
    pub n_levels: i32,
    pub levels: [i32; DSP_LEVELS_MAX],
    pub table: [f64; DSP_VX + 1],
    pub draft_round: f64,
    pub probe_extra: f64,
    pub age_r: f64,
    /// 0 = auto (DSP if DSpine-only, DFL if tandem), 1 = DFL, 2 = DSP, 3 = MTP
    pub start_cand: i32,
    /// Long-context (>=8192 tok) verify cost table for rows 1..=16 (if table_long[1] <= 0, falls back to table)
    pub table_long: [f64; DSP_VX + 1],
    /// Lazy DFlash2 context: defer dfl_start + dfl query=0 while DSpine stays fast; wake on demand if DSpine slows
    pub lazy_dfl: bool,
    /// Lazy MTP draft: skip concurrent MTP DRAFT on solo CAND_DSP rounds, replaying from GPU ring on demote/wake
    pub lazy_mtp: bool,
    /// Per-slot fast miss-ratio calibration blend weight (GR8_DSP_FAST_CAL, 0.0 = off)
    pub fast_cal: f64,
    /// Continuous exp(lp) inside confidence buckets (GR8_DSP_CONT_P)
    pub cont_p: bool,
    /// Minimum remaining tokens before promoting a demoted MTP session back to DSpine (GR8_DSP_PROMOTE_WARM)
    pub promote_warm: i32,
    /// Per-round bucket decay for DspSpecLen (GR8_DSP_BUCKET_DECAY)
    pub bucket_decay: f64,
    /// Deterministic debug mode (GR8_DSP_DET_DEBUG): fixed K, per-request reset, DSel off
    pub det_debug: bool,
    /// Unbiased DSpine tok/ms threshold for zero-contention lazy-MTP direct handoff (GR8_DSP_MTP_HANDOFF; 0 = off)
    pub mtp_handoff: f64,
    /// Session-local zero-GPU prompt-lookup drafting minimum prompt suffix length (GR8_DSP_PLD; 0 = off)
    pub pld: i32,
    /// DSpine probe period in rounds while on MTP (GR8_DSP_MTP_PROBE; 0 = inherit GR8_S2_DSEL_PROBE)
    pub mtp_probe: i32,
    pub pld_min_ctx: i32,
    pub fix_dfl_sync: i32,
    /// Stateless continuous exp(lp) odds-shrinkage beta (GR8_DSP_DIRECT_LP; 0.0 = off)
    pub direct_lp: f64,
    /// Linear per-position slope on direct_lp odds-shrinkage (GR8_DSP_POS_SLOPE; 0.0 = off)
    pub pos_slope: f64,
    /// Charge MTP the same long-context target verify delta and GR8_DSP_MTP_PROBE period in DSel3 as DSpine (GR8_DSP_DSEL_CTX).
    pub dsel_ctx: bool,
    /// Tier-2 DSpine-validated prompt-lookup drafting minimum match length (GR8_DSP_PLD_VAL; 0 = off).
    pub pld_val: i32,
    /// Per-slot fast_cal EWMA decay override (GR8_DSP_FC_DEC; 0 = default).
    pub fc_dec: f64,
    /// Per-slot fast_cal Beta prior override (GR8_DSP_FC_PRIOR; 0 = default).
    pub fc_prior: f64,
    /// Concurrent DSpine max active sessions (GR8_S2_DSP_CONC; 0 = solo-only, 2..=8 = batched concurrent).
    pub conc_max: i32,
    /// Concurrent DSpine batch row capacity (32 or 48; 0 = default 32).
    pub conc_mb: i32,
    /// Concurrent M>16 verify slope multiplier (GR8_S2_DSP_CONC_SLOPE; <=0 = default 0.65).
    pub conc_slope: f64,
    /// Optional GR8_MOE_UNION_CAP-calibrated M=16 verify ms for concurrent waterfill (GR8_S2_DSP_CONC_V16; 0 = inherit).
    pub conc_v16: f64,
    /// Optional explicit concurrent batched DSpine step ms (GR8_S2_DSP_CONC_DMS; 0 = tier-scaled draft_round).
    pub conc_dms: f64,
    /// Minimum concurrent session count S to unlock MB=48 tier (GR8_S2_DSP_CONC_M48_MIN_S; default 5, 0 = all S>=2).
    pub conc_m48_min_s: i32,
}

impl Default for CDspCfg {
    fn default() -> Self {
        let sl = DspSpecLen::default();
        CDspCfg {
            on: false,
            kv: DSP_KX as i32,
            adaptive: true,
            n_levels: 0,
            levels: [0; DSP_LEVELS_MAX],
            table: sl.table,
            draft_round: 9.5,
            probe_extra: 6.5,
            age_r: 0.95,
            start_cand: 0,
            table_long: sl.table,
            lazy_dfl: false,
            lazy_mtp: false,
            fast_cal: 0.0,
            cont_p: false,
            promote_warm: 24,
            bucket_decay: 0.998,
            det_debug: false,
            mtp_handoff: 0.0,
            pld: 0,
            mtp_probe: 0,
            pld_min_ctx: 0,
            fix_dfl_sync: 0,
            direct_lp: 0.0,
            pos_slope: 0.0,
            dsel_ctx: false,
            pld_val: 0,
            fc_dec: 0.0,
            fc_prior: 0.0,
            conc_max: 0,
            conc_mb: 0,
            conc_slope: 0.65,
            conc_v16: 0.0,
            conc_dms: 0.0,
            conc_m48_min_s: 5,
        }
    }
}

/// Per-slot DSpine runtime counters (`g6s2_dsp_stats`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CDspStats {
    pub dsp_rounds: i64,
    pub dsp_drafted: i64,
    pub dsp_tokens: i64,
    pub cand: i32,
    pub pld_rounds: i64,
    pub pld_tokens: i64,
}

/// Per-slot DSpine draft & probe state (zero heap allocation per round).
#[derive(Clone, Copy, Debug)]
pub struct DspSt {
    pub cand: i32,
    pub sd: [i32; DSP_B],
    pub sl: [f32; DSP_B],
    pub spb: i32,
    pub spd: [i32; DSP_B],
    pub spl: [f32; DSP_B],
    pub lo: i32,
    pub probe_rr: i32,
    pub dsp_rounds: i64,
    pub dsp_drafted: i64,
    pub dsp_tokens: i64,
    pub dfl_synced: bool,
    pub mtp_defer_from: i32,
    pub mtp_defer_to: i32,
    pub cal_miss_got: f64,
    pub cal_miss_pred: f64,
    pub mtp_tried: bool,
    pub pld_k: i32,
    pub pld_tier: u8,
    pub pld_rounds: i64,
    pub pld_drafted: i64,
    pub pld_tokens: i64,
    pub dsp_have: bool,
    pub dsp_have_k: i32,
    pub ring_ready: bool,
    pub mtp_hole: bool,
}

impl Default for DspSt {
    fn default() -> Self {
        DspSt {
            cand: CAND_DFL,
            sd: [0; DSP_B],
            sl: [f32::NAN; DSP_B],
            spb: -1,
            spd: [0; DSP_B],
            spl: [f32::NAN; DSP_B],
            lo: 0,
            probe_rr: 0,
            dsp_rounds: 0,
            dsp_drafted: 0,
            dsp_tokens: 0,
            dfl_synced: true,
            mtp_defer_from: -1,
            mtp_defer_to: -1,
            cal_miss_got: 0.0,
            cal_miss_pred: 0.0,
            mtp_tried: false,
            pld_k: 0,
            pld_tier: 0,
            pld_rounds: 0,
            pld_drafted: 0,
            pld_tokens: 0,
            dsp_have: false,
            dsp_have_k: 0,
            ring_ready: false,
            mtp_hole: false,
        }
    }
}

impl DspSt {
    pub fn reset(&mut self) {
        *self = DspSt::default();
    }
}

/// Zero-alloc-per-token 4-way set-associative 6-gram suffix index for session-local Prompt-Lookup Drafting (PLD).
/// Lazily allocated (1 MiB) only when GR8_DSP_PLD > 0; exact token-slice verification prevents hash-collision matches.
#[derive(Clone, Debug, Default)]
pub struct PldIndex {
    buckets: Vec<[u32; 4]>,
    indexed: usize,
}

impl PldIndex {
    const NBUCKETS: usize = 65536;
    const MASK: usize = Self::NBUCKETS - 1;
    const GRAM: usize = 6;
    const MAX_EXT: usize = 48;
    const MIN_CONT: usize = 4;

    #[inline]
    fn hash6(toks: &[i32], end: usize) -> usize {
        let mut h: u64 = 0xcbf29ce484222325;
        for &t in &toks[end - Self::GRAM..end] {
            h ^= (t as u32) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (((h ^ (h >> 32)) ^ (h >> 16)) as usize) & Self::MASK
    }

    pub fn clear(&mut self) {
        if !self.buckets.is_empty() {
            self.buckets.fill([0; 4]);
        }
        self.indexed = 0;
    }

    #[inline]
    fn put(&mut self, toks: &[i32], end: usize) {
        let b = Self::hash6(toks, end);
        let slot = &mut self.buckets[b];
        slot[0] = slot[1];
        slot[1] = slot[2];
        slot[2] = slot[3];
        slot[3] = end as u32;
    }

    pub fn lookup(
        &mut self,
        tokens: &[i32],
        prompt_len: usize,
        p_min_l: usize,
        g_min_l: usize,
        max_k: usize,
    ) -> Option<(i32, [i32; DSP_B])> {
        self.lookup_len(tokens, prompt_len, p_min_l, g_min_l, max_k).map(|(k, _l, out)| (k, out))
    }

    pub fn lookup_len(
        &mut self,
        tokens: &[i32],
        prompt_len: usize,
        p_min_l: usize,
        g_min_l: usize,
        max_k: usize,
    ) -> Option<(i32, usize, [i32; DSP_B])> {
        let end = tokens.len();
        if end < Self::GRAM || max_k < Self::MIN_CONT {
            return None;
        }
        if self.buckets.is_empty() {
            self.buckets = vec![[0u32; 4]; Self::NBUCKETS];
            self.indexed = 0;
        } else if end < self.indexed {
            self.buckets.fill([0; 4]);
            self.indexed = 0;
        }
        let start = self.indexed.max(Self::GRAM);
        for t in start..end {
            self.put(tokens, t);
        }
        self.indexed = end;

        let b = Self::hash6(tokens, end);
        let cands = self.buckets[b];
        let mut best_l: usize = 0;
        let mut best_m: usize = 0;
        for &m32 in cands.iter().rev() {
            let m = m32 as usize;
            if m < Self::GRAM || m >= end {
                continue;
            }
            if tokens[m - Self::GRAM..m] != tokens[end - Self::GRAM..end] {
                continue;
            }
            let req = if m <= prompt_len { p_min_l } else { g_min_l };
            if req < Self::GRAM || m < req || end < req {
                continue;
            }
            let lim = Self::MAX_EXT.min(m).min(end);
            let mut l = Self::GRAM;
            while l < lim && tokens[m - 1 - l] == tokens[end - 1 - l] {
                l += 1;
            }
            if l >= req && l > best_l {
                best_l = l;
                best_m = m;
            }
        }
        if best_l == 0 {
            return None;
        }
        let avail = end - best_m;
        if avail < Self::MIN_CONT {
            return None;
        }
        let k = max_k.min(avail).min(DSP_KX);
        let mut out = [0i32; DSP_B];
        out[1..=k].copy_from_slice(&tokens[best_m..best_m + k]);
        Some((k as i32, best_l, out))
    }
}

/// Adaptive verify-length estimator up to `DSP_KX = 15` drafts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DspSpecLen {
    pub on: bool,
    pub levels: [i32; DSP_LEVELS_MAX],
    pub n_levels: usize,
    pub draft_round: f64,
    pub table: [f64; DSP_VX + 1],
    pub table_long: [f64; DSP_VX + 1],
    pub seed: [f64; DSP_KX + 1],
    pub pn: [f64; DSP_KX + 1],
    pub pk: [f64; DSP_KX + 1],
    pub bn: [[f64; DSP_NB]; DSP_KX + 1],
    pub bk: [[f64; DSP_NB]; DSP_KX + 1],
    pub pos_decay: f64,
    pub bucket_decay: f64,
    pub prior: f64,
    pub direct_lp: f64,
    pub pos_slope: f64,
    pub conc_slope: f64,
    pub conc_v16: f64,
    pub rounds: i64,
    pub chosen: [i64; DSP_KX + 1],
    pub pred_sum: f64,
    pub got_sum: f64,
}

impl Default for DspSpecLen {
    fn default() -> Self {
        DspSpecLen {
            on: false,
            levels: [0; DSP_LEVELS_MAX],
            n_levels: 0,
            draft_round: 9.5,
            // Verify ms for rows 1..=16 (rows 1..8 match SpecLen; rows 9..16 continue ~+6.3 ms/row at TP4)
            table: [
                0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4,
                103.7, 110.0, 116.3, 122.6, 128.9, 135.2, 141.5, 147.8,
            ],
            table_long: [
                0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4,
                103.7, 110.0, 116.3, 122.6, 128.9, 135.2, 141.5, 147.8,
            ],
            seed: [
                0.0, 0.78, 0.75, 0.72, 0.70, 0.70, 0.68, 0.68,
                0.66, 0.66, 0.64, 0.64, 0.62, 0.62, 0.60, 0.60,
            ],
            pn: [0.0; DSP_KX + 1],
            pk: [0.0; DSP_KX + 1],
            bn: [[0.0; DSP_NB]; DSP_KX + 1],
            bk: [[0.0; DSP_NB]; DSP_KX + 1],
            pos_decay: 0.9,
            bucket_decay: 0.998,
            prior: 1.5,
            direct_lp: 0.0,
            pos_slope: 0.0,
            conc_slope: 0.65,
            conc_v16: 0.0,
            rounds: 0,
            chosen: [0; DSP_KX + 1],
            pred_sum: 0.0,
            got_sum: 0.0,
        }
    }
}

fn at(lp: Option<&[f32]>, j: usize) -> f32 {
    lp.and_then(|l| l.get(j).copied()).unwrap_or(f32::NAN)
}

impl DspSpecLen {
    pub fn levels(&self) -> &[i32] {
        &self.levels[..self.n_levels]
    }

    pub fn set_levels(&mut self, v: &[i32]) -> bool {
        let mut l: Vec<i32> = v.iter().copied().filter(|&k| (1..=DSP_KX as i32).contains(&k)).collect();
        l.sort_unstable();
        l.dedup();
        self.n_levels = l.len().min(DSP_LEVELS_MAX);
        self.levels = [0; DSP_LEVELS_MAX];
        self.levels[..self.n_levels].copy_from_slice(&l[..self.n_levels]);
        self.n_levels > 0
    }

    pub fn rate(&self, j: usize) -> f64 {
        (self.pk[j] + self.prior * self.seed[j]) / (self.pn[j] + self.prior)
    }

    /// Calibrated cold-start prior per confidence bucket ([0.2, 0.4, 0.6, 0.75, 0.88, 0.95, 0.99] edges)
    /// so round 1 immediately verifies up to k=15 on high-confidence blocks and truncates early on low-confidence ones,
    /// while converging to exact empirical acceptance rates once bucket observations accumulate.
    pub const BUCKET_PRIOR: [f64; DSP_NB] = [0.15, 0.30, 0.50, 0.68, 0.82, 0.91, 0.96, 0.985];

    pub fn cond(&self, j: usize, lp: f32) -> f64 {
        let r = self.rate(j);
        if lp.is_nan() {
            return r;
        }
        let b = SpecLen::bucket(lp);
        let p0 = Self::BUCKET_PRIOR[b];
        let (mut n, mut k) = (0.0, 0.0);
        for i in 1..=DSP_KX {
            n += self.bn[i][b];
            k += self.bk[i][b];
        }
        let pool = (k + self.prior * p0) / (n + self.prior);
        (self.bk[j][b] + self.prior * pool) / (self.bn[j][b] + self.prior)
    }

    pub fn verify_ms_ctx(&self, rows: i32, ctx: i32) -> f64 {
        let r = rows.clamp(1, DSP_VX as i32) as usize;
        let ts = self.table[r];
        let tl = self.table_long[r];
        if !(tl > 0.0) || ctx <= 2048 {
            return ts;
        }
        if ctx >= 8192 {
            return tl;
        }
        let frac = (ctx - 2048) as f64 / (8192 - 2048) as f64;
        ts + frac * (tl - ts)
    }

    pub fn verify_ms(&self, rows: i32) -> f64 {
        self.verify_ms_ctx(rows, 0)
    }

    /// Context-aware verify cost for concurrent waterfill (M = 1..=48; solo M<=16 never calls this).
    pub fn verify_ms_ctx_wide(&self, rows: i32, ctx: i32) -> f64 {
        if rows <= 8 {
            return self.verify_ms_ctx(rows, ctx);
        }
        let v8 = self.verify_ms_ctx(8, ctx);
        let v16_raw = self.verify_ms_ctx(DSP_VX as i32, ctx);
        let v16 = if self.conc_v16 > 0.0 {
            self.conc_v16 + (v16_raw - self.table[DSP_VX]).max(0.0)
        } else {
            v16_raw
        };
        if rows <= DSP_VX as i32 {
            if self.conc_v16 > 0.0 {
                let frac = (rows - 8) as f64 / (DSP_VX as i32 - 8) as f64;
                return v8 + frac * (v16 - v8);
            }
            return self.verify_ms_ctx(rows, ctx);
        }
        let mult = if self.conc_slope > 0.0 { self.conc_slope } else { 0.65 };
        let slope = ((v16 - v8) / 8.0 * mult).max(0.4);
        v16 + slope * (rows - DSP_VX as i32) as f64
    }

    pub fn cond_cal(&self, j: usize, lp: f32, miss_ratio: f64, cont_p: bool) -> f64 {
        if self.direct_lp > 0.0 && !lp.is_nan() {
            let p_base = (lp as f64).exp().clamp(0.01, 0.999);
            let pos_mult = if self.pos_slope != 0.0 {
                (1.0 + self.pos_slope * (j.saturating_sub(1) as f64)).max(0.2)
            } else {
                1.0
            };
            let r_tot = self.direct_lp * pos_mult * miss_ratio;
            return (p_base / (p_base + (1.0 - p_base) * r_tot)).clamp(0.01, 0.999);
        }
        let p_emp = self.cond(j, lp);
        if lp.is_nan() || p_emp <= 0.0 || p_emp >= 1.0 {
            return p_emp;
        }
        let mut p_base = p_emp;
        let mut r_tot = miss_ratio;
        if cont_p {
            let b = SpecLen::bucket(lp);
            let p_mid = Self::BUCKET_PRIOR[b].clamp(0.01, 0.999);
            let pe = p_emp.clamp(0.01, 0.999);
            let r_emp = ((p_mid * (1.0 - pe)) / (pe * (1.0 - p_mid))).clamp(0.55, 1.85);
            p_base = (lp as f64).exp().clamp(0.01, 0.999);
            r_tot *= r_emp;
        }
        if (r_tot - 1.0).abs() < 1e-9 {
            return p_base;
        }
        (p_base / (p_base + (1.0 - p_base) * r_tot)).clamp(0.01, 0.999)
    }

    pub fn ratio_ctx_cal(&self, k: i32, lp: Option<&[f32]>, ctx: i32, miss_ratio: f64, cont_p: bool, e_out: Option<&mut f64>) -> f64 {
        let (mut e, mut s) = (1.0, 1.0);
        for j in 1..=k.clamp(0, DSP_KX as i32) as usize {
            s *= self.cond_cal(j, at(lp, j), miss_ratio, cont_p);
            e += s;
        }
        if let Some(o) = e_out {
            *o = e;
        }
        e / (self.verify_ms_ctx(k + 1, ctx) + self.draft_round)
    }

    pub fn ratio_ctx(&self, k: i32, lp: Option<&[f32]>, ctx: i32, e_out: Option<&mut f64>) -> f64 {
        self.ratio_ctx_cal(k, lp, ctx, 1.0, false, e_out)
    }

    pub fn ratio(&self, k: i32, lp: Option<&[f32]>, e_out: Option<&mut f64>) -> f64 {
        self.ratio_ctx(k, lp, 0, e_out)
    }

    pub fn choose_ctx_cal(&self, lp: Option<&[f32]>, n: i32, ctx: i32, miss_ratio: f64, cont_p: bool, e_out: Option<&mut f64>) -> i32 {
        let cap = n.clamp(1, DSP_KX as i32);
        let (mut best, mut br, mut be) = (0, -1.0, 1.0);
        for &k in self.levels() {
            if k > cap {
                break;
            }
            let mut e = 0.0;
            let r = self.ratio_ctx_cal(k, lp, ctx, miss_ratio, cont_p, Some(&mut e));
            if r > br * (1.0 + 1e-9) {
                br = r;
                best = k;
                be = e;
            }
        }
        if best == 0 {
            best = cap;
            let mut e = 0.0;
            let _ = self.ratio_ctx_cal(best, lp, ctx, miss_ratio, cont_p, Some(&mut e));
            be = e;
        }
        if let Some(o) = e_out {
            *o = be;
        }
        best
    }

    pub fn choose_ctx(&self, lp: Option<&[f32]>, n: i32, ctx: i32, e_out: Option<&mut f64>) -> i32 {
        self.choose_ctx_cal(lp, n, ctx, 1.0, false, e_out)
    }

    pub fn choose(&self, lp: Option<&[f32]>, n: i32, e_out: Option<&mut f64>) -> i32 {
        self.choose_ctx(lp, n, 0, e_out)
    }

    pub fn best_rate(&self, max_k: i32) -> f64 {
        let cap = max_k.clamp(1, DSP_KX as i32);
        if self.n_levels == 0 {
            return self.ratio(cap, None, None);
        }
        let mut br = 0.0;
        for &k in self.levels() {
            if k <= cap {
                br = dmax(br, self.ratio(k, None, None));
            }
        }
        br
    }

    pub fn observe(&mut self, k: i32, a: i32, lp: Option<&[f32]>, predicted: f64) {
        for j in 1..=DSP_KX {
            self.pn[j] *= self.pos_decay;
            self.pk[j] *= self.pos_decay;
            for b in 0..DSP_NB {
                self.bn[j][b] *= self.bucket_decay;
                self.bk[j][b] *= self.bucket_decay;
            }
        }
        let k_clamped = k.clamp(0, DSP_KX as i32);
        let mut j = 1;
        while j <= k_clamped && j <= a + 1 {
            let acc = if j <= a { 1.0 } else { 0.0 };
            let ju = j as usize;
            self.pn[ju] += 1.0;
            self.pk[ju] += acc;
            if let Some(l) = lp {
                let b = SpecLen::bucket(at(Some(l), ju));
                self.bn[ju][b] += 1.0;
                self.bk[ju][b] += acc;
            }
            j += 1;
        }
        self.rounds += 1;
        self.chosen[k_clamped as usize] += 1;
        self.pred_sum += predicted;
        self.got_sum += (a + 1) as f64;
    }

    pub fn fresh(&self) -> DspSpecLen {
        DspSpecLen {
            on: self.on,
            levels: self.levels,
            n_levels: self.n_levels,
            draft_round: self.draft_round,
            table: self.table,
            table_long: self.table_long,
            seed: self.seed,
            pos_decay: self.pos_decay,
            bucket_decay: self.bucket_decay,
            prior: self.prior,
            direct_lp: self.direct_lp,
            pos_slope: self.pos_slope,
            ..DspSpecLen::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_spec_len_adapts_up_to_15() {
        let mut s = DspSpecLen { on: true, ..DspSpecLen::default() };
        assert!(s.set_levels(&[1, 2, 4, 6, 8, 10, 12, 15, 20]));
        assert_eq!(s.levels(), &[1, 2, 4, 6, 8, 10, 12, 15]);
        let hi_lp = [-0.01f32; DSP_B];
        for _ in 0..40 {
            s.observe(15, 15, Some(&hi_lp), 0.0);
        }
        assert_eq!(s.choose(Some(&hi_lp), 15, None), 15);

        let mut s_low = s.fresh();
        let lo_lp = [-2.0f32; DSP_B];
        for _ in 0..40 {
            s_low.observe(6, 1, Some(&lo_lp), 0.0);
        }
        assert!(s_low.choose(Some(&lo_lp), 15, None) <= 4);

        // Cold-start round 1 with high confidence should immediately choose k >= 10 (no deadlock at k=3..4)
        let cold = s.fresh();
        assert!(cold.choose(Some(&hi_lp), 15, None) >= 10);
        assert!(cold.choose(Some(&lo_lp), 15, None) <= 2);
    }

    #[test]
    fn dsp_spec_len_ctx_interp() {
        let mut s = DspSpecLen { on: true, ..DspSpecLen::default() };
        for r in 1..=DSP_VX {
            s.table[r] = 30.0 + 5.0 * r as f64;
            s.table_long[r] = 40.0 + 6.0 * r as f64;
        }
        assert!((s.verify_ms_ctx(8, 512) - 70.0).abs() < 1e-9);
        assert!((s.verify_ms_ctx(8, 2048) - 70.0).abs() < 1e-9);
        assert!((s.verify_ms_ctx(8, 5120) - 79.0).abs() < 1e-9);
        assert!((s.verify_ms_ctx(8, 8192) - 88.0).abs() < 1e-9);
        assert!((s.verify_ms_ctx(8, 32768) - 88.0).abs() < 1e-9);
    }

    #[test]
    fn dsp_spec_len_cal_and_cont_p() {
        let s = DspSpecLen { on: true, ..DspSpecLen::default() };
        // Exact identity at miss_ratio=1.0, cont_p=false
        let lp = -0.08f32; // p ~ 0.923 (bucket 5)
        assert!((s.cond_cal(1, lp, 1.0, false) - s.cond(1, lp)).abs() < 1e-12);
        // Miss ratio > 1 trims uncertain tokens, < 1 boosts them
        assert!(s.cond_cal(1, lp, 1.5, false) < s.cond(1, lp));
        assert!(s.cond_cal(1, lp, 0.7, false) > s.cond(1, lp));
        // Continuous p separates tokens inside the same bucket (0.951 vs 0.989, both bucket 6)
        let p_lo = s.cond_cal(1, (0.951f32).ln(), 1.0, true);
        let p_hi = s.cond_cal(1, (0.989f32).ln(), 1.0, true);
        assert!(p_hi > p_lo + 0.03, "expected cont_p separation: {p_lo} vs {p_hi}");
    }

    #[test]
    fn dsp_spec_len_direct_lp_stateless() {
        let mut s = DspSpecLen { on: true, direct_lp: 2.0, ..DspSpecLen::default() };
        s.set_levels(&[1, 2, 4, 8, 12, 15]);
        let lp = (0.8f32).ln();
        let p0 = s.cond_cal(1, lp, 1.0, false);
        // p / (p + (1 - p) * 2.0) = 0.8 / (0.8 + 0.4) = 2/3
        assert!((p0 - (2.0 / 3.0)).abs() < 1e-6, "got {p0}");
        // Observe tons of failures into global buckets -> direct_lp must remain 100% invariant!
        let bad_lp = [-0.2f32; DSP_B];
        for _ in 0..50 {
            s.observe(8, 0, Some(&bad_lp), 0.0);
        }
        let p1 = s.cond_cal(1, lp, 1.0, false);
        assert!((p1 - p0).abs() < 1e-12, "direct_lp must ignore global bucket pollution: {p0} vs {p1}");
        // Per-slot miss_ratio multiplies beta cleanly
        let p_mr = s.cond_cal(1, lp, 1.5, false);
        let exp_mr = 0.8 / (0.8 + 0.2 * 3.0);
        assert!((p_mr - exp_mr).abs() < 1e-6, "got {p_mr} vs {exp_mr}");
        assert_eq!(s.fresh().direct_lp, 2.0);
    }

    #[test]
    fn dsp_spec_len_direct_lp_pos_slope() {
        let s0 = DspSpecLen { on: true, direct_lp: 2.6, pos_slope: 0.0, ..DspSpecLen::default() };
        let sn = DspSpecLen { on: true, direct_lp: 2.6, pos_slope: -0.035, ..DspSpecLen::default() };
        let lp = (0.85f32).ln();
        // At j=1 (first draft), pos_slope has zero effect:
        assert!((s0.cond_cal(1, lp, 1.0, false) - sn.cond_cal(1, lp, 1.0, false)).abs() < 1e-12);
        // At j=11 (deeper streak), negative pos_slope reduces effective beta -> higher conditional prob:
        let p_flat = s0.cond_cal(11, lp, 1.0, false);
        let p_deep = sn.cond_cal(11, lp, 1.0, false);
        let exp_deep = 0.85 / (0.85 + 0.15 * (2.6 * (1.0 - 0.35)));
        assert!((p_deep - exp_deep).abs() < 1e-6, "got {p_deep} vs {exp_deep}");
        assert!(p_deep > p_flat + 0.04, "expected deep streak confidence lift: {p_deep} vs {p_flat}");
        assert!((sn.fresh().pos_slope - (-0.035)).abs() < 1e-12);
    }
}
